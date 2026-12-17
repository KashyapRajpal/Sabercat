// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent double-precision CPU compositor for the hybrid mesh path (plan 3.1.2 and
// 3.1.3, modes Default, Stable and TileRayDepth, plan 8.6). It merges each pixel's
// front and behind splat walks with the resolved opaque layer:
//
//   Front walk:  T = 1, C = 0; for e in L_p, front entries only: C += T a c; T *= 1 - a;
//                stop when T < 1e-4.
//   Behind walk (only when cov < 1): Tb = 1, Cb = 0; the same over behind entries.
//   S = C + T (1 - cov) Cb,  aS = (1 - T) + T (1 - cov)(1 - Tb)
//   out.rgb = S + T O_premul,  out.a = aS + T cov
//   D = sum_front T a z + T cov dO + T (1 - cov) sum_behind Tb a z
//   front = depth of the first front contributor; else (cov > 0 ? dO : 0)
//
// An entry is front when depth_e < dO - occlusionDepthBias; a tie is behind. cov == 0
// makes every entry front. Alpha below 1/255 is skipped, as in cpu_splat_reference.h.
//
// Two entry points:
//   compositeTileLists()  Tier 1. The GPU's per-tile lists (sortedValues, tileRanges), its
//                         projected records and a mesh layer (cpu_mesh_raster.h or a
//                         readMeshLayer readback) go in; no key is recomputed.
//   cpuRenderWithMeshes() Tier 2. Projects and bins on the CPU with cpu_splat_reference.h,
//                         orders each tile with the mode's key, then runs the Tier 1 core.
//
// Transparent fragments (plan 3.2) join the same lists. A list value with bit 31 set,
// 0x80000000 | index, names CpuFragment[index]; it contributes only at the fragment's own
// pixel, with alpha = fragment alpha * coverageFraction (plan 5). Tier 2 keys a fragment by
// its depth (Default, TileRayDepth) or by its Stable bucket with no hysteresis. At equal keys a
// splat sorts before a fragment.
//
// Output is row-major, top row first, pixel index y * width + x, as cpu_reference::cpuRender.
// Everything is double, so the only fp32 error in a comparison is the GPU's.
//
// Mode keys (Tier 2):
//   Default       center depth (double), as cpuRender.
//   Stable        sticky bucket key from examples/sort_study/stable_key_model.h
//                 (stableKeyStep). The key is per Gaussian; state carries across calls
//                 through the stableKeys argument. Link stable_key_model.cpp.
//   TileRayDepth  float(max(t*, 0)) where t* is the peak depth of the Gaussian along the ray
//                 through the tile center (px = 16 tx + 7.5, py = 16 ty + 7.5), the key the
//                 sort study checks against (sort_modes_test, section e2).
// Ties on the key fall back to Gaussian index, as the sort does.

#include "cpu_mesh_raster.h"
#include "cpu_splat_reference.h"
#include "../sort_study/stable_key_model.h"

#include <sabercat/forward_pass.h>
#include <sabercat/mesh.h>
#include <sabercat/render_config.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sabercat::cpu
{

enum class CpuMeshMode : uint32_t
{
    Default = 0,
    Stable = 1,
    TileRayDepth = 2,
};

// The walk-mode knobs. The Stable fields are read by cpuRenderWithMeshes only; Tier 1
// takes its ordering from the GPU lists.
struct CpuMeshCompositeFlags
{
    double occlusionDepthBias = 0.0; // front if depth_e < dO - bias
    double stableHysteresis = 1.0;   // buckets (Sabercat default SortSettings)
    CpuMeshMode mode = CpuMeshMode::Default;
    uint32_t stableBucketsPerOctave = 1024; // Sabercat default SortSettings
};

// The GPU's per-tile lists. sortedValues holds Gaussian indices for every tile;
// tileRanges[tile] = [first, last) into it, tile row-major with tilesX = ceil(width / 16).
struct CpuTileLists
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> sortedValues;
    std::vector<TileRange> tileRanges;
};

// Per-pixel result. Every array is row-major, top row first, one entry per pixel unless the
// comment says otherwise. Depth layouts follow plan 3.1.3 and the 1.1 kernel's units.
struct CpuMeshCompositeResult
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<double> rgba;          // 4 per pixel: out.rgb, out.a
    std::vector<double> splatRgb;      // 3 per pixel: S
    std::vector<double> splatAlpha;    // aS
    std::vector<double> transmittance; // Tf, the front-walk transmittance
    std::vector<double> depthSum;      // D, unnormalized: sum of weights times depth
    std::vector<double> frontDepth;    // "front" layout
    std::vector<double> coverage;      // out.a, kept separately for the depth outputs
};

// A mesh layer with no geometry: cov = 0 and dO = +inf everywhere. Passing it to
// cpuRenderWithMeshes gives the mesh-free splat render.
inline CpuMeshLayer cpuEmptyMeshLayer(uint32_t width, uint32_t height)
{
    const size_t pixels = static_cast<size_t>(width) * height;
    CpuMeshLayer layer;
    layer.depth.assign(pixels, std::numeric_limits<double>::infinity());
    layer.coverage.assign(pixels, 0.0);
    layer.color.assign(pixels * 4, 0.0f);
    layer.ambiguous.assign(pixels, 0);
    layer.texelMargin.assign(pixels, std::numeric_limits<double>::infinity());
    return layer;
}

namespace compositor_detail
{

// Alpha below this is skipped (plan 3.1.3); transmittance below this stops a walk.
constexpr double kAlphaSkip = 1.0 / 255.0;
constexpr double kTransmittanceStop = 1e-4;

// The double view of one splat record that the compositor reads.
struct Splat
{
    double center[2];
    double conic[3];
    double alpha;
    double color[3];
    double depth;
};

inline Splat splatFromProjected(const ProjectedGaussian & p)
{
    Splat s{};
    s.center[0] = static_cast<double>(p.center.x);
    s.center[1] = static_cast<double>(p.center.y);
    s.conic[0] = static_cast<double>(p.conic.x);
    s.conic[1] = static_cast<double>(p.conic.y);
    s.conic[2] = static_cast<double>(p.conic.z);
    s.alpha = static_cast<double>(p.alpha);
    s.color[0] = static_cast<double>(p.color.x);
    s.color[1] = static_cast<double>(p.color.y);
    s.color[2] = static_cast<double>(p.color.z);
    s.depth = static_cast<double>(p.depth);
    return s;
}

inline Splat splatFromCpu(const cpu_reference::CpuSplat & p)
{
    Splat s{};
    s.center[0] = p.center[0];
    s.center[1] = p.center[1];
    s.conic[0] = p.conic[0];
    s.conic[1] = p.conic[1];
    s.conic[2] = p.conic[2];
    s.alpha = p.alpha;
    s.color[0] = p.color[0];
    s.color[1] = p.color[1];
    s.color[2] = p.color[2];
    s.depth = p.depth;
    return s;
}

// The per-pixel splat weight, in the operation order of cpu_reference::cpuRender so that
// a mesh-free composite reproduces it exactly. Returns false for an entry that does not
// contribute (negative exponent or alpha below 1/255).
inline bool evaluateSplat(const Splat & s, uint32_t x, uint32_t y, double & alpha)
{
    const double dx = static_cast<double>(x) - s.center[0];
    const double dy = static_cast<double>(y) - s.center[1];
    const double exponent =
        s.conic[0] * dx * dx + 2.0 * s.conic[1] * dx * dy + s.conic[2] * dy * dy;
    if (exponent < 0.0)
    {
        return false;
    }
    alpha = std::min(s.alpha * std::exp(-0.5 * exponent), static_cast<double>(kMaxAlpha));
    return alpha >= kAlphaSkip;
}

// Value words of the lists. Bit 31 marks a fragment; the low bits index the fragment records.
constexpr uint32_t kFragmentTag = 0x80000000u;
constexpr uint32_t kFragmentIndexMask = 0x7FFFFFFFu;

inline Splat splatFromFragment(const CpuFragment & f)
{
    Splat s{};
    s.color[0] = static_cast<double>(f.color[0]);
    s.color[1] = static_cast<double>(f.color[1]);
    s.color[2] = static_cast<double>(f.color[2]);
    s.depth = static_cast<double>(f.depth);
    return s;
}

// Depth of a list entry. Splats use their own depth; a fragment uses its record's.
inline double entryDepth(const std::vector<Splat> & splats, const std::vector<CpuFragment> & fragments, uint32_t v)
{
    return (v & kFragmentTag) != 0 ? static_cast<double>(fragments[v & kFragmentIndexMask].depth) : splats[v].depth;
}

// The entry's splat view (color and depth), for the walk.
inline Splat entrySplat(const std::vector<Splat> & splats, const std::vector<CpuFragment> & fragments, uint32_t v)
{
    return (v & kFragmentTag) != 0 ? splatFromFragment(fragments[v & kFragmentIndexMask]) : splats[v];
}

// Alpha of entry v at pixel (x, y). A fragment contributes only at its own pixel, and its alpha
// is scaled by the coverage fraction (plan 5). False when it does not contribute there.
inline bool entryAlpha(const std::vector<Splat> & splats, const std::vector<CpuFragment> & fragments, uint32_t v,
                       uint32_t x, uint32_t y, double & alpha)
{
    if ((v & kFragmentTag) == 0)
    {
        return evaluateSplat(splats[v], x, y, alpha);
    }
    const CpuFragment & f = fragments[v & kFragmentIndexMask];
    if (f.x != x || f.y != y)
    {
        return false;
    }
    alpha = static_cast<double>(f.alpha) * static_cast<double>(f.coverageFraction);
    return alpha >= kAlphaSkip;
}

// The empty fragment list, for the splat-only entry points.
inline const std::vector<CpuFragment> & noFragments()
{
    static const std::vector<CpuFragment> kEmpty;
    return kEmpty;
}

// One walk over a pixel's entries.
struct Walk
{
    double transmittance = 1.0;
    double rgb[3] = {0.0, 0.0, 0.0};
    double depthSum = 0.0;
    double firstDepth = 0.0;
    bool hasFirst = false;

    void accumulate(const Splat & s, double alpha)
    {
        for (int ch = 0; ch < 3; ++ch)
        {
            rgb[ch] += transmittance * alpha * s.color[ch];
        }
        depthSum += transmittance * alpha * s.depth;
        if (!hasFirst)
        {
            hasFirst = true;
            firstDepth = s.depth;
        }
        transmittance *= 1.0 - alpha;
    }
};

// Shared by both tiers. Validates the inputs, then runs plan 3.1.3 per pixel.
inline CpuMeshCompositeResult compositeCore(const std::vector<Splat> & splats,
                                            const std::vector<CpuFragment> & fragments,
                                            const std::vector<uint32_t> & sortedValues,
                                            const std::vector<TileRange> & tileRanges,
                                            uint32_t width, uint32_t height,
                                            const CpuMeshLayer & layer,
                                            const CpuMeshCompositeFlags & flags)
{
    if (width == 0 || height == 0)
    {
        throw std::invalid_argument("cpu_mesh_compositor: image size must be positive");
    }
    if (!std::isfinite(flags.occlusionDepthBias))
    {
        throw std::invalid_argument("cpu_mesh_compositor: occlusionDepthBias must be finite");
    }
    if (flags.mode != CpuMeshMode::Default && flags.mode != CpuMeshMode::Stable
        && flags.mode != CpuMeshMode::TileRayDepth)
    {
        throw std::invalid_argument("cpu_mesh_compositor: unknown mode");
    }
    const size_t pixelCount = static_cast<size_t>(width) * height;
    if (layer.depth.size() != pixelCount || layer.coverage.size() != pixelCount
        || layer.color.size() != pixelCount * 4)
    {
        throw std::invalid_argument(
            "cpu_mesh_compositor: mesh layer size does not match the image");
    }
    const uint32_t tilesX = dispatchGroups(width, kTileSize);
    const uint32_t tilesY = dispatchGroups(height, kTileSize);
    if (tileRanges.size() != static_cast<size_t>(tilesX) * tilesY)
    {
        throw std::invalid_argument(
            "cpu_mesh_compositor: tileRanges must hold tilesX * tilesY entries");
    }
    for (const TileRange & range : tileRanges)
    {
        if (range.first > range.last || range.last > sortedValues.size())
        {
            throw std::invalid_argument("cpu_mesh_compositor: tile range outside sortedValues");
        }
    }
    for (uint32_t v : sortedValues)
    {
        if ((v & kFragmentTag) != 0)
        {
            if ((v & kFragmentIndexMask) >= fragments.size())
            {
                throw std::invalid_argument("cpu_mesh_compositor: sortedValues names a missing fragment");
            }
        }
        else if (v >= splats.size())
        {
            throw std::invalid_argument("cpu_mesh_compositor: sortedValues names a missing splat");
        }
    }
    for (const CpuFragment & f : fragments)
    {
        if (f.x >= width || f.y >= height)
        {
            throw std::invalid_argument("cpu_mesh_compositor: fragment lies outside the image");
        }
    }

    // Default's early break relies on a list that is non-decreasing in depth. Check it
    // instead of assuming it, so a mis-keyed list fails loudly.
    const bool monotone = flags.mode == CpuMeshMode::Default;
    if (monotone)
    {
        for (const TileRange & range : tileRanges)
        {
            for (uint32_t i = range.first + 1; i < range.last; ++i)
            {
                if (entryDepth(splats, fragments, sortedValues[i]) < entryDepth(splats, fragments, sortedValues[i - 1]))
                {
                    throw std::invalid_argument(
                        "cpu_mesh_compositor: Default tile list is not monotone in depth");
                }
            }
        }
    }

    CpuMeshCompositeResult out;
    out.width = width;
    out.height = height;
    out.rgba.assign(pixelCount * 4, 0.0);
    out.splatRgb.assign(pixelCount * 3, 0.0);
    out.splatAlpha.assign(pixelCount, 0.0);
    out.transmittance.assign(pixelCount, 1.0);
    out.depthSum.assign(pixelCount, 0.0);
    out.frontDepth.assign(pixelCount, 0.0);
    out.coverage.assign(pixelCount, 0.0);

    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const size_t p = static_cast<size_t>(y) * width + x;
            const TileRange range =
                tileRanges[static_cast<size_t>(y / kTileSize) * tilesX + x / kTileSize];

            const double cov = layer.coverage[p];
            const double dO = layer.depth[p];
            const bool covered = cov > 0.0;
            const double threshold = dO - flags.occlusionDepthBias;
            const auto isFront = [&](uint32_t v)
            {
                return !covered || entryDepth(splats, fragments, v) < threshold;
            };

            // Default: the front entries are a prefix of the list. split is the first behind one.
            size_t split = range.last;
            if (monotone)
            {
                split = range.first;
                while (split < range.last && isFront(sortedValues[split]))
                {
                    ++split;
                }
            }

            Walk front;
            const size_t frontEnd = monotone ? split : range.last;
            for (size_t i = range.first; i < frontEnd; ++i)
            {
                const uint32_t v = sortedValues[i];
                if (!isFront(v))
                {
                    continue;
                }
                double alpha = 0.0;
                if (!entryAlpha(splats, fragments, v, x, y, alpha))
                {
                    continue;
                }
                front.accumulate(entrySplat(splats, fragments, v), alpha);
                if (front.transmittance < kTransmittanceStop)
                {
                    break;
                }
            }

            Walk behind;
            if (cov < 1.0)
            {
                const size_t behindStart = monotone ? split : range.first;
                for (size_t i = behindStart; i < range.last; ++i)
                {
                    const uint32_t v = sortedValues[i];
                    if (isFront(v))
                    {
                        continue;
                    }
                    double alpha = 0.0;
                    if (!entryAlpha(splats, fragments, v, x, y, alpha))
                    {
                        continue;
                    }
                    behind.accumulate(entrySplat(splats, fragments, v), alpha);
                    if (behind.transmittance < kTransmittanceStop)
                    {
                        break;
                    }
                }
            }

            const double T = front.transmittance;
            const double Tb = behind.transmittance;
            const double behindWeight = T * (1.0 - cov);
            const double O[3] = {static_cast<double>(layer.color[4 * p + 0]),
                                 static_cast<double>(layer.color[4 * p + 1]),
                                 static_cast<double>(layer.color[4 * p + 2])};

            double rgb[3];
            for (int ch = 0; ch < 3; ++ch)
            {
                const double S = front.rgb[ch] + behindWeight * behind.rgb[ch];
                out.splatRgb[3 * p + ch] = S;
                rgb[ch] = S + T * O[ch];
            }
            const double aS = (1.0 - T) + behindWeight * (1.0 - Tb);
            const double alphaOut = aS + T * cov;
            out.splatAlpha[p] = aS;
            out.transmittance[p] = T;

            // A zero-coverage pixel has dO = +inf, and 0 * inf is NaN, so the mesh term is skipped.
            out.depthSum[p] =
                front.depthSum + (covered ? T * cov * dO : 0.0) + behindWeight * behind.depthSum;
            out.frontDepth[p] = front.hasFirst ? front.firstDepth : (covered ? dO : 0.0);

            out.rgba[4 * p + 0] = rgb[0];
            out.rgba[4 * p + 1] = rgb[1];
            out.rgba[4 * p + 2] = rgb[2];
            out.rgba[4 * p + 3] = alphaOut;
            out.coverage[p] = alphaOut;
        }
    }
    return out;
}

// Peak depth of a Gaussian along the ray through pixel center (px, py), in camera space:
// t* = (m^T A d) / (d^T A d), with A = adj(Sigma) (the determinant cancels). d = ((px - cx) / fx,
// -(py - cy) / fy, -1) is the ray the sort study uses. Falls back to centerDepth if non-finite.
inline double tileRayPeakDepth(const cpu_reference::CpuCamera & cam,
                               const cpu_reference::SyntheticGaussian & g, double px, double py,
                               double centerDepth)
{
    const glm::mat4 & m = cam.worldToCamera;
    double W[3][3];
    double local[3];
    for (int i = 0; i < 3; ++i)
    {
        local[i] = static_cast<double>(m[3][i]);
        for (int j = 0; j < 3; ++j)
        {
            W[i][j] = static_cast<double>(m[j][i]);
            local[i] += W[i][j] * static_cast<double>(g.position[j]);
        }
    }

    double sigmaWorld[3][3];
    cpu_reference::cpuCovariance(g.scale, g.rotation, sigmaWorld);
    double WS[3][3];
    double S[3][3];
    for (int i = 0; i < 3; ++i)
    {
        for (int l = 0; l < 3; ++l)
        {
            WS[i][l] = W[i][0] * sigmaWorld[0][l] + W[i][1] * sigmaWorld[1][l]
                       + W[i][2] * sigmaWorld[2][l];
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            S[i][j] = WS[i][0] * W[j][0] + WS[i][1] * W[j][1] + WS[i][2] * W[j][2];
        }
    }

    // Adjugate of the symmetric matrix S.
    const double a = S[0][0], b = S[0][1], c = S[0][2], d = S[1][1], e = S[1][2], f = S[2][2];
    const double A[3][3] = {
        {d * f - e * e, c * e - b * f, b * e - c * d},
        {c * e - b * f, a * f - c * c, b * c - a * e},
        {b * e - c * d, b * c - a * e, a * d - b * b},
    };

    const double dir[3] = {(px - static_cast<double>(cam.cx)) / static_cast<double>(cam.fx),
                           -(py - static_cast<double>(cam.cy)) / static_cast<double>(cam.fy), -1.0};
    double Ad[3];
    for (int i = 0; i < 3; ++i)
    {
        Ad[i] = A[i][0] * dir[0] + A[i][1] * dir[1] + A[i][2] * dir[2];
    }
    const double num = local[0] * Ad[0] + local[1] * Ad[1] + local[2] * Ad[2];
    const double den = dir[0] * Ad[0] + dir[1] * Ad[1] + dir[2] * Ad[2];
    const double t = num / den;
    return std::isfinite(t) ? t : centerDepth;
}

} // namespace compositor_detail

// Tier 1. The GPU's lists and projected records, composited against a mesh layer.
// projected[g] is the GPU's ProjectedGaussian for Gaussian index g.
inline CpuMeshCompositeResult compositeTileLists(const CpuTileLists & lists,
                                                 const std::vector<ProjectedGaussian> & projected,
                                                 const CpuMeshLayer & layer,
                                                 const CpuMeshCompositeFlags & flags)
{
    std::vector<compositor_detail::Splat> splats;
    splats.reserve(projected.size());
    for (const ProjectedGaussian & p : projected)
    {
        splats.push_back(compositor_detail::splatFromProjected(p));
    }
    return compositor_detail::compositeCore(splats, compositor_detail::noFragments(), lists.sortedValues,
                                            lists.tileRanges, lists.width, lists.height, layer, flags);
}

// Tier 1 with transparent fragments. The list's value words may carry fragment tags (see the
// header comment); fragments[index] is the record they name.
inline CpuMeshCompositeResult compositeWithFragments(const CpuTileLists & lists,
                                                     const std::vector<ProjectedGaussian> & projected,
                                                     const std::vector<CpuFragment> & fragments,
                                                     const CpuMeshLayer & layer,
                                                     const CpuMeshCompositeFlags & flags)
{
    std::vector<compositor_detail::Splat> splats;
    splats.reserve(projected.size());
    for (const ProjectedGaussian & p : projected)
    {
        splats.push_back(compositor_detail::splatFromProjected(p));
    }
    return compositor_detail::compositeCore(splats, fragments, lists.sortedValues, lists.tileRanges,
                                            lists.width, lists.height, layer, flags);
}

// Tier 2 core, shared by the splat-only and fragment entry points. Projects, orders and bins
// the Gaussians and fragments on the CPU, then composites against the layer. Fragments are
// keyed as entries with index Gaussians + f, so at equal keys a splat sorts first.
// stableKeys (optional) carries the Stable sticky keys across calls: nullptr or an empty
// vector starts fresh (sentinel keys), a vector of one key per Gaussian is read and then
// overwritten with the new keys. Only Stable reads or writes it.
inline CpuMeshCompositeResult tier2Composite(
    const std::vector<cpu_reference::SyntheticGaussian> & gaussians,
    const cpu_reference::CpuCamera & camera, const CpuMeshLayer & layer,
    const std::vector<CpuFragment> & fragments, const CpuMeshCompositeFlags & flags,
    std::vector<uint32_t> * stableKeys)
{
    if (camera.width == 0 || camera.height == 0)
    {
        throw std::invalid_argument("cpu_mesh_compositor: camera image size must be positive");
    }
    const size_t count = gaussians.size();

    std::vector<cpu_reference::CpuSplat> projected(count);
    std::vector<compositor_detail::Splat> splats(count);
    for (size_t i = 0; i < count; ++i)
    {
        projected[i] = cpu_reference::cpuProject(gaussians[i], camera);
        splats[i] = compositor_detail::splatFromCpu(projected[i]);
    }

    // Stable: one sticky key per Gaussian, updated exactly as the sort study's host model does.
    std::vector<uint32_t> stableKey;
    if (flags.mode == CpuMeshMode::Stable)
    {
        if (!(flags.stableBucketsPerOctave > 0) || !std::isfinite(flags.stableHysteresis)
            || flags.stableHysteresis < 0.0)
        {
            throw std::invalid_argument(
                "cpu_mesh_compositor: Stable needs buckets > 0 and hysteresis >= 0");
        }
        if (stableKeys != nullptr)
        {
            if (stableKeys->empty())
            {
                stableKeys->assign(count, study::kStableSentinel);
            }
            if (stableKeys->size() != count)
            {
                throw std::invalid_argument(
                    "cpu_mesh_compositor: stableKeys must hold one key per Gaussian");
            }
        }
        stableKey.assign(count, study::kStableSentinel);
        for (size_t i = 0; i < count; ++i)
        {
            const uint32_t stored =
                stableKeys != nullptr ? (*stableKeys)[i] : study::kStableSentinel;
            stableKey[i] = study::stableKeyStep(stored, static_cast<float>(projected[i].depth),
                                                projected[i].visible ? projected[i].tileCount : 0u,
                                                static_cast<float>(flags.stableBucketsPerOctave),
                                                static_cast<float>(flags.stableHysteresis));
            if (stableKeys != nullptr)
            {
                (*stableKeys)[i] = stableKey[i];
            }
        }
    }

    const uint32_t tilesX = dispatchGroups(camera.width, kTileSize);
    const uint32_t tilesY = dispatchGroups(camera.height, kTileSize);
    std::vector<std::vector<uint32_t>> bins(static_cast<size_t>(tilesX) * tilesY);
    for (uint32_t i = 0; i < count; ++i)
    {
        const cpu_reference::CpuSplat & s = projected[i];
        if (!s.visible)
        {
            continue;
        }
        for (int ty = s.tileMin[1]; ty <= s.tileMax[1]; ++ty)
        {
            for (int tx = s.tileMin[0]; tx <= s.tileMax[0]; ++tx)
            {
                bins[static_cast<size_t>(ty) * tilesX + tx].push_back(i);
            }
        }
    }

    // Fragments bin into the tile of their own pixel. Their indices follow the splats' so that
    // one sort orders both, with the splat first at equal keys.
    const size_t fragmentCount = fragments.size();
    if (count + fragmentCount > compositor_detail::kFragmentTag)
    {
        throw std::invalid_argument("cpu_mesh_compositor: entries exceed the fragment tag range");
    }
    for (size_t f = 0; f < fragmentCount; ++f)
    {
        const CpuFragment & frag = fragments[f];
        if (frag.x >= camera.width || frag.y >= camera.height)
        {
            throw std::invalid_argument("cpu_mesh_compositor: fragment lies outside the image");
        }
        const size_t tile = static_cast<size_t>(frag.y / kTileSize) * tilesX + frag.x / kTileSize;
        bins[tile].push_back(static_cast<uint32_t>(count + f));
    }

    CpuTileLists lists;
    lists.width = camera.width;
    lists.height = camera.height;
    lists.tileRanges.resize(bins.size());
    for (size_t tile = 0; tile < bins.size(); ++tile)
    {
        const uint32_t tx = static_cast<uint32_t>(tile % tilesX);
        const uint32_t ty = static_cast<uint32_t>(tile / tilesX);
        const double px = static_cast<double>(kTileSize) * tx + 7.5;
        const double py = static_cast<double>(kTileSize) * ty + 7.5;

        // Each entry's (key, index) pair; the index breaks ties, as the GPU sort does.
        std::vector<std::pair<double, uint32_t>> keyed;
        keyed.reserve(bins[tile].size());
        for (uint32_t entry : bins[tile])
        {
            if (entry >= count)
            {
                // A fragment: keyed by its depth (Default, TileRayDepth), or by the Stable
                // bucket of its depth with no hysteresis (plan 3.2; a fragment has no sticky key).
                const CpuFragment & frag = fragments[entry - count];
                double fragmentKey = static_cast<double>(frag.depth);
                if (flags.mode == CpuMeshMode::Stable)
                {
                    fragmentKey = static_cast<double>(
                        study::stableKeyStep(study::kStableSentinel, frag.depth, 1u,
                                             static_cast<float>(flags.stableBucketsPerOctave), 0.0f));
                }
                keyed.emplace_back(fragmentKey, entry);
                continue;
            }
            const uint32_t g = entry;
            double key = projected[g].depth;
            if (flags.mode == CpuMeshMode::Stable)
            {
                key = static_cast<double>(stableKey[g]);
            }
            else if (flags.mode == CpuMeshMode::TileRayDepth)
            {
                const double peak =
                    compositor_detail::tileRayPeakDepth(camera, gaussians[g], px, py,
                                                        projected[g].depth);
                key = static_cast<double>(static_cast<float>(std::max(peak, 0.0)));
            }
            keyed.emplace_back(key, g);
        }
        std::sort(keyed.begin(), keyed.end());

        const size_t first = lists.sortedValues.size();
        for (const auto & entry : keyed)
        {
            lists.sortedValues.push_back(entry.second < count
                                             ? entry.second
                                             : compositor_detail::kFragmentTag
                                                   | static_cast<uint32_t>(entry.second - count));
        }
        lists.tileRanges[tile] = TileRange{static_cast<uint32_t>(first),
                                           static_cast<uint32_t>(lists.sortedValues.size())};
    }

    return compositor_detail::compositeCore(splats, fragments, lists.sortedValues, lists.tileRanges,
                                            lists.width, lists.height, layer, flags);
}

// Tier 2 against a mesh layer, splats only. Same result as before fragments existed.
inline CpuMeshCompositeResult cpuRenderWithMeshes(
    const std::vector<cpu_reference::SyntheticGaussian> & gaussians,
    const cpu_reference::CpuCamera & camera, const CpuMeshLayer & layer,
    const CpuMeshCompositeFlags & flags, std::vector<uint32_t> * stableKeys = nullptr)
{
    return tier2Composite(gaussians, camera, layer, compositor_detail::noFragments(), flags, stableKeys);
}

// Tier 2 with transparent fragments and a mesh layer, both given.
inline CpuMeshCompositeResult compositeWithFragments(
    const std::vector<cpu_reference::SyntheticGaussian> & gaussians,
    const cpu_reference::CpuCamera & camera, const CpuMeshLayer & layer,
    const std::vector<CpuFragment> & fragments, const CpuMeshCompositeFlags & flags,
    std::vector<uint32_t> * stableKeys = nullptr)
{
    return tier2Composite(gaussians, camera, layer, fragments, flags, stableKeys);
}

// Tier 2 end to end: the mesh layer and the transparent fragments are rasterized from the scene
// (cpu_mesh_raster.h), then composited with the splats.
inline CpuMeshCompositeResult compositeWithFragments(
    const std::vector<cpu_reference::SyntheticGaussian> & gaussians,
    const cpu_reference::CpuCamera & camera, const MeshScene & scene, uint32_t msaaSamples,
    double nearDepth, const CpuMeshCompositeFlags & flags,
    std::vector<uint32_t> * stableKeys = nullptr)
{
    CpuMeshCamera meshCamera;
    meshCamera.worldToCamera = camera.worldToCamera;
    meshCamera.fx = camera.fx;
    meshCamera.fy = camera.fy;
    meshCamera.cx = camera.cx;
    meshCamera.cy = camera.cy;
    meshCamera.width = camera.width;
    meshCamera.height = camera.height;
    const CpuMeshLayer layer = rasterizeMeshes(scene, meshCamera, msaaSamples, nearDepth);
    const std::vector<CpuFragment> fragments =
        rasterizeTransparentFragments(scene, meshCamera, layer, msaaSamples, nearDepth);
    return tier2Composite(gaussians, camera, layer, fragments, flags, stableKeys);
}

// Tier 2 with the mesh layer rasterized here from the scene (cpu_mesh_raster.h, same defaults).
inline CpuMeshCompositeResult cpuRenderWithMeshes(
    const std::vector<cpu_reference::SyntheticGaussian> & gaussians,
    const cpu_reference::CpuCamera & camera, const MeshScene & scene, uint32_t msaaSamples,
    double nearDepth, const CpuMeshCompositeFlags & flags,
    std::vector<uint32_t> * stableKeys = nullptr)
{
    CpuMeshCamera meshCamera;
    meshCamera.worldToCamera = camera.worldToCamera;
    meshCamera.fx = camera.fx;
    meshCamera.fy = camera.fy;
    meshCamera.cx = camera.cx;
    meshCamera.cy = camera.cy;
    meshCamera.width = camera.width;
    meshCamera.height = camera.height;
    const CpuMeshLayer layer = rasterizeMeshes(scene, meshCamera, msaaSamples, nearDepth);
    return cpuRenderWithMeshes(gaussians, camera, layer, flags, stableKeys);
}

} // namespace sabercat::cpu
