// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Independent CPU models of the window sort modes (PixelWindow K16 and K32, Hybrid K8) and the
// stochastic sort modes (S4 and S8) with a triangle layer. They follow plan 1.2.0-hybrid.md
// sections 3.1.2 (occlusion per mode), 3.1.3 (per-pixel compositing), 3.2 (fragment candidates)
// and 8.8 (P6). The splat ordering and the stochastic threshold reuse the existing sort-study
// models (examples/sort_study/cpu_reference.cpp and blue_noise.h), so the models reduce to them
// exactly when the opaque layer is empty. No shader or renderer source is used.
//
// Conventions where the plan is silent. Each one is also stated where it is made.
//   M1  Window modes take no fragments (Q9). A tile list that names a fragment is refused with
//       std::invalid_argument.
//   M2  A splat's depth for occlusion is its per-pixel ray depth t* at arrival (the double value
//       evalRayDepth gives, NaN mapped to +inf). dO is in the same units. A splat is FRONT when
//       t* < dO - occlusionDepthBias, and BEHIND otherwise, so a tie is behind. With cov = 0 every
//       splat is front (dO is not read).
//   M3  The front walk is the existing K-entry window, popped smallest first on overflow. After a
//       pop saturates the front walk (T < 1e-4), later front entries are skipped. Behind entries
//       are still seen.
//   M4  Behind entries blend at arrival, outside the window, in their own walk (Tb, Cb). The walk
//       stops once Tb < 1e-4, the same floor as the front walk. The walk is skipped when cov >= 1,
//       since its weight (1 - cov) is zero then.
//   M5  Stochastic fragment candidates. Their depth is the fragment depth z_f (no ray form), their
//       alpha is a_f as given (no 1/255 cut-off and no 0.99 clamp, which are splat rules), and a
//       fragment is a candidate only at pixel == fragment.pixel. Its list position decides ties, as
//       for splats. The per-sample threshold key of a fragment is its record content,
//       meshFragmentKey (P6 Part A), not its value word 0x80000000 | index: the GPU's append
//       position is not deterministic. A splat's key is its Gaussian index, as before.
//   M6  Stochastic opaque seeds. Each sample starts opaque or empty, decided by the hash below.
//       Seeded samples start at depthS = dO and colorS = O, where O = premulRgb / cov (cov > 0).
//       The candidates then merge exactly as in the existing model: a candidate counts when
//       alpha > xi and t < depthS, strict, so an earlier candidate in the list wins a tie.
//   M7  The stochastic frame seed for the opaque hash is MeshStochasticOptions::frameIndex.
//   M8  Output. Window: premultiplied RGBA, the mesh_composite result. Stochastic: rgb is the mean
//       color over the samples, a is the covered fraction, as in renderStochasticModel.
//
// Opaque seed hash (fully specified, so a shader can reproduce it from this comment). All values
// are uint32 and multiplications wrap modulo 2^32.
//   fmix(h):  h ^= h >> 16;  h *= 0x85EBCA6B;  h ^= h >> 13;  h *= 0xC2B2AE35;  h ^= h >> 16;
//   hash32(pixelIndex, sampleIndex, frameSeed, salt):
//             h = 0;  h = fmix(h ^ pixelIndex);  h = fmix(h ^ sampleIndex);
//             h = fmix(h ^ frameSeed);  h = fmix(h ^ salt);  return h;
//   seedHash = hash32(pixelIndex, sampleIndex, frameSeed, 0x6D657368)   (salt is "mesh" in ASCII)
//   pixelIndex = y * width + x; sampleIndex = s in [0, samples); frameSeed = frameIndex.
//   Sample s is opaque-seeded iff seedHash / 2^32 < cov. Exactly, in double: the test is
//   double(seedHash) * 2^-32 < double(cov). Equivalently, in integers: seedHash < T, where
//   T = ceil(double(cov) * 2^32), so cov = 0 never seeds and cov = 1 always seeds.
//
// The existing per-candidate stochastic hash (stochasticHash in blue_noise.h) and frame offset
// are unchanged. The model needs examples/sort_study and src/renderer on the include path, as
// sabercat_sort_study_core provides them, and it links cpu_reference.cpp and the sabercat library.
#pragma once

// Keep the CPU blend uncontracted, as cpu_reference.cpp does, so the rounding matches the shader.
#pragma fp_contract(off)

#include "cpu_reference.h"
#include "sabercat/parallel_for.h"

// stochasticHash and stochasticFrameOffset: the same helpers the existing stochastic model uses.
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "blue_noise.h"

namespace sabercat::cpu
{

// Bit 31 of a tile-list value marks a fragment; the low bits index the fragment array (M5).
constexpr uint32_t kMeshFragmentValueBit = 0x80000000u;

// The salt of the opaque seed hash: "mesh" in ASCII.
constexpr uint32_t kMeshSeedSalt = 0x6D657368u;

// The opaque layer value of one pixel: T0 of the composite (plan 3.1.3). Only 4-byte fields, so
// the struct has no padding.
struct MeshOpaquePixel
{
    float coverage = 0.0f;                                // cov, in [0, 1]
    float depth = std::numeric_limits<float>::infinity(); // dO, finite wherever coverage > 0
    glm::vec3 premulRgb{0.0f};                            // T0.rgb = cov * O
};
static_assert(sizeof(MeshOpaquePixel) == 20, "MeshOpaquePixel must be padding-free");

// A transparent fragment candidate (plan 3.2). It applies only at its own pixel.
struct MeshFragment
{
    uint32_t pixel = 0;    // linear pixel index, y * width + x
    float depth = 0.0f;    // z_f, in the same units as the splat depths
    float alpha = 0.0f;    // a_f, in [0, 1]
    glm::vec3 color{0.0f}; // c_f, display color
};
static_assert(sizeof(MeshFragment) == 24, "MeshFragment must be padding-free");

struct MeshWindowOptions
{
    uint32_t window = 16;            // K: 16 for PixelWindow, 32 for PixelWindow, 8 for Hybrid
    float occlusionDepthBias = 0.0f; // a splat is front iff t* < dO - bias
};
static_assert(sizeof(MeshWindowOptions) == 8, "MeshWindowOptions must be padding-free");

struct MeshStochasticOptions
{
    uint32_t samples = 4;    // 4 (S4) or 8 (S8)
    uint32_t frameIndex = 0; // selects the frame offset, the candidate hash and the opaque seed
};
static_assert(sizeof(MeshStochasticOptions) == 8, "MeshStochasticOptions must be padding-free");

// The fmix32 finalizer of the hash constructs in this file, as in the comment at the top.
inline uint32_t meshFmix32(uint32_t h)
{
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// The opaque seed hash of plan M8, exactly as specified in the comment at the top of this file.
inline uint32_t meshHash32(uint32_t pixelIndex, uint32_t sampleIndex, uint32_t frameSeed,
                           uint32_t salt)
{
    uint32_t h = 0u;
    h = meshFmix32(h ^ pixelIndex);
    h = meshFmix32(h ^ sampleIndex);
    h = meshFmix32(h ^ frameSeed);
    h = meshFmix32(h ^ salt);
    return h;
}

// The per-sample threshold key of a fragment candidate (M5, P6 Part A). The same fmix32 construct
// as the shader's meshFragmentContentKey, over the record words as the GPU stores them:
// colorRG = packHalf2x16(r, g), colorBA = packHalf2x16(b, a) with the recorded alpha, and the
// depth's bit pattern. The record's color and alpha are exact fp16 values, so packHalf2x16 gives
// back the stored bits. The key is the same for two records with the same content.
inline uint32_t meshFragmentKey(const MeshFragment & f)
{
    const uint32_t colorRG = glm::packHalf2x16(glm::vec2(f.color.r, f.color.g));
    const uint32_t colorBA = glm::packHalf2x16(glm::vec2(f.color.b, f.alpha));
    uint32_t depthBits = 0u;
    std::memcpy(&depthBits, &f.depth, sizeof depthBits);
    uint32_t key = 0u;
    key = meshFmix32(key ^ f.pixel);
    key = meshFmix32(key ^ depthBits);
    key = meshFmix32(key ^ colorRG);
    key = meshFmix32(key ^ colorBA);
    return key;
}

// True when sample s of pixel pixelIndex starts opaque: seedHash / 2^32 < coverage (plan M8).
inline bool meshSampleSeeded(uint32_t pixelIndex, uint32_t sampleIndex, uint32_t frameSeed,
                             float coverage)
{
    const uint32_t seedHash = meshHash32(pixelIndex, sampleIndex, frameSeed, kMeshSeedSalt);
    const double u = double(seedHash) * (1.0 / 4294967296.0); // exact: a power of two
    return u < double(coverage);
}

namespace mesh_sort_detail
{

constexpr uint32_t kTileSize = 16;
constexpr float kTransmittanceFloor = 1e-4f;
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMaxAlpha = 0.99f;

// evaluateSplat from forward_common.slangh, as cpu_reference.cpp has it, in float. Returns false
// when the splat does not contribute to the pixel.
inline bool evaluateSplat(float px, float py, const ProjectedGaussian & g, float & alphaOut)
{
    const float dx = px - g.center.x;
    const float dy = py - g.center.y;
    const float e = g.conic.x * dx * dx + 2.0f * g.conic.y * dx * dy + g.conic.z * dy * dy;
    if (e < 0.0f)
    {
        return false;
    }
    const float gaussian = std::exp(-0.5f * e);
    const float raw = g.alpha * gaussian;
    alphaOut = std::min(raw, kMaxAlpha);
    return alphaOut >= kMinAlpha;
}

// Front-to-back accumulation, in the operation order of the GPU and the existing model.
struct Walk
{
    glm::vec3 acc{0.0f};
    float transmittance = 1.0f;

    void add(float alpha, const glm::vec3 & color)
    {
        acc += transmittance * alpha * color;
        transmittance *= (1.0f - alpha);
    }

    bool saturated() const
    {
        return transmittance < kTransmittanceFloor;
    }
};

// A splat held in the window. Padding-free: 8 + 4 + 4 bytes.
struct WindowEntry
{
    double depth = 0.0; // t*, the window's order key
    uint32_t gaussian = 0;
    float alpha = 0.0f;
};
static_assert(sizeof(WindowEntry) == 16, "WindowEntry must be padding-free");

// Ascending by depth, ties broken by Gaussian index, as the existing model orders its window.
inline bool entryLess(const WindowEntry & a, const WindowEntry & b)
{
    return a.depth < b.depth || (a.depth == b.depth && a.gaussian < b.gaussian);
}

// t* of one splat along the ray (dx, dy, -1). A NaN is treated as infinitely far.
inline double rayDepthAt(const study::StudyCandidates & c, uint32_t gaussian, double dx, double dy)
{
    const float * form = c.rayForm.empty() ? nullptr : c.rayForm.data() + size_t(gaussian) * 12;
    const double depth = study::evalRayDepth(form, double(c.projected[gaussian].depth), dx, dy);
    return std::isnan(depth) ? std::numeric_limits<double>::infinity() : depth;
}

// The per-pixel window of plan 3.1.2 and the composite of 3.1.3, for one pixel.
inline glm::vec4 shadeWindowPixel(const study::StudyCandidates & c, TileRange range,
                                  uint32_t window, double occlusionDepthBias, uint32_t x,
                                  uint32_t y, const MeshOpaquePixel & op,
                                  std::vector<WindowEntry> & buffer)
{
    const double dx = (double(x) - double(c.cx)) / double(c.fx);
    const double dy = -(double(y) - double(c.cy)) / double(c.fy);
    const float px = float(x);
    const float py = float(y);
    const float cov = op.coverage;
    // With cov = 0 every entry is front (M2), so dO is not read.
    const bool classify = cov > 0.0f;
    const double frontLimit = double(op.depth) - occlusionDepthBias;
    const bool needBehind = cov < 1.0f;

    buffer.clear();
    Walk front;
    Walk behind;
    bool frontDone = false;
    bool behindDone = false;
    for (uint32_t i = range.first; i < range.last; ++i)
    {
        const uint32_t gaussian = c.sortedValues[i];
        const ProjectedGaussian & g = c.projected[gaussian];
        float alpha = 0.0f;
        if (!evaluateSplat(px, py, g, alpha))
        {
            continue;
        }

        const double t = rayDepthAt(c, gaussian, dx, dy);
        if (classify && !(t < frontLimit))
        {
            // Behind: blended at arrival with its own weight (M4).
            if (needBehind && !behindDone)
            {
                behind.add(alpha, g.color);
                behindDone = behind.saturated();
            }
            continue;
        }

        // Front: the window (M3). After a saturating pop, later front entries are skipped.
        if (frontDone)
        {
            continue;
        }
        if (buffer.size() >= window)
        {
            const WindowEntry smallest = buffer.front();
            front.add(smallest.alpha, c.projected[smallest.gaussian].color);
            buffer.erase(buffer.begin());
            if (front.saturated())
            {
                frontDone = true;
                buffer.clear();
                continue;
            }
        }
        const WindowEntry cur{t, gaussian, alpha};
        buffer.insert(std::upper_bound(buffer.begin(), buffer.end(), cur, entryLess), cur);
    }

    if (!frontDone)
    {
        for (const WindowEntry & s : buffer)
        {
            front.add(s.alpha, c.projected[s.gaussian].color);
            if (front.saturated())
            {
                break;
            }
        }
    }

    // The composite of plan 3.1.3, with T the front transmittance and cov the opaque coverage.
    const float T = front.transmittance;
    const float wBehind = T * (1.0f - cov);
    const glm::vec3 S = front.acc + wBehind * behind.acc;
    const float aS = (1.0f - T) + wBehind * (1.0f - behind.transmittance);
    return glm::vec4(S + T * op.premulRgb, aS + T * cov);
}

// rayDepthFloat of the existing stochastic model (operation order of rayDepthAlongRay).
inline float rayDepthFloat(const float * form12, float fallbackDepth, float dx, float dy)
{
    if (form12 == nullptr)
    {
        return fallbackDepth;
    }
    const glm::vec3 c0(form12[0], form12[1], form12[2]);
    const glm::vec3 c1(form12[3], form12[4], form12[5]);
    const glm::vec3 c2(form12[6], form12[7], form12[8]);
    const glm::vec3 u(form12[9], form12[10], form12[11]);

    const glm::vec3 dp = c0 * dx + c1 * dy - c2;
    const float dd = dp.x * dp.x + dp.y * dp.y + dp.z * dp.z;
    if (!(dd > 0.0f) || !std::isfinite(dd))
    {
        return fallbackDepth;
    }
    const float t = (u.x * dp.x + u.y * dp.y + u.z * dp.z) / dd;
    return std::isfinite(t) ? t : fallbackDepth;
}

inline float fractFloat(float x)
{
    return x - std::floor(x);
}

// One pixel of the stochastic model with opaque seeding (plan 3.1.2, M5 and M6). The operations
// follow renderStochasticModel in cpu_reference.cpp, with the seeded start added.
inline glm::vec4 shadeStochasticPixel(const study::StudyCandidates & c, TileRange range,
                                      const std::vector<MeshFragment> & fragments,
                                      const MeshOpaquePixel & op,
                                      const std::vector<uint16_t> & ranks, uint32_t samples,
                                      float frameOffset, uint32_t frameIndex, uint32_t x,
                                      uint32_t y)
{
    const uint32_t pixelIndex = y * c.width + x;
    const float px = float(x);
    const float py = float(y);
    const float dx = (px - c.cx) / c.fx;
    const float dy = -(py - c.cy) / c.fy;

    constexpr uint32_t kMaxSamples = 8;
    float noise[kMaxSamples];
    for (uint32_t s = 0; s < samples; ++s)
    {
        const uint32_t rank = ranks[((y + 23u * s) & 63u) * 64u + ((x + 41u * s) & 63u)];
        noise[s] = float(rank) * (1.0f / 4096.0f);
    }

    uint32_t seed[kMaxSamples];
    for (uint32_t s = 0; s < samples; ++s)
    {
        seed[s] = sabercat::stochasticHash(frameIndex * 8u + s);
    }

    // Opaque seeding (M6). Unseeded samples start empty; seeded ones start at the opaque depth.
    const float infinity = std::numeric_limits<float>::infinity();
    const glm::vec3 opaqueColor = op.coverage > 0.0f ? op.premulRgb / op.coverage : glm::vec3(0.0f);
    float depthS[kMaxSamples];
    glm::vec3 colorS[kMaxSamples];
    for (uint32_t s = 0; s < samples; ++s)
    {
        if (meshSampleSeeded(pixelIndex, s, frameIndex, op.coverage))
        {
            depthS[s] = op.depth;
            colorS[s] = opaqueColor;
        }
        else
        {
            depthS[s] = infinity;
            colorS[s] = glm::vec3(0.0f);
        }
    }

    for (uint32_t i = range.first; i < range.last; ++i)
    {
        const uint32_t value = c.sortedValues[i];
        float alpha = 0.0f;
        float t = 0.0f;
        glm::vec3 color(0.0f);
        // The candidate's hash key (M5): its Gaussian index, or the content key of its fragment.
        uint32_t key = value;
        if ((value & kMeshFragmentValueBit) != 0u)
        {
            // A fragment is a candidate only at its own pixel (3.2, M5).
            const MeshFragment & f = fragments[value & ~kMeshFragmentValueBit];
            if (f.pixel != pixelIndex)
            {
                continue;
            }
            alpha = f.alpha;
            t = f.depth;
            color = f.color;
            key = meshFragmentKey(f);
        }
        else
        {
            const ProjectedGaussian & g = c.projected[value];
            if (!evaluateSplat(px, py, g, alpha))
            {
                continue;
            }
            const float * form =
                c.rayForm.empty() ? nullptr : c.rayForm.data() + size_t(value) * 12;
            t = rayDepthFloat(form, g.depth, dx, dy);
            color = g.color;
        }

        for (uint32_t s = 0; s < samples; ++s)
        {
            const float hashTerm =
                float(sabercat::stochasticHash(key + seed[s]) >> 8) * (1.0f / 16777216.0f);
            const float xi = fractFloat((noise[s] + frameOffset) + hashTerm);
            if (alpha > xi && t < depthS[s])
            {
                depthS[s] = t;
                colorS[s] = color;
            }
        }
    }

    glm::vec3 acc(0.0f);
    uint32_t covered = 0;
    for (uint32_t s = 0; s < samples; ++s)
    {
        if (depthS[s] < infinity)
        {
            acc += colorS[s];
            ++covered;
        }
    }
    const float invSamples = 1.0f / float(samples);
    return glm::vec4(acc * invSamples, float(covered) * invSamples);
}

// Structural checks shared by both models. Throws std::invalid_argument, naming `who`.
inline void validateMeshCandidates(const study::StudyCandidates & c,
                                   const std::vector<MeshOpaquePixel> & opaque,
                                   size_t fragmentCount, bool allowFragments, const char * who)
{
    const std::string name(who);
    const size_t tileCount = size_t(c.tilesX) * c.tilesY;
    if (c.tileRanges.size() != tileCount)
    {
        throw std::invalid_argument(name + ": tileRanges must hold tilesX * tilesY entries");
    }
    if (size_t(c.tilesX) * kTileSize < c.width || size_t(c.tilesY) * kTileSize < c.height)
    {
        throw std::invalid_argument(name + ": the tile grid does not cover the image");
    }
    if (!c.rayForm.empty() && c.rayForm.size() != 12 * c.projected.size())
    {
        throw std::invalid_argument(name + ": rayForm must hold 12 floats per Gaussian");
    }
    for (const TileRange & r : c.tileRanges)
    {
        if (r.first > r.last || r.last > c.sortedValues.size())
        {
            throw std::invalid_argument(name + ": a tile range lies outside sortedValues");
        }
    }
    for (const uint32_t value : c.sortedValues)
    {
        if ((value & kMeshFragmentValueBit) != 0u)
        {
            if (!allowFragments)
            {
                throw std::invalid_argument(name + ": window modes refuse fragments (plan Q9)");
            }
            if ((value & ~kMeshFragmentValueBit) >= fragmentCount)
            {
                throw std::invalid_argument(name + ": sortedValues names a missing fragment");
            }
        }
        else if (value >= c.projected.size())
        {
            throw std::invalid_argument(name + ": sortedValues names a missing Gaussian");
        }
    }
    if (opaque.size() != size_t(c.width) * c.height)
    {
        throw std::invalid_argument(name + ": the opaque layer must hold width * height entries");
    }
    for (const MeshOpaquePixel & op : opaque)
    {
        if (!std::isfinite(op.coverage) || op.coverage < 0.0f || op.coverage > 1.0f)
        {
            throw std::invalid_argument(name + ": opaque coverage must be in [0, 1]");
        }
        if (op.coverage > 0.0f && !std::isfinite(op.depth))
        {
            throw std::invalid_argument(name
                                        + ": opaque depth must be finite wherever coverage > 0");
        }
        if (!std::isfinite(op.premulRgb.x) || !std::isfinite(op.premulRgb.y)
            || !std::isfinite(op.premulRgb.z))
        {
            throw std::invalid_argument(name + ": opaque premultiplied color must be finite");
        }
    }
}

} // namespace mesh_sort_detail

// The window sort modes with a triangle layer: PixelWindow K16 and K32, and Hybrid K8 (plan 3.1.2).
// Output is row-major width * height premultiplied RGBA, top row first. Throws
// std::invalid_argument for inconsistent candidates, a zero window, a non-positive focal length,
// or any fragment in the tile lists (M1).
inline std::vector<glm::vec4> renderMeshWindowModel(const study::StudyCandidates & c,
                                                    const std::vector<MeshOpaquePixel> & opaque,
                                                    const MeshWindowOptions & o)
{
    mesh_sort_detail::validateMeshCandidates(c, opaque, 0, false, "renderMeshWindowModel");
    if (o.window == 0)
    {
        throw std::invalid_argument("renderMeshWindowModel: the window needs K >= 1");
    }
    if (!(c.fx > 0.0f && c.fy > 0.0f))
    {
        throw std::invalid_argument("renderMeshWindowModel: needs positive fx and fy");
    }

    std::vector<glm::vec4> image(size_t(c.width) * c.height);
    sabercat::parallelFor(
        size_t(c.height),
        [&](size_t rowBegin, size_t rowEnd)
        {
            std::vector<mesh_sort_detail::WindowEntry> buffer;
            for (size_t y = rowBegin; y < rowEnd; ++y)
            {
                const size_t tileRow = y / mesh_sort_detail::kTileSize;
                for (uint32_t x = 0; x < c.width; ++x)
                {
                    const size_t pixel = y * c.width + x;
                    const TileRange range =
                        c.tileRanges[tileRow * c.tilesX + x / mesh_sort_detail::kTileSize];
                    image[pixel] = mesh_sort_detail::shadeWindowPixel(c,
                                                                      range,
                                                                      o.window,
                                                                      double(o.occlusionDepthBias),
                                                                      x,
                                                                      uint32_t(y),
                                                                      opaque[pixel],
                                                                      buffer);
                }
            }
        },
        1);
    return image;
}

// The stochastic sort modes with a triangle layer: S4 and S8 with opaque seeding (plan 3.1.2 and
// M5 to M7). Output is row-major width * height RGBA, top row first: rgb is the mean color over
// the samples and a is the covered fraction, as renderStochasticModel. Throws
// std::invalid_argument for a ranks table that is not 4096 entries, samples other than 4 or 8,
// a non-positive focal length, fragments that are out of range or not finite, or inconsistent
// candidates.
inline std::vector<glm::vec4> renderMeshStochasticModel(const study::StudyCandidates & c,
                                                        const std::vector<uint16_t> & ranks,
                                                        const std::vector<MeshOpaquePixel> & opaque,
                                                        const std::vector<MeshFragment> & fragments,
                                                        const MeshStochasticOptions & o)
{
    if (ranks.size() != size_t(sabercat::kBlueNoiseSize) * sabercat::kBlueNoiseSize)
    {
        throw std::invalid_argument(
            "renderMeshStochasticModel: ranks must hold 4096 entries (64 x 64)");
    }
    if (o.samples != 4 && o.samples != 8)
    {
        throw std::invalid_argument("renderMeshStochasticModel: samples must be 4 or 8");
    }
    mesh_sort_detail::validateMeshCandidates(
        c, opaque, fragments.size(), true, "renderMeshStochasticModel");
    if (!(c.fx > 0.0f && c.fy > 0.0f))
    {
        throw std::invalid_argument("renderMeshStochasticModel: needs positive fx and fy");
    }
    const size_t pixelCount = size_t(c.width) * c.height;
    for (const MeshFragment & f : fragments)
    {
        if (f.pixel >= pixelCount)
        {
            throw std::invalid_argument(
                "renderMeshStochasticModel: a fragment pixel lies outside the image");
        }
        if (!std::isfinite(f.alpha) || f.alpha < 0.0f || f.alpha > 1.0f || std::isnan(f.depth))
        {
            throw std::invalid_argument(
                "renderMeshStochasticModel: a fragment needs alpha in [0, 1] and a depth");
        }
    }

    const float frameOffset = sabercat::stochasticFrameOffset(o.frameIndex);
    std::vector<glm::vec4> image(pixelCount);
    sabercat::parallelFor(
        size_t(c.height),
        [&](size_t rowBegin, size_t rowEnd)
        {
            for (size_t y = rowBegin; y < rowEnd; ++y)
            {
                const size_t tileRow = y / mesh_sort_detail::kTileSize;
                for (uint32_t x = 0; x < c.width; ++x)
                {
                    const size_t pixel = y * c.width + x;
                    const TileRange range =
                        c.tileRanges[tileRow * c.tilesX + x / mesh_sort_detail::kTileSize];
                    image[pixel] = mesh_sort_detail::shadeStochasticPixel(c,
                                                                          range,
                                                                          fragments,
                                                                          opaque[pixel],
                                                                          ranks,
                                                                          o.samples,
                                                                          frameOffset,
                                                                          o.frameIndex,
                                                                          x,
                                                                          uint32_t(y));
                }
            }
        },
        1);
    return image;
}

} // namespace sabercat::cpu
