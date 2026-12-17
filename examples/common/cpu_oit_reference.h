// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent double-precision CPU reference for opt-in weighted blended OIT (plan 3.11.2 to
// 3.11.5, the acceptance of 8.7b). It is written from the plan's formulas and the existing CPU
// headers, and shares no code with the shaders or the GPU renderer.
//
// Pipeline, as the reference models the GPU:
//   1. hostOitRange() gives the per-frame depth range {zLo, invRange} from the visible BLEND
//      instances (plan 3.11.2, host side).
//   2. enumerateOitFragments() emits one record per BLEND triangle and pixel that passes the
//      depth test GREATER against the opaque layer (`[earlydepthstencil]`, so the test runs before
//      the shader). A record keeps the sample mask, which the MSAA resolve needs.
//   3. accumulateOitRecords() runs the fragment shader's guard and discard, then the blends in draw
//      order, per sample, with binary16 rounding after each addition (RGBA16F and R16F). It then
//      AVERAGE-resolves the samples. zNear is per pixel.
//   4. compositeOit() takes the splat tile lists, the projected splats, the resolved accumulation
//      and the opaque layer. It splits the splats into the front, middle and behind segments
//      (plan 3.11.4), composites them, and returns the intermediate images, so a test can feed GPU
//      readbacks into combineOitLayers() alone.
//
// Conventions where the plan is silent. Each one is also stated where it is made.
//   C1  The non-finite guard tests the material factors: the base color factor (rgb and a) and the
//       emissive factor. A non-finite factor rejects the fragment, and the rejection is counted.
//       Texture samples are finite and in [0, 1], so no other source of a non-finite color or alpha
//       exists. This is the shader's policy too (mesh_transparent_oit.slang). The computed color is
//       not tested there, because the measured driver folds that test to "finite". A finite sum that
//       overflows is clamped to 1 on both sides, as detail::shadeSample clamps it.
//   C2  Coverage is applied once. A fragment's per-sample value uses its alpha without coverage,
//       and the AVERAGE resolve supplies the covered fraction. This gives the sorted path's
//       alpha * coverage for one fragment (plan 3.11.4, "A = c a, R = 1 - a"). The discard test
//       uses alpha * coverage, as the sorted path's alpha skip does.
//   C3  The depth test is per pixel, against the layer's nearest-sample depth, as in
//       rasterizeTransparentFragments. The layer keeps one opaque depth per pixel, so a per-sample
//       test is not available. The approximation touches partly covered pixels only.
//   C4  Fragment enumeration repeats the triangle setup of rasterizeTransparentFragments, because
//       that function returns neither sample masks nor unsaturated alpha. The self-check compares
//       the two on pixel set, depth, color and coverage. Samples exactly on an edge use the top-left
//       rule (edgeIncludesTie), so a shared edge gives one fragment, as the hardware does.
//   C5  The record color is binary16-rounded, as CpuFragment's color is. The record alpha is kept
//       unrounded. The weight and the guard use it.
//   C6  zNear is the minimum record depth over accepted fragments, after the discard. A fragment
//       that is discarded or rejected does not move zNear.
//   C7  hostOitRange() takes the object-space box of each instance's BLEND primitives, transforms
//       its 8 corners to world space, then transforms the world box's corners to camera space
//       (d = -z). zLo is nearDepth when any corner has d <= nearDepth (the box reaches the near
//       plane, or is behind the camera); otherwise it is the smallest corner depth. zHi is the
//       largest depth over the corners with d > 0. An empty set gives zLo = nearDepth, widened.
//   C8  Segment priority: a splat is behind when the pixel is covered and depth >= dO - bias.
//       Otherwise it is front when depth <= zNear, and middle when it is not. The plan's "every
//       entry is front" for zNear = +inf refers to these non-behind entries. Behind entries of a
//       fully covered pixel are dropped, as the sorted path drops them.
//   C9  compositeOit ignores flags.mode. Segments are classified per entry, so the list does not
//       need to be monotone. occlusionDepthBias moves the behind threshold, as in 3.1.2.
//   C10 The resolved accum and revealage hold binary16 values, which is what RGBA16F and R16F
//       store. Exact double-precision sums are kept beside them for error bounds.
//   C11 In the overflow branch of the composite rule, a NaN component counts as 0.
//   C12 The weight is w = a * max(2^-6, 256 (1 - t)^3), with a = saturate(alpha) and no coverage.
//   C13 t uses the pixel-center linear depth, as stored in the record (fp32).
//   C14 A non-finite factor (C1) is rejected and counted before the 1/255 test. A finite alpha
//       below 1/255 is discarded and not counted.
//   C15 A pixel overflows when its resolved accum is non-finite or accum.a >= 65504. The GPU blend
//       saturates an RGBA16F sum at 65504, and the CPU's binary16 rounding gives +inf above it, so
//       the saturated weight sum (65504) is counted with the non-finite values, in the same branch.
//       Overflow takes the composite's overflow formula. For a saturated accum.a that formula equals
//       accum / accum.a whenever the color sum is at most the half maximum, so the values agree.
//       accumulateOitRecords and resolveOitLayer count it the same way.

#include "cpu_mesh_compositor.h"
#include "cpu_mesh_raster.h"

#include <sabercat/forward_pass.h>
#include <sabercat/material.h>
#include <sabercat/mesh.h>
#include <sabercat/render_config.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sabercat::cpu
{

// Per-frame weight range (plan 3.11.2). A record's linear depth z maps to t = saturate((z - zLo) *
// invRange). The plan's block holds fp32 values; this reference keeps double precision.
struct OitDepthRange
{
    double zLo;
    double invRange;
};
static_assert(sizeof(OitDepthRange) == 16, "OitDepthRange must stay padding-free");

// One BLEND triangle's fragment at one pixel, after the depth test. 40 B, padding-free.
struct OitFragment
{
    double alpha;         // baseColorFactor.a * tex.a before saturation, unrounded (C1, C5)
    float color[3];       // display color, rounded through binary16 (C5)
    float depth;          // linear view depth at the pixel center, fp32 (C13)
    uint32_t x;
    uint32_t y;
    uint32_t sampleMask;  // bit k: the triangle covers standard sample k
    uint32_t sampleCount; // msaaSamples
};
static_assert(sizeof(OitFragment) == 40, "OitFragment must stay padding-free");

// The resolved OIT layer. Every per-pixel array is row-major, top row first.
struct OitAccumulation
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t msaaSamples = 1;
    uint32_t oitRejectedFragments = 0; // NaN or infinite color or alpha (C1, C14)
    uint32_t oitOverflowPixels = 0;    // resolved accum non-finite (C15)
    std::vector<double> accum;          // 4 per pixel: resolved RGBA16F (rgb = sum c w, a = sum w), binary16 values
    std::vector<double> revealage;      // 1 per pixel: resolved R16F, binary16 value
    std::vector<double> zNear;          // 1 per pixel: min accepted record depth, +inf when none
    std::vector<double> exactAccum;     // 4 per pixel: resolved sums in double, no rounding
    std::vector<double> exactRevealage; // 1 per pixel: resolved product in double, no rounding
};

// Images that feed the composite (plan 3.11.4). The composite is linear in them except for the
// final alpha product, so a test can pass GPU readbacks straight to combineOitLayers().
struct OitCompositeImages
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<double> front;      // 4 per pixel: out0 = (C_f rgb, T_f)
    std::vector<double> middle;     // 4 per pixel: out1 = (M rgb, T_m), M = C_m + T_m (1 - cov) C_b
    std::vector<double> behind;     // 1 per pixel: out2 = (1 - cov) T_b
    std::vector<double> oitColor;   // 3 per pixel: A, the premultiplied OIT color after (1 - R)
    std::vector<double> revealage;  // 1 per pixel: R, clamped to [0, 1]
};

struct OitComposite
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<double> rgba;      // 4 per pixel: out.rgb, out.a
    OitCompositeImages images;
    uint32_t oitOverflowPixels = 0; // composite rule count (C15)
    uint32_t oitRejectedFragments = 0;
};

// The OIT layer with no fragment: accum 0, revealage 1, zNear +inf. Passing it to compositeOit
// gives the no-OIT composite (plan 3.11.4).
inline OitAccumulation oitEmptyAccumulation(uint32_t width, uint32_t height, uint32_t msaaSamples)
{
    const size_t pixels = static_cast<size_t>(width) * height;
    const double inf = std::numeric_limits<double>::infinity();
    OitAccumulation out;
    out.width = width;
    out.height = height;
    out.msaaSamples = msaaSamples;
    out.accum.assign(pixels * 4, 0.0);
    out.revealage.assign(pixels, 1.0);
    out.zNear.assign(pixels, inf);
    out.exactAccum.assign(pixels * 4, 0.0);
    out.exactRevealage.assign(pixels, 1.0);
    return out;
}

// Per-frame depth range (plan 3.11.2, host side). Visible instances that hold a BLEND primitive
// contribute the camera-space depths of their world box's corners (C7). zLo is nearDepth when a
// corner is at or in front of the near plane, else the smallest corner depth. zHi is the largest
// corner depth in front of the camera. zHi is widened when the range is degenerate (C7).
// Throws std::invalid_argument for a non-positive or non-finite nearDepth.
inline OitDepthRange hostOitRange(const MeshScene & scene, const CpuMeshCamera & camera, double nearDepth)
{
    if (!(nearDepth > 0.0) || !std::isfinite(nearDepth))
    {
        throw std::invalid_argument("cpu_oit_reference: nearDepth must be finite and > 0");
    }
    const double inf = std::numeric_limits<double>::infinity();
    const glm::dmat4 worldToCamera(camera.worldToCamera);
    double dMin = inf;
    double dMax = -inf;
    bool anyInFront = false;
    bool anyAtOrInFrontOfNear = false;

    for (const MeshInstance & instance : scene.instances)
    {
        if ((instance.flags & kMeshInstanceVisible) == 0)
        {
            continue;
        }
        const Mesh & mesh = scene.meshes.at(instance.mesh);
        double lo[3] = {inf, inf, inf};
        double hi[3] = {-inf, -inf, -inf};
        bool hasBlend = false;
        for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
        {
            const MeshPrimitive & primitive = scene.primitives.at(mesh.firstPrimitive + p);
            if (scene.materials.at(primitive.material).alphaMode != AlphaMode::Blend)
            {
                continue;
            }
            hasBlend = true;
            for (uint32_t i = 0; i < primitive.indexCount; ++i)
            {
                const uint32_t index = scene.indices.at(primitive.firstIndex + i);
                const MeshVertex & vertex = scene.vertices.at(static_cast<size_t>(primitive.baseVertex) + index);
                for (int c = 0; c < 3; ++c)
                {
                    const double v = static_cast<double>(vertex.position[c]);
                    lo[c] = std::min(lo[c], v);
                    hi[c] = std::max(hi[c], v);
                }
            }
        }
        if (!hasBlend || !(lo[0] <= hi[0]) || !(lo[1] <= hi[1]) || !(lo[2] <= hi[2]))
        {
            continue;
        }

        // World box: the 8 corners of the object box, transformed and re-boxed.
        const glm::dmat4 objectToWorld(instance.objectToWorld);
        double wlo[3] = {inf, inf, inf};
        double whi[3] = {-inf, -inf, -inf};
        for (int corner = 0; corner < 8; ++corner)
        {
            const glm::dvec4 w = objectToWorld
                                 * glm::dvec4((corner & 1) != 0 ? hi[0] : lo[0], (corner & 2) != 0 ? hi[1] : lo[1],
                                              (corner & 4) != 0 ? hi[2] : lo[2], 1.0);
            for (int c = 0; c < 3; ++c)
            {
                wlo[c] = std::min(wlo[c], w[c]);
                whi[c] = std::max(whi[c], w[c]);
            }
        }
        // Camera-space depths of the world box's corners (C7).
        for (int corner = 0; corner < 8; ++corner)
        {
            const glm::dvec4 q = worldToCamera
                                 * glm::dvec4((corner & 1) != 0 ? whi[0] : wlo[0], (corner & 2) != 0 ? whi[1] : wlo[1],
                                              (corner & 4) != 0 ? whi[2] : wlo[2], 1.0);
            const double depth = -q.z;
            dMin = std::min(dMin, depth);
            if (depth > 0.0)
            {
                dMax = std::max(dMax, depth);
                anyInFront = true;
            }
            if (depth <= nearDepth)
            {
                anyAtOrInFrontOfNear = true;
            }
        }
    }

    // A box that reaches the near plane, or lies behind the camera, starts at nearDepth. Clipped
    // triangles have d >= nearDepth, so nearDepth is then the true lower bound.
    const bool startsAtNear = anyAtOrInFrontOfNear || !anyInFront;
    const double zLo = startsAtNear ? nearDepth : dMin;
    double zHi = anyInFront ? dMax : zLo;
    if (zHi <= zLo * (1.0 + 1e-3))
    {
        zHi = zLo * (1.0 + 1e-3) + 1e-6;
    }
    OitDepthRange range;
    range.zLo = zLo;
    range.invRange = 1.0 / (zHi - zLo);
    return range;
}

namespace oit_detail
{

// Top-left inclusion, as the rasterizer applies it to the snapped coordinates (Vulkan rule). A
// sample exactly on an edge belongs to one triangle only: a shared edge runs the opposite way in
// its other triangle, and exactly one of the two directions is included. The edge opposite vertex
// k runs from a to b in counter-clockwise order (normalized by the sign of area2). It is included
// when it runs up (dy > 0) or left along a horizontal edge (dy == 0, dx < 0).
inline bool edgeIncludesTie(const detail::ScreenTriangle & tri, int k)
{
    const int a = tri.area2 > 0.0 ? (k + 1) % 3 : (k + 2) % 3;
    const int b = tri.area2 > 0.0 ? (k + 2) % 3 : (k + 1) % 3;
    const double dx = tri.vertex[b].u - tri.vertex[a].u;
    const double dy = tri.vertex[b].v - tri.vertex[a].v;
    return dy > 0.0 || (dy == 0.0 && dx < 0.0);
}

// True when the barycentric weights of a sample place it inside the triangle, with ties resolved
// by edgeIncludesTie.
inline bool sampleInside(const detail::ScreenTriangle & tri, const double w[3])
{
    for (int k = 0; k < 3; ++k)
    {
        if (w[k] < 0.0 || (w[k] == 0.0 && !edgeIncludesTie(tri, k)))
        {
            return false;
        }
    }
    return true;
}

// Same alpha floor as the sorted path's skip (plan 3.1.3, 3.11.2).
constexpr double kOitAlphaSkip = 1.0 / 255.0;
constexpr double kOitWeightFloor = 0x1p-6;
constexpr double kOitWeightScale = 256.0;
// The binary16 maximum. The GPU blend saturates an RGBA16F sum here (C15).
constexpr double kOitHalfMax = 65504.0;

// Emits the depth-passing BLEND fragments of one screen triangle, one per pixel, with its sample
// mask. Triangle setup, depth test and shading follow rasterizeTransparentFragments (C4).
inline void emitOitTriangle(const detail::ScreenTriangle & tri, const CpuMeshLayer & opaque, uint32_t width,
                            uint32_t height, uint32_t samples, std::vector<OitFragment> & out)
{
    // C1: the factors that the shader's guard reads (base color rgb and a, emissive rgb).
    const Material & material = *tri.material;
    const bool finiteFactors = std::isfinite(material.baseColorFactor.r) && std::isfinite(material.baseColorFactor.g)
                               && std::isfinite(material.baseColorFactor.b) && std::isfinite(material.baseColorFactor.a)
                               && std::isfinite(material.emissiveFactor.r) && std::isfinite(material.emissiveFactor.g)
                               && std::isfinite(material.emissiveFactor.b);
    double minU = tri.vertex[0].u, maxU = minU;
    double minV = tri.vertex[0].v, maxV = minV;
    for (int k = 1; k < 3; ++k)
    {
        minU = std::min(minU, tri.vertex[k].u);
        maxU = std::max(maxU, tri.vertex[k].u);
        minV = std::min(minV, tri.vertex[k].v);
        maxV = std::max(maxV, tri.vertex[k].v);
    }
    uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    if (!detail::pixelRange(minU - 1.0, maxU + 1.0, width, x0, x1)
        || !detail::pixelRange(minV - 1.0, maxV + 1.0, height, y0, y1))
    {
        return;
    }
    const detail::ScreenVertex & a = tri.vertex[0];
    const detail::ScreenVertex & b = tri.vertex[1];
    const detail::ScreenVertex & c = tri.vertex[2];
    const detail::SampleLocation * locations = detail::sampleLocationsFor(samples);
    for (uint32_t j = y0; j <= y1; ++j)
    {
        for (uint32_t i = x0; i <= x1; ++i)
        {
            uint32_t mask = 0;
            for (uint32_t k = 0; k < samples; ++k)
            {
                const detail::SampleLocation off = detail::sampleOffset(locations[k]);
                double w[3];
                detail::barycentrics(tri, static_cast<double>(i) + off.x, static_cast<double>(j) + off.y, w);
                if (sampleInside(tri, w))
                {
                    mask |= 1u << k;
                }
            }
            if (mask == 0)
            {
                continue;
            }

            double centre[3];
            detail::barycentrics(tri, static_cast<double>(i), static_cast<double>(j), centre);
            const double centreInvDepth = centre[0] * a.invDepth + centre[1] * b.invDepth + centre[2] * c.invDepth;
            const double centreU =
                (centre[0] * a.uvOverDepth[0] + centre[1] * b.uvOverDepth[0] + centre[2] * c.uvOverDepth[0])
                / centreInvDepth;
            const double centreV =
                (centre[0] * a.uvOverDepth[1] + centre[1] * b.uvOverDepth[1] + centre[2] * c.uvOverDepth[1])
                / centreInvDepth;

            const size_t pixel = static_cast<size_t>(j) * width + i;
            const float depth = static_cast<float>(1.0 / centreInvDepth);
            const double cov = opaque.coverage[pixel];
            const double dO = opaque.depth[pixel];
            if (!(cov < 1.0 || static_cast<double>(depth) < dO))
            {
                continue;
            }

            float rgb[3] = {0.0f, 0.0f, 0.0f};
            double alpha = 0.0;
            double margin = 0.0;
            detail::shadeSample(tri, centreU, centreV, rgb, alpha, margin);

            OitFragment f{};
            f.alpha = alpha;
            f.color[0] = rgb[0];
            f.color[1] = rgb[1];
            f.color[2] = rgb[2];
            if (!finiteFactors)
            {
                // C1: accumulateOitRecords rejects a record with a NaN color. shadeSample clamps an
                // infinite factor to 1, so the mark is set here.
                const float nan = std::numeric_limits<float>::quiet_NaN();
                f.color[0] = nan;
                f.color[1] = nan;
                f.color[2] = nan;
            }
            f.depth = depth;
            f.x = i;
            f.y = j;
            f.sampleMask = mask;
            f.sampleCount = samples;
            out.push_back(f);
        }
    }
}

} // namespace oit_detail

// Fragments of every visible BLEND primitive that pass the depth test, in draw order (instance,
// primitive, triangle). The guard and the discard run later, in accumulateOitRecords. Throws
// std::invalid_argument under the same conditions as rasterizeTransparentFragments.
inline std::vector<OitFragment> enumerateOitFragments(const MeshScene & scene, const CpuMeshCamera & camera,
                                                      const CpuMeshLayer & opaque, uint32_t msaaSamples,
                                                      double nearDepth, uint32_t subPixelBits = 8)
{
    if (msaaSamples != 1 && msaaSamples != 2 && msaaSamples != 4 && msaaSamples != 8)
    {
        throw std::invalid_argument("cpu_oit_reference: msaaSamples must be 1, 2, 4 or 8");
    }
    if (camera.width == 0 || camera.height == 0 || !(camera.fx > 0.0f) || !(camera.fy > 0.0f))
    {
        throw std::invalid_argument("cpu_oit_reference: camera needs a non-empty image and fx, fy > 0");
    }
    if (!(nearDepth > 0.0) || !std::isfinite(nearDepth))
    {
        throw std::invalid_argument("cpu_oit_reference: nearDepth must be finite and > 0");
    }
    if (subPixelBits < 1 || subPixelBits > 16)
    {
        throw std::invalid_argument("cpu_oit_reference: subPixelBits must be 1..16");
    }
    for (const MeshTexture & tex : scene.textures)
    {
        const bool sizeOk = tex.width > 0 && tex.height > 0
                            && tex.rgba8.size() == static_cast<size_t>(tex.width) * tex.height * 4;
        if (!sizeOk)
        {
            throw std::invalid_argument("cpu_oit_reference: texture size does not match rgba8");
        }
    }
    const size_t pixelCount = static_cast<size_t>(camera.width) * camera.height;
    if (opaque.depth.size() != pixelCount || opaque.coverage.size() != pixelCount)
    {
        throw std::invalid_argument("cpu_oit_reference: opaque layer does not match the camera");
    }

    const double snapScale = std::ldexp(1.0, static_cast<int>(subPixelBits));
    const double fx = static_cast<double>(camera.fx);
    const double fy = static_cast<double>(camera.fy);
    const double cx = static_cast<double>(camera.cx);
    const double cy = static_cast<double>(camera.cy);
    const glm::dmat4 worldToCamera(camera.worldToCamera);
    const bool cameraReflects = glm::determinant(glm::dmat3(worldToCamera)) < 0.0;

    std::vector<OitFragment> out;
    for (const MeshInstance & instance : scene.instances)
    {
        if ((instance.flags & kMeshInstanceVisible) == 0)
        {
            continue;
        }
        const Mesh & mesh = scene.meshes.at(instance.mesh);
        const glm::dmat4 cameraFromObject = worldToCamera * glm::dmat4(instance.objectToWorld);
        const bool flipped = ((instance.flags & kMeshInstanceFlipWinding) != 0) != cameraReflects;

        for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
        {
            const MeshPrimitive & primitive = scene.primitives.at(mesh.firstPrimitive + p);
            const Material & material = scene.materials.at(primitive.material);
            if (material.alphaMode != AlphaMode::Blend)
            {
                continue;
            }

            detail::ScreenTriangle tri{};
            tri.material = &material;
            tri.texture = nullptr;
            if (material.baseColorTexture.texture >= 0 && material.baseColorTexture.texCoord == 0)
            {
                tri.texture = &scene.textures.at(static_cast<size_t>(material.baseColorTexture.texture));
            }
            tri.sampler = MeshSampler{};
            if (tri.texture != nullptr && tri.texture->sampler != 0xFFFFFFFFu)
            {
                tri.sampler = scene.samplers.at(tri.texture->sampler);
            }

            for (uint32_t t = 0; t + 2 < primitive.indexCount; t += 3)
            {
                detail::CamVertex corners[3];
                for (uint32_t k = 0; k < 3; ++k)
                {
                    const uint32_t index = scene.indices.at(primitive.firstIndex + t + k);
                    const MeshVertex & vertex = scene.vertices.at(static_cast<size_t>(primitive.baseVertex) + index);
                    const glm::dvec4 c = cameraFromObject
                                         * glm::dvec4(static_cast<double>(vertex.position[0]),
                                                      static_cast<double>(vertex.position[1]),
                                                      static_cast<double>(vertex.position[2]), 1.0);
                    corners[k].x = c.x;
                    corners[k].y = c.y;
                    corners[k].z = c.z;
                    corners[k].uv[0] = static_cast<double>(vertex.uv0[0]);
                    corners[k].uv[1] = static_cast<double>(vertex.uv0[1]);
                }

                detail::CamVertex polygon[4];
                const int count = detail::clipNearPlane(corners, 3, nearDepth, polygon);
                for (int k = 1; k + 1 < count; ++k)
                {
                    const detail::CamVertex fan[3] = {polygon[0], polygon[k], polygon[k + 1]};
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q] = detail::projectVertex(fan[q], fx, fy, cx, cy);
                    }
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q].u = detail::snapToGrid(tri.vertex[q].u, snapScale);
                        tri.vertex[q].v = detail::snapToGrid(tri.vertex[q].v, snapScale);
                    }
                    tri.area2 = (tri.vertex[1].u - tri.vertex[0].u) * (tri.vertex[2].v - tri.vertex[0].v)
                                - (tri.vertex[1].v - tri.vertex[0].v) * (tri.vertex[2].u - tri.vertex[0].u);
                    if (tri.area2 == 0.0 || !std::isfinite(tri.area2))
                    {
                        continue;
                    }
                    const bool frontFacing = (tri.area2 < 0.0) != flipped;
                    tri.shade = frontFacing || material.doubleSided != 0;
                    if (tri.shade)
                    {
                        oit_detail::emitOitTriangle(tri, opaque, camera.width, camera.height, msaaSamples, out);
                    }
                }
            }
        }
    }
    return out;
}

// Accumulates records into the resolved OIT layer (plan 3.11.2, 3.11.5). Records are first
// stable-sorted by pixel, so each pixel sees its records in draw order. Per sample, a record
// blends into the samples of its mask:
//   accum_s += (c w, w), each channel rounded through binary16;
//   revealage_s *= (1 - a), rounded through binary16.
// Uncovered samples keep accum 0 and revealage 1. The resolve averages the N samples, then rounds
// the result to binary16. Throws std::invalid_argument for an unsupported msaaSamples, a record
// outside the image or with a mismatched sample count or mask, or a range that is not finite
// with invRange > 0.
inline OitAccumulation accumulateOitRecords(std::vector<OitFragment> records, uint32_t width, uint32_t height,
                                            uint32_t msaaSamples, const OitDepthRange & depthRange)
{
    if (msaaSamples != 1 && msaaSamples != 2 && msaaSamples != 4 && msaaSamples != 8)
    {
        throw std::invalid_argument("cpu_oit_reference: msaaSamples must be 1, 2, 4 or 8");
    }
    if (width == 0 || height == 0)
    {
        throw std::invalid_argument("cpu_oit_reference: image size must be positive");
    }
    if (!std::isfinite(depthRange.zLo) || !(depthRange.invRange > 0.0) || !std::isfinite(depthRange.invRange))
    {
        throw std::invalid_argument("cpu_oit_reference: depth range needs finite zLo and invRange > 0");
    }
    const uint64_t pixelCount = static_cast<uint64_t>(width) * height;
    for (const OitFragment & f : records)
    {
        if (f.x >= width || f.y >= height || f.sampleCount != msaaSamples || f.sampleMask == 0
            || (f.sampleMask >> msaaSamples) != 0)
        {
            throw std::invalid_argument("cpu_oit_reference: record outside the image or with a bad sample mask");
        }
    }
    const auto pixelOf = [width](const OitFragment & f) { return static_cast<uint64_t>(f.y) * width + f.x; };
    std::stable_sort(records.begin(), records.end(),
                     [&pixelOf](const OitFragment & lhs, const OitFragment & rhs)
                     { return pixelOf(lhs) < pixelOf(rhs); });

    const double inf = std::numeric_limits<double>::infinity();
    const double nd = static_cast<double>(msaaSamples);
    const auto saturate = [](double v) { return std::min(std::max(v, 0.0), 1.0); };

    OitAccumulation out = oitEmptyAccumulation(width, height, msaaSamples);
    out.msaaSamples = msaaSamples;
    size_t next = 0;
    for (uint64_t pixel = 0; pixel < pixelCount; ++pixel)
    {
        double accS[8][4];
        double exactS[8][4];
        double revS[8];
        double exactRev[8];
        for (uint32_t k = 0; k < 8; ++k)
        {
            for (int ch = 0; ch < 4; ++ch)
            {
                accS[k][ch] = 0.0;
                exactS[k][ch] = 0.0;
            }
            revS[k] = 1.0;
            exactRev[k] = 1.0;
        }
        double zNear = inf;

        while (next < records.size() && pixelOf(records[next]) == pixel)
        {
            const OitFragment & f = records[next++];
            // C1, C14: a non-finite factor shows as a non-finite alpha or color (emitOitTriangle marks it).
            const bool finite = std::isfinite(f.alpha) && std::isfinite(f.color[0]) && std::isfinite(f.color[1])
                                && std::isfinite(f.color[2]);
            if (!finite)
            {
                ++out.oitRejectedFragments;
                continue;
            }
            const double a = saturate(f.alpha);
            const double coverage = static_cast<double>(std::popcount(f.sampleMask)) / nd;
            if (a * coverage < oit_detail::kOitAlphaSkip)
            {
                continue;
            }

            // C6, C12, C13: depth, weight and zNear.
            const double z = static_cast<double>(f.depth);
            const double t = saturate((z - depthRange.zLo) * depthRange.invRange);
            const double oneMinusT = 1.0 - t;
            const double w = a * std::max(oit_detail::kOitWeightFloor,
                                          oit_detail::kOitWeightScale * oneMinusT * oneMinusT * oneMinusT);
            zNear = std::min(zNear, z);

            const double src[4] = {static_cast<double>(f.color[0]) * w, static_cast<double>(f.color[1]) * w,
                                   static_cast<double>(f.color[2]) * w, w};
            const double oneMinusA = 1.0 - a;
            for (uint32_t k = 0; k < msaaSamples; ++k)
            {
                if ((f.sampleMask & (1u << k)) == 0)
                {
                    continue;
                }
                for (int ch = 0; ch < 4; ++ch)
                {
                    accS[k][ch] = static_cast<double>(detail::roundToHalf(accS[k][ch] + src[ch]));
                    exactS[k][ch] += src[ch];
                }
                revS[k] = static_cast<double>(detail::roundToHalf(revS[k] * oneMinusA));
                exactRev[k] *= oneMinusA;
            }
        }

        // AVERAGE resolve over the samples, then the binary16 store of the resolved images.
        for (int ch = 0; ch < 4; ++ch)
        {
            double sum = 0.0;
            double exactSum = 0.0;
            for (uint32_t k = 0; k < msaaSamples; ++k)
            {
                sum += accS[k][ch];
                exactSum += exactS[k][ch];
            }
            const size_t idx = static_cast<size_t>(pixel) * 4 + static_cast<size_t>(ch);
            out.accum[idx] = static_cast<double>(detail::roundToHalf(sum / nd));
            out.exactAccum[idx] = exactSum / nd;
        }
        double revSum = 0.0;
        double exactRevSum = 0.0;
        for (uint32_t k = 0; k < msaaSamples; ++k)
        {
            revSum += revS[k];
            exactRevSum += exactRev[k];
        }
        out.revealage[static_cast<size_t>(pixel)] = static_cast<double>(detail::roundToHalf(revSum / nd));
        out.exactRevealage[static_cast<size_t>(pixel)] = exactRevSum / nd;
        out.zNear[static_cast<size_t>(pixel)] = zNear;

        // C15: the same test as the composite's overflow branch.
        const size_t base = static_cast<size_t>(pixel) * 4;
        if (!std::isfinite(out.accum[base + 3]) || !std::isfinite(out.accum[base + 0])
            || !std::isfinite(out.accum[base + 1]) || !std::isfinite(out.accum[base + 2])
            || out.accum[base + 3] >= oit_detail::kOitHalfMax)
        {
            ++out.oitOverflowPixels;
        }
    }
    return out;
}

// Full accumulation for one frame: enumerate the fragments of the scene, then accumulate them.
// `range` is hostOitRange(scene, camera, nearDepth) or the range the GPU used.
inline OitAccumulation accumulateOit(const MeshScene & scene, const CpuMeshCamera & camera,
                                     const CpuMeshLayer & opaque, uint32_t msaaSamples, double nearDepth,
                                     const OitDepthRange & depthRange, uint32_t subPixelBits = 8)
{
    std::vector<OitFragment> records =
        enumerateOitFragments(scene, camera, opaque, msaaSamples, nearDepth, subPixelBits);
    return accumulateOitRecords(std::move(records), camera.width, camera.height, msaaSamples, depthRange);
}

// The composite's per-pixel OIT term (plan 3.11.2). Writes A (premultiplied, already times 1 - R)
// and R (clamped). Returns true when the pixel takes the overflow branch.
inline bool resolveOitLayer(const double accum[4], double revealage, double A[3], double & R)
{
    constexpr double kHalfMax = oit_detail::kOitHalfMax;
    const auto saturate = [](double v) { return std::min(std::max(v, 0.0), 1.0); };
    if (!(accum[3] > 1e-6))
    {
        A[0] = 0.0;
        A[1] = 0.0;
        A[2] = 0.0;
        R = 1.0;
        return false;
    }
    R = saturate(revealage);
    // C15: a saturated weight sum is overflow, as a non-finite accumulation is.
    const bool overflow = !std::isfinite(accum[0]) || !std::isfinite(accum[1]) || !std::isfinite(accum[2])
                          || !std::isfinite(accum[3]) || accum[3] >= kHalfMax;
    if (overflow)
    {
        for (int ch = 0; ch < 3; ++ch)
        {
            // C11: NaN counts as 0; the rest are capped at the half maximum before the division.
            const double v = std::isnan(accum[ch]) ? 0.0 : std::min(accum[ch], kHalfMax);
            A[ch] = saturate(v / kHalfMax) * (1.0 - R);
        }
        return true;
    }
    for (int ch = 0; ch < 3; ++ch)
    {
        A[ch] = saturate(accum[ch] / accum[3]) * (1.0 - R);
    }
    return false;
}

// The final composite of plan 3.11.4 from its images. `opaqueRgb` holds 3 values per pixel,
// the opaque layer's premultiplied color (O_premul), as GPU readbacks give it:
//   rgb = C_f + T_f (A + R (M + T_m O_premul)),   a = 1 - T_f R T_m out2.
inline std::vector<double> combineOitLayers(const OitCompositeImages & images, const std::vector<double> & opaqueRgb)
{
    const size_t pixels = static_cast<size_t>(images.width) * images.height;
    if (images.front.size() != pixels * 4 || images.middle.size() != pixels * 4 || images.behind.size() != pixels
        || images.oitColor.size() != pixels * 3 || images.revealage.size() != pixels || opaqueRgb.size() != pixels * 3)
    {
        throw std::invalid_argument("cpu_oit_reference: composite images do not match the image size");
    }
    std::vector<double> rgba(pixels * 4, 0.0);
    for (size_t p = 0; p < pixels; ++p)
    {
        const double Tf = images.front[4 * p + 3];
        const double Tm = images.middle[4 * p + 3];
        const double R = images.revealage[p];
        for (size_t ch = 0; ch < 3; ++ch)
        {
            const double M = images.middle[4 * p + ch];
            const double A = images.oitColor[3 * p + ch];
            rgba[4 * p + ch] = images.front[4 * p + ch] + Tf * (A + R * (M + Tm * opaqueRgb[3 * p + ch]));
        }
        rgba[4 * p + 3] = 1.0 - Tf * R * Tm * images.behind[p];
    }
    return rgba;
}

// Tier 1 OIT composite. `lists` holds splat entries only (no fragment tags). Each pixel's entries
// go to one of three segments, in list order (plan 3.11.4, C8):
//   behind  when the pixel is covered and depth >= dO - bias (walked only when cov < 1);
//   front   when depth <= zNear;
//   middle  otherwise.
// Each segment is a front-to-back walk with the T < 1e-4 stop and the 1/255 alpha skip.
// Throws std::invalid_argument for size mismatches, tile ranges outside the list, fragment tags,
// indices outside `projected`, or a non-finite occlusionDepthBias.
inline OitComposite compositeOit(const CpuTileLists & lists, const std::vector<ProjectedGaussian> & projected,
                                 const OitAccumulation & oit, const CpuMeshLayer & layer,
                                 const CpuMeshCompositeFlags & flags)
{
    using namespace compositor_detail;
    if (lists.width == 0 || lists.height == 0)
    {
        throw std::invalid_argument("cpu_oit_reference: image size must be positive");
    }
    if (!std::isfinite(flags.occlusionDepthBias))
    {
        throw std::invalid_argument("cpu_oit_reference: occlusionDepthBias must be finite");
    }
    const uint32_t width = lists.width;
    const uint32_t height = lists.height;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    if (oit.width != width || oit.height != height || oit.accum.size() != pixelCount * 4
        || oit.revealage.size() != pixelCount || oit.zNear.size() != pixelCount)
    {
        throw std::invalid_argument("cpu_oit_reference: OIT layer does not match the lists");
    }
    if (layer.depth.size() != pixelCount || layer.coverage.size() != pixelCount || layer.color.size() != pixelCount * 4)
    {
        throw std::invalid_argument("cpu_oit_reference: mesh layer size does not match the image");
    }
    const uint32_t tilesX = dispatchGroups(width, kTileSize);
    const uint32_t tilesY = dispatchGroups(height, kTileSize);
    if (lists.tileRanges.size() != static_cast<size_t>(tilesX) * tilesY)
    {
        throw std::invalid_argument("cpu_oit_reference: tileRanges must hold tilesX * tilesY entries");
    }
    for (const TileRange & range : lists.tileRanges)
    {
        if (range.first > range.last || range.last > lists.sortedValues.size())
        {
            throw std::invalid_argument("cpu_oit_reference: tile range outside sortedValues");
        }
    }
    for (uint32_t v : lists.sortedValues)
    {
        if ((v & kFragmentTag) != 0 || v >= projected.size())
        {
            throw std::invalid_argument("cpu_oit_reference: OIT lists hold splat entries only, in range");
        }
    }

    std::vector<Splat> splats;
    splats.reserve(projected.size());
    for (const ProjectedGaussian & p : projected)
    {
        splats.push_back(splatFromProjected(p));
    }

    OitComposite out;
    out.width = width;
    out.height = height;
    out.oitRejectedFragments = oit.oitRejectedFragments;
    out.rgba.assign(pixelCount * 4, 0.0);
    out.images.width = width;
    out.images.height = height;
    out.images.front.assign(pixelCount * 4, 0.0);
    out.images.middle.assign(pixelCount * 4, 0.0);
    out.images.behind.assign(pixelCount, 0.0);
    out.images.oitColor.assign(pixelCount * 3, 0.0);
    out.images.revealage.assign(pixelCount, 1.0);
    std::vector<double> opaqueRgb(pixelCount * 3, 0.0);

    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const size_t p = static_cast<size_t>(y) * width + x;
            const TileRange range = lists.tileRanges[static_cast<size_t>(y / kTileSize) * tilesX + x / kTileSize];

            const double cov = layer.coverage[p];
            const double dO = layer.depth[p];
            const bool covered = cov > 0.0;
            const double threshold = dO - flags.occlusionDepthBias;
            const double zNear = oit.zNear[p];

            Walk front;
            Walk middle;
            Walk behind;
            for (size_t i = range.first; i < range.last; ++i)
            {
                const uint32_t v = lists.sortedValues[i];
                const Splat & s = splats[v];
                Walk * walk = nullptr;
                if (covered && s.depth >= threshold)
                {
                    if (!(cov < 1.0))
                    {
                        continue; // a fully covered pixel never walks its behind entries
                    }
                    walk = &behind;
                }
                else if (s.depth <= zNear)
                {
                    walk = &front;
                }
                else
                {
                    walk = &middle;
                }
                if (walk->transmittance < kTransmittanceStop)
                {
                    continue;
                }
                double alpha = 0.0;
                if (!evaluateSplat(s, x, y, alpha))
                {
                    continue;
                }
                walk->accumulate(s, alpha);
            }

            const double Tf = front.transmittance;
            const double Tm = middle.transmittance;
            const double Tb = behind.transmittance;
            const double oneMinusCov = 1.0 - cov;
            const double behindWeight = Tm * oneMinusCov;

            out.images.front[4 * p + 0] = front.rgb[0];
            out.images.front[4 * p + 1] = front.rgb[1];
            out.images.front[4 * p + 2] = front.rgb[2];
            out.images.front[4 * p + 3] = Tf;
            for (int ch = 0; ch < 3; ++ch)
            {
                out.images.middle[4 * p + ch] = middle.rgb[ch] + behindWeight * behind.rgb[ch];
                opaqueRgb[3 * p + ch] = static_cast<double>(layer.color[4 * p + ch]);
            }
            out.images.middle[4 * p + 3] = Tm;
            out.images.behind[p] = oneMinusCov * Tb;

            double A[3];
            double R = 1.0;
            if (resolveOitLayer(&oit.accum[4 * p], oit.revealage[p], A, R))
            {
                ++out.oitOverflowPixels;
            }
            out.images.oitColor[3 * p + 0] = A[0];
            out.images.oitColor[3 * p + 1] = A[1];
            out.images.oitColor[3 * p + 2] = A[2];
            out.images.revealage[p] = R;
        }
    }

    const std::vector<double> rgba = combineOitLayers(out.images, opaqueRgb);
    out.rgba = rgba;
    return out;
}

} // namespace sabercat::cpu
