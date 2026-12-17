// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Stochastic-transparency rasterizer with a triangle layer (Stochastic mode, plan 3.1.2,
// 3.2): the mesh-aware variant of tile_rasterize_stochastic.slang. The legacy kernel is not
// edited; this file is a copy that adds the opaque layer and the fragment candidates.
//
// Opaque layer. Each sample s of a pixel is seeded with probability cov (the opaque
// coverage of mesh_resolve), from the seeding stream of sort_modes_common (plan 3.1.2): a
// seeded sample starts with depthS = dO and colorS = O, the unpremultiplied opaque color
// T0.rgb / cov. An unseeded sample starts at +inf, as in the legacy kernel. The seeded
// sample is a candidate that covers the sample with certainty, so it behaves as the nearest
// covering contributor: a splat in front of dO replaces it, a splat behind dO cannot. This
// keeps the stochastic estimate's expectation equal to the premultiplied opaque color
// T0 = cov * O, so the composite needs no separate opaque term: the kernel writes
// Tf = 0 and mesh_composite adds 0 * T0.
//
// Fragments. A tile entry with bit 31 set is a transparent fragment (plan 3.2). It covers
// only its own pixel, so only the thread of that pixel tests it, with the fragment's alpha
// and its depth t = f.depth (the linear camera depth). It takes the same threshold test as
// a splat candidate, but its hash key is its record content (meshFragmentContentKey in
// mesh_sort_modes_common.slangh), not its value word. The value word holds the fragment's
// atomic append position, which differs between runs, so keying on it made two renders of
// one frame differ (P6 Part A). A splat's key stays its Gaussian index.
//
// Everything else is the legacy kernel: the threshold per sample, the strict nearest-depth
// rule (a tie keeps the first candidate in the tile's list, and a seeded opaque sample wins
// a tie with a splat), and the output encoding of outputImage (the mean color and the covered
// fraction) and outputDepth (the nearest covered depth, or 0).
//
// One workgroup per 16x16 tile, one thread per pixel. Shared memory: the legacy staging (20480
// B) plus batchPixel[256] (1024 B), 21504 B in total. Fragment entries stage their tile-local
// pixel in batchPixel, their alpha and depth in batchAlpha and batchDepth, and not their
// records: only the owning thread reads the record, when a sample takes it.

#include "sort_common.slangh"
#include "mesh_sort_modes_common.slangh"

#ifndef SABERCAT_ST_SAMPLES
#error "tile_rasterize_stochastic_mesh.slang needs -DSABERCAT_ST_SAMPLES=<S>; build it through the sabercat_add_shader_variant calls in shaders/CMakeLists.txt"
#endif

// batchPixel sentinel for a Gaussian entry. A fragment entry stores its tile-local pixel index,
// which is below SABERCAT_TILE_THREADS.
static const uint kMeshSplatEntry = 0xFFFFFFFFu;

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> sortedValues;   // Gaussian index or fragment value word, tile-major
[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint2> tileRanges;    // per tile: (firstInstance, lastInstance)
// SABERCAT_RAY_FORM_FLOATS floats per Gaussian, indexed index * 12 + k.
[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<float> rayForm;
// The 64x64 blue-noise rank table: a permutation of 0..4095, index y * 64 + x.
[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> ranks;
// Element 0: x = the per-frame noise offset (stochasticFrameOffset on the host), y = frame index.
[[vk::binding(5, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint4> params;

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

[[vk::binding(6, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outputImage;
[[vk::binding(7, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> outputDepth;

// MeshOpaqueDC: x = dO (+inf where nothing is covered), y = cov. Load only, GENERAL layout.
[[vk::binding(SABERCAT_STOCH_MESH_OPAQUE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

// T0, the resolved opaque color of mesh_resolve (premultiplied by cov). Read with Load.
[[vk::binding(SABERCAT_STOCH_MESH_OPAQUE_COLOR_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> opaqueColor;

// Written as 0: the opaque layer is already inside the samples (see the header).
[[vk::binding(SABERCAT_STOCH_MESH_TRANSMITTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> transmittanceImage;

// Transparent fragment records (read only), see MeshFragmentGpu in mesh_common.slangh.
[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshFragmentGpu> fragments;

// One batch of the tile's candidates, staged cooperatively by the workgroup, as in the legacy
// kernel. For a fragment entry batchIndex holds the value word, batchPixel its tile-local
// pixel, batchAlpha its alpha and batchDepth its depth; batchCenter, batchConic and the ray
// form are not written for it.
groupshared uint batchIndex[SABERCAT_TILE_THREADS];
groupshared uint batchPixel[SABERCAT_TILE_THREADS];
groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
// The 12 ray-form floats, as three float4 per Gaussian:
//   batchForm0 = f0..f3, batchForm1 = f4..f7, batchForm2 = f8..f11
// (see rayDepthFromStaged for the unpacking).
groupshared float4 batchForm0[SABERCAT_TILE_THREADS];
groupshared float4 batchForm1[SABERCAT_TILE_THREADS];
groupshared float4 batchForm2[SABERCAT_TILE_THREADS];

// Peak depth along the pixel ray for the staged Gaussian i. This repeats the
// arithmetic of rayDepthAlongRay (sort_common.slangh) operation for operation,
// because that function reads an SSBO and this one reads the shared copy; the
// sample depths must agree with the window and sort-key paths on t*.
float rayDepthFromStaged(uint i, float2 dxdy)
{
    float3 c0 = batchForm0[i].xyz;
    float3 c1 = float3(batchForm0[i].w, batchForm1[i].x, batchForm1[i].y);
    float3 c2 = float3(batchForm1[i].z, batchForm1[i].w, batchForm2[i].x);
    float3 u = batchForm2[i].yzw;

    float3 dp = c0 * dxdy.x + c1 * dxdy.y - c2;
    float dd = dot(dp, dp);
    // Degenerate form (all zeros, or non-finite): the Gaussian's center depth,
    // exactly as rayDepthAlongRay falls back.
    if (!(dd > 0.0f) || !isfinite(dd))
    {
        return batchDepth[i];
    }
    float t = dot(u, dp) / dd;
    return isfinite(t) ? t : batchDepth[i];
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    uint tileId = groupId.y * camera.tilesX + groupId.x;
    uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                        groupId.y * SABERCAT_TILE_SIZE + localId.y);
    bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    // Pixel centers at integer coordinates, as in tile_rasterize.slang.
    float2 pixelPosition = float2(pixel);
    // Camera-space ray through this pixel, (dx, dy) of d = (dx, dy, -1), the
    // same parameterization as the sort keys and the window model.
    float2 dxdy = float2((pixelPosition.x - camera.cx) / camera.fx,
                         -(pixelPosition.y - camera.cy) / camera.fy);

    // +infinity, written as a bit pattern so it is exact on every backend.
    float infinity = asfloat(0x7f800000u);

    // The opaque layer at this pixel (mesh_resolve). Outside the image nothing is read.
    float opaqueDepth = infinity;
    float coverage = 0.0f;
    if (inside)
    {
        const float2 opaque = opaqueDC[pixel];
        opaqueDepth = opaque.x;
        coverage = opaque.y;
    }
    // The unpremultiplied opaque color O = T0.rgb / cov. Read only where a sample can be seeded.
    float3 opaqueRgb = float3(0.0f, 0.0f, 0.0f);
    if (inside && coverage > 0.0f)
    {
        opaqueRgb = opaqueColor.Load(int3(int2(pixel), 0)).rgb / coverage;
    }

    // Per-sample state. thresholdBase[s] = u_s + frameOffset depends only on the
    // pixel and the sample, so it is formed once here, in the same order the
    // per-candidate threshold adds it (the two adds are not reassociated).
    // params[0] = {asuint(frameOffset), frame index, 0, 0}. The per-(frame, sample)
    // seed makes the hash rotation of u differ for every frame and sample: with a
    // rotation fixed per Gaussian, two candidates at one pixel would keep the same
    // relative offset for the whole run, their coverage would stay perfectly
    // dependent and the accumulated image would converge to a biased value
    // (measured: MAE stalled at 0.022 over 256 frames).
    float frameOffset = asfloat(params[0].x);
    uint frameIndex = params[0].y;
    // The seeding stream's pixel index (plan M8, the CPU reference): y * width + x.
    const uint pixelIndex = pixel.y * camera.imageWidth + pixel.x;
    uint seedS[SABERCAT_ST_SAMPLES];
    float thresholdBase[SABERCAT_ST_SAMPLES];
    float depthS[SABERCAT_ST_SAMPLES];
    float3 colorS[SABERCAT_ST_SAMPLES];
    for (uint s = 0; s < SABERCAT_ST_SAMPLES; ++s)
    {
        thresholdBase[s] = 0.0f;
        seedS[s] = stochasticHash(frameIndex * 8u + s);
        depthS[s] = infinity;
        colorS[s] = float3(0.0f, 0.0f, 0.0f);
        if (inside)
        {
            // The rank table is 64x64 and tiled by wrapping the pixel index;
            // the per-sample offsets (23, 41) decorrelate the samples' lookups.
            uint rank = ranks[((pixel.y + 23u * s) & 63u) * 64u + ((pixel.x + 41u * s) & 63u)];
            thresholdBase[s] = stochasticNoiseUnit(rank) + frameOffset;

            // Opaque seeding (plan 3.1.2): the sample is covered by the opaque layer with
            // probability cov, from the CPU reference's stream (mesh_sort_modes_common.slangh).
            // cov = 0 never seeds and cov = 1 always does, so both edge cases are deterministic.
            if (meshOpaqueSeeded(pixelIndex, s, frameIndex, coverage))
            {
                depthS[s] = opaqueDepth;
                colorS[s] = opaqueRgb;
            }
        }
    }

    uint2 range = tileRanges[tileId];
    uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        // Cooperative load: one entry per thread, a Gaussian or a transparent fragment.
        if (linearThread < batchSize)
        {
            const uint value = sortedValues[batchStart + linearThread];
            batchIndex[linearThread] = value;
            if ((value & kMeshFragmentValueBit) != 0u)
            {
                const MeshFragmentGpu f = fragments[value & kMeshFragmentIndexMask];
                const uint pixelIndex = f.pixel;
                const uint fx = pixelIndex % camera.imageWidth;
                const uint fy = pixelIndex / camera.imageWidth;
                batchPixel[linearThread] = (fy & (SABERCAT_TILE_SIZE - 1)) * SABERCAT_TILE_SIZE
                                           + (fx & (SABERCAT_TILE_SIZE - 1));
                batchAlpha[linearThread] = meshFragmentAlpha(f);
                batchDepth[linearThread] = f.depth;
            }
            else
            {
                ProjectedGaussian splat = projected[value];
                batchPixel[linearThread] = kMeshSplatEntry;
                batchCenter[linearThread] = splat.center;
                batchConic[linearThread] = splat.conic;
                batchAlpha[linearThread] = splat.alpha;
                batchDepth[linearThread] = splat.depth;

                uint base = value * SABERCAT_RAY_FORM_FLOATS;
                batchForm0[linearThread] = float4(rayForm[base + 0], rayForm[base + 1],
                                                  rayForm[base + 2], rayForm[base + 3]);
                batchForm1[linearThread] = float4(rayForm[base + 4], rayForm[base + 5],
                                                  rayForm[base + 6], rayForm[base + 7]);
                batchForm2[linearThread] = float4(rayForm[base + 8], rayForm[base + 9],
                                                  rayForm[base + 10], rayForm[base + 11]);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (inside)
        {
            for (uint i = 0; i < batchSize; ++i)
            {
                const uint entry = batchIndex[i];
                float alpha = 0.0f;
                float t = 0.0f;
                // The threshold key: the Gaussian index for a splat, the fragment's record content for
                // a fragment (see the header; the value word is not deterministic for a fragment).
                uint key = entry;
                if (batchPixel[i] == kMeshSplatEntry)
                {
                    // Same contributor test as the other rasterizers: a candidate that does
                    // not contribute at this pixel has no alpha to cover a sample with.
                    float gaussian = 0.0f;
                    bool clamped = false;
                    if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                       alpha, gaussian, clamped))
                    {
                        continue;
                    }
                    t = rayDepthFromStaged(i, dxdy);
                }
                else
                {
                    // A fragment covers its own pixel only. It has no 1/255 cut-off and no 0.99
                    // clamp, which are splat rules (CPU reference, M5): an alpha of 0 never
                    // satisfies alpha > xi, so no further test is needed.
                    if (batchPixel[i] != linearThread)
                    {
                        continue;
                    }
                    alpha = batchAlpha[i];
                    t = batchDepth[i];
                    key = meshFragmentContentKey(fragments[entry & kMeshFragmentIndexMask]);
                }

                const bool isFragment = batchPixel[i] != kMeshSplatEntry;
                for (uint s = 0; s < SABERCAT_ST_SAMPLES; ++s)
                {
                    // A 24-bit hash of the candidate key (the Gaussian index, or the fragment's
                    // record-content key) and the (frame, sample) seed, in [0, 1): a per-candidate
                    // rotation of the threshold.
                    float hashTerm =
                        (float)(stochasticHash(key + seedS[s]) >> 8u) * (1.0f / 16777216.0f);
                    float xi = fractf(thresholdBase[s] + hashTerm);
                    // Strict <: on a depth tie the first candidate in the
                    // tile's list keeps the sample, and a seeded opaque sample (listed first)
                    // keeps it against a splat at dO.
                    if (alpha > xi && t < depthS[s])
                    {
                        depthS[s] = t;
                        if (isFragment)
                        {
                            colorS[s] = meshFragmentRgb(fragments[entry & kMeshFragmentIndexMask]);
                        }
                        else
                        {
                            colorS[s] = projected[entry].color;
                        }
                    }
                }
            }
        }

        // Every thread reaches this barrier before the next batch overwrites
        // shared memory, including pixels outside the image.
        GroupMemoryBarrierWithGroupSync();
    }

    if (inside)
    {
        // Samples are summed in ascending order, then scaled by 1/S. The
        // coverage is the fraction of samples that took any candidate, opaque included.
        float3 acc = float3(0.0f, 0.0f, 0.0f);
        uint covered = 0u;
        float nearest = infinity;
        for (uint s = 0; s < SABERCAT_ST_SAMPLES; ++s)
        {
            if (depthS[s] < infinity)
            {
                acc += colorS[s];
                covered += 1u;
                nearest = min(nearest, depthS[s]);
            }
        }

        float invSamples = 1.0f / (float)SABERCAT_ST_SAMPLES;
        outputImage[pixel] = float4(acc * invSamples, (float)covered * invSamples);
        // No covered sample means no surface: depth 0, as the other rasterizers
        // write for an empty pixel.
        outputDepth[pixel] = covered > 0u ? nearest : 0.0f;
        // The opaque layer is in the samples, so the composite adds nothing (plan 3.1.3 data flow).
        transmittanceImage[pixel] = 0.0f;
    }
}
