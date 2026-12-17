// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The three-segment splat stop of WeightedOIT (plan 3.11.4), the OIT variant of tile_rasterize_mesh
// (plan 3.1.2, 3.1.3). Built as tile_rasterize_mesh_oit.comp.spv. The bindings are in
// mesh_oit_common.slangh.
//
// Scope. Default, Stable and TileRayDepth lists only. Default is center-depth monotone
// (keysMonotone = 1). Stable and TileRayDepth set keysMonotone = 0 and get the same logic without
// the monotone early-outs. WeightedOIT has no transparent fragment records (plan 3.11.7), so this
// kernel has no fragment staging. Differentiable forward is forced to SortedLists (plan 3.11.7), so
// this kernel has no pixelState, outputBuffer or depth-layout code.
//
// Segments. Each splat entry gets one of three segments, from its depth e (center view depth) and
// the per-pixel dO (opaqueDC.x) and zNear:
//   behind  when !(e < dO - bias)      (dO = +inf where cov = 0, so this never happens there)
//   front   otherwise, when e <= zNear (zNear = +inf without an OIT fragment, so every other entry)
//   middle  otherwise                  (zNear < e < dO)
// The behind test comes first. An OIT fragment at an MSAA edge can have zNear above dO, and then
// the entries between dO and zNear are behind, not front. The three segments still partition the
// entries. A tie at zNear is front (plan 3.11.4). A tie at dO is behind, as in the opaque rule.
//
// Walks. Each segment blends front to back in list order, with the T < 1e-4 stop:
//   front:  T_f = 1, C_f = 0, C_f += T_f*a*c, T_f *= 1-a
//   middle: T_m = 1, C_m = 0, the same
//   behind: T_b = 1, C_b = 0, the same, and only when 0 < cov < 1 (cov = 1 hides it, cov = 0 has none)
// Outputs, one per pixel:
//   out0 (binding 3, RGBA32F) = (C_f, T_f)
//   out1 (binding 4, RGBA32F) = (M, T_m), with M = C_m + T_m * (1 - cov) * C_b
//   out2 (binding 5, R32F)    = (1 - cov) * T_b
// mesh_composite_oit combines them (plan 3.11.4). The sorted composite of plan 3.1.3 is the same
// with the middle segment removed.
//
// Reduction. With no OIT fragment (zNear = +inf) and cov = 0 everywhere, every entry is front, so C_f
// and T_f are tile_rasterize's, operation for operation, and out1 = (0, 0, 0, 1) and out2 = 1. The
// composite then reduces to the sorted path. A tile with no coverage and no OIT fragment takes the
// legacy-shaped loop (tileNeedsSplit == 0), as tile_rasterize_mesh does for a tile without coverage.
//
// Early-outs. A thread is done when all three walks are done. The front walk is done at T_f < 1e-4,
// or, for a monotone list, once it has seen the first entry that is not front. The middle walk is
// done at T_m < 1e-4, or, for a monotone list, once it has seen the first behind entry. It is also
// done at once when the pixel has no OIT fragment. The behind walk is done at T_b < 1e-4, or at once
// when cov is 0 or 1. Pixels outside the image are done from the start.
//
// Shared memory: 10248 B, the tile_rasterize_mesh figure without batchPixel, because there are no fragments.

#include "forward_common.slangh"
#include "mesh_common.slangh"
#include "mesh_oit_common.slangh"

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> sortedValues;   // Gaussian index, tile-major/depth-sorted
[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint2> tileRanges;    // per tile: (firstInstance, lastInstance)

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

// out0: (C_f, T_f), read by mesh_composite_oit as a sampled RGBA32F image.
[[vk::binding(SABERCAT_MESH_OIT_RASTER_FRONT_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outFront;
// out1: (M, T_m).
[[vk::binding(SABERCAT_MESH_OIT_RASTER_MIDDLE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outMiddle;
// out2: (1 - cov) * T_b, R32F.
[[vk::binding(SABERCAT_MESH_OIT_RASTER_BEHIND_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> outBehind;
// Verification only, as in tile_rasterize.
[[vk::binding(SABERCAT_MESH_OIT_RASTER_BATCHES_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> batchesFetched;
// zNear per pixel, from mesh_transparent_oit (R32_UINT, asuint of the float, +inf when empty).
[[vk::binding(SABERCAT_MESH_OIT_RASTER_ZNEAR_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<uint> zNear;

// The layer parameters of mesh_common (occlusionDepthBias, keysMonotone). flags is unused here.
[[vk::binding(SABERCAT_MESH_OIT_RASTER_LAYER_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLayerParams> layer;

// MeshOpaqueDC: x = dO (linear view depth, +inf where nothing is covered), y = cov.
[[vk::binding(SABERCAT_MESH_OIT_RASTER_OPAQUE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

// One batch of Gaussians staged cooperatively by the whole workgroup.
groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float3 batchColor[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
// Threads whose walks are finished (or that lie outside the image). Once every thread has
// reported, no later batch can change the tile, so the batch loop stops.
groupshared uint doneCount;
// Nonzero when some pixel of the tile is covered, has a finite dO or has a finite zNear.
// Written before the first batch barrier and read only after it, so it is group-uniform in the batch loop.
groupshared uint tileNeedsSplit;

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    uint tileId = groupId.y * camera.tilesX + groupId.x;
    uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                        groupId.y * SABERCAT_TILE_SIZE + localId.y);

    // Pixel centers are at integer coordinates, matching the reference rasterizer's grid.
    float2 pixelPosition = float2(pixel);

    uint2 range = tileRanges[tileId];
    uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    const bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    // Opaque layer and zNear at this pixel. Outside the image the values are never used.
    float opaqueDepth = kMeshOitInfinity;
    float coverage = 0.0f;
    float zNearPixel = kMeshOitInfinity;
    if (inside)
    {
        const float2 opaque = opaqueDC[pixel];
        opaqueDepth = opaque.x;
        coverage = opaque.y;
        zNearPixel = asfloat(zNear[pixel]);
    }
    // An entry is behind when depth >= dO - bias (plan 3.1.2). A tie is behind.
    const float behindLimit = opaqueDepth - layer.occlusionDepthBias;
    const bool monotone = layer.keysMonotone != 0u;
    // The behind walk is needed only for 0 < cov < 1 (plan 3.11.4, as tile_rasterize_mesh).
    const bool behindNeeded = coverage > 0.0f && coverage < 1.0f;
    // Without an OIT fragment zNear is +inf, every entry is front or behind, and the middle walk is empty.
    const bool middleNeeded = zNearPixel < kMeshOitInfinity;

    float3 frontColor = float3(0.0f, 0.0f, 0.0f);   // C_f
    float frontTransmittance = 1.0f;                // T_f
    float3 middleColor = float3(0.0f, 0.0f, 0.0f);  // C_m
    float middleTransmittance = 1.0f;               // T_m
    float3 behindColor = float3(0.0f, 0.0f, 0.0f);  // C_b
    float behindTransmittance = 1.0f;               // T_b
    // Outside the image every walk counts as finished.
    bool frontDone = !inside;
    bool middleDone = !middleNeeded;
    bool behindDone = !behindNeeded;
    bool reportedDone = false;

    if (linearThread == 0)
    {
        doneCount = 0;
        tileNeedsSplit = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // Group-uniform: does any pixel of this tile need the split? If not, every entry is front and
    // the tile takes the legacy-shaped loop below. A separate word, not a bit of doneCount, so the
    // batch loop never reads doneCount while it is being added to.
    if (inside && (coverage > 0.0f || opaqueDepth < kMeshOitInfinity || zNearPixel < kMeshOitInfinity))
    {
        InterlockedOr(tileNeedsSplit, 1u);
    }

    if (frontDone && middleDone && behindDone)
    {
        InterlockedAdd(doneCount, 1);
        reportedDone = true;
    }

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        if (linearThread == 0)
        {
            InterlockedAdd(batchesFetched[tileId], 1);
        }

        // Cooperative load: one Gaussian per thread.
        if (linearThread < batchSize)
        {
            const uint value = sortedValues[batchStart + linearThread];
            ProjectedGaussian g = projected[value];
            batchCenter[linearThread] = g.center;
            batchConic[linearThread] = g.conic;
            batchColor[linearThread] = g.color;
            batchAlpha[linearThread] = g.alpha;
            batchDepth[linearThread] = g.depth;
        }
        GroupMemoryBarrierWithGroupSync();

        if (!(frontDone && middleDone && behindDone))
        {
            // Group-uniform fast path, the same operations as tile_rasterize_mesh's. Every pixel
            // of the tile has cov 0, dO +inf and zNear +inf, so every entry is front.
            if (tileNeedsSplit == 0u)
            {
                for (uint i = 0; i < batchSize; ++i)
                {
                    float alpha = 0.0f;
                    float gaussian = 0.0f;
                    bool clamped = false;
                    if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                       alpha, gaussian, clamped))
                    {
                        continue;
                    }

                    frontColor += frontTransmittance * alpha * batchColor[i];
                    frontTransmittance *= (1.0f - alpha);

                    if (frontTransmittance < 1e-4f)
                    {
                        frontDone = true;
                        break;
                    }
                }
            }
            else
            {
                for (uint i = 0; i < batchSize; ++i)
                {
                    const float depth = batchDepth[i];
                    const bool behind = !(depth < behindLimit);
                    const bool front = !behind && depth <= zNearPixel;

                    // Monotone lists: no later entry can be front after the first one that is not,
                    // and none can be middle after the first behind entry.
                    if (monotone && !front)
                    {
                        frontDone = true;
                        if (behind)
                        {
                            middleDone = true;
                        }
                    }
                    if (frontDone && middleDone && behindDone)
                    {
                        break;
                    }

                    if (behind)
                    {
                        if (!behindDone)
                        {
                            float alpha = 0.0f;
                            float gaussian = 0.0f;
                            bool clamped = false;
                            if (evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                              alpha, gaussian, clamped))
                            {
                                behindColor += behindTransmittance * alpha * batchColor[i];
                                behindTransmittance *= (1.0f - alpha);
                                if (behindTransmittance < 1e-4f)
                                {
                                    behindDone = true;
                                }
                            }
                        }
                    }
                    else if (front)
                    {
                        if (!frontDone)
                        {
                            float alpha = 0.0f;
                            float gaussian = 0.0f;
                            bool clamped = false;
                            if (evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                              alpha, gaussian, clamped))
                            {
                                frontColor += frontTransmittance * alpha * batchColor[i];
                                frontTransmittance *= (1.0f - alpha);
                                if (frontTransmittance < 1e-4f)
                                {
                                    frontDone = true;
                                }
                            }
                        }
                    }
                    else
                    {
                        if (!middleDone)
                        {
                            float alpha = 0.0f;
                            float gaussian = 0.0f;
                            bool clamped = false;
                            if (evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                              alpha, gaussian, clamped))
                            {
                                middleColor += middleTransmittance * alpha * batchColor[i];
                                middleTransmittance *= (1.0f - alpha);
                                if (middleTransmittance < 1e-4f)
                                {
                                    middleDone = true;
                                }
                            }
                        }
                    }

                    if (frontDone && middleDone && behindDone)
                    {
                        break;
                    }
                }
            }

            if (frontDone && middleDone && behindDone && !reportedDone)
            {
                InterlockedAdd(doneCount, 1);
                reportedDone = true;
            }
        }

        // Every thread must reach this barrier before the next batch overwrites shared memory.
        GroupMemoryBarrierWithGroupSync();

        // Every thread's doneCount report for this batch is visible past the barrier above.
        if (doneCount == SABERCAT_TILE_THREADS)
        {
            break;
        }
    }

    if (inside)
    {
        // out1's M folds the behind segment in with the (1 - cov) weight, as the sorted path does. With
        // cov = 0 or no behind entries these are exact zeros, so out1 = (0, 0, 0, 1) and out2 = 1.
        const float3 middleOut = middleColor + middleTransmittance * (1.0f - coverage) * behindColor;

        outFront[pixel] = float4(frontColor, frontTransmittance);
        outMiddle[pixel] = float4(middleOut, middleTransmittance);
        outBehind[pixel] = (1.0f - coverage) * behindTransmittance;
    }
}
