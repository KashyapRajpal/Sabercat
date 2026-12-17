// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The splatted G-buffer with a triangle layer (plan 3.3, layer A). This is gbuffer_rasterize
// with the mesh walk of tile_rasterize_mesh: each entry is front (depth < dO - bias) or behind,
// and the walks are those of the per-pixel model in plan 3.1.3.
//
//   Front walk:   T = 1; for front entries:  w = T a;  sums += w x;  T *= (1 - a)
//   Behind walk (only for 0 < cov < 1): Tb = 1; for behind entries: wb = Tb a; sumsB += wb x; Tb *= (1 - a)
//   Layer A sums = front sums + T (1 - cov) sumsB       (the composite's S terms, without T cov dO)
//   covA         = (1 - T) + T (1 - cov)(1 - Tb)        (= aS of plan 3.1.3)
//
// Transparent fragments enter the same walks with their own alpha, depth and lit payload
// (litExtra, same index as the record), at their own pixel only, and with ambient 1.
//
// Outputs are premultiplied sums with the same encoding and normalization as gbuffer_rasterize
// (deferred_lighting_mesh divides by covA), plus a fourth plane for fragment emission. The
// legacy kernel has none because splats do not emit. Splat-only pixels (cov = 0) run the same
// arithmetic as gbuffer_rasterize, operation for operation, so the result is bit-identical there.
//
// Tf (binding 12) is the front transmittance T. deferred_lighting_mesh multiplies it by cov
// for layer B.
//
// Shared memory: 80 B per entry for 256 entries (20480 B), under the 32 KB limit. Bindings are
// in mesh_lit_common.slangh.

#include "forward_common.slangh"
#include "relight_common.slangh"
#include "mesh_lit_common.slangh"

// batchPixel sentinel for a Gaussian entry. A fragment stores its tile-local pixel index.
static const uint kMeshSplatEntry = 0xFFFFFFFFu;

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> sortedValues;
[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint2> tileRanges;
[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<Surfel> surfels;

[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> gNormalDepth;        // sum w n (xyz), sum w z (w)
[[vk::binding(5, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> gBaseRoughness;      // sum w base (rgb), sum w roughness (w)
[[vk::binding(6, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> gMetalAmbientCoverage; // sum w metallic, sum w ambient, covA, 0
[[vk::binding(7, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> gEmissionA;          // sum w emission (rgb), 0

[[vk::binding(SABERCAT_MESH_RASTER_LAYER_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLayerParams> layer;

// MeshOpaqueDC (dO, cov) from mesh_resolve_lit, read with Load.
[[vk::binding(10, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshFragmentGpu> fragments;

// Front-walk transmittance T per pixel.
[[vk::binding(SABERCAT_MESH_RASTER_TRANSMITTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> transmittanceImage;

[[vk::binding(SABERCAT_MESH_LIT_EXTRA_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshLitExtraGpu> litExtra;

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

// The layer A sums of one walk. Every field is a sum of weights times a value.
struct LayerSums
{
    float3 normal;
    float depth;
    float3 base;
    float roughness;
    float metallic;
    float ambient;
    float3 emission;
};

LayerSums zeroLayerSums()
{
    LayerSums s;
    s.normal = float3(0.0f, 0.0f, 0.0f);
    s.depth = 0.0f;
    s.base = float3(0.0f, 0.0f, 0.0f);
    s.roughness = 0.0f;
    s.metallic = 0.0f;
    s.ambient = 0.0f;
    s.emission = float3(0.0f, 0.0f, 0.0f);
    return s;
}

// Adds w times one entry. The operations are gbuffer_rasterize's, in the same order.
void addEntry(inout LayerSums s, float w, float4 normalMetal, float4 baseRough, float ambient,
              float3 emission, float depth)
{
    s.normal += w * normalMetal.xyz;
    s.metallic += w * normalMetal.w;
    s.base += w * baseRough.xyz;
    s.roughness += w * baseRough.w;
    s.ambient += w * ambient;
    s.emission += w * emission;
    s.depth += w * depth;
}

// a + k * b, field by field.
LayerSums addScaled(LayerSums a, float k, LayerSums b)
{
    LayerSums s;
    s.normal = a.normal + k * b.normal;
    s.depth = a.depth + k * b.depth;
    s.base = a.base + k * b.base;
    s.roughness = a.roughness + k * b.roughness;
    s.metallic = a.metallic + k * b.metallic;
    s.ambient = a.ambient + k * b.ambient;
    s.emission = a.emission + k * b.emission;
    return s;
}

// One batch's entries, staged cooperatively. For a fragment, batchNormalMetal and batchBaseRough
// hold the decoded normal and base, and batchAmbient is 1. batchCenter and batchConic are not
// written for a fragment.
groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
groupshared uint batchPixel[SABERCAT_TILE_THREADS];
groupshared float4 batchNormalMetal[SABERCAT_TILE_THREADS];
groupshared float4 batchBaseRough[SABERCAT_TILE_THREADS];
groupshared float batchAmbient[SABERCAT_TILE_THREADS];
groupshared float3 batchEmission[SABERCAT_TILE_THREADS];
groupshared uint doneCount;
// Nonzero when some pixel of the tile is covered or has a finite dO (group-uniform, see below).
groupshared uint tileHasCoverage;

// +infinity as a float, exact in every compiler.
static const float kInfiniteDepth = asfloat(0x7F800000u);

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    uint tileId = groupId.y * camera.tilesX + groupId.x;
    uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                        groupId.y * SABERCAT_TILE_SIZE + localId.y);
    float2 pixelPosition = float2(pixel);

    uint2 range = tileRanges[tileId];
    uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    const bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    float opaqueDepth = kInfiniteDepth;
    float coverage = 0.0f;
    if (inside)
    {
        const float2 opaque = opaqueDC[pixel];
        opaqueDepth = opaque.x;
        coverage = opaque.y;
    }
    const float frontLimit = opaqueDepth - layer.occlusionDepthBias;
    const bool monotone = layer.keysMonotone != 0u;
    const bool hasFragments = (layer.flags & kMeshLayerHasFragments) != 0u;
    // The behind walk is needed only for 0 < cov < 1 (plan 3.1.3).
    const bool behindNeeded = coverage > 0.0f && coverage < 1.0f;

    LayerSums frontSums = zeroLayerSums();
    LayerSums behindSums = zeroLayerSums();
    float transmittance = 1.0f;       // T
    float behindTransmittance = 1.0f; // Tb
    bool frontDone = !inside;
    bool behindDone = !inside || !behindNeeded;
    bool reportedDone = false;

    if (linearThread == 0)
    {
        doneCount = 0;
        tileHasCoverage = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // Group-uniform: any covered or finite-dO pixel in the tile. If none, every entry is front and
    // the tile takes the legacy-shaped loop below.
    if (coverage > 0.0f || opaqueDepth < kInfiniteDepth)
    {
        InterlockedOr(tileHasCoverage, 1u);
    }

    if (frontDone && behindDone)
    {
        InterlockedAdd(doneCount, 1);
        reportedDone = true;
    }

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        if (linearThread < batchSize)
        {
            const uint value = sortedValues[batchStart + linearThread];
            if ((value & kMeshFragmentValueBit) != 0u)
            {
                const uint index = value & kMeshFragmentIndexMask;
                const MeshFragmentGpu f = fragments[index];
                const MeshLitExtraGpu e = litExtra[index];
                const uint fx = f.pixel % camera.imageWidth;
                const uint fy = f.pixel / camera.imageWidth;
                batchPixel[linearThread] = (fy & (SABERCAT_TILE_SIZE - 1)) * SABERCAT_TILE_SIZE
                                           + (fx & (SABERCAT_TILE_SIZE - 1));
                batchAlpha[linearThread] = meshFragmentAlpha(f);
                batchDepth[linearThread] = f.depth;
                batchNormalMetal[linearThread] = float4(meshLitDecodeNormal(e.normalOct),
                                                        meshLitFragmentMetallic(e));
                batchBaseRough[linearThread] = float4(meshLitFragmentBase(e),
                                                      meshLitFragmentRoughness(e));
                batchAmbient[linearThread] = 1.0f;
                batchEmission[linearThread] = meshLitFragmentEmission(e);
            }
            else
            {
                const ProjectedGaussian g = projected[value];
                const Surfel s = surfels[value];
                batchPixel[linearThread] = kMeshSplatEntry;
                batchCenter[linearThread] = g.center;
                batchConic[linearThread] = g.conic;
                batchAlpha[linearThread] = g.alpha;
                batchDepth[linearThread] = g.depth;
                batchNormalMetal[linearThread] = s.normalMetallic;
                batchBaseRough[linearThread] = s.baseColorRoughness;
                batchAmbient[linearThread] = s.ambient.x;
                batchEmission[linearThread] = float3(0.0f, 0.0f, 0.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (!(frontDone && behindDone))
        {
            if (tileHasCoverage == 0u && !hasFragments)
            {
                // Fast path (no covered pixel in the tile, no fragments): every entry is front, and
                // the loop is gbuffer_rasterize's, operation for operation.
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

                    const float w = transmittance * alpha;
                    addEntry(frontSums, w, batchNormalMetal[i], batchBaseRough[i], batchAmbient[i],
                             batchEmission[i], batchDepth[i]);
                    transmittance *= (1.0f - alpha);

                    if (transmittance < 1e-4f)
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
                    // Monotone lists: the first behind entry ends the front walk.
                    const bool front = batchDepth[i] < frontLimit;
                    if (monotone && !front)
                    {
                        frontDone = true;
                    }
                    if (frontDone && behindDone)
                    {
                        break;
                    }

                    float alpha = 0.0f;
                    const uint entryPixel = batchPixel[i];
                    if (entryPixel == kMeshSplatEntry)
                    {
                        float gaussian = 0.0f;
                        bool clamped = false;
                        if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                           alpha, gaussian, clamped))
                        {
                            continue;
                        }
                    }
                    else
                    {
                        // A fragment is one pixel's contributor and is skipped below 1/255, as a splat is.
                        if (entryPixel != linearThread)
                        {
                            continue;
                        }
                        alpha = batchAlpha[i];
                        if (!(alpha >= 1.0f / 255.0f))
                        {
                            continue;
                        }
                    }

                    if (front)
                    {
                        if (!frontDone)
                        {
                            const float w = transmittance * alpha;
                            addEntry(frontSums, w, batchNormalMetal[i], batchBaseRough[i], batchAmbient[i],
                                     batchEmission[i], batchDepth[i]);
                            transmittance *= (1.0f - alpha);

                            if (transmittance < 1e-4f)
                            {
                                frontDone = true;
                            }
                        }
                    }
                    else if (!behindDone)
                    {
                        const float wb = behindTransmittance * alpha;
                        addEntry(behindSums, wb, batchNormalMetal[i], batchBaseRough[i], batchAmbient[i],
                                 batchEmission[i], batchDepth[i]);
                        behindTransmittance *= (1.0f - alpha);

                        if (behindTransmittance < 1e-4f)
                        {
                            behindDone = true;
                        }
                    }

                    if (frontDone && behindDone)
                    {
                        break;
                    }
                }
            }

            if (frontDone && behindDone && !reportedDone)
            {
                InterlockedAdd(doneCount, 1);
                reportedDone = true;
            }
        }

        // Every thread reaches this barrier before the next batch overwrites shared memory.
        GroupMemoryBarrierWithGroupSync();
        if (doneCount == SABERCAT_TILE_THREADS)
        {
            break;
        }
    }

    if (inside)
    {
        // covA = aS (plan 3.1.3). With cov = 0 the behind term is not added, so covA = 1 - T exactly.
        float covA = 1.0f - transmittance;
        LayerSums sums = frontSums;
        if (behindNeeded)
        {
            covA += transmittance * (1.0f - coverage) * (1.0f - behindTransmittance);
            sums = addScaled(frontSums, transmittance * (1.0f - coverage), behindSums);
        }

        const uint p = pixel.y * camera.imageWidth + pixel.x;
        gNormalDepth[p] = float4(sums.normal, sums.depth);
        gBaseRoughness[p] = float4(sums.base, sums.roughness);
        gMetalAmbientCoverage[p] = float4(sums.metallic, sums.ambient, covA, 0.0f);
        gEmissionA[p] = float4(sums.emission, 0.0f);
        transmittanceImage[pixel] = transmittance;
    }
}
