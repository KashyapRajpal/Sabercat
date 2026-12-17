// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Baked visibility as a shadow source with a triangle layer (plan 3.3, 8.9 P7). The mesh counterpart
// of visibility_splat.slang for layer A: the same splat walk, SH evaluation and coverage normalization,
// with two changes that follow tile_rasterize_mesh's classification.
//
//  1. Fragment entries are skipped. A tile entry with bit 31 set (kMeshFragmentValueBit) is a
//     transparent fragment, which is not in `projected`, so it never reaches the walk.
//  2. Front rule. An entry is front when its depth is below dO - occlusionDepthBias, where dO is the
//     opaque layer's depth at the pixel (opaqueDC.x, +inf where nothing is covered). Behind entries do
//     not contribute, so at an edge pixel a splat behind the opaque surface does not darken it. Where
//     nothing is covered (dO = +inf) every entry is front, and the result is visibility_splat's.
// The coverage normalization is over the front entries only.
//
// Descriptor binding table (set 0). Layers of lights outside `lightMask` are left untouched (cleared to 1).
//   0  storage buffer ProjectedGaussian[]   projected
//   1  storage buffer uint[]                sortedValues (tile lists, fragment entries included)
//   2  storage buffer uint2[]               tileRanges
//   3  storage buffer float4[]              means
//   4  storage buffer float[]               visibilitySH (SABERCAT_VISIBILITY_COEFFS per Gaussian)
//   5  storage buffer SplatLight[]          lights
//   6  storage buffer SplatParams[1]        paramsBuffer
//   7  storage buffer RW                    visibility  float [light][pixel]
//   8  storage image RG32F                  opaqueDC    read with [], GENERAL
//   9  uniform buffer                       MeshLayerParams (mesh_common.slangh, 16 B)
//   push constant  CameraUniforms, 128 B (the receiver camera, as visibility_splat)
//
// Dispatch: one thread per pixel, SABERCAT_TILE_SIZE^2 groups, as tile_rasterize_mesh.

#include "forward_common.slangh"
#include "mesh_common.slangh"
#include "relight_common.slangh"

// One light, as light_visibility.slangh's TraceLight (only positionType and direction are read here).
struct SplatLight
{
    float4 positionType;
    float4 direction;
    float4 axisX;
    float4 axisY;
    float4 sizeLength;
};

struct SplatParams
{
    uint lightMask; // bit l: light l casts shadows (l < SABERCAT_MAX_LIGHTS)
    uint lightCount;
    uint pad0;
    uint pad1;
};

[[vk::binding(0, 0)]] StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, 0)]] StructuredBuffer<uint> sortedValues;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> tileRanges;
[[vk::binding(3, 0)]] StructuredBuffer<float4> means;
[[vk::binding(4, 0)]] StructuredBuffer<float> visibilitySH;
[[vk::binding(5, 0)]] StructuredBuffer<SplatLight> lights;
[[vk::binding(6, 0)]] StructuredBuffer<SplatParams> paramsBuffer;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(8, 0)]] RWTexture2D<float2> opaqueDC;
[[vk::binding(9, 0)]] ConstantBuffer<MeshLayerParams> layerParams;

// Hanning sigma-factors per band, as visibility_splat.slang.
static const float kVisibilityWindow[4] = { 1.0f, 0.853553391f, 0.5f, 0.146446609f };

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
groupshared uint batchIsFragment[SABERCAT_TILE_THREADS];
groupshared float batchVisibility[SABERCAT_MAX_LIGHTS][SABERCAT_TILE_THREADS];
groupshared uint doneCount;

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const SplatParams params = paramsBuffer[0];
    const uint tileId = groupId.y * camera.tilesX + groupId.x;
    const uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                              groupId.y * SABERCAT_TILE_SIZE + localId.y);
    const float2 pixelPosition = float2(pixel);
    const bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    const uint2 range = tileRanges[tileId];
    const uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    // The front limit of this pixel: an entry is front when depth < dO - bias. dO = +inf where
    // nothing is covered, so every entry is front there.
    float frontLimit = 0.0f;
    if (inside)
    {
        const float dO = opaqueDC[pixel].x;
        frontLimit = dO - layerParams.occlusionDepthBias;
    }

    float sums[SABERCAT_MAX_LIGHTS];
    for (uint l = 0; l < SABERCAT_MAX_LIGHTS; ++l)
    {
        sums[l] = 0.0f;
    }
    float transmittance = 1.0f;
    bool done = !inside;
    bool reportedDone = false;

    if (linearThread == 0)
    {
        doneCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    if (done)
    {
        InterlockedAdd(doneCount, 1);
        reportedDone = true;
    }

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        const uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        if (linearThread < batchSize)
        {
            const uint value = sortedValues[batchStart + linearThread];
            if ((value & kMeshFragmentValueBit) != 0u)
            {
                // A transparent fragment: not a Gaussian, never splatted here.
                batchIsFragment[linearThread] = 1u;
                batchAlpha[linearThread] = 0.0f;
                batchDepth[linearThread] = 0.0f;
                batchCenter[linearThread] = float2(0.0f, 0.0f);
                batchConic[linearThread] = float3(0.0f, 0.0f, 0.0f);
                for (uint l = 0; l < params.lightCount; ++l)
                {
                    batchVisibility[l][linearThread] = 0.0f;
                }
            }
            else
            {
                batchIsFragment[linearThread] = 0u;
                const uint index = value;
                const ProjectedGaussian g = projected[index];
                batchCenter[linearThread] = g.center;
                batchConic[linearThread] = g.conic;
                batchAlpha[linearThread] = g.alpha;
                batchDepth[linearThread] = g.depth;

                const float3 mean = means[index].xyz;
                const uint base = index * SABERCAT_VISIBILITY_COEFFS;
                for (uint l = 0; l < params.lightCount; ++l)
                {
                    float v = 1.0f;
                    if (((params.lightMask >> l) & 1u) != 0u)
                    {
                        const SplatLight light = lights[l];
                        float3 w = uint(light.positionType.w + 0.5f) == 0u
                                       ? -light.direction.xyz
                                       : light.positionType.xyz - mean;
                        const float wLen = length(w);
                        w = wLen > 1e-12f ? w / wLen : float3(0.0f, 1.0f, 0.0f);
                        float b[16];
                        shBasis16(w, b);
                        float sum = 0.0f;
                        for (uint k = 0; k < SABERCAT_VISIBILITY_COEFFS; ++k)
                        {
                            const uint band = k == 0u ? 0u : (k < 4u ? 1u : (k < 9u ? 2u : 3u));
                            sum += kVisibilityWindow[band] * visibilitySH[base + k] * b[k];
                        }
                        v = saturate(sum);
                    }
                    batchVisibility[l][linearThread] = v;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (!done)
        {
            for (uint i = 0; i < batchSize; ++i)
            {
                if (batchIsFragment[i] != 0u)
                {
                    continue;
                }
                // Behind entries (depth >= dO - bias) do not contribute.
                if (!(batchDepth[i] < frontLimit))
                {
                    continue;
                }
                float alpha = 0.0f;
                float gaussian = 0.0f;
                bool clamped = false;
                if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                   alpha, gaussian, clamped))
                {
                    continue;
                }

                const float w = transmittance * alpha;
                for (uint l = 0; l < params.lightCount; ++l)
                {
                    sums[l] += w * batchVisibility[l][i];
                }
                transmittance *= (1.0f - alpha);

                if (transmittance < 1e-4f)
                {
                    done = true;
                    break;
                }
            }

            if (done && !reportedDone)
            {
                InterlockedAdd(doneCount, 1);
                reportedDone = true;
            }
        }

        GroupMemoryBarrierWithGroupSync();
        if (doneCount == SABERCAT_TILE_THREADS)
        {
            break;
        }
    }

    if (inside)
    {
        const uint p = pixel.y * camera.imageWidth + pixel.x;
        const uint layerSize = camera.imageWidth * camera.imageHeight;
        const float coverage = 1.0f - transmittance;
        for (uint l = 0; l < params.lightCount; ++l)
        {
            if (((params.lightMask >> l) & 1u) != 0u)
            {
                visibility[l * layerSize + p] = coverage > 1e-6f ? sums[l] / coverage : 1.0f;
            }
        }
    }
}
