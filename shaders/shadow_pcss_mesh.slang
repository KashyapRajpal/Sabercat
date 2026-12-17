// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Percentage-closer soft shadows with triangle blockers (plan 3.3, 8.9 P7). The mesh counterpart of
// shadow_pcss.slang: the same three steps (blocker search, penumbra width, PCF) on the same map
// layout, with two changes.
//
//  1. Receivers per layer (push constant `layer`, see mesh_shadow_common.slangh). Layer 0 uses the
//     G-buffer receiver. Layer 1 uses dO of opaqueDC, the camera ray, and the normal of layer B0, with
//     the normal offset max(meshShadowBias * dO, normalOffset).
//  2. The light-view map holds the merged blockers built by shadow_map_mesh.slang:
//       x = min(splat median depth, opaque triangle depth)     (1e30 where neither blocks)
//       y = 0 where an opaque or MASK-surviving triangle is in the texel, else the splat's final T
//     A triangle is a T = 0 blocker: the transmittance of the light path drops to 0 at its depth, so
//     the 0.5 crossing of the combined transmittance is the smaller of the two crossing depths.
//     Transparent (BLEND) triangles are not in the map and do not cast PCSS shadows (plan 3.3).
// The blocker search, the penumbra and the PCF read x only, as shadow_pcss does, so a triangle texel
// blocks exactly like a splat texel that is opaque at its depth.
//
// Descriptor binding table (set 0). Visibility output is [light][pixel] floats, the layer's buffer.
//   0  storage buffer float4   gNormalDepth[]              layer 0 receiver
//   1  storage buffer float4   gMetalAmbientCoverage[]     layer 0 receiver (coverage in .z)
//   2  storage buffer float2   shadowMap[]                 merged map (x depth, y T), row-major mapWidth
//   3  storage buffer          MeshShadowPcssParams[1]
//   4  storage buffer RW       visibility                  float [light][pixel]
//   5  storage image RG32F     opaqueDC                    layer 1 receiver (read with [], GENERAL)
//   6  storage image RGBA32F   layer B0                    layer 1 receiver normal (read with [], GENERAL)
//   push constant  MeshShadowLayerPush, 4 B: layer (0 = A, 1 = B)
//
// Dispatch: one thread per pixel of width x height, SABERCAT_TILE_SIZE^2 groups.

#include "mesh_shadow_common.slangh"

// Mirrors the host MeshShadowPcssParams in src/renderer/mesh_shadow_layout.h. 224 B. The fields are
// shadow_pcss.slang's ShadowParams with `layer` renamed lightLayer, and meshShadowBias appended.
struct MeshShadowPcssParams
{
    float4x4 receiverCameraToWorld; // 0
    float4x4 lightWorldToCamera;    // 64
    float4 receiverIntrinsics;      // 128: fx, fy, cx, cy
    float4 lightIntrinsics;         // 144: fx, fy, cx, cy
    uint width;                     // 160
    uint height;                    // 164
    uint mapWidth;                  // 168
    uint mapHeight;                 // 172
    uint lightLayer;                // 176: visibility layer of the light
    uint blockerSamplesPerAxis;     // 180
    uint filterSamplesPerAxis;      // 184
    uint directional;               // 188
    float lightSize;                // 192: local: emitter radius; directional: tan(angular radius)
    float depthBias;                // 196: world units
    float normalOffset;             // 200: world units
    float maxFilterTexels;          // 204
    float meshShadowBias;           // 208: layer 1 normal offset, relative to dO
    uint pad0;                      // 212
    uint pad1;                      // 216
    uint pad2;                      // 220
};

// Push constant, 4 B.
struct MeshShadowLayerPush
{
    uint layer; // 0: receiver layer A, 1: receiver layer B
};

[[vk::binding(0, 0)]] StructuredBuffer<float4> gNormalDepth;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gMetalAmbientCoverage;
[[vk::binding(2, 0)]] StructuredBuffer<float2> shadowMap;
[[vk::binding(3, 0)]] StructuredBuffer<MeshShadowPcssParams> paramsBuffer;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(5, 0)]] RWTexture2D<float2> opaqueDC;
[[vk::binding(6, 0)]] RWTexture2D<float4> layerB0;

[vk::push_constant]
ConstantBuffer<MeshShadowLayerPush> layerPush;

// Slope bias, in shadow-map texels of depth error per unit tan(theta) (shadow_pcss.slang).
static const float kSlopeBiasTexels = 8.0f;

float mapDepth(MeshShadowPcssParams p, float2 uv)
{
    int2 t = int2(round(uv));
    if (t.x < 0 || t.y < 0 || t.x >= int(p.mapWidth) || t.y >= int(p.mapHeight))
    {
        return 1e30f; // outside the light's view: unshadowed
    }
    return shadowMap[uint(t.y) * p.mapWidth + uint(t.x)].x;
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const MeshShadowPcssParams p = paramsBuffer[0];
    if (id.x >= p.width || id.y >= p.height)
    {
        return;
    }
    const uint pixelIndex = id.y * p.width + id.x;
    float result = 1.0f;

    float3 P, N;
    float depth;
    bool valid;
    if (layerPush.layer == 0u)
    {
        valid = meshShadowReceiverA(gNormalDepth[pixelIndex], gMetalAmbientCoverage[pixelIndex].z, id.x, id.y,
                                    p.receiverCameraToWorld, p.receiverIntrinsics, P, N, depth);
    }
    else
    {
        valid = meshShadowReceiverB(opaqueDC[int2(id.xy)], layerB0[int2(id.xy)], id.x, id.y,
                                    p.receiverCameraToWorld, p.receiverIntrinsics, P, N, depth);
    }

    if (valid)
    {
        P += N * meshShadowNormalOffset(layerPush.layer, depth, p.normalOffset, p.meshShadowBias);

        const float3 lp = mul(p.lightWorldToCamera, float4(P, 1.0f)).xyz;
        const float dR = -lp.z;
        if (dR > 1e-6f)
        {
            const float f = p.lightIntrinsics.x;
            const float2 uv = float2(p.lightIntrinsics.x * lp.x / dR + p.lightIntrinsics.z,
                                     p.lightIntrinsics.w - p.lightIntrinsics.y * lp.y / dR);
            // The receiver's plane as the light sees it (shadow_pcss.slang): depth changes by
            // slope.x per texel in u and slope.y per texel in v. Grazing planes are clamped.
            const float3 Nl = mul(p.lightWorldToCamera, float4(N, 0.0f)).xyz;
            float facing = dot(Nl, float3(lp.x / dR, lp.y / dR, -1.0f));
            facing = facing < 0.0f ? min(facing, -0.05f) : max(facing, 0.05f);
            const float2 slope = float2(-Nl.x * dR / (facing * f), Nl.y * dR / (facing * p.lightIntrinsics.y));

            // Depth error of the map: the splat median depth and the triangle depth both sit on the
            // surface only up to the texel's footprint (shadow_pcss.slang).
            const float cosTheta = abs(dot(Nl, normalize(lp)));
            const float tanTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f)) / max(cosTheta, 0.05f);
            const float totalBias = p.depthBias + kSlopeBiasTexels * (dR / f) * tanTheta;

            // (1) Blocker search over the merged map.
            float searchTexels = p.directional != 0u ? p.lightSize * f : p.lightSize * f / dR;
            searchTexels = clamp(searchTexels, 1.0f, p.maxFilterTexels);
            const uint nb = max(p.blockerSamplesPerAxis, 1u);
            float blockerSum = 0.0f;
            float receiverSum = 0.0f;
            uint blockers = 0;
            for (uint by = 0; by < nb; ++by)
            {
                for (uint bx = 0; bx < nb; ++bx)
                {
                    const float2 o = (float2(bx, by) + 0.5f) / float(nb) * 2.0f - 1.0f;
                    const float2 t = round(uv + o * searchTexels);
                    const float d = mapDepth(p, t);
                    const float planeDepth = dR + dot(slope, t - uv);
                    if (d < planeDepth - totalBias)
                    {
                        blockerSum += d;
                        receiverSum += planeDepth;
                        ++blockers;
                    }
                }
            }

            if (blockers > 0)
            {
                // (2) Penumbra width at the receiver, in map texels.
                const float dB = blockerSum / float(blockers);
                const float dRecv = receiverSum / float(blockers);
                const float worldWidth = p.directional != 0u ? (dRecv - dB) * p.lightSize
                                                             : p.lightSize * (dRecv - dB) / max(dB, 1e-6f);
                const float filterTexels = clamp(worldWidth * f / dR, 0.5f, p.maxFilterTexels);

                // (3) PCF over the merged map.
                const uint nf = max(p.filterSamplesPerAxis, 1u);
                uint lit = 0;
                for (uint fy = 0; fy < nf; ++fy)
                {
                    for (uint fx = 0; fx < nf; ++fx)
                    {
                        const float2 o = (float2(fx, fy) + 0.5f) / float(nf) * 2.0f - 1.0f;
                        const float2 t = round(uv + o * filterTexels);
                        lit += mapDepth(p, t) >= dR + dot(slope, t - uv) - totalBias ? 1u : 0u;
                    }
                }
                result = float(lit) / float(nf * nf);
            }
        }
    }
    visibility[p.lightLayer * p.width * p.height + pixelIndex] = result;
}
