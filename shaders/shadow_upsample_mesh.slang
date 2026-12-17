// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Fills a full-resolution visibility layer from the downsampled receivers of shadow_rt_mesh.slang
// (plan 3.3, 8.9 P7). The mesh counterpart of shadow_upsample.slang: the same bilinear and
// joint-bilateral blend, with the edge-aware planes of the selected receiver layer.
//
//   layer 0 (A)  the planes of shadow_upsample.slang: gNormalDepth (normal, depth * coverage) and
//                gMetalAmbientCoverage.z (coverage). Depth is normalDepth.w / coverage.
//   layer 1 (B)  opaqueDC (x = dO, y = cov) for the depth and coverage, and layerB0.xyz for the normal.
//                Depth is dO. Uncovered pixels (cov <= 1e-6) read 1.
//
// The blend and its rules are unchanged: a traced pixel keeps its value exactly, and when every
// neighbor is rejected the most similar one is used.
//
// Descriptor binding table (set 0):
//   0  storage buffer float4     gNormalDepth[]          layer 0
//   1  storage buffer float4     gMetalAmbientCoverage[] layer 0
//   2  storage buffer float      lowRes[]                read, [light][lw x lh]
//   3  storage buffer RW         visibility              float [light][pixel]
//   4  storage image RG32F       opaqueDC                layer 1 (read with [], GENERAL)
//   5  storage image RGBA32F     layer B0                layer 1 (read with [], GENERAL)
//   push constant  MeshUpsamplePush, 20 B

#include "config.slangh"

struct MeshUpsamplePush
{
    uint width;      // 0
    uint height;     // 4
    uint lightLayer; // 8: visibility layer of the light
    uint downsample; // 12: s, as shadow_rt_mesh
    uint layer;      // 16: receiver layer, 0 = A, 1 = B
};

[[vk::binding(0, 0)]] StructuredBuffer<float4> gNormalDepth;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gMetalAmbientCoverage;
[[vk::binding(2, 0)]] StructuredBuffer<float> lowRes;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(4, 0)]] RWTexture2D<float2> opaqueDC;
[[vk::binding(5, 0)]] RWTexture2D<float4> layerB0;

[vk::push_constant]
ConstantBuffer<MeshUpsamplePush> params;

// Unit normal and depth of pixel (x, y) of the selected receiver layer; false where it is uncovered.
bool receiverAt(uint x, uint y, out float3 n, out float depth)
{
    const uint p = y * params.width + x;
    if (params.layer == 0u)
    {
        const float coverage = gMetalAmbientCoverage[p].z;
        const float4 nd = gNormalDepth[p];
        const float len = length(nd.xyz);
        n = len > 1e-8f ? nd.xyz / len : float3(0.0f, 0.0f, 0.0f);
        depth = coverage > 1e-6f ? nd.w / coverage : 0.0f;
        return coverage > 1e-6f;
    }
    const float2 dc = opaqueDC[int2(x, y)];
    const float4 b0 = layerB0[int2(x, y)];
    const float len = length(b0.xyz);
    n = len > 1e-8f ? b0.xyz / len : float3(0.0f, 0.0f, 0.0f);
    depth = dc.x;
    return dc.y > 1e-6f && isfinite(dc.x);
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.width || id.y >= params.height)
    {
        return;
    }
    const uint s = params.downsample;
    const uint lw = (params.width + s - 1u) / s;
    const uint lh = (params.height + s - 1u) / s;
    const uint pixel = id.y * params.width + id.x;
    const uint dst = params.lightLayer * params.width * params.height + pixel;

    float3 n;
    float depth;
    if (!receiverAt(id.x, id.y, n, depth))
    {
        visibility[dst] = 1.0f;
        return;
    }

    const uint lx0 = id.x / s;
    const uint ly0 = id.y / s;
    if (id.x == lx0 * s && id.y == ly0 * s)
    {
        visibility[dst] = lowRes[params.lightLayer * lw * lh + ly0 * lw + lx0]; // a traced pixel: exact
        return;
    }
    const float fx = float(id.x - lx0 * s) / float(s);
    const float fy = float(id.y - ly0 * s) / float(s);
    float sum = 0.0f;
    float weight = 0.0f;
    float bestSimilarity = -1.0f;
    float bestValue = 1.0f;
    for (uint k = 0; k < 4u; ++k)
    {
        const uint dx = k & 1u;
        const uint dy = k >> 1u;
        const uint lx = min(lx0 + dx, lw - 1u);
        const uint ly = min(ly0 + dy, lh - 1u);
        const float bilinear = (dx == 0u ? 1.0f - fx : fx) * (dy == 0u ? 1.0f - fy : fy);
        const uint qx = min(lx * s, params.width - 1u);
        const uint qy = min(ly * s, params.height - 1u);
        float3 nq;
        float dq;
        if (!receiverAt(qx, qy, nq, dq))
        {
            continue;
        }
        const float depthTerm = exp(-abs(dq - depth) / max(0.05f * depth, 1e-6f));
        const float normalTerm = (dot(n, n) > 0.0f && dot(nq, nq) > 0.0f) ? pow(saturate(dot(n, nq)), 4.0f) : 1.0f;
        const float similarity = depthTerm * normalTerm;
        const float value = lowRes[params.lightLayer * lw * lh + ly * lw + lx];
        if (similarity > bestSimilarity)
        {
            bestSimilarity = similarity;
            bestValue = value;
        }
        const float w = bilinear * similarity;
        sum += w * value;
        weight += w;
    }
    visibility[dst] = weight > 1e-4f ? sum / weight : bestValue;
}
