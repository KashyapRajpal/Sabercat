// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Resolves the lit opaque layer (plan 3.3). It does what mesh_resolve does for opaqueDC
// (dO = nearDepth / zMax, cov), and also writes the layer B planes, which are the resolved
// T1, T2 and T3 divided by cov (defined in mesh_lit_common.slangh). The coverage rule is
// mesh_resolve's: one sample means cov = 1 where depth > 0, and MSAA takes the resolved T3.a.
// Built as mesh_resolve_lit.comp.spv. Bindings are in mesh_lit_common.slangh.

#include "mesh_common.slangh"

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float> depthImage;

[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> t1Image;

[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> t2Image;

[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> t3Image;

[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

[[vk::binding(5, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> layerB0;

[[vk::binding(6, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> layerB1;

[[vk::binding(7, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> layerB2;

[vk::push_constant]
ConstantBuffer<MeshResolvePush> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
    {
        return;
    }

    const int3 p = int3(int2(id.xy), 0);
    // Reversed-Z: 0 is uncovered and every covered depth is above 0. MAX keeps the nearest sample.
    const float z = depthImage.Load(p);

    float2 result = float2(asfloat(0x7F800000u), 0.0); // +inf, no coverage
    float4 b0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 b1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 b2 = float4(0.0, 0.0, 0.0, 0.0);

    if (z > 0.0)
    {
        const float coverage = push.sampleCount <= 1u ? 1.0 : t3Image.Load(p).a;
        result = float2(push.nearDepth / z, coverage);

        if (coverage > 0.0)
        {
            // The resolved values are cov times the mean over the covered samples. Dividing by
            // cov gives the per-surface values. The normal is renormalized, because the mean of
            // unit normals is shorter than unit.
            const float4 t1 = t1Image.Load(p);
            const float4 t2 = t2Image.Load(p);
            const float4 t3 = t3Image.Load(p);
            const float3 n = t1.xyz;
            const float nLen = length(n);
            const float3 unitNormal = nLen > 1e-8 ? n / nLen : float3(0.0, 0.0, 1.0);

            b0 = float4(unitNormal, t1.w / coverage);
            b1 = float4(t2.rgb / coverage, t2.a / coverage);
            b2 = float4(t3.rgb / coverage, 0.0);
        }
    }

    opaqueDC[int2(id.xy)] = result;
    layerB0[int2(id.xy)] = b0;
    layerB1[int2(id.xy)] = b1;
    layerB2[int2(id.xy)] = b2;
}
