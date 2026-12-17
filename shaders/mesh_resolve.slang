// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Resolves the opaque layer into MeshOpaqueDC (plan 3.0 step 2, plan 5). One kernel
// for every sample count: there is no multisampled image in this shader, because
// the opaque pass resolves the depth itself (depth MAX, the nearest covered sample
// in reversed-Z) and the color with AVERAGE. The 1x and MSAA paths differ only in
// where coverage comes from. Output convention and bindings are in mesh_common.slangh.

#include "mesh_common.slangh"

// The opaque depth at 1x, MAX-resolved from the samples when MSAA is on.
[[vk::binding(SABERCAT_MESH_RESOLVE_DEPTH_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float> depthImage;

// The resolved T0. Its alpha is the AVERAGE of the sample alphas, and the fragment
// writes alpha 1, so the alpha is exactly covered samples / N (exact in fp16 for N <= 8).
[[vk::binding(SABERCAT_MESH_RESOLVE_COLOR_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> colorImage;

[[vk::binding(SABERCAT_MESH_RESOLVE_OPAQUE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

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

    int3 p = int3(int2(id.xy), 0);
    // Reversed-Z: the clear value 0 is uncovered, and every covered depth is above
    // 0, so z > 0 is "covered". The MAX resolve keeps the nearest covered sample.
    const float z = depthImage.Load(p);

    float2 result;
    if (z > 0.0)
    {
        // With one sample, a covered pixel is fully covered. Otherwise the resolved
        // alpha is the covered fraction.
        const float coverage = push.sampleCount <= 1u ? 1.0 : colorImage.Load(p).a;
        // dO = n / z_ndc, the linear view depth (plan 3.1.1).
        result = float2(push.nearDepth / z, coverage);
    }
    else
    {
        result = float2(asfloat(0x7F800000u), 0.0); // +inf, no coverage
    }
    opaqueDC[int2(id.xy)] = result;
}
