// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Final composite of the mesh path (plan 3.1.3, the last step). The splat
// result S sits in outputImage (written by tile_rasterize_mesh, or never
// written when there are no splats), and this pass adds the opaque layer behind
// it:
//   out.rgb = S.rgb + Tf * T0.rgb
//   out.a   = S.a   + Tf * T0.a
// T0 is premultiplied by coverage. When hasSplats == 0 there is no splat
// result, so S = 0 and Tf = 1 (Tf is not read).
//
// The result is written to both outputImage and outputBuffer, at the same
// pixel. outputImage is what present() blits and what the debug views read
// (Final and Alpha). outputBuffer is what readImage() and imageView() expose,
// for both modes. Host decision (P4): the storage image is binding 3, in
// GENERAL layout, and this pass reads S from it.

#include "mesh_common.slangh"

[[vk::binding(SABERCAT_MESH_COMPOSITE_COLOR_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> opaqueColor;

[[vk::binding(SABERCAT_MESH_COMPOSITE_TRANSMITTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float> transmittance;

[[vk::binding(SABERCAT_MESH_COMPOSITE_OUTPUT_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> outputBuffer;

[[vk::binding(SABERCAT_MESH_COMPOSITE_IMAGE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outputImage;

[vk::push_constant]
ConstantBuffer<MeshCompositePush> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
    {
        return;
    }

    uint pixel = id.y * push.width + id.x;
    int3 p = int3(int2(id.xy), 0);

    float4 t0 = opaqueColor.Load(p);

    float tf = 1.0;
    float4 s = float4(0.0);
    if (push.hasSplats != 0u)
    {
        tf = transmittance.Load(p);
        s = outputImage[id.xy];
    }

    const float4 result = float4(s.rgb + tf * t0.rgb, s.a + tf * t0.a);
    outputImage[id.xy] = result;
    outputBuffer[pixel] = result;
}
