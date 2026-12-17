// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Final composite of the WeightedOIT mesh path (plan 3.11.2 composite, 3.11.4, 3.11.5). Compute,
// 8x8. It replaces mesh_composite in WeightedOIT mode. Built as mesh_composite_oit.comp.spv. The
// bindings are in mesh_oit_common.slangh.
//
// Inputs, per pixel:
//   accum (resolved RGBA16F) and revealage (resolved R16F), from mesh_transparent_oit
//   out0 = (C_f, T_f), out1 = (M, T_m), out2 = (1 - cov) * T_b, from tile_rasterize_mesh_oit
//   T0, the resolved opaque color (premultiplied by cov, alpha = cov)
// Output, with R = revealage and O_premul = T0.rgb:
//   avg = accum.rgb / accum.a                      (the coverage-consistent weighted mean)
//   A   = avg * (1 - R)
//   rgb = C_f + T_f * (A + R * (M + T_m * O_premul))
//   a   = 1 - T_f * R * T_m * out2                 (out2 = (1 - cov) * T_b)
// Without an OIT fragment (accum.a <= 1e-6) A = 0 and R = 1, and the result is the splat layer over
// the opaque layer, as in plan 3.1.3.
//
// The zNear image is not read here. The formulas of plan 3.11.2 do not use it. It is used only by the
// rasterizer, which classifies the splats.
//
// Without splats (hasSplats = 0) tile_rasterize_mesh_oit did not run, so out0-out2 hold no data. This
// pass then uses C_f = 0, T_f = 1, M = 0, T_m = 1 and out2 = 1 - cov, with cov = T0.a.
//
// Overflow. accum is RGBA16F, which the blend does not carry past 65504: on this device an additive
// blend saturates at 65504 instead of reaching inf. So a pixel whose accum.a has reached 65504 is
// overflowed even though it is finite, and it is counted with the non-finite pixels. When accum.a or
// accum.rgb is not finite, or accum.a >= 65504, the average is the plan's clamped form,
// saturate(min(accum.rgb, 65504) / 65504). The pixel is counted in kMeshOitCounterOverflowPixels. The
// output stays finite: a non-finite revealage is replaced by 1 (no OIT), which should not happen,
// since revealage is a product of values in [0, 1].

#include "mesh_oit_common.slangh"

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_ACCUM_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> accumTex;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_REVEALAGE_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float> revealageTex;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_FRONT_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> frontTex;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_MIDDLE_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> middleTex;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_BEHIND_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float> behindTex;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_COLOR_BINDING, SABERCAT_MESH_FRAME_SET)]]
Texture2D<float4> opaqueColor;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_OUTPUT_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> outputBuffer;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_IMAGE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outputImage;

[[vk::binding(SABERCAT_MESH_OIT_COMPOSITE_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> oitCounters;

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

    const uint pixel = id.y * push.width + id.x;
    const int3 p = int3(int2(id.xy), 0);

    const float4 acc = accumTex.Load(p);
    float revealage = revealageTex.Load(p);
    const float4 t0 = opaqueColor.Load(p);

    float3 frontColor = float3(0.0f, 0.0f, 0.0f);
    float frontTransmittance = 1.0f;
    float3 middleColor = float3(0.0f, 0.0f, 0.0f);
    float middleTransmittance = 1.0f;
    // (1 - cov) * T_b. With no splats T_b = 1 and cov = T0.a.
    float behindFactor = 1.0f - t0.a;
    if (push.hasSplats != 0u)
    {
        const float4 front = frontTex.Load(p);
        const float4 middle = middleTex.Load(p);
        frontColor = front.rgb;
        frontTransmittance = front.a;
        middleColor = middle.rgb;
        middleTransmittance = middle.a;
        behindFactor = behindTex.Load(p);
    }

    // Plan 3.11.2. A is the weighted mean attenuated by the revealage.
    float3 oitColor = float3(0.0f, 0.0f, 0.0f);
    if (!(acc.a > 1e-6f))
    {
        // No OIT fragment at this pixel.
        revealage = 1.0f;
    }
    else if (!meshOitIsFinite(acc.a) || !meshOitIsFinite(acc.r) || !meshOitIsFinite(acc.g)
             || !meshOitIsFinite(acc.b) || acc.a >= kMeshOitHalfMax)
    {
        // At accum.a = 65504 the blend has saturated, so acc.rgb / acc.a is not the weighted mean.
        const float3 avg = saturate(min(acc.rgb, float3(kMeshOitHalfMax, kMeshOitHalfMax, kMeshOitHalfMax))
                                    / kMeshOitHalfMax);
        revealage = meshOitIsFinite(revealage) ? saturate(revealage) : 1.0f;
        InterlockedAdd(oitCounters[kMeshOitCounterOverflowPixels], 1u);
        oitColor = avg * (1.0f - revealage);
    }
    else
    {
        const float3 avg = saturate(acc.rgb / acc.a);
        revealage = meshOitIsFinite(revealage) ? saturate(revealage) : 1.0f;
        oitColor = avg * (1.0f - revealage);
    }

    const float3 rgb = frontColor + frontTransmittance * (oitColor + revealage * (middleColor + middleTransmittance * t0.rgb));
    const float alpha = 1.0f - frontTransmittance * revealage * middleTransmittance * behindFactor;

    const float4 result = float4(rgb, alpha);
    outputImage[id.xy] = result;
    outputBuffer[pixel] = result;
}
