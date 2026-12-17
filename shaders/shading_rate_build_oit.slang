// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The shading-rate image of a WeightedOIT adaptive frame (plan 6 step 5, 3.11.4, 8.10 P8). It is
// shading_rate_build for the OIT composite (mesh_composite_oit): the opaque color T0 enters that
// composite as Tf * R * Tm * cov * T0, so the weight of a texel is w = max over its pixels of
//   Tf * R * Tm * cov
// with Tf = out0.a (front transmittance), Tm = out1.a (middle transmittance), R the resolved revealage
// and cov the opaque coverage (opaqueDC.y). R is 1 where the composite has no OIT fragment, which it
// decides by accum.a > 1e-6 exactly as mesh_composite_oit does, and a non-finite revealage counts as 1
// (the larger weight, so the finer rate). Without splats (useTransmittance 0) the composite reads no
// segment, so Tf = Tm = 1. The rate classes and the attachment encoding are shading_rate_build's:
//   w > tau           1x1
//   tau/4 < w <= tau  2x2
//   w <= tau/4        4x4 when supports4x4, otherwise 2x2
// A texel where the prepass kept a MASK fragment (its red channel, mesh_prepass.slang) is 1x1 whatever its
// weight, as in shading_rate_build.
// counts[0..2] count the texels of each rate, one atomic add per texel. Texels at the image edge clip
// their pixel range to the image.
//
// Bindings (set 0; the host numbers are mesh_gpu::kMeshRateOit* in src/renderer/mesh_gpu_layout.h):
//   0  storage image RGBA32F  out0 (GENERAL, read only here)
//   1  storage image RGBA32F  out1 (GENERAL, read only here)
//   2  sampled image RGBA16F  accumulation (SHADER_READ_ONLY, read only here)
//   3  sampled image R16F     revealage (SHADER_READ_ONLY, read only here)
//   4  storage image RG32F    MeshOpaqueDC (GENERAL, read only here)
//   5  storage image R8_UINT  rate image (GENERAL, written)
//   6  storage buffer         uint counts[3]
//   7  sampled image RGBA     the prepass color (SHADER_READ_ONLY, read only here): red = MASK fraction
// The push constant is shading_rate_build's ShadingRatePush (32 B), with useTransmittance meaning
// "the segment images hold this frame's data".

struct ShadingRatePush
{
    uint width;            // 0: image size in pixels
    uint height;           // 4
    uint texelWidth;       // 8: device shading-rate attachment texel size
    uint texelHeight;      // 12
    float tau;             // 16: the threshold, (0, 1]
    uint supports4x4;      // 20: 0 or 1
    uint useTransmittance; // 24: 0 or 1; 0 means Tf = Tm = 1 (no splat stop)
    uint useMask;          // 28: 0 or 1; 1 when the scene has a MASK material (the prepass red channel is read)
};

[[vk::binding(0, 0)]]
[[vk::image_format("rgba32f")]]
RWTexture2D<float4> frontSegment;

[[vk::binding(1, 0)]]
[[vk::image_format("rgba32f")]]
RWTexture2D<float4> middleSegment;

[[vk::binding(2, 0)]]
Texture2D<float4> accumulation;

[[vk::binding(3, 0)]]
Texture2D<float> revealage;

[[vk::binding(4, 0)]]
RWTexture2D<float2> opaqueDC;

// The format is the attachment's VK_FORMAT_R8_UINT (SPIR-V r8ui), not the R32_UINT of a plain uint image.
[[vk::binding(5, 0)]]
[[vk::image_format("r8ui")]]
RWTexture2D<uint> rateImage;

[[vk::binding(6, 0)]]
RWStructuredBuffer<uint> counts;

[[vk::binding(7, 0)]]
Texture2D<float4> prepassColor;

[vk::push_constant]
ConstantBuffer<ShadingRatePush> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint texelsX = (push.width + push.texelWidth - 1u) / push.texelWidth;
    const uint texelsY = (push.height + push.texelHeight - 1u) / push.texelHeight;
    if (id.x >= texelsX || id.y >= texelsY)
    {
        return;
    }

    const uint x0 = id.x * push.texelWidth;
    const uint y0 = id.y * push.texelHeight;
    const uint x1 = min(x0 + push.texelWidth, push.width);
    const uint y1 = min(y0 + push.texelHeight, push.height);

    float w = 0.0;
    for (uint y = y0; y < y1; ++y)
    {
        for (uint x = x0; x < x1; ++x)
        {
            const int2 p = int2(int(x), int(y));
            const float cov = opaqueDC[p].y;
            float tf = 1.0;
            float tm = 1.0;
            if (push.useTransmittance != 0u)
            {
                tf = frontSegment[p].a;
                tm = middleSegment[p].a;
            }
            // The composite's revealage rule (mesh_composite_oit.slang): no OIT fragment means R = 1.
            float r = 1.0;
            if (accumulation.Load(int3(p, 0)).a > 1e-6)
            {
                const float rev = revealage.Load(int3(p, 0));
                r = isfinite(rev) ? saturate(rev) : 1.0;
            }
            w = max(w, tf * r * tm * cov);
        }
    }

    // The MASK test runs only in a scene with a MASK material (a second pass over the texel).
    bool masked = false;
    if (push.useMask != 0u)
    {
        for (uint y = y0; y < y1; ++y)
        {
            for (uint x = x0; x < x1; ++x)
            {
                masked = masked || prepassColor.Load(int3(int2(int(x), int(y)), 0)).r > 0.0;
            }
        }
    }

    // Exactly one class per texel, the comparisons of shading_rate_build in the same order. A kept MASK
    // fragment makes the texel 1x1.
    uint value;
    uint cls;
    if (masked || w > push.tau)
    {
        value = 0u;
        cls = 0u;
    }
    else if (w > push.tau * 0.25)
    {
        value = 5u; // 2x2: log2(2) << 2 | log2(2)
        cls = 1u;
    }
    else if (push.supports4x4 != 0u)
    {
        value = 10u; // 4x4: log2(4) << 2 | log2(4)
        cls = 2u;
    }
    else
    {
        value = 5u;
        cls = 1u;
    }

    rateImage[int2(int(id.x), int(id.y))] = value;
    InterlockedAdd(counts[cls], 1u);
}
