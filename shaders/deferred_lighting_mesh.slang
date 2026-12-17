// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Deferred lighting with a triangle layer (plan 3.3). This is deferred_lighting with the two-layer
// composite. Each pixel has two surfaces:
//   layer A: the splat and fragment G-buffer (gbuffer_rasterize_mesh), normalized by covA. Its
//            receiver is the layer A depth, and its visibility is visibilityA.
//   layer B: the opaque triangle layer (mesh_resolve_lit), normalized by cov. Its receiver is the exact
//            dO, and its visibility is visibilityB. Its ambient is 1.
// The composite is, in linear light for the lit output:
//   lit = shadeA * covA + shadeB * (T * cov) + bg * (1 - covA - T * cov)
// with T = Tf, the front transmittance. shadeX = direct (through the layer's visibility) +
// environment (times ambient) + emission (unshadowed, not scaled by ambient). The result is
// sRGB encoded as in deferred_lighting, and alpha is covA + T * cov.
//
// Without triangles, cov = 0 and T * cov = 0 everywhere. The layer B term is then skipped and every
// operation is deferred_lighting's, so the result is bit-identical.
//
// Debug outputs (LightingOutput). Each one is the same two-layer composite with its per-layer value:
//   Normal, BaseColor, Roughness, Metallic, Ambient, Visibility, Depth: layer value of each layer,
//     composed as premultiplied sums with the same background rule. Depth of layer B is dO.
//   Ambient of layer B is 1.
// Emission appears only in Lit.
//
// Bindings (set 0) and the layer definitions are in shaders/mesh_lit_common.slangh. No push constant.

#include "relight_common.slangh"
#include "color_space.slangh"

[[vk::binding(0, 0)]]
StructuredBuffer<float4> gNormalDepth;
[[vk::binding(1, 0)]]
StructuredBuffer<float4> gBaseRoughness;
[[vk::binding(2, 0)]]
StructuredBuffer<float4> gMetalAmbientCoverage;
[[vk::binding(3, 0)]]
StructuredBuffer<float4> gEmissionA;

[[vk::binding(4, 0)]]
RWTexture2D<float4> layerB0;
[[vk::binding(5, 0)]]
RWTexture2D<float4> layerB1;
[[vk::binding(6, 0)]]
RWTexture2D<float4> layerB2;
[[vk::binding(7, 0)]]
RWTexture2D<float2> opaqueDC;
[[vk::binding(8, 0)]]
RWTexture2D<float> transmittanceImage;

[[vk::binding(9, 0)]]
StructuredBuffer<GpuLight> lights;
[[vk::binding(10, 0)]]
StructuredBuffer<LightingParams> paramsBuffer;
[[vk::binding(11, 0)]]
StructuredBuffer<float> visibilityA; // [light][pixel], SABERCAT_MAX_LIGHTS layers
[[vk::binding(12, 0)]]
StructuredBuffer<float> visibilityB; // [light][pixel], SABERCAT_MAX_LIGHTS layers
[[vk::binding(13, 0)]]
RWStructuredBuffer<float4> litBuffer;
[[vk::binding(14, 0)]]
RWTexture2D<float4> litImage;

static const uint kOutLit = 0u;
static const uint kOutNormal = 1u;
static const uint kOutBaseColor = 2u;
static const uint kOutRoughness = 3u;
static const uint kOutMetallic = 4u;
static const uint kOutAmbient = 5u;
static const uint kOutVisibility = 6u;
static const uint kOutDepth = 7u;

// Copied from deferred_lighting.slang, which stays unchanged.
float3 environmentSH(LightingParams p, float3 dir, bool convolve)
{
    float b[16];
    shBasis16(dir, b);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    for (uint k = 0; k < 9; ++k)
    {
        uint band = k == 0 ? 0u : (k < 4 ? 1u : 2u);
        sum += (convolve ? kCosineBand[band] : 1.0f) * p.environment[k].xyz * b[k];
    }
    return max(sum, 0.0f);
}

// The asset-space point of a pixel at a depth, from the forward camera (deferred_lighting).
float3 reconstructPosition(LightingParams p, uint2 id, float depth)
{
    float3 local = float3((float(id.x) - p.intrinsics.z) * depth / p.intrinsics.x,
                          (p.intrinsics.w - float(id.y)) * depth / p.intrinsics.y, -depth);
    return mul(p.cameraToWorld, float4(local, 1.0f)).xyz;
}

// Direct light through this layer's visibility, plus the environment scaled by ambient.
// This is deferred_lighting's per-pixel loop, operation for operation. The emission term is not
// here, because it is not scaled by ambient and is added by the caller.
float3 shadeSurface(LightingParams p, bool layerB, uint pixelIndex, uint pixelCount,
                    float3 N, float3 P, float3 V, float3 baseColor, float roughness,
                    float metallic, float ambient)
{
    float3 lit = float3(0.0f, 0.0f, 0.0f);
    for (uint li = 0; li < p.lightCount; ++li)
    {
        GpuLight light = lights[li];
        uint type = uint(light.positionType.w + 0.5f);
        float shadow = 1.0f;
        if (light.axisXShadow.w > 0.5f)
        {
            shadow = layerB ? visibilityB[li * pixelCount + pixelIndex]
                            : visibilityA[li * pixelCount + pixelIndex];
        }
        if (shadow <= 0.0f)
        {
            continue;
        }
        float3 contribution = float3(0.0f, 0.0f, 0.0f);
        if (type == 0u)
        {
            float3 L = -normalize(light.direction.xyz);
            contribution = shadeBRDF(N, V, L, baseColor, roughness, metallic)
                           * light.radiance.xyz;
        }
        else if (type == 1u)
        {
            float3 toLight = light.positionType.xyz - P;
            float d2 = max(dot(toLight, toLight), 1e-8f);
            float3 L = toLight * rsqrt(d2);
            contribution = shadeBRDF(N, V, L, baseColor, roughness, metallic)
                           * light.radiance.xyz / d2;
        }
        else
        {
            // Stratified midpoints over the rectangle; one-sided emitter of radiance Le facing
            // cross(axisX, axisY). As in deferred_lighting.
            float3 ax = light.axisXShadow.xyz;
            float3 ay = light.axisY.xyz;
            float3 emitNormal = normalize(cross(ax, ay));
            float area = 4.0f * length(ax) * length(ay);
            uint n = max(p.rectSamplesPerAxis, 1u);
            float sampleArea = area / float(n * n);
            for (uint sy = 0; sy < n; ++sy)
            {
                for (uint sx = 0; sx < n; ++sx)
                {
                    float u = (float(sx) + 0.5f) / float(n) * 2.0f - 1.0f;
                    float v = (float(sy) + 0.5f) / float(n) * 2.0f - 1.0f;
                    float3 S = light.positionType.xyz + u * ax + v * ay;
                    float3 toLight = S - P;
                    float d2 = max(dot(toLight, toLight), 1e-8f);
                    float3 L = toLight * rsqrt(d2);
                    float cosLight = dot(emitNormal, -L);
                    if (cosLight <= 0.0f)
                    {
                        continue;
                    }
                    contribution += shadeBRDF(N, V, L, baseColor, roughness, metallic)
                                    * cosLight * sampleArea / d2;
                }
            }
            contribution *= light.radiance.xyz;
        }
        lit += shadow * contribution;
    }

    if (p.hasEnvironment != 0u)
    {
        // Diffuse: E(n) = pi * sum_l w_l L_lm Y_lm(n); BRDF base/pi.
        float3 irradiance = kPi * environmentSH(p, N, true);
        float NdotV = max(dot(N, V), 1e-4f);
        float3 f0 = lerp(float3(0.04f, 0.04f, 0.04f), baseColor, metallic);
        float3 F = fresnelSchlick(NdotV, f0);
        float3 diffuse = (1.0f - F) * (1.0f - metallic) * baseColor / kPi * irradiance;
        // Rough specular approximation, as in deferred_lighting.
        float3 R = reflect(-V, N);
        float3 specular = F * environmentSH(p, R, false) * (1.0f - 0.5f * roughness);
        lit += ambient * (diffuse + specular);
    }
    return lit;
}

// One layer's value for the output. Lit: direct, environment and emission. Other outputs:
// their data, as deferred_lighting's (depth is the layer's receiver depth).
float3 layerValue(LightingParams p, bool layerB, uint pixelIndex, uint pixelCount,
                  float3 N, float3 P, float3 V, float3 baseColor, float roughness,
                  float metallic, float ambient, float depth, float3 emission)
{
    if (p.output == kOutLit)
    {
        return shadeSurface(p, layerB, pixelIndex, pixelCount, N, P, V, baseColor, roughness,
                            metallic, ambient) + emission;
    }
    if (p.output == kOutNormal)
    {
        return N * 0.5f + 0.5f;
    }
    if (p.output == kOutBaseColor)
    {
        return baseColor;
    }
    if (p.output == kOutRoughness)
    {
        return float3(roughness, roughness, roughness);
    }
    if (p.output == kOutMetallic)
    {
        return float3(metallic, metallic, metallic);
    }
    if (p.output == kOutAmbient)
    {
        return float3(ambient, ambient, ambient);
    }
    if (p.output == kOutVisibility)
    {
        const uint light = min(p.visibilityLight, SABERCAT_MAX_LIGHTS - 1u);
        const float v = layerB ? visibilityB[light * pixelCount + pixelIndex]
                               : visibilityA[light * pixelCount + pixelIndex];
        return float3(v, v, v);
    }
    const float d = depth * p.depthScale.x;
    return float3(d, d, d);
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LightingParams p = paramsBuffer[0];
    if (id.x >= p.width || id.y >= p.height)
    {
        return;
    }
    const uint pixelIndex = id.y * p.width + id.x;
    const uint pixelCount = p.width * p.height;
    const int2 pix = int2(id.xy);

    const float4 nd = gNormalDepth[pixelIndex];
    const float4 br = gBaseRoughness[pixelIndex];
    const float4 mac = gMetalAmbientCoverage[pixelIndex];
    const float4 emis = gEmissionA[pixelIndex];
    const float coverageA = mac.z;

    const float2 opaque = opaqueDC[pix];
    const float receiverB = opaque.x;                      // dO, the exact receiver of layer B
    const float weightB = transmittanceImage[pix] * opaque.y; // T * cov

    float3 valueA = float3(0.0f, 0.0f, 0.0f);
    float3 valueB = float3(0.0f, 0.0f, 0.0f);

    // Layer A: deferred_lighting's normalization and receiver rule.
    if (coverageA > 1e-6f)
    {
        const float invCoverage = 1.0f / coverageA;
        const float nLen = length(nd.xyz);
        const float3 N = nLen > 1e-8f ? nd.xyz / nLen : float3(0.0f, 0.0f, 1.0f);
        const float depth = nd.w * invCoverage;
        const float3 baseColor = saturate(br.xyz * invCoverage);
        const float roughness = saturate(br.w * invCoverage);
        const float metallic = saturate(mac.x * invCoverage);
        const float ambient = saturate(mac.y * invCoverage);
        const float3 P = reconstructPosition(p, id.xy, depth);
        const float3 V = normalize(p.cameraPosition.xyz - P);
        valueA = layerValue(p, false, pixelIndex, pixelCount, N, P, V, baseColor, roughness,
                            metallic, ambient, depth, emis.xyz * invCoverage);
    }

    // Layer B: the triangle surface, normalized in mesh_resolve_lit. Ambient is 1.
    if (weightB > 0.0f)
    {
        const float3 N = layerB0[pix].xyz;
        const float roughness = saturate(layerB0[pix].w);
        const float3 baseColor = saturate(layerB1[pix].xyz);
        const float metallic = saturate(layerB1[pix].w);
        const float3 emission = layerB2[pix].xyz;
        const float3 P = reconstructPosition(p, id.xy, receiverB);
        const float3 V = normalize(p.cameraPosition.xyz - P);
        valueB = layerValue(p, true, pixelIndex, pixelCount, N, P, V, baseColor, roughness,
                            metallic, 1.0f, receiverB, emission);
    }

    // The composite. Without layer B (weightB = 0), valueB * weightB and weightB are exact zeros, and
    // the layer A expression is written exactly as deferred_lighting's color * coverage + background *
    // (1 - coverage): the same operations in the same shape, so the compiler contracts it the same way
    // (a separate premultiplied sum rounds the layer A product and differs by one ulp). The mesh
    // composite with layer B keeps the premultiplied form.
    const float coverageTotal = coverageA + weightB;
    const float3 background = p.backgroundExposure.xyz;
    const float exposure = p.backgroundExposure.w;

    float3 composed;
    if (weightB > 0.0f)
    {
        const float3 premultiplied = valueA * coverageA + valueB * weightB;
        if (p.output == kOutLit)
        {
            float3 linearComposed = (premultiplied + srgbToLinear(background) * (1.0f - coverageTotal)) * exposure;
            composed = linearToSrgb(saturate(linearComposed));
        }
        else
        {
            composed = (premultiplied + background * (1.0f - coverageTotal)) * exposure;
        }
    }
    else if (p.output == kOutLit)
    {
        float3 linearComposed = (valueA * coverageA + srgbToLinear(background) * (1.0f - coverageA)) * exposure;
        composed = linearToSrgb(saturate(linearComposed));
    }
    else
    {
        composed = (valueA * coverageA + background * (1.0f - coverageA)) * exposure;
    }
    const float4 result = float4(composed, coverageTotal);
    litBuffer[pixelIndex] = result;
    litImage[int2(id.xy)] = result;
}
