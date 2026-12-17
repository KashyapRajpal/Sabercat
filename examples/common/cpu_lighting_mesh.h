// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent CPU reference for the lit hybrid path (plan 3.3, acceptance 8.9): the two-layer
// deferred lighting that deferred_lighting_mesh evaluates. It is written from the plan's
// formulas and from the CPU port of deferred_lighting.slang in examples/relight_test/main.cpp.
// That port sits in the anonymous namespace of the test file, so it cannot be included; its
// functions are transcribed here with the same float operation order, and the transcription
// is checked against hand values in the self-check. Nothing here is shared with the shaders.
//
// Per pixel p, in linear light, then the 1.1 encode (plan 3.3):
//   shadeA = sum_l BRDF(N_A, V, L_l) * radiance_l * visA_l(p)  +  environment(N_A, V) * ambientA
//   shadeB = sum_l BRDF(N_B, V, L_l) * radiance_l * visB_l(p)  +  environment(N_B, V) * 1  +
//   emission_B lit    = shadeA * covA + T * cov * shadeB + bg * (1 - covA - T * cov) rgb    =
//   linearToSrgb(clamp(lit * exposure, 0, 1)),   alpha = covA + T * cov
// Layer A is the splat planes (premultiplied, normalized by covA as the port does). Layer B
// is the resolved opaque layer at the receiver position reconstructed from dO.
//
// Numbered conventions (the plan is silent or ambiguous on these; each is the simplest choice
// that is consistent with the plan's formulas):
//   L1  covA is the layer-A plane metalAmbientCoverage.z. Plan 3.1.3 defines aS as the coverage
//       of the splat walk, and the plane already holds its premultiplied sum, so no second
//       input carries it.
//   L2  "T" in the lit formula is the front transmittance of plan 3.1.3 (the Tf that
//       mesh_composite stores), the part of the opaque layer not covered by layer A's front
//       splats. It is an explicit per-pixel input (transmittanceA); empty means 1 (no splats
//       in front). The plan does not say where layer B gets it, so the caller supplies it.
//   L3  Layer A has no emission plane in the three planes. Transparent fragments' emission is
//       accumulated as a fourth premultiplied RGB plane (emissionA, same weight w = T a as the
//       other planes) and added to the linear composite unshadowed, without covA. Splats have
//       no emission, so the plane is empty for splat-only frames.
//   L4  Layer B coverage is the resolved T3.w; T1..T3 are final values (already divided by
//       cov, plan 3.3), so the formula multiplies by cov once. dO is +inf where cov == 0.
//   L5  Layer B ambient is 1 (plan 3.3). Lit fragments in layer A also add ambient 1 to the
//       ambient plane, since triangles have no per-vertex visibility SH.
//   L6  Normals: layer A normalizes the plane direction; layer B normalizes T1.xyz, with
//       (0, 0, 1) for a zero vector. Back faces are not flipped here (the GPU flips them
//       before writing T1 and the planes).
//   L7  Rect lights use settings.rectSamples as the port does; exposure multiplies the whole
//       composite, background included, as the port does.
//   L8  The background is display-referred and decoded to linear before compositing.
//   L9  Lit fragment payloads are quantized to the 36 B record before use: half for base,
//       roughness, metallic, emission and alpha (glm-compatible round-to-nearest-even), and
//       the normal through octahedral snorm16x2 (Cigolle et al. mapping). Depth stays float,
//       as in the 16 B unlit record. quantizeLitFragment applies this.
//   L10 Layer A front/behind for opaque-relative splat and fragment entries follows plan
//       3.1.2 (front if depth < dO - bias, a tie is behind, cov == 0 makes all front). The
//       walk order itself stays with the caller, as in cpu_mesh_compositor.h.

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <sabercat/camera.h>
#include <sabercat/lighting.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace sabercat::cpu
{

// Layer A and layer B inputs. Spans index width * height entries, row-major, top row first.
// Empty optional spans mean "absent" (see L2 and L3).
struct LitMeshInputs
{
    Camera camera;             // cameraToWorld and the intrinsics
    LightingSettings settings; // output must be LightingOutput::Lit
    EnvironmentLight environment;
    std::span<const Light> lights;

    // Layer A: the three premultiplied splat planes, as Renderer::GBufferData holds them.
    // covA = metalAmbientCoverage.z (L1).
    std::span<const glm::vec4> normalDepthA;
    std::span<const glm::vec4> baseRoughnessA;
    std::span<const glm::vec4> metalAmbientCoverageA;
    std::span<const glm::vec3> emissionA;  // optional, premultiplied (L3)
    std::span<const float> transmittanceA; // optional, T of plan 3.1.3 (L2)

    // Layer B: resolved opaque layer, already divided by cov (plan 3.3).
    std::span<const glm::vec4> resolvedNormalRoughness;  // T1: normal.xyz, roughness
    std::span<const glm::vec4> resolvedBaseMetallic;     // T2: base.rgb, metallic
    std::span<const glm::vec4> resolvedEmissionCoverage; // T3: emission.rgb, cov (L4)
    std::span<const float> opaqueDepth; // dO, linear view depth; +inf where cov == 0

    // Visibility, light-major: entry l * width * height + p (as the port).
    std::span<const float> visibilityA;
    std::span<const float> visibilityB;
};

namespace detail
{

constexpr float kLitPi = 3.14159265358979f;

// IEC 61966-2-1 in double, the same functions as examples/common/color_space.h.
inline double litSrgbDecode(double c)
{
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

inline double litSrgbEncode(double l)
{
    return l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}

inline glm::vec3 litToLinear(const glm::vec3 & c)
{
    return glm::vec3(static_cast<float>(litSrgbDecode(c.x)),
                     static_cast<float>(litSrgbDecode(c.y)),
                     static_cast<float>(litSrgbDecode(c.z)));
}

inline glm::vec3 litToSrgbClamped(const glm::vec3 & l)
{
    const glm::vec3 c = glm::clamp(l, 0.0f, 1.0f);
    return glm::vec3(static_cast<float>(litSrgbEncode(c.x)),
                     static_cast<float>(litSrgbEncode(c.y)),
                     static_cast<float>(litSrgbEncode(c.z)));
}

inline glm::vec3 litFresnel(float c, glm::vec3 f0)
{
    return f0 + (1.0f - f0) * std::pow(1.0f - std::clamp(c, 0.0f, 1.0f), 5.0f);
}

// Lambert plus GGX with metallic/roughness, times N.L (the port's brdfCos).
inline glm::vec3 litBrdfCos(glm::vec3 N, glm::vec3 V, glm::vec3 L, glm::vec3 base, float rough,
                            float metal)
{
    const float NdotL = glm::dot(N, L);
    if (NdotL <= 0.0f)
    {
        return glm::vec3(0.0f);
    }
    const float NdotV = std::max(glm::dot(N, V), 1e-4f);
    const glm::vec3 H = glm::normalize(L + V);
    const float NdotH = std::clamp(glm::dot(N, H), 0.0f, 1.0f);
    const float VdotH = std::clamp(glm::dot(V, H), 0.0f, 1.0f);
    const float a = std::max(rough * rough, 1e-3f);
    const float a2 = a * a;
    const glm::vec3 f0 = glm::mix(glm::vec3(0.04f), base, metal);
    const glm::vec3 F = litFresnel(VdotH, f0);
    const float d = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    const float D = a2 / std::max(kLitPi * d * d, 1e-12f);
    const float gv = NdotL * std::sqrt(NdotV * NdotV * (1.0f - a2) + a2);
    const float gl = NdotV * std::sqrt(NdotL * NdotL * (1.0f - a2) + a2);
    const float Vis = 0.5f / std::max(gv + gl, 1e-12f);
    const glm::vec3 spec = F * D * Vis;
    const glm::vec3 diff = (1.0f - F) * (1.0f - metal) * base / kLitPi;
    return (diff + spec) * NdotL;
}

// Degree-2 environment radiance (convolve = irradiance weights) in the SH basis of shBasis16.
inline glm::vec3 litEnvSH(const EnvironmentLight & env, glm::vec3 dir, bool convolve)
{
    float b[16];
    shBasis16(dir, b);
    glm::vec3 sum(0.0f);
    for (int k = 0; k < 9; ++k)
    {
        const float w = !convolve ? 1.0f : (k == 0 ? 1.0f : (k < 4 ? 2.0f / 3.0f : 0.25f));
        sum += w * env.sh[static_cast<size_t>(k)] * env.intensity * b[k];
    }
    return glm::max(sum, glm::vec3(0.0f));
}

// Environment term with an ambient factor: ambient * (diffuse irradiance + rough specular).
inline glm::vec3 litEnvironmentTerm(const EnvironmentLight & env, glm::vec3 N, glm::vec3 V,
                                    glm::vec3 base, float rough, float metal, float ambient)
{
    const glm::vec3 irradiance = kLitPi * litEnvSH(env, N, true);
    const float NdotV = std::max(glm::dot(N, V), 1e-4f);
    const glm::vec3 f0 = glm::mix(glm::vec3(0.04f), base, metal);
    const glm::vec3 F = litFresnel(NdotV, f0);
    const glm::vec3 diffuse = (1.0f - F) * (1.0f - metal) * base / kLitPi * irradiance;
    const glm::vec3 R = glm::reflect(-V, N);
    const glm::vec3 spec = F * litEnvSH(env, R, false) * (1.0f - 0.5f * rough);
    return ambient * (diffuse + spec);
}

// Sum over lights of BRDF * radiance * visibility (no environment, no emission).
inline glm::vec3 litDirect(const LitMeshInputs & in, glm::vec3 P, glm::vec3 N, glm::vec3 V,
                           glm::vec3 base, float rough, float metal, std::span<const float> vis,
                           size_t layerSize, size_t p)
{
    glm::vec3 lit(0.0f);
    for (size_t li = 0; li < in.lights.size(); ++li)
    {
        const Light & l = in.lights[li];
        const glm::vec3 radiance = l.color * l.intensity;
        glm::vec3 c(0.0f);
        if (l.type == LightType::Directional)
        {
            c = litBrdfCos(N, V, -glm::normalize(l.direction), base, rough, metal) * radiance;
        }
        else if (l.type == LightType::Point)
        {
            const glm::vec3 to = l.position - P;
            const float d2 = std::max(glm::dot(to, to), 1e-8f);
            c = litBrdfCos(N, V, to / std::sqrt(d2), base, rough, metal) * radiance / d2;
        }
        else
        {
            const glm::vec3 ax = glm::normalize(l.axisX) * l.halfWidth;
            const glm::vec3 ay = glm::normalize(l.axisY) * l.halfHeight;
            const glm::vec3 en = glm::normalize(glm::cross(ax, ay));
            const float area = 4.0f * glm::length(ax) * glm::length(ay);
            const uint32_t n =
                std::max(1u,
                         static_cast<uint32_t>(
                             std::lround(std::sqrt(static_cast<double>(in.settings.rectSamples)))));
            const float sa = area / static_cast<float>(n * n);
            for (uint32_t sy = 0; sy < n; ++sy)
            {
                for (uint32_t sx = 0; sx < n; ++sx)
                {
                    const float a =
                        (static_cast<float>(sx) + 0.5f) / static_cast<float>(n) * 2.0f - 1.0f;
                    const float b =
                        (static_cast<float>(sy) + 0.5f) / static_cast<float>(n) * 2.0f - 1.0f;
                    const glm::vec3 S = l.position + a * ax + b * ay;
                    const glm::vec3 to = S - P;
                    const float d2 = std::max(glm::dot(to, to), 1e-8f);
                    const glm::vec3 L = to / std::sqrt(d2);
                    const float cl = glm::dot(en, -L);
                    if (cl <= 0.0f)
                    {
                        continue;
                    }
                    c += litBrdfCos(N, V, L, base, rough, metal) * cl * sa / d2;
                }
            }
            c *= radiance;
        }
        lit += c * vis[li * layerSize + p];
    }
    return lit;
}

// World position of pixel p at linear view depth `depth` (the port's reconstruction).
inline glm::vec3 litPosition(const Camera & cam, size_t p, float depth)
{
    const float u = static_cast<float>(p % cam.width), v = static_cast<float>(p / cam.width);
    const glm::vec3 local((u - cam.cx) * depth / cam.fx, (cam.cy - v) * depth / cam.fy, -depth);
    return glm::vec3(cam.cameraToWorld * glm::vec4(local, 1.0f));
}

inline void litValidate(const LitMeshInputs & in)
{
    if (!in.camera.valid())
    {
        throw std::invalid_argument("cpuDeferredLightingMesh: camera is not valid");
    }
    if (in.settings.output != LightingOutput::Lit)
    {
        throw std::invalid_argument("cpuDeferredLightingMesh: only LightingOutput::Lit is defined");
    }
    const size_t n = static_cast<size_t>(in.camera.width) * in.camera.height;
    const auto need = [n](size_t size, const char * name)
    {
        if (size != n)
        {
            throw std::invalid_argument(std::string("cpuDeferredLightingMesh: ") + name
                                        + " must hold width * height entries");
        }
    };
    need(in.normalDepthA.size(), "normalDepthA");
    need(in.baseRoughnessA.size(), "baseRoughnessA");
    need(in.metalAmbientCoverageA.size(), "metalAmbientCoverageA");
    need(in.resolvedNormalRoughness.size(), "resolvedNormalRoughness");
    need(in.resolvedBaseMetallic.size(), "resolvedBaseMetallic");
    need(in.resolvedEmissionCoverage.size(), "resolvedEmissionCoverage");
    need(in.opaqueDepth.size(), "opaqueDepth");
    if (!in.emissionA.empty())
    {
        need(in.emissionA.size(), "emissionA");
    }
    if (!in.transmittanceA.empty())
    {
        need(in.transmittanceA.size(), "transmittanceA");
    }
    const size_t visibleCount = in.lights.size() * n;
    if (in.visibilityA.size() != visibleCount || in.visibilityB.size() != visibleCount)
    {
        throw std::invalid_argument(
            "cpuDeferredLightingMesh: visibility must hold lights * width * height entries");
    }
}

} // namespace detail

// One pixel of the lit composite. Returns the display rgb (sRGB encoded) and alpha = covA + T cov.
// linearOut, when given, receives the unclamped linear composite (exposure applied), so a test can
// check the encode separately.
inline glm::vec4 cpuDeferredLightingMeshPixel(const LitMeshInputs & in, size_t p,
                                              glm::vec3 * linearOut = nullptr)
{
    // Layer A: normalized splat planes, weighted by covA (L1).
    const glm::vec4 nd = in.normalDepthA[p];
    const glm::vec4 br = in.baseRoughnessA[p];
    const glm::vec4 mac = in.metalAmbientCoverageA[p];
    const float covA = mac.z;
    const float T = in.transmittanceA.empty() ? 1.0f : in.transmittanceA[p]; // L2

    glm::vec3 linear(0.0f);
    if (covA > 1e-6f)
    {
        const float inv = 1.0f / covA;
        const float nLen = glm::length(glm::vec3(nd));
        const glm::vec3 N = nLen > 1e-8f ? glm::vec3(nd) / nLen : glm::vec3(0.0f, 0.0f, 1.0f);
        const float depth = nd.w * inv;
        const glm::vec3 base = glm::clamp(glm::vec3(br) * inv, 0.0f, 1.0f);
        const float rough = std::clamp(br.w * inv, 0.0f, 1.0f);
        const float metal = std::clamp(mac.x * inv, 0.0f, 1.0f);
        const float ambient = std::clamp(mac.y * inv, 0.0f, 1.0f);
        const glm::vec3 P = detail::litPosition(in.camera, p, depth);
        const glm::vec3 V = glm::normalize(glm::vec3(in.camera.cameraToWorld[3]) - P);
        const size_t layerSize = static_cast<size_t>(in.camera.width) * in.camera.height;
        glm::vec3 shadeA =
            detail::litDirect(in, P, N, V, base, rough, metal, in.visibilityA, layerSize, p);
        shadeA += detail::litEnvironmentTerm(in.environment, N, V, base, rough, metal, ambient);
        linear += shadeA * covA;
    }

    // Emission of transparent fragments: premultiplied, unshadowed, not scaled by covA (L3).
    if (!in.emissionA.empty())
    {
        linear += in.emissionA[p];
    }

    // Layer B: resolved opaque layer at dO, normalized values, weighted by T cov (L4, L5).
    const glm::vec4 t1 = in.resolvedNormalRoughness[p];
    const glm::vec4 t2 = in.resolvedBaseMetallic[p];
    const glm::vec4 t3 = in.resolvedEmissionCoverage[p];
    const float cov = t3.w;
    if (cov > 1e-6f)
    {
        const float dO = in.opaqueDepth[p];
        const float nLen = glm::length(glm::vec3(t1));
        const glm::vec3 N = nLen > 1e-8f ? glm::vec3(t1) / nLen : glm::vec3(0.0f, 0.0f, 1.0f); // L6
        const glm::vec3 base = glm::clamp(glm::vec3(t2), 0.0f, 1.0f);
        const float rough = std::clamp(t1.w, 0.0f, 1.0f);
        const float metal = std::clamp(t2.w, 0.0f, 1.0f);
        const glm::vec3 P = detail::litPosition(in.camera, p, dO);
        const glm::vec3 V = glm::normalize(glm::vec3(in.camera.cameraToWorld[3]) - P);
        const size_t layerSize = static_cast<size_t>(in.camera.width) * in.camera.height;
        glm::vec3 shadeB =
            detail::litDirect(in, P, N, V, base, rough, metal, in.visibilityB, layerSize, p);
        shadeB += detail::litEnvironmentTerm(in.environment, N, V, base, rough, metal, 1.0f); // L5
        shadeB += glm::vec3(t3); // emission, unshadowed
        linear += T * cov * shadeB;
    }

    // Background weight is 1 - covA - T cov; the background is decoded first (L8). Exposure
    // multiplies the whole composite (L7).
    const float layerBWeight = T * cov;
    const glm::vec3 bg = detail::litToLinear(in.settings.background);
    linear += bg * (1.0f - covA - layerBWeight);
    linear *= in.settings.exposure;

    if (linearOut != nullptr)
    {
        *linearOut = linear;
    }
    return glm::vec4(detail::litToSrgbClamped(linear), covA + layerBWeight);
}

// The whole image, row-major, width * height entries. Validates the spans first.
inline std::vector<glm::vec4> cpuDeferredLightingMesh(const LitMeshInputs & in)
{
    detail::litValidate(in);
    const size_t n = static_cast<size_t>(in.camera.width) * in.camera.height;
    std::vector<glm::vec4> out(n);
    for (size_t p = 0; p < n; ++p)
    {
        out[p] = cpuDeferredLightingMeshPixel(in, p);
    }
    return out;
}

// --- Lit transparent fragments (plan 3.2 record, plan 3.3 layer A) ---

// Decoded lit payload of one transparent fragment. The unlit 16 B record's depth and alpha
// are kept; the lit fields follow the 36 B record (L9).
struct LitFragment
{
    glm::vec3 normal{0.0f, 0.0f, 1.0f};
    glm::vec3 base{1.0f};
    glm::vec3 emission{0.0f};
    float depth = 0.0f; // linear view depth d (the unlit record's depth)
    float roughness = 1.0f;
    float metallic = 0.0f;
    float alpha = 1.0f; // fragment alpha a (the unlit record's colorBA.a)
};

// Octahedral snorm16x2 (Cigolle et al. 2014), the record's normalOct field (L9).
inline std::array<int16_t, 2> encodeNormalOctSnorm16(glm::vec3 n)
{
    const float l1 = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z);
    n = l1 > 0.0f ? n / l1 : glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec2 e(n.x, n.y);
    if (n.z < 0.0f)
    {
        const glm::vec2 signs(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
        e = (1.0f - glm::abs(glm::vec2(n.y, n.x))) * signs;
    }
    e = glm::clamp(e, -1.0f, 1.0f);
    return {static_cast<int16_t>(std::lround(e.x * 32767.0f)),
            static_cast<int16_t>(std::lround(e.y * 32767.0f))};
}

inline glm::vec3 decodeNormalOctSnorm16(const std::array<int16_t, 2> & q)
{
    glm::vec2 e(static_cast<float>(q[0]) / 32767.0f, static_cast<float>(q[1]) / 32767.0f);
    glm::vec3 v(e.x, e.y, 1.0f - std::fabs(e.x) - std::fabs(e.y));
    if (v.z < 0.0f)
    {
        const glm::vec2 signs(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        const glm::vec2 folded = (1.0f - glm::abs(glm::vec2(v.y, v.x))) * signs;
        v.x = folded.x;
        v.y = folded.y;
    }
    return glm::normalize(v);
}

// Rounds the record's fields as the GPU stores them: half for base, roughness, metallic,
// emission and alpha (glm::packHalf1x16, round-to-nearest-even), and the normal through
// octahedral snorm16x2. Depth is untouched.
inline LitFragment quantizeLitFragment(const LitFragment & f)
{
    const auto half = [](float v)
    {
        return glm::unpackHalf1x16(glm::packHalf1x16(v));
    };
    LitFragment q = f;
    q.normal = decodeNormalOctSnorm16(encodeNormalOctSnorm16(f.normal));
    q.base = glm::vec3(half(f.base.x), half(f.base.y), half(f.base.z));
    q.emission = glm::vec3(half(f.emission.x), half(f.emission.y), half(f.emission.z));
    q.roughness = half(f.roughness);
    q.metallic = half(f.metallic);
    q.alpha = half(f.alpha);
    return q;
}

// One pixel of the layer-A planes, premultiplied as the splat planes are.
struct LitLayerAPixel
{
    glm::vec4 normalDepth{0.0f};   // sum w * n.xyz, sum w * d
    glm::vec4 baseRoughness{0.0f}; // sum w * base.rgb, sum w * roughness
    glm::vec4 metalAmbientCoverage{
        0.0f}; // sum w * metallic, sum w * 1 (L5), sum w (= covA contribution), unused
    glm::vec3 emission{0.0f}; // sum w * emission (L3)
};

// Adds one lit fragment to a pixel of layer A. Splats and fragments use the same weights (plan
// 3.3, 3.1.3): w = T a, where T is the transmittance of the walk before the entry. A front
// fragment passes weight T a. A behind entry, which contributes through (1 - cov) with its own
// Tb (plan 3.1.3), passes weight T (1 - cov) Tb a. The caller keeps the walk and the T updates
// (T *= 1 - a), as for splats. Plan 3.2: the fragment's depth and alpha come from the unlit record.
inline void accumulateLitFragmentIntoLayerA(LitLayerAPixel & pixel, const LitFragment & f,
                                            float weight)
{
    pixel.normalDepth += glm::vec4(f.normal * weight, f.depth * weight);
    pixel.baseRoughness += glm::vec4(f.base * weight, f.roughness * weight);
    pixel.metalAmbientCoverage += glm::vec4(f.metallic * weight, weight, weight, 0.0f);
    pixel.emission += f.emission * weight;
}

// Plan 3.1.2 front test for an entry whose depth is depthE, against the opaque depth dO.
// A tie is behind. With cov == 0, dO is +inf and every entry is front.
inline bool isFrontOfOpaque(float depthE, float opaqueDepth, float occlusionDepthBias)
{
    return depthE < opaqueDepth - occlusionDepthBias;
}

} // namespace sabercat::cpu
