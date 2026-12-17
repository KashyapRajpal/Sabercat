// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent brute-force CPU shadow visibility for triangle meshes and splats (plan 3.3
// "shadow_rt_mesh" rules, acceptance 8.9). It is the test oracle for the GPU ray-traced
// shadows. Every visible triangle is tested for every ray (no acceleration structure), in
// double precision. The Gaussian part is the unchanged peak model of the existing ray tracer
// (shadow_test / visibility_test: alpha = min(opacity exp(-d^2 / 2), kMaxAlpha) at the peak
// along the ray, 3-sigma cut, alpha below 1/255 skipped, transmittance cut below 1e-4). That
// model lives in those tests' anonymous namespaces, so it is transcribed here with the same
// formulas; see the conventions below.
//
// Query (plan 3.3, layer A and layer B alike):
//   origin = receiver + normal * max(meshShadowBias * viewDepth, normalOffset) (L14).
//   The ray runs from origin along toLight to lightDistance (+inf for directional lights). A point
//   light is aimed from origin too (L19), as the GPU kernels do.
//
// Result (plan 3.3, shadow_rt_mesh):
//   1. OPAQUE triangles (AlphaMode::Opaque, the 0x02 class): any hit gives V = 0.
//   2. Transmittance product over MASK and BLEND triangles (the 0x04 class) and Gaussians:
//        BLEND: T *= 1 - alpha,  alpha = baseColorFactor.a * texel.a at the hit uv
//        MASK:  alpha >= alphaCutoff -> T = 0, otherwise T unchanged
//        Gaussians: the peak model (below), T multiplied in
//      Nothing is committed, so the product is order-independent. V = T.
//   Triangles are two-sided (ray queries use no cull flags).
//
// Numbered conventions (continued from cpu_lighting_mesh.h):
//   L14   The offset side. Plan 3.3 gives "a normal offset of max(meshShadowBias * d, normalOffset)"
//        and no side rule, so the offset is +normal on both layers whatever the sign of
//        normal . toLight. The legacy kernel shadow_rt offsets the same way, and shadow_rt_mesh
//        must match it bit for bit for off-screen meshes. d is the view depth (plan 3.3 bias
//        rule), and normalOffset is in world units.
//   L19  A point light is aimed from the offset origin: direction normalize(light - origin), tMax
//        |light - origin|. Aiming from the un-offset receiver would give a different ray, a
//        shift of the normal offset (about 1e-3), which moves the Gaussians near the ray.
//        Directional lights have one direction, so they are unaffected.
//   L15  Textured alpha uses the base-color texture at the base level, nearest or bilinear as
//        the sampler says, through detail::sampleTexture of cpu_mesh_raster.h (no LOD). The
//        uv attribute is interpolated with the barycentrics of the hit and then transformed by
//        KHR_texture_transform when enabled, as the raster reference does.
//   L16  Gaussians are traced as the existing ray tracer does: 3-sigma radius from
//        kRadiusSigmas, peak alpha min(opacity exp(-d^2/2), kMaxAlpha), alpha below 1/255 skipped,
//        T < 1e-4 reported as 0. Triangles and Gaussians are multiplied, so the cut applies to
//        the Gaussian product only (the GPU stops its Gaussian loop at the same 1e-4).
//   L17  Ties. A triangle hit is "tied" when its barycentric coordinate lies within kEdgeEps of
//        an edge, or its ray parameter lies within kRayEps relative of 0 or lightDistance, or a
//        MASK alpha lies within kAlphaEps of the cutoff, or a Gaussian is borderline (its
//        decision flips across the 3-sigma, 1/255 or t-range boundary, as in the existing tracer).
//        Depth ties between two surfaces need no separate rule: the product is order-independent,
//        and an opaque hit gives 0 in either order.
//        The interval is [lo, hi] with lo <= hi: lo counts every tied hit as occluding (opaque
//        ties block, BLEND and MASK ties multiply in), hi counts only definite hits. V lies in
//        [lo, hi]; nearTie marks pixels where lo != hi is possible. Plan 8.9 compares GPU values
//        against this interval at near-tie pixels, and to 1e-4 absolute elsewhere.
//   L18  Triangles are kept in world space in double, built once from the visible instances
//        (kMeshInstanceVisible). Parallel rays (|det| tiny) miss: no triangle is tied by that case.

#include <glm/glm.hpp>

#include <sabercat/lighting.h>
#include <sabercat/mesh.h>
#include <sabercat/render_config.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "cpu_mesh_raster.h"

namespace sabercat::cpu
{

// One Gaussian in the layout the peak model needs: rows of R^T (columns of R), 1/scale, mean,
// opacity. Built from the splat's quaternion (x, y, z, w), linear scale and mean.
struct CpuGaussianRay
{
    glm::dvec3 rt[3];
    glm::dvec3 invScale;
    glm::dvec3 mean;
    double opacity = 0.0;
};

inline CpuGaussianRay cpuGaussianRay(const glm::vec4 & rotationXYZW, const glm::vec3 & scale,
                                     const glm::vec3 & mean, float opacity)
{
    CpuGaussianRay f;
    const glm::dvec4 q = glm::dvec4(rotationXYZW);
    const glm::dvec4 n = q / std::sqrt(glm::dot(q, q));
    const double x = n.x, y = n.y, z = n.z, w = n.w;
    const double r[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                            {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                            {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
    for (int k = 0; k < 3; ++k)
    {
        f.rt[k] = glm::dvec3(r[0][k], r[1][k], r[2][k]);
    }
    f.invScale = 1.0 / glm::dvec3(scale);
    f.mean = glm::dvec3(mean);
    f.opacity = std::min(static_cast<double>(opacity), 1.0);
    return f;
}

namespace detail
{

constexpr double kRayEdgeEps = 1e-9;  // barycentric tie band (edges)
constexpr double kRayParamEps = 1e-9; // relative tie band on the ray parameter
constexpr double kAlphaEps = 1e-6;    // MASK cutoff tie band (alpha units)
constexpr double kGaussianMinAlpha = 1.0 / 255.0;
constexpr double kGaussianCut = 1e-4; // transmittance below this is reported as 0

// Result of the Gaussian product: lo counts borderline Gaussians, hi does not (as cpuTrace).
struct GaussianTransmittance
{
    double lo = 1.0;
    double hi = 1.0;
    bool borderline = false;
};

// The peak model of the existing ray tracer (cpuTrace), transcribed.
inline GaussianTransmittance gaussianTransmittance(const std::vector<CpuGaussianRay> & gs,
                                                   const glm::dvec3 & origin,
                                                   const glm::dvec3 & dir, double tMin, double tMax)
{
    const double minAlpha = kGaussianMinAlpha;
    const double maxD2 = static_cast<double>(kRadiusSigmas) * kRadiusSigmas;
    const double maxAlpha = static_cast<double>(kMaxAlpha);
    GaussianTransmittance result;
    for (const CpuGaussianRay & f : gs)
    {
        const glm::dvec3 v = origin - f.mean;
        const glm::dvec3 o =
            glm::dvec3(glm::dot(f.rt[0], v), glm::dot(f.rt[1], v), glm::dot(f.rt[2], v))
            * f.invScale;
        const glm::dvec3 d =
            glm::dvec3(glm::dot(f.rt[0], dir), glm::dot(f.rt[1], dir), glm::dot(f.rt[2], dir))
            * f.invScale;
        const double dd = glm::dot(d, d);
        const glm::dvec3 c = glm::cross(o, d);
        const double d2 = glm::dot(c, c) / dd;
        const double t = -glm::dot(o, d) / dd;
        const double alpha = std::min(f.opacity * std::exp(-0.5 * d2), maxAlpha);
        const double tTol = 1e-4 * std::max(1.0, std::fabs(t));
        const bool counted = !(d2 > maxD2 || alpha < minAlpha || t < tMin || t > tMax);
        // L17: a Gaussian is borderline only when its decision can flip. One far outside the
        // support or below the skip can never count, so a t-range band near it is not a tie.
        const bool canCount = d2 <= maxD2 * (1.0 + 1e-3) && alpha >= minAlpha * (1.0 - 2e-3);
        const bool flips = std::fabs(d2 - maxD2) < 1e-3 * maxD2 || std::fabs(alpha - minAlpha) < 2e-3 * minAlpha
                           || std::fabs(t - tMin) < tTol || std::fabs(t - tMax) < tTol;
        if (canCount && flips)
        {
            result.lo *= 1.0 - alpha;
            result.borderline = true;
        }
        else if (counted)
        {
            result.lo *= 1.0 - alpha;
            result.hi *= 1.0 - alpha;
        }
    }
    const auto cut = [](double v)
    {
        return v < kGaussianCut ? 0.0 : v;
    };
    result.lo = cut(result.lo);
    result.hi = cut(result.hi);
    return result;
}

} // namespace detail

// One triangle in world space, with what the transmittance step needs.
struct CpuShadowTriangle
{
    glm::dvec3 p[3];
    glm::dvec2 uv[3];
    AlphaMode mode = AlphaMode::Opaque;
    float factorAlpha = 1.0f; // baseColorFactor.a
    float cutoff = 0.5f;      // alphaCutoff (MASK)
    const MeshTexture * texture =
        nullptr; // base-color texture, or null (points into the MeshScene)
    MeshSampler sampler{};
    TextureTransform transform{};
};

// Built once from a MeshScene. The scene's textures must outlive the result.
struct CpuShadowScene
{
    std::vector<CpuShadowTriangle> triangles;
    std::vector<CpuGaussianRay> gaussians;
};

// Triangles of every visible instance, in world space. The gaussians go in unchanged.
inline CpuShadowScene buildCpuShadowScene(const MeshScene & scene,
                                          std::vector<CpuGaussianRay> gaussians = {})
{
    CpuShadowScene out;
    out.gaussians = std::move(gaussians);
    for (const MeshInstance & instance : scene.instances)
    {
        if ((instance.flags & kMeshInstanceVisible) == 0)
        {
            continue;
        }
        const Mesh & mesh = scene.meshes.at(instance.mesh);
        const glm::dmat4 toWorld = glm::dmat4(instance.objectToWorld);
        for (uint32_t pi = 0; pi < mesh.primitiveCount; ++pi)
        {
            const MeshPrimitive & primitive = scene.primitives.at(mesh.firstPrimitive + pi);
            const Material & material = scene.materials.at(primitive.material);
            CpuShadowTriangle proto;
            proto.mode = material.alphaMode;
            proto.factorAlpha = material.baseColorFactor.a;
            proto.cutoff = material.alphaCutoff;
            proto.transform = material.baseColorTransform;
            if (material.baseColorTexture.texture >= 0 && material.baseColorTexture.texCoord == 0)
            {
                proto.texture =
                    &scene.textures.at(static_cast<size_t>(material.baseColorTexture.texture));
                if (proto.texture->sampler != 0xFFFFFFFFu)
                {
                    proto.sampler = scene.samplers.at(proto.texture->sampler);
                }
            }
            for (uint32_t t = 0; t + 2 < primitive.indexCount; t += 3)
            {
                CpuShadowTriangle tri = proto;
                for (uint32_t k = 0; k < 3; ++k)
                {
                    const uint32_t index = scene.indices.at(primitive.firstIndex + t + k);
                    const MeshVertex & vertex =
                        scene.vertices.at(static_cast<size_t>(primitive.baseVertex) + index);
                    const glm::dvec4 w = toWorld
                                         * glm::dvec4(static_cast<double>(vertex.position[0]),
                                                      static_cast<double>(vertex.position[1]),
                                                      static_cast<double>(vertex.position[2]),
                                                      1.0);
                    tri.p[k] = glm::dvec3(w);
                    tri.uv[k] = glm::dvec2(static_cast<double>(vertex.uv0[0]),
                                           static_cast<double>(vertex.uv0[1]));
                }
                out.triangles.push_back(tri);
            }
        }
    }
    return out;
}

// One shadow query. For a directional light, toLight is a unit vector toward the light (-direction)
// and lightDistance is infinite. For a point light, set pointLight and lightPosition (L19); toLight
// and lightDistance are then unused by the brute force.
struct ShadowRayQuery
{
    glm::dvec3 receiver{0.0};
    glm::dvec3 normal{0.0, 0.0, 1.0};  // unit
    double viewDepth = 0.0;            // d, for the meshShadowBias term
    glm::dvec3 toLight{0.0, 0.0, 1.0}; // unit
    double lightDistance = std::numeric_limits<double>::infinity();
    bool pointLight = false;
    glm::dvec3 lightPosition{0.0};
    double meshShadowBias = 1e-4; // MeshRenderSettings::meshShadowBias
    double normalOffset = 0.0;    // ShadowSettings::normalOffset * focusRadius, world units
};

// The visibility interval of one query (L17). lo <= hi, both in [0, 1]. nearTie is set when
// lo and hi can differ, so a GPU value is compared against the interval there.
struct ShadowInterval
{
    double lo = 1.0;
    double hi = 1.0;
    bool nearTie = false;
};

// Brute-force visibility of one receiver and one light, with the rules above.
inline ShadowInterval cpuShadowVisibility(const CpuShadowScene & scene, const ShadowRayQuery & q)
{
    const double offset = std::max(q.meshShadowBias * q.viewDepth, q.normalOffset);
    const glm::dvec3 origin = q.receiver + q.normal * offset;
    glm::dvec3 dir;
    double tMax;
    if (q.pointLight)
    {
        const glm::dvec3 toLight = q.lightPosition - origin;
        tMax = glm::length(toLight);
        dir = toLight / tMax;
    }
    else
    {
        dir = glm::normalize(q.toLight);
        tMax = q.lightDistance;
    }

    double triLo = 1.0;
    double triHi = 1.0;
    bool tie = false;
    for (const CpuShadowTriangle & tri : scene.triangles)
    {
        const glm::dvec3 e1 = tri.p[1] - tri.p[0];
        const glm::dvec3 e2 = tri.p[2] - tri.p[0];
        const glm::dvec3 h = glm::cross(dir, e2);
        const double a = glm::dot(e1, h);
        if (std::fabs(a) < 1e-300)
        {
            continue; // parallel: no hit (L18)
        }
        const double f = 1.0 / a;
        const glm::dvec3 s = origin - tri.p[0];
        const double u = f * glm::dot(s, h);
        if (u < -detail::kRayEdgeEps || u > 1.0 + detail::kRayEdgeEps)
        {
            continue;
        }
        const glm::dvec3 qv = glm::cross(s, e1);
        const double v = f * glm::dot(dir, qv);
        if (v < -detail::kRayEdgeEps || u + v > 1.0 + detail::kRayEdgeEps)
        {
            continue;
        }
        const double t = f * glm::dot(e2, qv);
        const double tEps = detail::kRayParamEps * (1.0 + std::fabs(t));
        if (t < -tEps || t > tMax + tEps)
        {
            continue;
        }

        // Definite hit: inside the triangle away from its edges, strictly inside the ray.
        const double w = 1.0 - u - v;
        const bool edgeTie =
            !(u > detail::kRayEdgeEps && v > detail::kRayEdgeEps && w > detail::kRayEdgeEps);
        const bool rayTie = !(t > tEps && t < tMax - tEps);
        const bool hitTie = edgeTie || rayTie;
        tie = tie || hitTie;

        if (tri.mode == AlphaMode::Opaque)
        {
            triLo = 0.0;
            if (!hitTie)
            {
                triHi = 0.0;
            }
            continue;
        }

        // Textured alpha at the hit (L15).
        const glm::dvec2 uv = w * tri.uv[0] + u * tri.uv[1] + v * tri.uv[2];
        double alpha = static_cast<double>(tri.factorAlpha);
        if (tri.texture != nullptr)
        {
            double uvt[2] = {uv.x, uv.y};
            if (tri.transform.enabled != 0)
            {
                detail::transformUv(tri.transform, uvt);
            }
            alpha *= detail::sampleTexture(*tri.texture, tri.sampler, uvt[0], uvt[1]).a;
        }
        alpha = std::clamp(alpha, 0.0, 1.0);

        if (tri.mode == AlphaMode::Blend)
        {
            const double keep = 1.0 - alpha;
            triLo *= keep;
            if (!hitTie)
            {
                triHi *= keep;
            }
        }
        else // Mask: alpha >= cutoff blocks (plan 3.3 step 2)
        {
            const double cutoff = static_cast<double>(tri.cutoff);
            const bool nearCut = std::fabs(alpha - cutoff) < detail::kAlphaEps;
            tie = tie || nearCut;
            if (alpha >= cutoff - detail::kAlphaEps)
            {
                triLo = 0.0;
            }
            if (!hitTie && !nearCut && alpha >= cutoff)
            {
                triHi = 0.0;
            }
        }
    }

    const detail::GaussianTransmittance g =
        detail::gaussianTransmittance(scene.gaussians, origin, dir, 0.0, tMax);
    ShadowInterval out;
    out.lo = triLo * g.lo;
    out.hi = triHi * g.hi;
    out.nearTie = tie || g.borderline;
    return out;
}

// True where the query's result is ambiguous: a triangle edge, a ray endpoint, a MASK cutoff
// or a Gaussian boundary is within its tie band. Such pixels are compared as an interval.
inline bool isNearTie(const CpuShadowScene & scene, const ShadowRayQuery & q)
{
    return cpuShadowVisibility(scene, q).nearTie;
}

} // namespace sabercat::cpu
