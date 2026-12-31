// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of transparent triangle fragments (plan 8.7, phase P5; plan 3.2 and 5).
//
// A BLEND triangle contributes one fragment per pixel per triangle. The GPU stores the
// fragments, sorts them into the tile lists with the splats (value 0x80000000 | index), and the
// splat stop composites them. This test checks that against examples/common:
//
// Tier 1 (every pixel): the GPU's sorted lists, projected records, mesh layer and fragment
// records are read back and recomposited with cpu::compositeWithFragments. The color and alpha
// must agree to 2e-6 and 1e-6 on every pixel, in Default, Stable and TileRayDepth, at MSAA 1 and
// 4, for Viewer frames and for Differentiable frames with each depth layout. Tier 1 uses the
// GPU's own order, so it needs no key on the CPU and holds for TileRayDepth too.
//
// Tier 2 (end to end): cpu::tier2Composite renders the same scene on the CPU (its own
// projection, binning, keys, mesh layer and fragments). Interior pixels are compared to 1e-3.
// Excluded: pixels the CPU marks ambiguous (triangle edges, found by rasterizing the same
// geometry as opaque), and pixels where a fragment depth lies within 1e-5 relative of a splat
// depth. TileRayDepth keys can disagree with a depth-ordered model, so its Tier 2 error is
// printed as INFO and not gated.
//
// Fragment records come back in buffer order, which is nondeterministic. Each record carries
// its position (MeshFragmentReadback::index), and the list values name that position, so the
// fragments are placed by index before the CPU reads them. Each stored alpha already contains
// the MSAA coverage (plan 5), so the CPU fragment gets coverageFraction 1 and the stored alpha.
//
// Known MSAA seam (documented, tested): a triangle edge shared by two triangles gives each
// fragment half the samples at a seam pixel. For a 0.5 alpha quad split on its diagonal, a
// 2-of-4 split gives alpha 1 - (1 - 0.25)^2 = 0.4375 where one triangle would give 0.5.
// Interior pixels (one triangle, full coverage) are exact.
//
// Coplanar transparent surfaces (caseCoplanar) are checked by Tier 1 only: two surfaces at one
// depth have no order of their own. A quad split on its diagonal (caseSharedDiagonal) is different:
// its seam pixels hold two equal-depth fragments of one surface, and the tie word of the sort
// (mesh_common.slangh) fixes their order, so its frames must be bit-identical.
//
// Fixture decisions. The glass is three single triangles, not quads, which keeps the sorted
// regression rows unchanged. Before the tie word (1.2 P8-C), two triangles that share an edge tied in
// depth at a seam pixel at MSAA 4, and the composite followed the atomic buffer order (plan A6). The
// shared-diagonal case now covers that seam. The three triangles are 0.8 apart in depth where they overlap on screen, so no two fragments share
// a Stable bucket at a pixel. Fragment depth is the pixel-center depth, the value the fragment
// shader interpolates (cpu_mesh_raster.h, detail::emitTriangleFragments); the first covered sample
// was tried first and disagreed with the GPU by up to 1e-3 in depth, which flips the order against
// nearby splats.
//
// Cases (each one prints its own numbers). Performance is Release only, prints the transparent
// merge cost per 1M fragments, and fails only when it is more than 1.5x the plan target.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/buffer.h"
#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/forward_pass.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/highlight_settings.h"
#include "sabercat/layer_transform.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"
#include "sabercat/selection_mask.h"
#include "sabercat/sort_settings.h"

#include "../common/cpu_mesh_compositor.h"
#include "../common/cpu_mesh_raster.h"
#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

// 97 x 61 is odd in both axes, so tiles cross the image edges.
constexpr uint32_t kWidth = 97;
constexpr uint32_t kHeight = 61;
constexpr uint32_t kSplatCount = 5000;
constexpr uint32_t kShDegree = 3;
constexpr uint32_t kDefaultCap = 1u << 23; // MeshRenderSettings default
constexpr double kNearDepth = 0.01;        // MeshRenderSettings default nearDepth

// Tier 1 tolerances (plan 8.7 and the brief).
constexpr double kTier1Rgb = 2e-6;
constexpr double kTier1Alpha = 1e-6;
constexpr double kTier1Depth = 2e-6;
constexpr double kTier1Front = 2e-6;
// Tier 2 tolerance (plan 8.7).
constexpr double kTier2 = 1e-3;
// A fragment depth and a splat depth within this relative distance are a tie (excluded).
constexpr double kTieRelative = 1e-5;

// Performance: plan 9.2 targets, transparent merge per 1M fragments (0.5M at 960x540 in 1.2 ms,
// 2M at 1080p in 4 ms; the brief asks 2 ms per 1M at 1080p, so 2.4 ms per 1M at 960x540).
constexpr double kPerfTargetQuarterMega = 2.4;
constexpr double kPerfTargetFull = 2.0;
constexpr double kPerfGateFactor = 1.5;
constexpr uint32_t kPerfWarmup = 10;
constexpr uint32_t kPerfFrames = 100;

const std::array<SortMode, 3> kModes = {SortMode::Default, SortMode::Stable, SortMode::TileRayDepth};

int g_failures = 0;
int g_checks = 0;

std::string strf(const char * format, ...)
{
    char buffer[2048];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    return buffer;
}

void check(bool ok, const std::string & what)
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

template <typename Fn>
void expectThrowContaining(const std::string & what, const char * substring, Fn && fn)
{
    try
    {
        fn();
    }
    catch (const std::exception & e)
    {
        const std::string message = e.what();
        check(message.find(substring) != std::string::npos,
              strf("%s: error lacks '%s': %s", what.c_str(), substring, message.c_str()));
        return;
    }
    check(false, what + ": no exception thrown");
}

bool bitIdentical(const std::vector<float> & a, const std::vector<float> & b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

size_t countDifferent(const std::vector<float> & a, const std::vector<float> & b)
{
    size_t n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    {
        n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1 : 0;
    }
    return n;
}

const char * sortName(SortMode mode)
{
    return sortModeName(mode);
}

const char * layoutName(DepthLayout layout)
{
    switch (layout)
    {
    case DepthLayout::None:
        return "none";
    case DepthLayout::Depth:
        return "1";
    case DepthLayout::DepthCoverage:
        return "2";
    case DepthLayout::DepthCoverageFront:
        return "4";
    }
    return "?";
}

size_t layoutFloats(DepthLayout layout)
{
    switch (layout)
    {
    case DepthLayout::Depth:
        return 1;
    case DepthLayout::DepthCoverage:
        return 2;
    case DepthLayout::DepthCoverageFront:
        return 4;
    case DepthLayout::None:
        break;
    }
    return 0;
}

cpu::CpuMeshMode cpuModeOf(SortMode mode)
{
    switch (mode)
    {
    case SortMode::Default:
        return cpu::CpuMeshMode::Default;
    case SortMode::Stable:
        return cpu::CpuMeshMode::Stable;
    case SortMode::TileRayDepth:
        return cpu::CpuMeshMode::TileRayDepth;
    default:
        break;
    }
    throw std::logic_error("cpuModeOf: the mesh splat stop has no variant for this sort mode");
}

// ---------------------------------------------------------------------------
// Splat scenes. The generators are the ones of mesh_composite_test (copied: they live in that
// test's anonymous namespace), which mirror forward_regression_test.
// ---------------------------------------------------------------------------

class Xorshift32
{
  public:
    explicit Xorshift32(uint32_t seed) : m_state(seed)
    {
    }

    uint32_t next()
    {
        m_state ^= m_state << 13;
        m_state ^= m_state >> 17;
        m_state ^= m_state << 5;
        return m_state;
    }

    // [0, 1) from the top 24 bits. Exact: 2^24 fits a float's significand.
    float unit()
    {
        return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f);
    }

    // lo + (hi - lo) * unit(): two correctly rounded float operations.
    float range(float lo, float hi)
    {
        return lo + (hi - lo) * unit();
    }

  private:
    uint32_t m_state;
};

// The host layout of GaussianHostInput: 4 floats per position, scale and rotation, 64 floats of
// SH per Gaussian (16 coefficients x rgb, pad).
struct GaussianSet
{
    std::vector<float> means;
    std::vector<float> scales;
    std::vector<float> rotations;
    std::vector<float> opacities;
    std::vector<float> sh;

    uint32_t count() const
    {
        return static_cast<uint32_t>(opacities.size());
    }
};

glm::vec3 drawBox(Xorshift32 & rng, glm::vec3 lo, glm::vec3 hi)
{
    glm::vec3 v;
    v.x = rng.range(lo.x, hi.x);
    v.y = rng.range(lo.y, hi.y);
    v.z = rng.range(lo.z, hi.z);
    return v;
}

void appendGaussian(GaussianSet & set, Xorshift32 & rng, glm::vec3 center, glm::vec3 scale, float opacity)
{
    set.means.insert(set.means.end(), {center.x, center.y, center.z, 0.0f});
    set.scales.insert(set.scales.end(), {scale.x, scale.y, scale.z, 0.0f});

    float q[4];
    for (float & c : q)
    {
        c = rng.range(-1.0f, 1.0f);
    }
    float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(norm > 1e-6f))
    {
        q[0] = 0.0f;
        q[1] = 0.0f;
        q[2] = 0.0f;
        q[3] = 1.0f;
        norm = 1.0f;
    }
    for (float & c : q)
    {
        c /= norm;
    }
    set.rotations.insert(set.rotations.end(), {q[0], q[1], q[2], q[3]});
    set.opacities.push_back(opacity);

    for (uint32_t k = 0; k < 16; ++k)
    {
        const float spread = (k == 0) ? 1.5f : 0.15f;
        for (int c = 0; c < 3; ++c)
        {
            set.sh.push_back(rng.range(-spread, spread));
        }
        set.sh.push_back(0.0f);
    }
}

void appendScatter(GaussianSet & set, Xorshift32 & rng, uint32_t count, glm::vec3 lo, glm::vec3 hi,
                   float scaleLo, float scaleHi)
{
    for (uint32_t i = 0; i < count; ++i)
    {
        const glm::vec3 center = drawBox(rng, lo, hi);
        const glm::vec3 scale = drawBox(rng, glm::vec3(scaleLo), glm::vec3(scaleHi));
        const float opacity = rng.unit();
        appendGaussian(set, rng, center, scale, opacity);
    }
}

GaussianHostInput inputOf(const GaussianSet & set)
{
    GaussianHostInput in;
    in.count = set.count();
    in.means = const_cast<float *>(set.means.data());
    in.scales = const_cast<float *>(set.scales.data());
    in.rotations = const_cast<float *>(set.rotations.data());
    in.opacities = const_cast<float *>(set.opacities.data());
    in.shCoefficients = const_cast<float *>(set.sh.data());
    in.shDegree = kShDegree;
    in.antialiased = false;
    return in;
}

// The same Gaussians in the CPU reference's form, from the same floats the GPU receives.
std::vector<cpu_reference::SyntheticGaussian> cpuGaussiansOf(const GaussianSet & set)
{
    std::vector<cpu_reference::SyntheticGaussian> out(set.count());
    for (size_t i = 0; i < out.size(); ++i)
    {
        cpu_reference::SyntheticGaussian & g = out[i];
        const float * m = &set.means[4 * i];
        const float * s = &set.scales[4 * i];
        const float * q = &set.rotations[4 * i];
        g.position = glm::vec3(m[0], m[1], m[2]);
        g.scale = glm::vec3(s[0], s[1], s[2]);
        g.rotation = glm::vec4(q[0], q[1], q[2], q[3]);
        g.opacity = set.opacities[i];
        const float * c = &set.sh[64 * i];
        g.sh0 = glm::vec3(c[0], c[1], c[2]);
        for (uint32_t k = 1; k < 16; ++k)
        {
            g.shRest[k - 1] = glm::vec3(c[4 * k], c[4 * k + 1], c[4 * k + 2]);
        }
    }
    return out;
}

glm::vec4 vec4At(const std::vector<float> & values, size_t index)
{
    return glm::vec4(values[4 * index], values[4 * index + 1], values[4 * index + 2], values[4 * index + 3]);
}

void uploadSet(GaussianCloud & cloud, const GaussianSet & set)
{
    const size_t count = set.count();
    const size_t coefficients = 16;
    cloud.initialize(count);
    for (size_t i = 0; i < count; ++i)
    {
        cloud.positions()[i] = vec4At(set.means, i);
        cloud.scales()[i] = vec4At(set.scales, i);
        cloud.rotations()[i] = vec4At(set.rotations, i);
        cloud.opacities()[i] = set.opacities[i];
        for (size_t k = 0; k < coefficients; ++k)
        {
            cloud.shCoefficients()[coefficients * i + k] = vec4At(set.sh, coefficients * i + k);
        }
    }
    cloud.uploadToGPU();
}

// The interpenetrating-glass fixture's splat cloud: 5000 seeded splats in a box that the three
// glass quads cut through, so the fragment-versus-center order flips across the image.
GaussianSet glassCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x61A55001u);
    appendScatter(set, rng, kSplatCount, glm::vec3(-1.6f, -1.3f, -6.0f), glm::vec3(1.6f, 1.3f, -1.0f), 0.04f,
                  0.3f);
    return set;
}

// ---------------------------------------------------------------------------
// Cameras and meshes.
// ---------------------------------------------------------------------------

Camera makeCamera(uint32_t width, uint32_t height)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = 0.5f * static_cast<float>(width);
    camera.fy = camera.fx;
    camera.cx = 0.5f * static_cast<float>(width);
    camera.cy = 0.5f * static_cast<float>(height);
    camera.cameraToWorld = glm::translate(glm::mat4(1.0f), glm::vec3(0.1f, -0.05f, 0.2f))
                           * glm::rotate(glm::mat4(1.0f), 0.05f, glm::vec3(0.0f, 1.0f, 0.0f));
    return camera;
}

// Identity pose: the camera-space depth of a world point is exactly -z.
Camera makeIdentityCamera(uint32_t width, uint32_t height)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = 0.5f * static_cast<float>(width);
    camera.fy = camera.fx;
    camera.cx = 0.5f * static_cast<float>(width);
    camera.cy = 0.5f * static_cast<float>(height);
    camera.cameraToWorld = glm::mat4(1.0f);
    return camera;
}

cpu::CpuMeshCamera referenceCamera(const Camera & camera)
{
    cpu::CpuMeshCamera out;
    out.worldToCamera = camera.worldToCamera();
    out.fx = camera.fx;
    out.fy = camera.fy;
    out.cx = camera.cx;
    out.cy = camera.cy;
    out.width = camera.width;
    out.height = camera.height;
    return out;
}

cpu_reference::CpuCamera cpuCameraOf(const Camera & camera)
{
    cpu_reference::CpuCamera out;
    out.worldToCamera = camera.worldToCamera();
    out.cameraPosition = glm::vec3(camera.cameraToWorld[3]);
    out.fx = camera.fx;
    out.fy = camera.fy;
    out.cx = camera.cx;
    out.cy = camera.cy;
    out.width = camera.width;
    out.height = camera.height;
    out.shDegree = kShDegree;
    out.antialiased = false;
    return out;
}

struct Tri
{
    glm::vec3 p[3];
    glm::vec2 uv[3];
    uint32_t material;
};

Tri makeTri(const glm::vec3 & a, const glm::vec3 & b, const glm::vec3 & c, uint32_t material)
{
    Tri t{};
    t.p[0] = a;
    t.p[1] = b;
    t.p[2] = c;
    t.uv[0] = glm::vec2(0.0f, 0.0f);
    t.uv[1] = glm::vec2(1.0f, 0.0f);
    t.uv[2] = glm::vec2(0.0f, 1.0f);
    t.material = material;
    return t;
}

// A quad over [x0, x1] x [y0, y1] whose depth is zAtX0 + slope * (x - x0). Counter-clockwise in
// xy, so it faces the camera (+z side).
std::vector<Tri> tiltedQuad(float x0, float x1, float y0, float y1, float zAtX0, float slope, uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c2(x1, y1, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    return {makeTri(c0, c1, c2, material), makeTri(c0, c2, c3, material)};
}

// One tilted triangle over the lower-left half of [x0, x1] x [y0, y1], depth zAtX0 + slope *
// (x - x0), counter-clockwise in xy (facing +z). The glass fixture uses single triangles, not quads:
// two triangles that share an edge agree in depth along it, so at MSAA 4 the fragments on a seam
// pixel tie in depth and, in Stable, in bucket, and the composite follows the atomic buffer order
// (nondeterministic, plan A6). Coplanar surfaces are a separate case (caseCoplanar).
std::vector<Tri> tiltedTriangle(float x0, float x1, float y0, float y1, float zAtX0, float slope, uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    return {makeTri(c0, c1, c3, material)};
}

// A quad covering the whole image at a constant depth, for the identity camera.
std::vector<Tri> fullScreenQuad(uint32_t width, uint32_t height, float depth, uint32_t material)
{
    const float halfX = 1.05f * depth;
    const float halfY = 1.05f * depth * static_cast<float>(height) / static_cast<float>(width);
    return tiltedQuad(-halfX, halfX, -halfY, halfY, -depth, 0.0f, material);
}

Material opaqueMaterial(const glm::vec3 & rgb, bool doubleSided = false)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.alphaMode = AlphaMode::Opaque;
    m.doubleSided = doubleSided ? 1u : 0u;
    return m;
}

Material glassMaterial(const glm::vec3 & rgb, float alpha)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, alpha);
    m.alphaMode = AlphaMode::Blend;
    m.doubleSided = 0;
    return m;
}

// Builds a MeshScene from triangles, one mesh with one instance per call.
class MeshBuilder
{
  public:
    MeshScene scene;

    uint32_t addMaterial(const Material & material)
    {
        scene.materials.push_back(material);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    uint32_t addInstance(const std::vector<Tri> & tris, const glm::mat4 & objectToWorld, bool visible)
    {
        Mesh mesh;
        mesh.name = "mesh";
        mesh.firstPrimitive = static_cast<uint32_t>(scene.primitives.size());
        mesh.primitiveCount = static_cast<uint32_t>(tris.size());
        const uint32_t baseVertex = static_cast<uint32_t>(scene.vertices.size());
        for (size_t t = 0; t < tris.size(); ++t)
        {
            const Tri & tri = tris[t];
            glm::vec3 normal = glm::cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0]);
            const float length = glm::length(normal);
            normal = length > 0.0f ? normal / length : glm::vec3(0.0f, 0.0f, 1.0f);

            MeshPrimitive primitive{};
            primitive.firstIndex = static_cast<uint32_t>(scene.indices.size());
            primitive.indexCount = 3;
            primitive.material = tri.material;
            primitive.baseVertex = baseVertex;
            for (uint32_t k = 0; k < 3; ++k)
            {
                MeshVertex vertex{};
                vertex.position[0] = tri.p[k].x;
                vertex.position[1] = tri.p[k].y;
                vertex.position[2] = tri.p[k].z;
                vertex.normal[0] = normal.x;
                vertex.normal[1] = normal.y;
                vertex.normal[2] = normal.z;
                vertex.uv0[0] = tri.uv[k].x;
                vertex.uv0[1] = tri.uv[k].y;
                scene.vertices.push_back(vertex);
                scene.indices.push_back(static_cast<uint32_t>(3 * t + k));
            }
            scene.primitives.push_back(primitive);
        }
        scene.meshes.push_back(mesh);

        MeshInstance instance;
        instance.objectToWorld = objectToWorld;
        instance.mesh = static_cast<uint32_t>(scene.meshes.size() - 1);
        uint32_t flags = visible ? kMeshInstanceVisible : 0u;
        if (glm::determinant(glm::mat3(objectToWorld)) < 0.0f)
        {
            flags |= kMeshInstanceFlipWinding;
        }
        instance.flags = flags;
        scene.instances.push_back(instance);
        return static_cast<uint32_t>(scene.instances.size() - 1);
    }
};

// The interpenetrating-glass fixture: three tilted BLEND triangles with alpha 0.3, 0.5 and 0.7.
// Each crosses the splat cloud at a different angle, so the fragments sort between the splats in
// different places across the image.
MeshScene glassScene()
{
    MeshBuilder b;
    const uint32_t a = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.3f, 0.2f), 0.3f));
    const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.8f, 0.3f), 0.5f));
    const uint32_t c = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.7f));
    b.addInstance(tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -2.6f, 0.6f, a), glm::mat4(1.0f), true);
    // C sits 0.8 in front of A, and B is 1.4 behind A, so no two glass surfaces share a depth bucket at
    // a pixel (plan A6). The cloud still runs through all three.
    b.addInstance(tiltedTriangle(-1.6f, 1.6f, -1.2f, 1.2f, -4.0f, -0.5f, m), glm::mat4(1.0f), true);
    b.addInstance(tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -1.8f, 0.6f, c), glm::mat4(1.0f), true);
    return b.scene;
}

// The same glass fixture with every alpha set to one value (for the alpha cases).
MeshScene singleGlassScene(float alpha)
{
    MeshBuilder b;
    const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.8f, 0.3f), alpha));
    b.addInstance(tiltedQuad(-1.6f, 1.6f, -1.3f, 1.3f, -3.5f, 0.6f, m), glm::mat4(1.0f), true);
    return b.scene;
}

// Renderer setup.
std::unique_ptr<Renderer> makeRenderer(uint32_t width, uint32_t height, DepthLayout layout)
{
    auto renderer = std::make_unique<Renderer>(width, height, layout);
    if (!renderer->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }
    if (!renderer->meshesSupported())
    {
        throw std::runtime_error("this device cannot run mesh rendering (meshesSupported() is false)");
    }
    return renderer;
}

// MSAA above 1 needs depth MAX resolve (MeshPass::renderLayer throws without it). Probed once per
// process on a renderer of this device.
bool depthResolveMaxAvailable()
{
    static const bool available = [] {
        auto probe = makeRenderer(kWidth, kHeight, DepthLayout::None);
        return probe->sabercatDevice().features().depthResolveMax;
    }();
    return available;
}

// True, after printing the [SKIP] line, when a case or iteration renders at msaa above 1 on a device
// without depth MAX resolve. MSAA 1 is never skipped.
bool skipMsaaCase(const std::string & name, uint32_t msaa)
{
    if (msaa <= 1 || depthResolveMaxAvailable())
    {
        return false;
    }
    std::printf("[SKIP] %s: device has no depth MAX resolve\n", name.c_str());
    return true;
}

void applySettings(Renderer & renderer, uint32_t msaa, float bias, uint32_t cap = kDefaultCap,
                   MeshTransparencyMode transparency = MeshTransparencyMode::SortedLists)
{
    MeshRenderSettings settings = renderer.meshRenderSettings();
    settings.msaaSamples = msaa;
    settings.occlusionDepthBias = bias;
    settings.maxTransparentFragments = cap;
    settings.transparencyMode = transparency;
    renderer.setMeshRenderSettings(settings);
}

void applySort(Renderer & renderer, SortMode mode)
{
    SortSettings settings = renderer.sortSettings();
    settings.mode = mode;
    renderer.setSortSettings(settings);
}

// Splats (when given) and the mesh (when given), with the camera.
void loadFrame(Renderer & renderer, const Camera & camera, const GaussianSet * splats, const MeshScene * mesh)
{
    if (splats != nullptr)
    {
        renderer.setGaussians(inputOf(*splats));
    }
    renderer.setCamera(camera);
    if (mesh != nullptr)
    {
        renderer.addMeshes(*mesh);
    }
}

// ---------------------------------------------------------------------------
// Readback and the CPU composite.
// ---------------------------------------------------------------------------

struct FrameLists
{
    cpu::CpuTileLists tiles;
    std::vector<ProjectedGaussian> projected;
    MeshLayerReadback layer;
};

// Reads the intermediates of the last forward() that ran the mesh path. Call it before any other
// frame, since the next run overwrites the buffers.
FrameLists readFrameLists(Renderer & renderer, uint32_t width, uint32_t height)
{
    FrameLists out;
    const ForwardPass & pass = renderer.forwardPassForVerification();
    // The sorted list holds the Gaussian entries and the stored fragments (value 0x80000000 | i).
    const uint32_t instances = pass.lastInstanceCount() + renderer.meshFrameStats().transparentFragments;
    out.tiles.width = width;
    out.tiles.height = height;
    out.tiles.sortedValues.resize(instances);
    if (instances > 0)
    {
        pass.sortedValues().download(out.tiles.sortedValues.data(), instances * sizeof(uint32_t));
    }
    const size_t tiles = static_cast<size_t>(dispatchGroups(width, kTileSize)) * dispatchGroups(height, kTileSize);
    out.tiles.tileRanges.resize(tiles);
    pass.tileRanges().download(out.tiles.tileRanges.data(), tiles * sizeof(TileRange));
    const uint32_t count = renderer.gaussianCount();
    out.projected.resize(count);
    if (count > 0)
    {
        pass.projected().download(out.projected.data(), count * sizeof(ProjectedGaussian));
    }
    out.layer = renderer.readMeshLayer();
    return out;
}

cpu::CpuMeshLayer toCpuLayer(const MeshLayerReadback & gpu)
{
    const size_t pixels = static_cast<size_t>(gpu.width) * gpu.height;
    cpu::CpuMeshLayer layer;
    layer.depth.resize(pixels);
    layer.coverage.resize(pixels);
    for (size_t p = 0; p < pixels; ++p)
    {
        layer.depth[p] = static_cast<double>(gpu.depth[p]);
        layer.coverage[p] = static_cast<double>(gpu.coverage[p]);
    }
    layer.color = gpu.color;
    layer.ambiguous.assign(pixels, 0);
    layer.texelMargin.assign(pixels, std::numeric_limits<double>::infinity());
    return layer;
}

// The stored fragments of the last frame, in buffer order: fragments[i] is the record at buffer
// position i, which is the index the list values name. Empty when the frame stored none.
struct FragmentSet
{
    std::vector<cpu::CpuFragment> fragments;
    uint32_t rawCount = 0;
    uint32_t dropped = 0;
};

FragmentSet readFragments(Renderer & renderer)
{
    FragmentSet out;
    const MeshFrameStats & stats = renderer.meshFrameStats();
    out.dropped = stats.droppedFragments;
    if (stats.transparentFragments == 0)
    {
        return out;
    }
    const MeshTransparentReadback readback = renderer.readTransparentFragments();
    out.rawCount = readback.rawCount;
    out.fragments.resize(readback.fragments.size());
    std::vector<uint8_t> placed(readback.fragments.size(), 0);
    for (const MeshFragmentReadback & f : readback.fragments)
    {
        if (f.index >= out.fragments.size() || placed[f.index] != 0)
        {
            throw std::runtime_error("readTransparentFragments: record index out of range or repeated");
        }
        placed[f.index] = 1;
        cpu::CpuFragment c;
        c.x = f.x;
        c.y = f.y;
        c.depth = f.depth;
        c.color[0] = f.rgba[0];
        c.color[1] = f.rgba[1];
        c.color[2] = f.rgba[2];
        c.alpha = f.rgba[3];        // already multiplied by the MSAA coverage (plan 5)
        c.coverageFraction = 1.0f;  // so the CPU does not scale it a second time
        c.ambiguous = 0;
        out.fragments[f.index] = c;
    }
    return out;
}

// The worst absolute error seen by a comparison, with where it was.
struct Worst
{
    double error = 0.0;
    size_t pixel = 0;
    size_t channel = 0;
    double gpu = 0.0;
    double cpu = 0.0;
    size_t samples = 0;
};

void consider(Worst & worst, double gpu, double reference, size_t pixel, size_t channel, double error)
{
    ++worst.samples;
    if (!(error <= worst.error))
    {
        worst.error = error;
        worst.pixel = pixel;
        worst.channel = channel;
        worst.gpu = gpu;
        worst.cpu = reference;
    }
}

std::string describe(const Worst & worst)
{
    return strf("max %.3g at pixel %zu channel %zu (GPU %.9g, CPU %.9g) over %zu values", worst.error,
                worst.pixel, worst.channel, worst.gpu, worst.cpu, worst.samples);
}

// RGBA image against the composite. Color and alpha are compared separately.
void compareRgba(const std::vector<float> & image, const cpu::CpuMeshCompositeResult & ref,
                 const std::vector<uint8_t> * include, Worst & rgb, Worst & alpha)
{
    const size_t pixels = static_cast<size_t>(ref.width) * ref.height;
    for (size_t p = 0; p < pixels; ++p)
    {
        if (include != nullptr && (*include)[p] == 0)
        {
            continue;
        }
        for (size_t c = 0; c < 3; ++c)
        {
            const double g = image[4 * p + c];
            const double r = ref.rgba[4 * p + c];
            consider(rgb, g, r, p, c, std::fabs(g - r));
        }
        const double g = image[4 * p + 3];
        const double r = ref.rgba[4 * p + 3];
        consider(alpha, g, r, p, 3, std::fabs(g - r));
    }
}

// The CPU's per-pixel fragment coverages (plan 5). The GPU readback holds alpha times coverage only,
// so the pixel classes (partial, seam, interior) come from the CPU's per-triangle fragments, which
// the GPU must match. Glass-only scenes: the opaque layer is empty.
std::vector<std::vector<float>> cpuCoverageMap(const MeshScene & scene, const Camera & camera, uint32_t msaa)
{
    const cpu::CpuMeshLayer empty = cpu::cpuEmptyMeshLayer(kWidth, kHeight);
    const std::vector<cpu::CpuFragment> fragments =
        cpu::rasterizeTransparentFragments(scene, referenceCamera(camera), empty, msaa, kNearDepth);
    std::vector<std::vector<float>> map(static_cast<size_t>(kWidth) * kHeight);
    for (const cpu::CpuFragment & f : fragments)
    {
        map[static_cast<size_t>(f.y) * kWidth + f.x].push_back(f.coverageFraction);
    }
    return map;
}

// ---------------------------------------------------------------------------
// Tier 1: the GPU's lists and records against the CPU composite, every pixel.
// ---------------------------------------------------------------------------

// Tier 1 for a Viewer frame with splats and fragments (or without fragments, where the list
// holds only splats). The frame must have no dropped fragments.
void checkTier1Viewer(const std::string & label, Renderer & renderer, const std::vector<float> & image, SortMode mode)
{
    const FrameLists frame = readFrameLists(renderer, kWidth, kHeight);
    const FragmentSet frags = readFragments(renderer);
    const MeshFrameStats & stats = renderer.meshFrameStats();
    check(stats.droppedFragments == 0, strf("%s: droppedFragments is %u (must be 0)", label.c_str(),
                                            stats.droppedFragments));
    check(frags.fragments.size() == stats.transparentFragments,
          strf("%s: read %zu fragments, stats say %u", label.c_str(), frags.fragments.size(),
               stats.transparentFragments));

    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpuModeOf(mode);
    flags.occlusionDepthBias = 0.0;
    const cpu::CpuMeshCompositeResult ref = cpu::compositeWithFragments(
        frame.tiles, frame.projected, frags.fragments, toCpuLayer(frame.layer), flags);

    Worst rgb;
    Worst alpha;
    compareRgba(image, ref, nullptr, rgb, alpha);
    std::printf("  %s: fragments %u, rgb %s\n", label.c_str(), stats.transparentFragments, describe(rgb).c_str());
    std::printf("  %s: alpha %s\n", label.c_str(), describe(alpha).c_str());
    check(rgb.error <= kTier1Rgb, label + ": Tier 1 rgb " + describe(rgb) + " (tolerance 2e-6)");
    check(alpha.error <= kTier1Alpha, label + ": Tier 1 alpha " + describe(alpha) + " (tolerance 1e-6)");
}

// Tier 1 for a Differentiable frame (Default order). The depth layout channels are compared when
// the renderer has one; a None renderer must refuse readDepth() instead.
void checkTier1Differentiable(const std::string & label, Renderer & renderer, const std::vector<float> & image,
                              DepthLayout layout)
{
    const FrameLists frame = readFrameLists(renderer, kWidth, kHeight);
    const FragmentSet frags = readFragments(renderer);
    check(renderer.meshFrameStats().droppedFragments == 0, label + ": droppedFragments must be 0");
    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpu::CpuMeshMode::Default;
    const cpu::CpuMeshCompositeResult ref = cpu::compositeWithFragments(
        frame.tiles, frame.projected, frags.fragments, toCpuLayer(frame.layer), flags);

    Worst rgb;
    Worst alpha;
    compareRgba(image, ref, nullptr, rgb, alpha);
    check(rgb.error <= kTier1Rgb, label + ": Tier 1 rgb " + describe(rgb) + " (tolerance 2e-6)");
    check(alpha.error <= kTier1Alpha, label + ": Tier 1 alpha " + describe(alpha) + " (tolerance 1e-6)");

    if (layout == DepthLayout::None)
    {
        expectThrowContaining(label + ": readDepth with DepthLayout::None", "DepthLayout::None",
                              [&] { renderer.readDepth(); });
        return;
    }

    const size_t floats = layoutFloats(layout);
    const std::vector<float> depth = renderer.readDepth();
    const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
    check(depth.size() == pixels * floats, label + ": readDepth size is not width*height*n");
    if (depth.size() != pixels * floats)
    {
        return;
    }

    Worst d;
    Worst cov;
    Worst front;
    Worst pad;
    for (size_t p = 0; p < pixels; ++p)
    {
        const double gd = depth[p * floats];
        consider(d, gd, ref.depthSum[p], p, 0, std::fabs(gd - ref.depthSum[p]));
        if (floats >= 2)
        {
            const double gc = depth[p * floats + 1];
            consider(cov, gc, ref.coverage[p], p, 1, std::fabs(gc - ref.coverage[p]));
        }
        if (floats == 4)
        {
            const double gf = depth[p * floats + 2];
            consider(front, gf, ref.frontDepth[p], p, 2, std::fabs(gf - ref.frontDepth[p]));
            const double gp = depth[p * floats + 3];
            consider(pad, gp, 0.0, p, 3, std::fabs(gp));
        }
    }
    check(d.error <= kTier1Depth, label + ": Tier 1 D " + describe(d) + " (tolerance 2e-6)");
    if (floats >= 2)
    {
        check(cov.error <= kTier1Alpha, label + ": Tier 1 coverage " + describe(cov) + " (tolerance 1e-6)");
    }
    if (floats == 4)
    {
        check(front.error <= kTier1Front, label + ": Tier 1 front depth " + describe(front) + " (tolerance 2e-6)");
        check(pad.error == 0.0, label + ": depth pad channel is not zero: " + describe(pad));
    }
}

// Tier 1 over every mode, every depth layout and Differentiable, at one MSAA count.
void tier1(uint32_t msaa)
{
    if (skipMsaaCase(strf("tier1 msaa %u", msaa), msaa))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();
    const std::string tag = strf("tier1 msaa %u", msaa);

    const DepthLayout layouts[] = {DepthLayout::None, DepthLayout::Depth, DepthLayout::DepthCoverage,
                                   DepthLayout::DepthCoverageFront};
    std::vector<std::vector<float>> viewerImages[4];
    std::vector<float> diffImages[4];
    size_t partialFragments = 0;

    for (size_t li = 0; li < 4; ++li)
    {
        const DepthLayout layout = layouts[li];
        auto renderer = makeRenderer(kWidth, kHeight, layout);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, msaa, 0.0f);

        for (SortMode mode : kModes)
        {
            applySort(*renderer, mode);
            renderer->forward(RenderMode::Viewer);
            const std::vector<float> image = renderer->readImage();
            const std::string label = strf("%s layout %s %s viewer", tag.c_str(), layoutName(layout), sortName(mode));
            checkTier1Viewer(label, *renderer, image, mode);
            if (li == 0 && mode == SortMode::Default)
            {
                for (const std::vector<float> & pixel : cpuCoverageMap(glass, camera, msaa))
                {
                    for (float coverage : pixel)
                    {
                        partialFragments += coverage < 1.0f ? 1 : 0;
                    }
                }
            }
            viewerImages[li].push_back(image);
        }

        renderer->forward(RenderMode::Differentiable);
        diffImages[li] = renderer->readImage();
        checkTier1Differentiable(strf("%s layout %s differentiable", tag.c_str(), layoutName(layout)), *renderer,
                                 diffImages[li], layout);
    }

    // Color is identical across depth layouts, for every mode and for Differentiable.
    for (size_t m = 0; m < kModes.size(); ++m)
    {
        for (size_t li = 1; li < 4; ++li)
        {
            check(bitIdentical(viewerImages[li][m], viewerImages[0][m]),
                  strf("%s: viewer %s color differs between layout %s and none on %zu values", tag.c_str(),
                       sortName(kModes[m]), layoutName(layouts[li]),
                       countDifferent(viewerImages[li][m], viewerImages[0][m])));
        }
    }
    for (size_t li = 1; li < 4; ++li)
    {
        check(bitIdentical(diffImages[li], diffImages[0]),
              strf("%s: differentiable color differs between layout %s and none on %zu values", tag.c_str(),
                   layoutName(layouts[li]), countDifferent(diffImages[li], diffImages[0])));
    }

    // MSAA 1 can only give full-coverage fragments; MSAA 4 must give partial ones at the edges.
    if (msaa == 1)
    {
        check(partialFragments == 0, strf("%s: MSAA 1 produced %zu partial fragments", tag.c_str(), partialFragments));
    }
    else
    {
        check(partialFragments > 0, strf("%s: MSAA %u produced no partial fragment", tag.c_str(), msaa));
    }
    std::printf("  %s: partial-coverage fragments (Default, layout none) %zu\n", tag.c_str(), partialFragments);
}

// ---------------------------------------------------------------------------
// Tier 2: the CPU renders the scene end to end.
// ---------------------------------------------------------------------------

// The triangle edges of the scene, as the CPU layer sees them when every triangle is opaque (the
// rasterizer marks edges of non-Blend triangles only).
std::vector<uint8_t> edgeAmbiguity(const MeshScene & scene, const cpu::CpuMeshCamera & camera, uint32_t msaa,
                                   double nearDepth, uint32_t subPixelBits)
{
    MeshScene opaque = scene;
    for (Material & material : opaque.materials)
    {
        material.alphaMode = AlphaMode::Opaque;
    }
    return cpu::rasterizeMeshes(opaque, camera, msaa, nearDepth, subPixelBits).ambiguous;
}

// Tier 2 for one frame. The CPU renders the same splats and scene with its own projection, binning,
// keys, mesh layer and fragments. The GPU image is compared on the non-tie pixels. Returns the rgb
// worst case; gate is false for TileRayDepth, where the error is printed as INFO only.
Worst tier2Check(const std::string & label, Renderer & renderer, const std::vector<float> & image,
                 const std::vector<cpu_reference::SyntheticGaussian> & splats, const Camera & camera,
                 const MeshScene & scene, uint32_t msaa, SortMode mode, bool gate)
{
    const cpu_reference::CpuCamera cpuCamera = cpuCameraOf(camera);
    const cpu::CpuMeshCamera meshCamera = referenceCamera(camera);
    const double nearDepth = static_cast<double>(renderer.meshRenderSettings().nearDepth);
    const uint32_t subPixelBits = renderer.sabercatDevice().properties().limits.subPixelPrecisionBits;

    const cpu::CpuMeshLayer layer = cpu::rasterizeMeshes(scene, meshCamera, msaa, nearDepth, subPixelBits);
    const std::vector<cpu::CpuFragment> fragments =
        cpu::rasterizeTransparentFragments(scene, meshCamera, layer, msaa, nearDepth, subPixelBits);
    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpuModeOf(mode);
    flags.occlusionDepthBias = 0.0;
    const cpu::CpuMeshCompositeResult ref = cpu::tier2Composite(splats, cpuCamera, layer, fragments, flags, nullptr);

    // Visible splat depths, sorted, for the fragment-versus-splat tie test.
    std::vector<double> sortedDepths;
    for (const cpu_reference::SyntheticGaussian & g : splats)
    {
        const cpu_reference::CpuSplat s = cpu_reference::cpuProject(g, cpuCamera);
        if (s.visible)
        {
            sortedDepths.push_back(s.depth);
        }
    }
    std::sort(sortedDepths.begin(), sortedDepths.end());

    const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
    const std::vector<uint8_t> edges = edgeAmbiguity(scene, meshCamera, msaa, nearDepth, subPixelBits);
    std::vector<uint8_t> include(pixels, 1);
    size_t excludedEdges = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        if (edges[p] != 0 || layer.ambiguous[p] != 0)
        {
            include[p] = 0;
            ++excludedEdges;
        }
    }
    size_t excludedTies = 0;
    for (const cpu::CpuFragment & f : fragments)
    {
        const size_t p = static_cast<size_t>(f.y) * kWidth + f.x;
        const double depth = static_cast<double>(f.depth);
        const double tolerance = kTieRelative * std::fabs(depth);
        const auto low = std::lower_bound(sortedDepths.begin(), sortedDepths.end(), depth - tolerance);
        if (include[p] != 0 && low != sortedDepths.end() && *low <= depth + tolerance)
        {
            include[p] = 0;
            ++excludedTies;
        }
    }
    size_t interior = 0;
    for (uint8_t v : include)
    {
        interior += v;
    }
    std::printf("  %s: interior %zu, excluded %zu (edge or ambiguous) and %zu (fragment-splat tie)\n", label.c_str(),
                interior, excludedEdges, excludedTies);
    check(interior > 0, label + ": no interior pixels to compare");

    Worst rgb;
    Worst alpha;
    compareRgba(image, ref, &include, rgb, alpha);
    std::printf("  %s: rgb %s\n", label.c_str(), describe(rgb).c_str());
    std::printf("  %s: alpha %s\n", label.c_str(), describe(alpha).c_str());
    if (gate)
    {
        check(rgb.error <= kTier2, label + ": Tier 2 rgb " + describe(rgb) + " (tolerance 1e-3)");
        check(alpha.error <= kTier2, label + ": Tier 2 alpha " + describe(alpha) + " (tolerance 1e-3)");
    }
    else
    {
        std::printf("  %s: INFO (not gated): TileRayDepth keys may disagree with a depth-ordered CPU model\n",
                    label.c_str());
    }
    return rgb;
}

// Tier 2 over every mode, with the splats and the glass fixture.
void tier2(uint32_t msaa)
{
    if (skipMsaaCase(strf("tier2 msaa %u", msaa), msaa))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const std::vector<cpu_reference::SyntheticGaussian> cpuSplats = cpuGaussiansOf(splats);
    const MeshScene glass = glassScene();

    for (SortMode mode : kModes)
    {
        const std::string label = strf("tier2 msaa %u %s", msaa, sortName(mode));
        // A fresh renderer per mode, so Stable's first frame starts from the sentinel keys as the CPU does.
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, msaa, 0.0f);
        applySort(*renderer, mode);
        renderer->forward(RenderMode::Viewer);
        const std::vector<float> image = renderer->readImage();
        check(renderer->meshFrameStats().droppedFragments == 0, label + ": droppedFragments must be 0");
        check(renderer->meshFrameStats().transparentFragments > 0, label + ": the frame stored no fragments");
        tier2Check(label, *renderer, image, cpuSplats, camera, glass, msaa, mode, mode != SortMode::TileRayDepth);

        // Non-vacuity: the glass must change the splat-only image, or the comparison above proves nothing.
        if (mode == SortMode::Default)
        {
            auto splatOnly = makeRenderer(kWidth, kHeight, DepthLayout::None);
            loadFrame(*splatOnly, camera, &splats, nullptr);
            applySettings(*splatOnly, msaa, 0.0f);
            applySort(*splatOnly, mode);
            splatOnly->forward(RenderMode::Viewer);
            const size_t changed = countDifferent(image, splatOnly->readImage());
            std::printf("  %s: glass changes %zu of %zu values against the splat-only frame\n", label.c_str(), changed,
                        image.size());
            check(changed > 0, label + ": the glass does not change the image");
        }
    }
}

// ---------------------------------------------------------------------------
// Cases.
// ---------------------------------------------------------------------------

// Regrow: a tiny capacity overflows on the first frame, the frame runs a second submission, and
// its result is bit-identical to the frame with the default capacity.
void caseRegrow()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    auto base = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*base, camera, &splats, &glass);
    applySettings(*base, 1, 0.0f);
    applySort(*base, SortMode::Default);
    base->forward(RenderMode::Viewer);
    const std::vector<float> baseImage = base->readImage();
    const uint32_t baseFragments = base->meshFrameStats().transparentFragments;
    check(baseFragments > 0, "regrow: the base frame stored no fragments");

    auto tiny = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*tiny, camera, &splats, &glass);
    applySettings(*tiny, 1, 0.0f);
    applySort(*tiny, SortMode::Default);
    tiny->setTransparentFragmentCapacityForTest(64);
    tiny->forward(RenderMode::Viewer);
    const std::vector<float> tinyImage = tiny->readImage();
    const MeshFrameStats & stats = tiny->meshFrameStats();
    std::printf("  regrow: capacity 64, fragments %u, regrow submissions %u, dropped %u\n",
                stats.transparentFragments, stats.regrowSubmissions, stats.droppedFragments);
    check(stats.regrowSubmissions >= 1, strf("regrow: regrowSubmissions is %u (need >= 1)", stats.regrowSubmissions));
    check(stats.droppedFragments == 0, strf("regrow: dropped %u fragments (must be 0)", stats.droppedFragments));
    check(stats.transparentFragments == baseFragments,
          strf("regrow: %u fragments, base has %u", stats.transparentFragments, baseFragments));
    check(bitIdentical(tinyImage, baseImage),
          strf("regrow: image differs from the default-capacity render on %zu values",
               countDifferent(tinyImage, baseImage)));
    checkTier1Viewer("regrow tiny Default", *tiny, tinyImage, SortMode::Default);
}

// Determinism: two fresh renders and a repeated forward on one renderer are bit-identical, for the
// non-coplanar fixture, in every mode and in Differentiable.
void caseDeterminism()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    for (SortMode mode : kModes)
    {
        std::vector<float> first;
        std::vector<float> second;
        std::vector<float> repeat;
        {
            auto a = makeRenderer(kWidth, kHeight, DepthLayout::None);
            loadFrame(*a, camera, &splats, &glass);
            applySettings(*a, 1, 0.0f);
            applySort(*a, mode);
            a->forward(RenderMode::Viewer);
            first = a->readImage();
            a->forward(RenderMode::Viewer);
            repeat = a->readImage();
        }
        {
            auto b = makeRenderer(kWidth, kHeight, DepthLayout::None);
            loadFrame(*b, camera, &splats, &glass);
            applySettings(*b, 1, 0.0f);
            applySort(*b, mode);
            b->forward(RenderMode::Viewer);
            second = b->readImage();
        }
        check(bitIdentical(first, second),
              strf("determinism %s: two renders differ on %zu values", sortName(mode), countDifferent(first, second)));
        check(bitIdentical(first, repeat),
              strf("determinism %s: a repeated forward differs on %zu values", sortName(mode),
                   countDifferent(first, repeat)));
    }

    if (skipMsaaCase("determinism differentiable msaa 4", 4))
    {
        return;
    }
    std::vector<float> diffA;
    std::vector<float> diffB;
    for (int run = 0; run < 2; ++run)
    {
        auto r = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
        loadFrame(*r, camera, &splats, &glass);
        applySettings(*r, 4, 0.0f);
        r->forward(RenderMode::Differentiable);
        (run == 0 ? diffA : diffB) = r->readImage();
    }
    check(bitIdentical(diffA, diffB), strf("determinism differentiable msaa 4: differs on %zu values",
                                           countDifferent(diffA, diffB)));
    std::printf("  determinism: 3 modes (fresh and repeated) and differentiable msaa 4 checked\n");
}

// Splat at a fragment's depth, splat first: the stable sort keeps splat slots before fragment
// slots at an equal key (plan 3.2). The fixture is built from the GPU's own fragment depth, so the
// two keys are the same float.
void caseSplatTie()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const glm::mat4 identity(1.0f);

    // Pass 1: fragments only. Pick a pixel near the center covered by exactly one fragment.
    MeshBuilder fb;
    const uint32_t blue = fb.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
    fb.addInstance(tiltedQuad(-3.0f, 3.0f, -3.0f, 3.0f, -2.0f, 0.0f, blue), identity, true);
    const MeshScene flat = fb.scene;

    auto probe = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*probe, camera, nullptr, &flat);
    applySettings(*probe, 1, 0.0f);
    probe->forward(RenderMode::Viewer);
    const FragmentSet probeFrags = readFragments(*probe);

    std::vector<uint32_t> perPixel(static_cast<size_t>(kWidth) * kHeight, 0);
    for (const cpu::CpuFragment & f : probeFrags.fragments)
    {
        perPixel[static_cast<size_t>(f.y) * kWidth + f.x] += 1;
    }
    int64_t bestX = -1;
    int64_t bestY = -1;
    int64_t bestDistance = std::numeric_limits<int64_t>::max();
    for (int64_t y = 0; y < kHeight; ++y)
    {
        for (int64_t x = 0; x < kWidth; ++x)
        {
            const int64_t dx = x - kWidth / 2;
            const int64_t dy = y - kHeight / 2;
            const int64_t distance = dx * dx + dy * dy;
            if (perPixel[static_cast<size_t>(y) * kWidth + x] == 1 && distance < bestDistance)
            {
                bestDistance = distance;
                bestX = x;
                bestY = y;
            }
        }
    }
    check(bestX >= 0, "splat tie: no pixel with exactly one fragment");
    if (bestX < 0)
    {
        return;
    }
    float depth = 0.0f;
    for (const cpu::CpuFragment & f : probeFrags.fragments)
    {
        if (f.x == static_cast<uint32_t>(bestX) && f.y == static_cast<uint32_t>(bestY))
        {
            depth = f.depth;
        }
    }

    // Pass 2: one splat whose camera depth is the fragment's depth float exactly. The identity
    // camera makes the splat's depth -z, so the stored value is the same float.
    GaussianSet set;
    Xorshift32 rng(0x7E5C0001u);
    appendGaussian(set, rng, glm::vec3(0.0f, 0.0f, -depth), glm::vec3(0.3f), 1.0f);
    auto r = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*r, camera, &set, &flat);
    applySettings(*r, 1, 0.0f);
    applySort(*r, SortMode::Default);
    r->forward(RenderMode::Viewer);
    const std::vector<float> image = r->readImage();
    const FrameLists frame = readFrameLists(*r, kWidth, kHeight);
    const FragmentSet frags = readFragments(*r);

    const bool prerequisite = frame.projected.size() == 1 && frame.projected[0].depth == depth;
    std::printf("  splat tie: pixel (%lld, %lld), fragment depth %.9g, splat depth %.9g\n",
                static_cast<long long>(bestX), static_cast<long long>(bestY), static_cast<double>(depth),
                frame.projected.empty() ? 0.0 : static_cast<double>(frame.projected[0].depth));
    check(prerequisite, "splat tie: the splat's stored depth is not the fragment's depth float");

    const uint32_t tilesX = dispatchGroups(kWidth, kTileSize);
    const size_t tile = static_cast<size_t>(bestY / kTileSize) * tilesX + static_cast<size_t>(bestX / kTileSize);
    const TileRange range = frame.tiles.tileRanges[tile];
    int64_t splatPosition = -1;
    int64_t fragmentPosition = -1;
    for (uint32_t pos = range.first; pos < range.last; ++pos)
    {
        const uint32_t value = frame.tiles.sortedValues[pos];
        if (value == 0u)
        {
            splatPosition = pos;
        }
        else if ((value & 0x80000000u) != 0u)
        {
            check((value & 0x7FFFFFFFu) < frags.fragments.size(), "splat tie: a list value names a missing fragment");
            if ((value & 0x7FFFFFFFu) >= frags.fragments.size())
            {
                break;
            }
            const cpu::CpuFragment & f = frags.fragments[value & 0x7FFFFFFFu];
            if (f.x == static_cast<uint32_t>(bestX) && f.y == static_cast<uint32_t>(bestY) && fragmentPosition < 0)
            {
                fragmentPosition = pos;
            }
        }
    }
    check(splatPosition >= 0 && fragmentPosition >= 0, "splat tie: the splat or the fragment is not in the tile list");
    check(splatPosition < fragmentPosition,
          strf("splat tie: the fragment (position %lld) sorts before the splat (position %lld)",
               static_cast<long long>(fragmentPosition), static_cast<long long>(splatPosition)));
    std::printf("  splat tie: list positions splat %lld, fragment %lld\n", static_cast<long long>(splatPosition),
                static_cast<long long>(fragmentPosition));
    checkTier1Viewer("splat tie Default", *r, image, SortMode::Default);
}

// Coplanar transparent quads: no fixed order at equal depth (plan 3.2), so this is Tier 1 only and
// is excluded from determinism. Tier 1 still holds, because it uses the GPU's own order.
void caseCoplanar()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t a = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.2f, 0.2f), 0.3f));
    const uint32_t c = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.2f, 0.9f), 0.6f));
    b.addInstance(tiltedQuad(-1.6f, 1.6f, -1.3f, 1.3f, -3.0f, 0.0f, a), glm::mat4(1.0f), true);
    b.addInstance(tiltedQuad(-1.6f, 1.6f, -1.3f, 1.3f, -3.0f, 0.0f, c), glm::mat4(1.0f), true);
    const MeshScene coplanar = b.scene;

    for (uint32_t msaa : {1u, 4u})
    {
        if (skipMsaaCase(strf("coplanar msaa %u", msaa), msaa))
        {
            continue;
        }
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &coplanar);
        applySettings(*renderer, msaa, 0.0f);
        applySort(*renderer, SortMode::Default);
        renderer->forward(RenderMode::Viewer);
        const std::vector<float> image = renderer->readImage();
        const FragmentSet frags = readFragments(*renderer);

        // Count the pixels where two fragments share a depth, for the report only.
        std::vector<float> depthsAt(static_cast<size_t>(kWidth) * kHeight, -1.0f);
        size_t equalDepthPixels = 0;
        for (const cpu::CpuFragment & f : frags.fragments)
        {
            const size_t p = static_cast<size_t>(f.y) * kWidth + f.x;
            if (depthsAt[p] == f.depth)
            {
                ++equalDepthPixels;
            }
            depthsAt[p] = f.depth;
        }
        std::printf("  coplanar msaa %u: pixels with two fragments at equal depth %zu (excluded from determinism)\n",
                    msaa, equalDepthPixels);
        check(equalDepthPixels > 0, strf("coplanar msaa %u: no equal-depth pixel was produced", msaa));
        checkTier1Viewer(strf("coplanar msaa %u Default", msaa), *renderer, image, SortMode::Default);
    }
}

// A BLEND quad split on its diagonal, at MSAA 1 and 4. The two triangles share the diagonal, so the
// seam pixels hold two fragments with equal depth and equal tile. Their order comes from the tie
// word, so every frame of a mode must be bit-identical: 40 forwards on one renderer, and 10 fresh
// renderers, all compared with the first frame. Tier 1 must hold on that frame.
void caseSharedDiagonal()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.3f, 0.2f), 0.5f));
    b.addInstance(tiltedQuad(-1.6f, 1.6f, -1.3f, 1.3f, -3.0f, 0.0f, m), glm::mat4(1.0f), true);
    const MeshScene quad = b.scene;
    constexpr uint32_t kRepeated = 40;
    constexpr uint32_t kFresh = 10;

    for (uint32_t msaa : {1u, 4u})
    {
        if (skipMsaaCase(strf("shared diagonal msaa %u", msaa), msaa))
        {
            continue;
        }
        for (SortMode mode : kModes)
        {
            const std::string label = strf("shared diagonal msaa %u %s", msaa, sortName(mode));
            std::vector<float> reference;
            const auto compare = [&](const std::vector<float> & image, const char * how)
            {
                if (reference.empty())
                {
                    reference = image;
                    return;
                }
                check(bitIdentical(image, reference),
                      strf("%s: a %s frame differs from the first on %zu values", label.c_str(), how,
                           countDifferent(image, reference)));
            };

            auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
            loadFrame(*renderer, camera, &splats, &quad);
            applySettings(*renderer, msaa, 0.0f);
            applySort(*renderer, mode);
            std::vector<float> last;
            for (uint32_t i = 0; i < kRepeated; ++i)
            {
                renderer->forward(RenderMode::Viewer);
                last = renderer->readImage();
                compare(last, "repeated");
            }
            // The seam must really hold equal-depth fragments, or the case checks nothing. At MSAA 1
            // no pixel center is covered by both triangles, so the check is for MSAA 4 only.
            const FragmentSet frags = readFragments(*renderer);
            std::vector<float> depthsAt(static_cast<size_t>(kWidth) * kHeight, -1.0f);
            size_t equalDepthPixels = 0;
            for (const cpu::CpuFragment & f : frags.fragments)
            {
                const size_t p = static_cast<size_t>(f.y) * kWidth + f.x;
                if (depthsAt[p] == f.depth)
                {
                    ++equalDepthPixels;
                }
                depthsAt[p] = f.depth;
            }
            if (msaa == 4)
            {
                check(equalDepthPixels > 0, strf("%s: no equal-depth seam pixel was produced", label.c_str()));
            }
            checkTier1Viewer(label + " tier 1", *renderer, last, mode);

            for (uint32_t i = 0; i < kFresh; ++i)
            {
                auto fresh = makeRenderer(kWidth, kHeight, DepthLayout::None);
                loadFrame(*fresh, camera, &splats, &quad);
                applySettings(*fresh, msaa, 0.0f);
                applySort(*fresh, mode);
                fresh->forward(RenderMode::Viewer);
                compare(fresh->readImage(), "fresh");
            }
            std::printf("  %s: %u repeated and %u fresh frames, %zu equal-depth seam pixels\n", label.c_str(),
                        kRepeated, kFresh, equalDepthPixels);
        }
    }
}

// A fragment behind the opaque layer at an MSAA 4 edge pixel: the behind walk (plan 5). Tier 1 must
// hold there, and the case must actually produce such a pixel.
void caseBehindOpaque()
{
    if (skipMsaaCase("behind_opaque_msaa4_edge", 4))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t opaque = b.addMaterial(opaqueMaterial(glm::vec3(0.8f, 0.4f, 0.2f)));
    b.addInstance(tiltedQuad(-1.6f, 0.4f, -1.4f, 1.4f, -3.4f, 0.5f, opaque), glm::mat4(1.0f), true);
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
    b.addInstance(tiltedQuad(-3.0f, 3.0f, -3.0f, 3.0f, -6.0f, 0.0f, glass), glm::mat4(1.0f), true);
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, &splats, &scene);
    applySettings(*renderer, 4, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> image = renderer->readImage();
    const MeshLayerReadback layer = renderer->readMeshLayer();
    const FragmentSet frags = readFragments(*renderer);

    size_t behindEdge = 0;
    for (const cpu::CpuFragment & f : frags.fragments)
    {
        const size_t p = static_cast<size_t>(f.y) * kWidth + f.x;
        const float cov = layer.coverage[p];
        if (cov > 0.0f && cov < 1.0f && static_cast<double>(f.depth) > static_cast<double>(layer.depth[p]))
        {
            ++behindEdge;
        }
    }
    std::printf("  behind-opaque msaa 4: fragments behind the opaque layer at edge pixels %zu\n", behindEdge);
    check(behindEdge > 0, "behind-opaque msaa 4: no fragment sits behind the opaque layer at an edge pixel");
    checkTier1Viewer("behind-opaque msaa 4 Default", *renderer, image, SortMode::Default);
}

// Alpha below 1/255 is no fragment (plan 3.1.3); a control with the same geometry at alpha 0.5 is.
void caseAlphaBelow()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const MeshScene faint = singleGlassScene(0.003f);
    const MeshScene control = singleGlassScene(0.5f);

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, nullptr, &faint);
    applySettings(*renderer, 1, 0.0f);
    renderer->forward(RenderMode::Viewer);
    check(renderer->meshFrameStats().transparentFragments == 0,
          strf("alpha 0.003: %u fragments (must be 0)", renderer->meshFrameStats().transparentFragments));
    expectThrowContaining("alpha 0.003 readTransparentFragments", "had no transparent mesh fragments",
                          [&] { renderer->readTransparentFragments(); });

    auto other = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*other, camera, nullptr, &control);
    applySettings(*other, 1, 0.0f);
    other->forward(RenderMode::Viewer);
    check(other->meshFrameStats().transparentFragments > 0, "alpha 0.5 control: no fragments");
    std::printf("  alpha below 1/255: 0 fragments; alpha 0.5 control: %u fragments\n",
                other->meshFrameStats().transparentFragments);
}

// Alpha 1 BLEND: every fragment has alpha 1 and Tier 1 holds.
void caseAlphaOne()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene opaqueLike = singleGlassScene(1.0f);

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, &splats, &opaqueLike);
    applySettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> image = renderer->readImage();
    const FragmentSet frags = readFragments(*renderer);
    size_t notOne = 0;
    for (const cpu::CpuFragment & f : frags.fragments)
    {
        notOne += f.alpha != 1.0f ? 1 : 0;
    }
    check(!frags.fragments.empty(), "alpha 1: no fragments");
    check(notOne == 0, strf("alpha 1: %zu fragments are not alpha 1", notOne));
    std::printf("  alpha 1 BLEND: %zu fragments, %zu not alpha 1\n", frags.fragments.size(), notOne);
    checkTier1Viewer("alpha 1 Default", *renderer, image, SortMode::Default);
}

// The capacity edge: maxTransparentFragments = the exact fragment count drops nothing; one fewer
// drops exactly one and reports the raw count.
void caseCapacityExact()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, &splats, &glass);
    applySettings(*renderer, 1, 0.0f, kDefaultCap);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> base = renderer->readImage();
    const uint32_t exact = renderer->meshFrameStats().transparentFragments;
    check(exact > 0 && renderer->meshFrameStats().droppedFragments == 0, "capacity: the base frame must store all");

    applySettings(*renderer, 1, 0.0f, exact);
    renderer->forward(RenderMode::Viewer);
    const MeshFrameStats atExact = renderer->meshFrameStats();
    const std::vector<float> atExactImage = renderer->readImage();
    std::printf("  capacity = %u: stored %u, dropped %u\n", exact, atExact.transparentFragments,
                atExact.droppedFragments);
    check(atExact.transparentFragments == exact && atExact.droppedFragments == 0,
          strf("capacity exact: stored %u dropped %u (want %u and 0)", atExact.transparentFragments,
               atExact.droppedFragments, exact));
    check(bitIdentical(atExactImage, base), "capacity exact: image differs from the base render");
    checkTier1Viewer("capacity exact Default", *renderer, atExactImage, SortMode::Default);

    applySettings(*renderer, 1, 0.0f, exact - 1);
    renderer->forward(RenderMode::Viewer);
    const MeshFrameStats oneFewer = renderer->meshFrameStats();
    const uint32_t raw = renderer->readTransparentFragments().rawCount;
    std::printf("  capacity = %u: stored %u, dropped %u, raw %u\n", exact - 1, oneFewer.transparentFragments,
                oneFewer.droppedFragments, raw);
    check(oneFewer.droppedFragments == 1 && oneFewer.transparentFragments == exact - 1,
          strf("capacity one fewer: stored %u dropped %u (want %u and 1)", oneFewer.transparentFragments,
               oneFewer.droppedFragments, exact - 1));
    check(raw == exact, strf("capacity one fewer: raw count %u (want %u)", raw, exact));
}

// Mesh-only with BLEND (no Gaussians), in every mode and at MSAA 1 and 4. The CPU composites the
// scene's own fragments (no splats), so the comparison is Tier 2 with an empty splat set.
void caseMeshOnly()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const MeshScene glass = glassScene();
    const std::vector<cpu_reference::SyntheticGaussian> noSplats;

    for (uint32_t msaa : {1u, 4u})
    {
        if (skipMsaaCase(strf("mesh-only msaa %u", msaa), msaa))
        {
            continue;
        }
        for (SortMode mode : kModes)
        {
            const std::string label = strf("mesh-only msaa %u %s", msaa, sortName(mode));
            auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
            loadFrame(*renderer, camera, nullptr, &glass);
            applySettings(*renderer, msaa, 0.0f);
            applySort(*renderer, mode);
            renderer->forward(RenderMode::Viewer);
            const std::vector<float> image = renderer->readImage();
            check(renderer->meshFrameStats().transparentFragments > 0, label + ": no fragments");
            check(renderer->meshFrameStats().droppedFragments == 0, label + ": droppedFragments must be 0");
            tier2Check(label, *renderer, image, noSplats, camera, glass, msaa, mode, mode != SortMode::TileRayDepth);
        }
    }
}

// Highlight active with glass: the tint is applied to the splats after projection, so it does not
// change the fragments, and Tier 1 must still hold with fragments and the highlight on.
void caseHighlight()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet set = glassCloud();
    const MeshScene glass = glassScene();

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    GaussianCloud cloud(renderer->sabercatDevice());
    uploadSet(cloud, set);
    renderer->mergeLayersOnGpu({{&cloud, LayerTransform{}}});
    renderer->setCamera(camera);
    renderer->addMeshes(glass);
    applySettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);

    renderer->forward(RenderMode::Viewer);
    const std::vector<float> base = renderer->readImage();
    checkTier1Viewer("highlight base", *renderer, base, SortMode::Default);

    const auto maskOf = [&](uint32_t first, uint32_t last) {
        std::vector<uint32_t> words((set.count() + 31) / 32, 0u);
        for (uint32_t i = first; i < last; ++i)
        {
            words[i >> 5] |= 1u << (i & 31u);
        }
        return words;
    };
    SelectionMask mask(renderer->sabercatDevice(), set.count());
    HighlightSettings highlight;
    highlight.enabled = 1;
    highlight.tint[0] = 1.0f;
    highlight.tint[1] = 0.0f;
    highlight.tint[2] = 0.0f;
    highlight.tint[3] = 1.0f;
    mask.upload(maskOf(0, 1500));
    renderer->setSelectionHighlight({mask.view()}, highlight);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> tinted = renderer->readImage();
    const size_t changed = countDifferent(tinted, base);
    std::printf("  highlight with glass: %zu values differ from the base\n", changed);
    check(changed > 0, "highlight with glass: the tint did not change the image");
    check(renderer->meshFrameStats().transparentFragments > 0, "highlight with glass: no fragments");
    checkTier1Viewer("highlight with glass Default", *renderer, tinted, SortMode::Default);
}

// Refusals, each with its named message. PixelWindow and Hybrid cannot take transparent meshes,
// and the SHDegree debug view cannot read a fragment frame.
void caseRefused()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    for (SortMode mode : {SortMode::PixelWindow, SortMode::Hybrid})
    {
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, 0.0f);
        applySort(*renderer, mode);
        expectThrowContaining(strf("refused %s with blend", sortName(mode)), "does not support transparent meshes",
                              [&] { renderer->forward(RenderMode::Viewer); });
    }

    {
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, 0.0f);
        applySort(*renderer, SortMode::Default);
        renderer->forward(RenderMode::Viewer);
        check(renderer->meshFrameStats().transparentFragments > 0, "refused SHDegree: the frame has no fragments");
        expectThrowContaining("refused SHDegree debug view", "transparent mesh fragments",
                              [&] { renderer->readDebugView(DebugView::SHDegree); });
    }
    std::printf("  refusals: PixelWindow, Hybrid and SHDegree checked\n");
}

// WeightedOIT renders a visible BLEND frame in Viewer Default order (plan 3.11.7). Its frame keeps
// no fragment lists, so readTransparentFragments() refuses, and switching back to SortedLists must
// reproduce the earlier sorted image bit for bit.
void caseWeightedOitRenders()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();
    const uint32_t sortedMode = static_cast<uint32_t>(MeshTransparencyMode::SortedLists);
    const uint32_t oitMode = static_cast<uint32_t>(MeshTransparencyMode::WeightedOIT);

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, &splats, &glass);
    applySettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> sorted = renderer->readImage();
    check(renderer->meshFrameStats().transparentFragments > 0, "weighted OIT: the sorted reference has no fragments");
    check(renderer->meshFrameStats().effectiveTransparencyMode == sortedMode,
          "weighted OIT: the sorted reference must report SortedLists");

    applySettings(*renderer, 1, 0.0f, kDefaultCap, MeshTransparencyMode::WeightedOIT);
    renderer->forward(RenderMode::Viewer);
    const MeshFrameStats & oit = renderer->meshFrameStats();
    check(oit.effectiveTransparencyMode == oitMode, "weighted OIT: the frame must report WeightedOIT");
    check(oit.droppedFragments == 0, strf("weighted OIT: droppedFragments is %u (must be 0)", oit.droppedFragments));
    check(oit.transparentFragments == 0, strf("weighted OIT: %u fragments stored (must be 0)", oit.transparentFragments));
    expectThrowContaining("weighted OIT fragment readback", "had no transparent mesh fragments",
                          [&] { renderer->readTransparentFragments(); });

    applySettings(*renderer, 1, 0.0f, kDefaultCap, MeshTransparencyMode::SortedLists);
    renderer->forward(RenderMode::Viewer);
    check(renderer->meshFrameStats().effectiveTransparencyMode == sortedMode,
          "weighted OIT: switching back must report SortedLists");
    check(bitIdentical(renderer->readImage(), sorted),
          "weighted OIT: SortedLists after WeightedOIT must match the earlier sorted image bit for bit");
}

// A MASK primitive stays on the opaque path: no fragments, no transparent draws.
void caseMaskOpaque()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    Material mask;
    mask.baseColorFactor = glm::vec4(0.8f, 0.6f, 0.3f, 1.0f);
    mask.alphaMode = AlphaMode::Mask;
    mask.alphaCutoff = 0.5f;
    const uint32_t m = b.addMaterial(mask);
    b.addInstance(tiltedQuad(-1.6f, 1.6f, -1.4f, 1.4f, -3.0f, 0.2f, m), glm::mat4(1.0f), true);
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, &splats, &scene);
    applySettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> image = renderer->readImage();
    const MeshFrameStats & stats = renderer->meshFrameStats();
    std::printf("  mask: opaque draws %u, transparent draws %u, fragments %u\n", stats.opaqueDraws,
                stats.transparentDraws, stats.transparentFragments);
    check(stats.transparentDraws == 0, strf("mask: %u transparent draws (must be 0)", stats.transparentDraws));
    check(stats.transparentFragments == 0, strf("mask: %u fragments (must be 0)", stats.transparentFragments));
    check(stats.opaqueDraws >= 1, "mask: the MASK primitive was not drawn on the opaque path");
    checkTier1Viewer("mask opaque Default", *renderer, image, SortMode::Default);
}

// 1x versus 4x in the interior: where every 4x fragment at a pixel has full coverage and the 1x
// pixel has the same fragments in the same depth order, the colors are bit-equal. Edge pixels
// differ by design.
void caseInteriorOneVsFour()
{
    if (skipMsaaCase("interior_1x_vs_4x", 4))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const MeshScene glass = glassScene();
    const size_t pixels = static_cast<size_t>(kWidth) * kHeight;

    struct Frame
    {
        std::vector<float> image;
        std::vector<std::vector<cpu::CpuFragment>> perPixel;
    };
    const auto render = [&](uint32_t msaa) {
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, nullptr, &glass);
        applySettings(*renderer, msaa, 0.0f);
        renderer->forward(RenderMode::Viewer);
        Frame out;
        out.image = renderer->readImage();
        out.perPixel.resize(pixels);
        for (const cpu::CpuFragment & f : readFragments(*renderer).fragments)
        {
            out.perPixel[static_cast<size_t>(f.y) * kWidth + f.x].push_back(f);
        }
        return out;
    };
    const Frame one = render(1);
    const Frame four = render(4);
    const std::vector<std::vector<float>> coverage4 = cpuCoverageMap(glass, camera, 4);

    size_t interior = 0;
    size_t mismatched = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        std::vector<cpu::CpuFragment> a = one.perPixel[p];
        std::vector<cpu::CpuFragment> b = four.perPixel[p];
        if (a.empty() || a.size() != b.size())
        {
            continue;
        }
        bool full = true;
        for (float coverage : coverage4[p])
        {
            full = full && coverage == 1.0f;
        }
        if (!full)
        {
            continue;
        }
        const auto byDepth = [](const cpu::CpuFragment & x, const cpu::CpuFragment & y) { return x.depth < y.depth; };
        std::sort(a.begin(), a.end(), byDepth);
        std::sort(b.begin(), b.end(), byDepth);
        bool sameOrder = true;
        for (size_t i = 0; i < a.size(); ++i)
        {
            sameOrder = sameOrder && a[i].alpha == b[i].alpha && a[i].color[0] == b[i].color[0]
                        && a[i].color[1] == b[i].color[1] && a[i].color[2] == b[i].color[2];
        }
        if (!sameOrder)
        {
            continue;
        }
        ++interior;
        for (size_t c = 0; c < 4; ++c)
        {
            mismatched += std::memcmp(&one.image[4 * p + c], &four.image[4 * p + c], sizeof(float)) != 0 ? 1 : 0;
        }
    }
    std::printf("  1x vs 4x: interior pixels %zu, mismatched values %zu\n", interior, mismatched);
    check(interior > 0, "1x vs 4x: no interior pixel to compare");
    check(mismatched == 0, strf("1x vs 4x: %zu interior values differ", mismatched));
}

// Known MSAA seam (plan 5, documented): two triangles sharing a diagonal give a 2-of-4 split at the
// seam pixels, so alpha 0.4375 instead of 0.5 for a 0.5 quad. Interior pixels are exact. The CPU
// reference models per-triangle fragments, so it must agree on the seam too.
void caseMsaaSeam()
{
    if (skipMsaaCase("msaa4_seam", 4))
    {
        return;
    }
    // Identity camera, depth 2. The quad's diagonal runs through the pixel centers (k, k) on the
    // screen, so each seam pixel has two samples on each side.
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const float d = 2.0f;
    const auto toCamera = [&](float u, float v) {
        const float x = (u - camera.cx) * d / camera.fx;
        const float y = (camera.cy - v) * d / camera.fy;
        return glm::vec3(x, y, -d);
    };
    const glm::vec3 p0 = toCamera(10.0f, 10.0f); // top-left
    const glm::vec3 p1 = toCamera(70.0f, 10.0f); // top-right
    const glm::vec3 p2 = toCamera(70.0f, 70.0f); // bottom-right
    const glm::vec3 p3 = toCamera(10.0f, 70.0f); // bottom-left

    MeshBuilder b;
    const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
    std::vector<Tri> tris;
    tris.push_back(makeTri(p0, p3, p2, m));
    tris.push_back(makeTri(p0, p2, p1, m));
    b.addInstance(tris, glm::mat4(1.0f), true);
    const MeshScene seam = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    loadFrame(*renderer, camera, nullptr, &seam);
    applySettings(*renderer, 4, 0.0f);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> image = renderer->readImage();
    const FragmentSet frags = readFragments(*renderer);

    // The GPU's fragment count per pixel must match the CPU's for every pixel.
    const std::vector<std::vector<float>> cpuCoverage = cpuCoverageMap(seam, camera, 4);
    std::vector<size_t> gpuCount(static_cast<size_t>(kWidth) * kHeight, 0);
    for (const cpu::CpuFragment & f : frags.fragments)
    {
        gpuCount[static_cast<size_t>(f.y) * kWidth + f.x] += 1;
    }
    size_t countMismatch = 0;
    for (size_t p = 0; p < gpuCount.size(); ++p)
    {
        countMismatch += gpuCount[p] != cpuCoverage[p].size() ? 1 : 0;
    }
    check(countMismatch == 0, strf("MSAA seam: %zu pixels have a GPU fragment count that differs from the CPU",
                                   countMismatch));

    const double seamExpected = 1.0 - (1.0 - 0.25) * (1.0 - 0.25);
    size_t seamPixels = 0;
    size_t seamMatches = 0;
    double seamWorst = 0.0;
    size_t interior = 0;
    size_t interiorMatches = 0;
    for (size_t p = 0; p < cpuCoverage.size(); ++p)
    {
        const std::vector<float> & list = cpuCoverage[p];
        if (list.size() == 2 && list[0] == 0.5f && list[1] == 0.5f)
        {
            ++seamPixels;
            const double err = std::fabs(static_cast<double>(image[4 * p + 3]) - seamExpected);
            seamWorst = std::max(seamWorst, err);
            seamMatches += err <= 1e-6 ? 1 : 0;
        }
        else if (list.size() == 1 && list[0] == 1.0f)
        {
            ++interior;
            const double err = std::fabs(static_cast<double>(image[4 * p + 3]) - 0.5);
            interiorMatches += err <= 1e-6 ? 1 : 0;
        }
    }
    std::printf("  MSAA 4 seam: %zu seam pixels (alpha 0.4375 expected, worst error %.3g, %zu within 1e-6)\n",
                seamPixels, seamWorst, seamMatches);
    std::printf("  MSAA 4 interior: %zu full-coverage pixels, %zu with alpha 0.5 within 1e-6\n", interior,
                interiorMatches);
    check(seamPixels > 0, "MSAA seam: no two-fragment seam pixel was produced");
    check(seamMatches == seamPixels, strf("MSAA seam: %zu of %zu seam pixels are not 0.4375", seamPixels - seamMatches,
                                          seamPixels));
    check(interior > 0 && interiorMatches == interior, "MSAA seam: interior alpha is not exactly 0.5");

    // The GPU and the CPU agree on the seam: the CPU's per-triangle fragments give the same image.
    tier2Check("MSAA 4 seam (mesh-only)", *renderer, image, {}, camera, seam, 4, SortMode::Default, true);
}

// True in an AddressSanitizer build, whose instrumentation makes wall-clock timing meaningless.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAddressSanitizerBuild = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kAddressSanitizerBuild = true;
#else
constexpr bool kAddressSanitizerBuild = false;
#endif
#else
constexpr bool kAddressSanitizerBuild = false;
#endif

// True when the renderer runs on a CPU (software) Vulkan device, such as lavapipe.
bool isSoftwareDevice(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    return properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

// Performance (Release only): the transparent merge (generate, bin, sort, raster) per 1M fragments,
// measured as the forward time with the quads visible minus the same frame with them invisible,
// both over kPerfFrames after kPerfWarmup. The stage timings cover the ForwardPass submission,
// whose sort stage includes the fragment stages, so the total difference is the cost.
void casePerformance()
{
#ifdef NDEBUG
    struct Size
    {
        uint32_t width;
        uint32_t height;
        double target;
        const char * label;
    };
    const Size sizes[] = {
        {960, 540, kPerfTargetQuarterMega, "960x540, one full-screen layer (about 0.5M fragments)"},
        {1920, 1080, kPerfTargetFull, "1920x1080, one full-screen layer (about 2M fragments)"},
    };

    for (const Size & size : sizes)
    {
        auto renderer = std::make_unique<Renderer>(size.width, size.height, DepthLayout::None);
        if (!renderer->initialize({}, true, testShaderDir()))
        {
            throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
        }
        if (!renderer->meshesSupported())
        {
            throw std::runtime_error("this device cannot run mesh rendering");
        }
        // The numbers are printed only (the gate is skipped on a software device and under ASan),
        // and the 1080p size takes longer than the test timeout there.
        if (size.width > 960 && kAddressSanitizerBuild && isSoftwareDevice(*renderer))
        {
            std::printf("  [SKIP] %s: software device in an AddressSanitizer build\n", size.label);
            continue;
        }
        // One splat behind the camera, so the ForwardPass runs and stamps its stage timings. It
        // contributes nothing to the image.
        GaussianSet behind;
        Xorshift32 rng(0xBEB0001u);
        appendGaussian(behind, rng, glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.1f), 0.5f);
        renderer->setGaussians(inputOf(behind));
        renderer->setCamera(makeIdentityCamera(size.width, size.height));
        MeshBuilder b;
        const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
        b.addInstance(fullScreenQuad(size.width, size.height, 2.0f, m), glm::mat4(1.0f), true);
        renderer->addMeshes(b.scene);
        applySettings(*renderer, 1, 0.0f);
        applySort(*renderer, SortMode::Default);
        renderer->setStageTimingEnabled(true);

        // Mean of the valid total and sort timings over the measured frames.
        const auto measure = [&](double & sortMean) {
            for (uint32_t i = 0; i < kPerfWarmup; ++i)
            {
                renderer->forward(RenderMode::Viewer);
            }
            double total = 0.0;
            double sort = 0.0;
            uint32_t valid = 0;
            for (uint32_t i = 0; i < kPerfFrames; ++i)
            {
                renderer->forward(RenderMode::Viewer);
                const ForwardStageTimings & t = renderer->lastStageTimings();
                if (t.valid)
                {
                    total += static_cast<double>(t.total);
                    sort += static_cast<double>(t.sort);
                    ++valid;
                }
            }
            sortMean = valid > 0 ? sort / valid : std::numeric_limits<double>::quiet_NaN();
            return valid > 0 ? total / valid : std::numeric_limits<double>::quiet_NaN();
        };

        double sortOn = 0.0;
        const double totalOn = measure(sortOn);
        const uint32_t fragments = renderer->meshFrameStats().transparentFragments;
        check(renderer->meshFrameStats().droppedFragments == 0, strf("perf %s: fragments were dropped", size.label));
        renderer->setMeshInstanceVisible(0, false);
        double sortOff = 0.0;
        const double totalOff = measure(sortOff);

        const double delta = totalOn - totalOff;
        const double perMillion = delta / (static_cast<double>(fragments) / 1e6);
        std::printf("perf %s: %u fragments\n", size.label, fragments);
        std::printf("  forward total  on %.4f ms, off (no fragments) %.4f ms, difference %.4f ms\n", totalOn,
                    totalOff, delta);
        std::printf("  sort stage     on %.4f ms, off %.4f ms (includes the fragment stages)\n", sortOn, sortOff);
        std::printf("  transparent merge per 1M fragments %.4f ms (target %.2f ms, gate at %.2f ms)\n", perMillion,
                    size.target, kPerfGateFactor * size.target);
        if (!std::isfinite(perMillion))
        {
            std::printf("  [SKIP] stage timings are not valid on this device\n");
        }
        else if (perMillion > kPerfGateFactor * size.target && (kAddressSanitizerBuild || isSoftwareDevice(*renderer)))
        {
            std::printf("  [SKIP] timing gate: software device or sanitizer build\n");
        }
        else if (perMillion > kPerfGateFactor * size.target)
        {
            check(false, strf("perf %s: %.3f ms per 1M fragments is more than 1.5x the %.2f ms target", size.label,
                              perMillion, size.target));
        }
    }
#else
    std::printf("[SKIP perf] Debug build: the timing report is Release only\n");
#endif
}

struct NamedCase
{
    const char * name;
    void (*run)();
};

void caseTier1Msaa1()
{
    tier1(1);
}

void caseTier1Msaa4()
{
    tier1(4);
}

void caseTier2Msaa1()
{
    tier2(1);
}

void caseTier2Msaa4()
{
    tier2(4);
}

const NamedCase kCases[] = {
    {"tier1_msaa1", caseTier1Msaa1},
    {"tier1_msaa4", caseTier1Msaa4},
    {"tier2_msaa1", caseTier2Msaa1},
    {"tier2_msaa4", caseTier2Msaa4},
    {"regrow_tiny_capacity", caseRegrow},
    {"determinism", caseDeterminism},
    {"splat_tie_splat_first", caseSplatTie},
    {"coplanar_excluded", caseCoplanar},
    {"shared_diagonal_bit_identical", caseSharedDiagonal},
    {"behind_opaque_msaa4_edge", caseBehindOpaque},
    {"alpha_below_threshold", caseAlphaBelow},
    {"alpha_one", caseAlphaOne},
    {"capacity_exact", caseCapacityExact},
    {"mesh_only_blend", caseMeshOnly},
    {"highlight_with_glass", caseHighlight},
    {"refused_modes", caseRefused},
    {"weighted_oit_renders", caseWeightedOitRenders},
    {"mask_stays_opaque", caseMaskOpaque},
    {"interior_1x_vs_4x", caseInteriorOneVsFour},
    {"msaa4_seam", caseMsaaSeam},
    {"performance", casePerformance},
};

} // namespace

int main()
{
    int caseFailures = 0;
    for (const NamedCase & test : kCases)
    {
        const int before = g_failures;
        std::printf("[case] %s\n", test.name);
        try
        {
            test.run();
        }
        catch (const std::exception & e)
        {
            check(false, strf("unexpected exception: %s", e.what()));
        }
        if (g_failures != before)
        {
            ++caseFailures;
        }
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", test.name);
    }

    std::printf("\nmesh_glass_test: %d checks, %d failures, %d failing cases of %zu\n", g_checks, g_failures,
                caseFailures, sizeof(kCases) / sizeof(kCases[0]));
    if (g_failures != 0)
    {
        std::printf("mesh_glass_test: FAILED\n");
        return EXIT_FAILURE;
    }
    std::printf("mesh_glass_test: PASSED\n");
    return EXIT_SUCCESS;
}
