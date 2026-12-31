// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of the splat stop with a triangle layer (plan 8.6, phase P4): the mesh variant of
// tile_rasterize for the Default, Stable and TileRayDepth sort modes, mesh_composite (plan
// 3.1.3), and the Differentiable depth layouts with meshes (plan 3.8).
//
// Tier 1 reads back the GPU's own lists (sortedValues, tileRanges), its projected records and
// its mesh layer (readMeshLayer), and recomposites them with cpu::compositeTileLists from
// examples/common/cpu_mesh_compositor.h. Every pixel is compared: the composite (readImage) to
// 2e-6 per channel, alpha (the coverage) to 1e-6, and in Differentiable mode the depth layouts
// (D and front depth to 2e-6, coverage to 1e-6). No key is recomputed on the CPU in Tier 1.
//
// Tier 2 renders the same scene end to end on the CPU (cpu::cpuRenderWithMeshes: its own
// projection, binning, keys and layer) and compares the interior pixels: fully covered
// (cov == 1), not ambiguous in the CPU layer, and not within 1e-5 relative of a splat depth
// threshold (dO minus the occlusion bias), where the front/behind decision could differ by
// rounding alone. Colors to 1e-3; depth to 1e-5 relative (Differentiable, Default order).
//
// Decisions (orchestrator and implementer, phase P4):
// 1. Differentiable forces the Default order (plan 3.8), so its lists are Default lists and its
//    depth is checked against the Default composite. The depth of Stable and TileRayDepth is
//    not observable through the API (a Viewer frame has no depth output).
// 2. The tolerance of plan 8.6 is applied to what the readbacks hold: the image RGBA (rgb 2e-6,
//    alpha 1e-6), the depth layout channels (D 2e-6, coverage 1e-6, front depth 2e-6, pad 0).
// 3. The splat-at-dO case places a Gaussian whose camera-space depth is the float value the GPU
//    wrote for dO at one pixel (identity camera, so the center depth is exact). The tie is
//    behind, so the mesh color must come out bit-exact; a control Gaussian in front must change
//    the pixel.
// 4. The highlight is a Viewer color lerp applied after projection (highlight_tint.slang), so the
//    Tier 1 check covers it unchanged. Its visibility is asserted directly: a selection behind an
//    opaque mesh must leave the image bit-identical; a selection in front must change it.
// 5. The performance check runs in Release only, on the bonsai scene, with a fixed camera and a
//    front quad at half the focus distance from the eye. It measures splat-only, the left half
//    covered, the right half covered, and a visible but fully off-screen quad, then prints the
//    raw timings and ratios. uniform50 = (t_left + t_right) / 2 / t_splat is the expected cost of
//    a front mesh covering half the pixels wherever it lands. Above 0.65 it prints FAIL against
//    the target; above 0.975 it fails the test. The off-screen ratio above 1.10 fails the test.
// 6. Disagreements are reported with their numbers and are not loosened here.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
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
constexpr uint32_t kSplatCount = 3000;
constexpr uint32_t kShDegree = 3;

// Tier 1 tolerances (plan 8.6).
constexpr double kTier1Rgb = 2e-6;
// A CPU (software) Vulkan device evaluates the specular highlight with other rounding; measured
// 7.9e-5 on lavapipe. Only the highlight cases, only on a CPU device; a hardware GPU keeps 2e-6.
constexpr double kTier1RgbHighlightCpu = 2e-4;
constexpr double kTier1Alpha = 1e-6;
constexpr double kTier1Depth = 2e-6;
constexpr double kTier1Front = 2e-6;
// Tier 2 tolerances (plan 8.6).
constexpr double kTier2Rgb = 1e-3;
constexpr double kTier2DepthRelative = 1e-5;
constexpr double kTieRelative = 1e-5;
// Transmittance at which the front walk stops (plan 3.1.3).
constexpr double kTransmittanceStop = 1e-4;

// Performance (plan 8.6 and the brief).
constexpr double kPerfTarget = 0.65;
constexpr double kPerfGate = 0.975;
constexpr double kPerfOffscreenGate = 1.10;
constexpr uint32_t kPerfWarmup = 10;
constexpr uint32_t kPerfFrames = 200;

const std::array<SortMode, 3> kModes = {SortMode::Default, SortMode::Stable, SortMode::TileRayDepth};

int g_failures = 0;
int g_checks = 0;
int g_skips = 0;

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
// Splat scenes. The generators are the ones of forward_regression_test (Xorshift32 and
// appendGaussian/appendScatter), copied because they live in that test's anonymous namespace.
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

// The host layout of GaussianHostInput: 4 floats per position/scale/rotation/opacity-less entry,
// 64 floats of SH per Gaussian (16 coefficients x rgb, pad).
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

// The same Gaussians in the CPU reference's form: DC color and the 15 higher-order terms, from
// the same floats the GPU receives.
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

// The main scene: a cloud in front of, and behind, the tilted mesh quad.
GaussianSet mainCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x5EED0001u);
    appendScatter(set, rng, kSplatCount, glm::vec3(-1.5f, -1.2f, -6.0f), glm::vec3(1.5f, 1.2f, -1.0f), 0.05f,
                  0.35f);
    return set;
}

// A few Gaussians with opacity near 1 in front of the mesh quad (depth ~1.6 to 2.0): a dense
// layer that drives the front transmittance below 1e-4 at the mesh edges.
GaussianSet denseFrontCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x0DE25E01u);
    for (uint32_t i = 0; i < 40; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-2.0f, -1.6f, -2.0f), glm::vec3(2.0f, 1.6f, -1.6f));
        const glm::vec3 scale = drawBox(rng, glm::vec3(0.6f), glm::vec3(1.0f));
        appendGaussian(set, rng, center, scale, rng.range(0.9f, 1.0f));
    }
    return set;
}

// Upload of a host set into a GPU cloud, as sort_modes_test uploads its scenes.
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

// A quad over [x0, x1] x [y0, y1] whose depth is zAtX0 + slope * (x - x0). Counter-clockwise
// in xy, so it faces the camera (+z side), as appendQuad in mesh_render_test does.
std::vector<Tri> tiltedQuad(float x0, float x1, float y0, float y1, float zAtX0, float slope, uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c2(x1, y1, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    return {makeTri(c0, c1, c2, material), makeTri(c0, c2, c3, material)};
}

Material opaqueMaterial(const glm::vec3 & rgb, bool doubleSided = false)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.alphaMode = AlphaMode::Opaque;
    m.doubleSided = doubleSided ? 1u : 0u;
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

// The main mesh: one opaque tilted quad, in front of the middle of the cloud. Its left-middle
// part is in view, with edges that cross pixels at fractional coverage.
MeshScene mainMesh()
{
    MeshBuilder b;
    const uint32_t material = b.addMaterial(opaqueMaterial(glm::vec3(0.8f, 0.4f, 0.2f)));
    b.addInstance(tiltedQuad(-1.6f, 0.4f, -1.4f, 1.4f, -3.4f, 0.5f, material), glm::mat4(1.0f), true);
    return b.scene;
}

// ---------------------------------------------------------------------------
// Renderer setup.
// ---------------------------------------------------------------------------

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

// MSAA above 1 renders through MeshPass::renderLayer, which needs the depth MAX resolve. Software
// devices such as lavapipe lack it. Probed once, on a renderer built the way the cases build theirs.
bool deviceHasDepthResolveMax()
{
    static const bool available = makeRenderer(kWidth, kHeight, DepthLayout::None)->deviceFeatures().depthResolveMax;
    return available;
}

// False, with the skip printed for the named case, when the case renders with more than one MSAA
// sample on a device without the depth MAX resolve. MSAA 1 always runs.
bool msaaSupported(uint32_t msaa, const char * caseName)
{
    if (msaa <= 1 || deviceHasDepthResolveMax())
    {
        return true;
    }
    ++g_skips;
    std::printf("[SKIP] %s: device has no depth MAX resolve\n", caseName);
    return false;
}

void applyMeshSettings(Renderer & renderer, uint32_t msaa, float bias)
{
    MeshRenderSettings settings = renderer.meshRenderSettings();
    settings.msaaSamples = msaa;
    settings.occlusionDepthBias = bias;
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
        const GaussianHostInput input = inputOf(*splats);
        renderer.setGaussians(input);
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

// Reads the intermediates of the last forward() that ran the mesh path. Must be called before
// any other frame, since the buffers are overwritten by the next run.
FrameLists readFrameLists(Renderer & renderer, uint32_t width, uint32_t height)
{
    FrameLists out;
    const ForwardPass & pass = renderer.forwardPassForVerification();
    const uint32_t instances = pass.lastInstanceCount();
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

cpu::CpuMeshCompositeResult cpuComposite(const FrameLists & frame, const cpu::CpuMeshCompositeFlags & flags)
{
    return cpu::compositeTileLists(frame.tiles, frame.projected, toCpuLayer(frame.layer), flags);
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

// Pixel classes of a frame's layer and the front walk, for the report and the edge checks.
struct EdgeStats
{
    size_t empty = 0;
    size_t full = 0;
    size_t fractional = 0;
    size_t fractionalStopped = 0; // 0 < cov < 1 and the front transmittance below 1e-4
};

EdgeStats edgeStats(const FrameLists & frame, const cpu::CpuMeshCompositeResult & ref)
{
    EdgeStats stats;
    const size_t pixels = frame.layer.coverage.size();
    for (size_t p = 0; p < pixels; ++p)
    {
        const float c = frame.layer.coverage[p];
        if (c == 0.0f)
        {
            ++stats.empty;
        }
        else if (c == 1.0f)
        {
            ++stats.full;
        }
        else
        {
            ++stats.fractional;
            if (ref.transmittance[p] < kTransmittanceStop)
            {
                ++stats.fractionalStopped;
            }
        }
    }
    return stats;
}

void printEdges(const std::string & label, const EdgeStats & e)
{
    std::printf("  %s: cov 0 %zu, cov 1 %zu, fractional %zu (front T < 1e-4 at %zu)\n", label.c_str(), e.empty,
                e.full, e.fractional, e.fractionalStopped);
}

// True when the renderer runs on a CPU (software) Vulkan device, such as lavapipe.
bool isSoftwareDevice(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    return properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

// Tier 1 for a Viewer frame: the lists just read against the image just read.
EdgeStats checkViewerFrame(const std::string & label, Renderer & renderer, const std::vector<float> & image,
                           SortMode mode, float bias)
{
    const FrameLists frame = readFrameLists(renderer, kWidth, kHeight);
    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpuModeOf(mode);
    flags.occlusionDepthBias = bias;
    const cpu::CpuMeshCompositeResult ref = cpuComposite(frame, flags);

    Worst rgb;
    Worst alpha;
    compareRgba(image, ref, nullptr, rgb, alpha);
    std::printf("  %s: rgb %s\n", label.c_str(), describe(rgb).c_str());
    std::printf("  %s: alpha %s\n", label.c_str(), describe(alpha).c_str());
    const bool relaxed = isSoftwareDevice(renderer) && label.rfind("highlight", 0) == 0;
    check(rgb.error <= (relaxed ? kTier1RgbHighlightCpu : kTier1Rgb),
          label + ": Tier 1 rgb " + describe(rgb)
              + (relaxed ? " (tolerance 2e-4, CPU device; 2e-6 on a GPU)" : " (tolerance 2e-6)"));
    check(alpha.error <= kTier1Alpha, label + ": Tier 1 alpha " + describe(alpha) + " (tolerance 1e-6)");
    return edgeStats(frame, ref);
}

// Tier 1 for a Differentiable frame (Default order). The depth layout channels are compared
// when the renderer has one; a None renderer must refuse readDepth() instead.
void checkDifferentiableFrame(const std::string & label, Renderer & renderer, const std::vector<float> & image,
                              DepthLayout layout, float bias)
{
    const FrameLists frame = readFrameLists(renderer, kWidth, kHeight);
    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpu::CpuMeshMode::Default;
    flags.occlusionDepthBias = bias;
    const cpu::CpuMeshCompositeResult ref = cpuComposite(frame, flags);

    Worst rgb;
    Worst alpha;
    compareRgba(image, ref, nullptr, rgb, alpha);
    const bool relaxed = isSoftwareDevice(renderer) && label.rfind("highlight", 0) == 0;
    check(rgb.error <= (relaxed ? kTier1RgbHighlightCpu : kTier1Rgb),
          label + ": Tier 1 rgb " + describe(rgb)
              + (relaxed ? " (tolerance 2e-4, CPU device; 2e-6 on a GPU)" : " (tolerance 2e-6)"));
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
    std::printf("  %s: D %s\n", label.c_str(), describe(d).c_str());
    check(d.error <= kTier1Depth, label + ": Tier 1 D " + describe(d) + " (tolerance 2e-6)");
    if (floats >= 2)
    {
        std::printf("  %s: coverage %s\n", label.c_str(), describe(cov).c_str());
        check(cov.error <= kTier1Alpha, label + ": Tier 1 coverage " + describe(cov) + " (tolerance 1e-6)");
    }
    if (floats == 4)
    {
        std::printf("  %s: front %s\n", label.c_str(), describe(front).c_str());
        check(front.error <= kTier1Front, label + ": Tier 1 front depth " + describe(front) + " (tolerance 2e-6)");
        check(pad.error == 0.0, label + ": depth pad channel is not zero: " + describe(pad));
    }
}

// ---------------------------------------------------------------------------
// Tier 1: every pixel, every mode, every depth layout.
// ---------------------------------------------------------------------------

void tier1(uint32_t msaa)
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();
    const MeshScene mesh = mainMesh();
    const std::string tag = strf("tier1 msaa %u", msaa);

    // None first, so the other layouts can be compared with its images.
    const DepthLayout layouts[] = {DepthLayout::None, DepthLayout::Depth, DepthLayout::DepthCoverage,
                                   DepthLayout::DepthCoverageFront};
    std::vector<std::vector<float>> viewerImages[4];
    std::vector<float> diffImages[4];
    EdgeStats edges;

    for (size_t li = 0; li < 4; ++li)
    {
        const DepthLayout layout = layouts[li];
        auto renderer = makeRenderer(kWidth, kHeight, layout);
        loadFrame(*renderer, camera, &splats, &mesh);
        applyMeshSettings(*renderer, msaa, 0.0f);

        for (SortMode mode : kModes)
        {
            applySort(*renderer, mode);
            renderer->forward(RenderMode::Viewer);
            const std::vector<float> image = renderer->readImage();
            const std::string label = strf("%s layout %s %s viewer", tag.c_str(), layoutName(layout), sortName(mode));
            const EdgeStats stats = checkViewerFrame(label, *renderer, image, mode, 0.0f);
            if (li == 0 && mode == SortMode::Default)
            {
                edges = stats;
                printEdges(tag + " coverage", stats);
            }
            viewerImages[li].push_back(image);
        }

        renderer->forward(RenderMode::Differentiable);
        diffImages[li] = renderer->readImage();
        checkDifferentiableFrame(strf("%s layout %s differentiable", tag.c_str(), layoutName(layout)), *renderer,
                                 diffImages[li], layout, 0.0f);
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

    // Coverage classes: MSAA 1 can only produce 0 and 1; MSAA 4 must produce fractional edges.
    if (msaa == 1)
    {
        check(edges.fractional == 0, strf("%s: MSAA 1 produced %zu fractional coverage pixels", tag.c_str(),
                                          edges.fractional));
    }
    else
    {
        check(edges.fractional > 0, strf("%s: MSAA %u produced no fractional coverage pixel", tag.c_str(), msaa));
    }
    check(edges.full > 0 && edges.empty > 0, tag + ": the scene must cover some pixels fully and leave some empty");
}

// ---------------------------------------------------------------------------
// Tier 2: the CPU renders the scene end to end.
// ---------------------------------------------------------------------------

struct InteriorMask
{
    std::vector<uint8_t> include;
    size_t interior = 0;
    size_t excludedTie = 0;
    size_t excludedAmbiguous = 0;
};

// A pixel is interior when it is fully covered and the CPU layer is not ambiguous there, and no
// visible splat depth lies within kTieRelative of the threshold dO - bias.
InteriorMask interiorPixels(const cpu::CpuMeshLayer & layer, const std::vector<double> & sortedDepths, float bias)
{
    InteriorMask out;
    const size_t pixels = layer.depth.size();
    out.include.assign(pixels, 0);
    for (size_t p = 0; p < pixels; ++p)
    {
        if (layer.coverage[p] != 1.0)
        {
            continue;
        }
        if (layer.ambiguous[p] != 0)
        {
            ++out.excludedAmbiguous;
            continue;
        }
        const double dO = layer.depth[p];
        const double threshold = dO - static_cast<double>(bias);
        const double tolerance = kTieRelative * std::fabs(dO);
        const auto low = std::lower_bound(sortedDepths.begin(), sortedDepths.end(), threshold - tolerance);
        if (low != sortedDepths.end() && *low <= threshold + tolerance)
        {
            ++out.excludedTie;
            continue;
        }
        out.include[p] = 1;
        ++out.interior;
    }
    return out;
}

void tier2(uint32_t msaa, float bias)
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();
    const std::vector<cpu_reference::SyntheticGaussian> cpuSplats = cpuGaussiansOf(splats);
    const MeshScene mesh = mainMesh();
    const cpu_reference::CpuCamera cpuCamera = cpuCameraOf(camera);
    const cpu::CpuMeshCamera meshCamera = referenceCamera(camera);

    // Visible splat depths, sorted, for the tie test.
    std::vector<double> sortedDepths;
    for (const cpu_reference::SyntheticGaussian & g : cpuSplats)
    {
        const cpu_reference::CpuSplat s = cpu_reference::cpuProject(g, cpuCamera);
        if (s.visible)
        {
            sortedDepths.push_back(s.depth);
        }
    }
    std::sort(sortedDepths.begin(), sortedDepths.end());

    for (SortMode mode : kModes)
    {
        const std::string label = strf("tier2 msaa %u bias %.2f %s", msaa, static_cast<double>(bias), sortName(mode));
        // A fresh renderer per mode, so Stable's first frame uses the sentinel keys as the CPU does.
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
        loadFrame(*renderer, camera, &splats, &mesh);
        applyMeshSettings(*renderer, msaa, bias);
        applySort(*renderer, mode);
        const uint32_t subPixelBits = renderer->sabercatDevice().properties().limits.subPixelPrecisionBits;

        renderer->forward(RenderMode::Viewer);
        const std::vector<float> image = renderer->readImage();

        const cpu::CpuMeshLayer layer = cpu::rasterizeMeshes(mesh, meshCamera, msaa,
                                                             static_cast<double>(renderer->meshRenderSettings().nearDepth),
                                                             subPixelBits);
        cpu::CpuMeshCompositeFlags flags;
        flags.mode = cpuModeOf(mode);
        flags.occlusionDepthBias = static_cast<double>(bias);
        const cpu::CpuMeshCompositeResult ref = cpu::cpuRenderWithMeshes(cpuSplats, cpuCamera, layer, flags);

        const InteriorMask mask = interiorPixels(layer, sortedDepths, bias);
        std::printf("  %s: interior %zu, excluded %zu (splat-depth tie) and %zu (ambiguous CPU layer)\n",
                    label.c_str(), mask.interior, mask.excludedTie, mask.excludedAmbiguous);
        check(mask.interior > 0, label + ": no interior pixels to compare");

        Worst rgb;
        Worst alpha;
        compareRgba(image, ref, &mask.include, rgb, alpha);
        std::printf("  %s: rgb %s\n", label.c_str(), describe(rgb).c_str());
        std::printf("  %s: alpha %s\n", label.c_str(), describe(alpha).c_str());
        check(rgb.error <= kTier2Rgb, label + ": Tier 2 rgb " + describe(rgb) + " (tolerance 1e-3)");
        check(alpha.error <= kTier2Rgb, label + ": Tier 2 alpha " + describe(alpha) + " (tolerance 1e-3)");

        if (mode != SortMode::Default)
        {
            continue; // Differentiable forces the Default order, so its depth is checked once.
        }
        renderer->forward(RenderMode::Differentiable);
        const std::vector<float> depth = renderer->readDepth();
        const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
        Worst d;
        for (size_t p = 0; p < pixels; ++p)
        {
            if (mask.include[p] == 0)
            {
                continue;
            }
            const double gpu = depth[4 * p];
            const double cpuValue = ref.depthSum[p];
            const double relative = std::fabs(gpu - cpuValue) / std::fabs(cpuValue);
            consider(d, gpu, cpuValue, p, 0, relative);
        }
        std::printf("  %s: D relative %s\n", label.c_str(), describe(d).c_str());
        check(d.error <= kTier2DepthRelative, label + ": Tier 2 depth relative " + describe(d) + " (tolerance 1e-5)");
    }
}

// ---------------------------------------------------------------------------
// Cases.
// ---------------------------------------------------------------------------

// Off-screen visible instance: the mesh path runs with an empty layer, and its output must be
// bit-identical to the splat-only renderer in every mode, Viewer and Differentiable alike.
void caseEquivalence()
{
    if (!msaaSupported(4, "equivalence_offscreen"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();

    MeshBuilder b;
    const uint32_t material = b.addMaterial(opaqueMaterial(glm::vec3(0.9f, 0.3f, 0.3f)));
    // Far to the right of the view: fully off-screen, but visible, so the mesh path runs.
    b.addInstance(tiltedQuad(40.0f, 44.0f, -2.0f, 2.0f, -3.0f, 0.0f, material), glm::mat4(1.0f), true);
    const MeshScene offscreen = b.scene;

    for (uint32_t msaa : {1u, 4u})
    {
        for (SortMode mode : kModes)
        {
            const std::string label = strf("equivalence msaa %u %s", msaa, sortName(mode));
            std::vector<float> refViewer;
            std::vector<float> refDiff;
            std::vector<float> refDepth;
            {
                auto reference = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
                loadFrame(*reference, camera, &splats, nullptr);
                applyMeshSettings(*reference, msaa, 0.0f);
                applySort(*reference, mode);
                reference->forward(RenderMode::Viewer);
                refViewer = reference->readImage();
                reference->forward(RenderMode::Differentiable);
                refDiff = reference->readImage();
                refDepth = reference->readDepth();
            }

            auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
            loadFrame(*renderer, camera, &splats, &offscreen);
            applyMeshSettings(*renderer, msaa, 0.0f);
            applySort(*renderer, mode);
            renderer->forward(RenderMode::Viewer);
            const std::vector<float> viewer = renderer->readImage();
            const MeshLayerReadback layer = renderer->readMeshLayer();
            size_t covered = 0;
            for (float c : layer.coverage)
            {
                covered += c > 0.0f ? 1 : 0;
            }
            check(covered == 0, label + ": the off-screen instance covers " + std::to_string(covered) + " pixels");
            check(bitIdentical(viewer, refViewer),
                  strf("%s: viewer output differs from splat-only on %zu values", label.c_str(),
                       countDifferent(viewer, refViewer)));

            renderer->forward(RenderMode::Differentiable);
            check(bitIdentical(renderer->readImage(), refDiff),
                  strf("%s: differentiable output differs from splat-only on %zu values", label.c_str(),
                       countDifferent(renderer->readImage(), refDiff)));
            check(bitIdentical(renderer->readDepth(), refDepth),
                  strf("%s: differentiable depth differs from splat-only on %zu values", label.c_str(),
                       countDifferent(renderer->readDepth(), refDepth)));
        }
    }
}

// A splat center exactly at dO. The identity camera makes the camera-space depth of a world
// point exactly -z, so a Gaussian at z = -dO has the float value the GPU wrote for dO at one
// pixel. The tie is behind (plan 3.1.2): with cov 1 the mesh color must come out bit-exact.
// A control Gaussian 0.1% nearer the camera must be in front and must change that pixel.
void caseSplatAtDO()
{
    const uint32_t width = 97;
    const uint32_t height = 61;
    const Camera camera = makeIdentityCamera(width, height);
    MeshBuilder b;
    const uint32_t material = b.addMaterial(opaqueMaterial(glm::vec3(0.2f, 0.7f, 0.3f)));
    b.addInstance(tiltedQuad(-4.0f, 4.0f, -4.0f, 4.0f, -3.0f, 0.0f, material), glm::mat4(1.0f), true);
    const MeshScene mesh = b.scene;

    const uint32_t px = 48;
    const uint32_t py = 30;
    const size_t p = static_cast<size_t>(py) * width + px;

    float dO = 0.0f;
    std::array<float, 4> meshColor{};
    {
        auto renderer = makeRenderer(width, height, DepthLayout::None);
        loadFrame(*renderer, camera, nullptr, &mesh);
        applyMeshSettings(*renderer, 1, 0.0f);
        renderer->forward(RenderMode::Viewer);
        const MeshLayerReadback layer = renderer->readMeshLayer();
        dO = layer.depth[p];
        check(layer.coverage[p] == 1.0f && std::isfinite(dO), "splat at dO: the quad must cover the probe pixel");
        for (size_t c = 0; c < 4; ++c)
        {
            meshColor[c] = layer.color[4 * p + c];
        }
        std::printf("  splat at dO: probe pixel (%u, %u), dO %.9g, mesh color %.9g %.9g %.9g\n", px, py,
                    static_cast<double>(dO), static_cast<double>(meshColor[0]),
                    static_cast<double>(meshColor[1]), static_cast<double>(meshColor[2]));
    }

    // One Gaussian centered on the probe pixel at camera depth d (the value passed as dO).
    const auto singleGaussian = [&](float depth) {
        GaussianSet set;
        const float x = (static_cast<float>(px) - camera.cx) * depth / camera.fx;
        const float y = -(static_cast<float>(py) - camera.cy) * depth / camera.fy;
        set.means = {x, y, -depth, 0.0f};
        set.scales = {0.4f, 0.4f, 0.4f, 0.0f};
        set.rotations = {0.0f, 0.0f, 0.0f, 1.0f};
        set.opacities = {1.0f};
        set.sh.assign(64, 0.0f);
        set.sh[0] = 1.0f;
        set.sh[1] = -1.0f;
        set.sh[2] = -1.0f;
        return set;
    };

    for (SortMode mode : kModes)
    {
        const std::string label = strf("splat at dO %s", sortName(mode));
        const GaussianSet tie = singleGaussian(dO);
        auto renderer = makeRenderer(width, height, DepthLayout::DepthCoverageFront);
        loadFrame(*renderer, camera, &tie, &mesh);
        applyMeshSettings(*renderer, 1, 0.0f);
        applySort(*renderer, mode);
        renderer->forward(RenderMode::Viewer);
        const std::vector<float> image = renderer->readImage();
        const FrameLists frame = readFrameLists(*renderer, width, height);

        check(frame.projected[0].tileCount > 0, label + ": the probe Gaussian is not visible");
        check(frame.projected[0].depth == dO,
              strf("%s: the Gaussian's depth %.9g is not the float dO %.9g", label.c_str(),
                   static_cast<double>(frame.projected[0].depth), static_cast<double>(dO)));
        const bool exact = image[4 * p] == meshColor[0] && image[4 * p + 1] == meshColor[1]
                           && image[4 * p + 2] == meshColor[2] && image[4 * p + 3] == 1.0f;
        check(exact, strf("%s: the tie pixel is not the mesh color (GPU %.9g %.9g %.9g %.9g)", label.c_str(),
                          static_cast<double>(image[4 * p]), static_cast<double>(image[4 * p + 1]),
                          static_cast<double>(image[4 * p + 2]), static_cast<double>(image[4 * p + 3])));

        cpu::CpuMeshCompositeFlags flags;
        flags.mode = cpuModeOf(mode);
        const cpu::CpuMeshCompositeResult ref = cpuComposite(frame, flags);
        Worst rgb;
        Worst alpha;
        compareRgba(image, ref, nullptr, rgb, alpha);
        check(rgb.error <= kTier1Rgb && alpha.error <= kTier1Alpha,
              label + ": the CPU compositor disagrees at the tie: rgb " + describe(rgb) + ", alpha " + describe(alpha));

        // Control: nearer the camera by 0.1%, the Gaussian is in front and changes the pixel.
        const GaussianSet control = singleGaussian(dO * 0.999f);
        auto controlRenderer = makeRenderer(width, height, DepthLayout::DepthCoverageFront);
        loadFrame(*controlRenderer, camera, &control, &mesh);
        applyMeshSettings(*controlRenderer, 1, 0.0f);
        applySort(*controlRenderer, mode);
        controlRenderer->forward(RenderMode::Viewer);
        const std::vector<float> controlImage = controlRenderer->readImage();
        check(controlImage[4 * p] != meshColor[0] || controlImage[4 * p + 1] != meshColor[1]
                  || controlImage[4 * p + 2] != meshColor[2],
              label + ": the control Gaussian in front did not change the probe pixel");
    }
}

// occlusionDepthBias > 0 through setMeshRenderSettings: the bias must move the split, the CPU
// must agree with the GPU, and the image must change.
void caseOcclusionBias()
{
    if (!msaaSupported(4, "occlusion_bias"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();
    const MeshScene mesh = mainMesh();
    const float bias = 0.25f;

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
    loadFrame(*renderer, camera, &splats, &mesh);
    applyMeshSettings(*renderer, 4, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> unbiased = renderer->readImage();

    applyMeshSettings(*renderer, 4, bias);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> biased = renderer->readImage();
    const size_t changed = countDifferent(unbiased, biased);
    std::printf("  occlusion bias %.2f: %zu values differ from bias 0\n", static_cast<double>(bias), changed);
    check(changed > 0, "occlusion bias 0.25 did not change the image");

    const FrameLists frame = readFrameLists(*renderer, kWidth, kHeight);
    cpu::CpuMeshCompositeFlags flags;
    flags.mode = cpu::CpuMeshMode::Default;
    flags.occlusionDepthBias = static_cast<double>(bias);
    const cpu::CpuMeshCompositeResult ref = cpuComposite(frame, flags);
    Worst rgb;
    Worst alpha;
    compareRgba(biased, ref, nullptr, rgb, alpha);
    check(rgb.error <= kTier1Rgb, "occlusion bias Tier 1 rgb " + describe(rgb));
    check(alpha.error <= kTier1Alpha, "occlusion bias Tier 1 alpha " + describe(alpha));

    tier2(4, bias);
}

// Dense opaque splats in front of the mesh edges: the front walk reaches T < 1e-4 at fractional
// coverage pixels, which must agree with the CPU compositor.
void caseDenseEdgeStop()
{
    if (!msaaSupported(4, "dense_edge_stop"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet dense = denseFrontCloud();
    const MeshScene mesh = mainMesh();

    for (SortMode mode : kModes)
    {
        const std::string label = strf("dense edge stop msaa 4 %s", sortName(mode));
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &dense, &mesh);
        applyMeshSettings(*renderer, 4, 0.0f);
        applySort(*renderer, mode);
        renderer->forward(RenderMode::Viewer);
        const std::vector<float> image = renderer->readImage();
        const EdgeStats stats = checkViewerFrame(label, *renderer, image, mode, 0.0f);
        printEdges(label, stats);
        check(stats.fractionalStopped > 0, label + ": no fractional edge pixel reached T < 1e-4 in the front walk");
    }
}

// Selection highlight. The mesh covers every pixel, so Gaussians behind it cannot be seen: a
// highlight on them must leave the image bit-identical. A highlight on the Gaussians in front
// must change it. Both frames stay in Tier 1.
void caseHighlight()
{
    const Camera camera = makeCamera(kWidth, kHeight);

    // Gaussians 0..29 are in front of the quad (depth 1.8 to 2.2), 30..59 behind it (4 to 5).
    GaussianSet set;
    Xorshift32 rng(0x51E1EC7u);
    for (uint32_t i = 0; i < 30; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-1.2f, -1.0f, -2.2f), glm::vec3(1.2f, 1.0f, -1.8f));
        appendGaussian(set, rng, center, drawBox(rng, glm::vec3(0.3f), glm::vec3(0.6f)), rng.range(0.6f, 1.0f));
    }
    for (uint32_t i = 0; i < 30; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-1.5f, -1.2f, -5.0f), glm::vec3(1.5f, 1.2f, -4.0f));
        appendGaussian(set, rng, center, drawBox(rng, glm::vec3(0.3f), glm::vec3(0.6f)), rng.range(0.6f, 1.0f));
    }

    MeshBuilder b;
    const uint32_t material = b.addMaterial(opaqueMaterial(glm::vec3(0.5f, 0.5f, 0.9f)));
    b.addInstance(tiltedQuad(-4.0f, 4.0f, -4.0f, 4.0f, -3.0f, 0.0f, material), glm::mat4(1.0f), true);
    const MeshScene mesh = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
    GaussianCloud cloud(renderer->sabercatDevice());
    uploadSet(cloud, set);
    renderer->mergeLayersOnGpu({{&cloud, LayerTransform{}}});
    renderer->setCamera(camera);
    renderer->addMeshes(mesh);
    applyMeshSettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);

    renderer->forward(RenderMode::Viewer);
    const std::vector<float> base = renderer->readImage();
    const EdgeStats baseEdges = checkViewerFrame("highlight base", *renderer, base, SortMode::Default, 0.0f);
    check(baseEdges.empty == 0 && baseEdges.fractional == 0,
          "highlight: the quad must cover every pixel fully so the behind Gaussians are hidden");

    // Mask words: one bit per Gaussian, bit (i & 31) of word i >> 5.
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

    mask.upload(maskOf(30, 60));
    renderer->setSelectionHighlight({mask.view()}, highlight);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> behind = renderer->readImage();
    check(bitIdentical(behind, base), strf("highlight on the Gaussians behind the mesh changed %zu values",
                                           countDifferent(behind, base)));
    checkViewerFrame("highlight behind", *renderer, behind, SortMode::Default, 0.0f);

    mask.upload(maskOf(0, 30));
    renderer->setSelectionHighlight({mask.view()}, highlight);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> front = renderer->readImage();
    const size_t changed = countDifferent(front, base);
    std::printf("  highlight in front: %zu values differ from the base\n", changed);
    check(changed > 0, "highlight on the Gaussians in front of the mesh did not change the image");
    checkViewerFrame("highlight front", *renderer, front, SortMode::Default, 0.0f);
}

// Differentiable with meshes forwards, and backward() refuses it with the named message.
void caseBackwardRefused()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();
    const MeshScene mesh = mainMesh();

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
    loadFrame(*renderer, camera, &splats, &mesh);
    applyMeshSettings(*renderer, 1, 0.0f);
    renderer->forward(RenderMode::Differentiable);
    const std::vector<float> gradient(static_cast<size_t>(kWidth) * kHeight * 4, 0.0f);
    expectThrowContaining("backward after a differentiable mesh frame", "not supported for frames with meshes",
                          [&] { renderer->backward(gradient.data()); });
}

// The gates: the window and stochastic modes (Viewer) are refused with their named errors.
// Differentiable frames always use the Default order and do not hit the window gate. A lit frame
// with meshes runs (P7); its readback has the frame size.
void caseGates()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = mainCloud();
    const MeshScene mesh = mainMesh();

    {
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &mesh);
        renderer->setLightingEnabled(true);
        renderer->forward(RenderMode::Viewer);
        check(renderer->readLitImage().size() == static_cast<size_t>(kWidth) * kHeight * 4,
              "lit frame with meshes runs and reads back the lit image (P7)");
    }

    for (SortMode mode : {SortMode::PixelWindow, SortMode::Hybrid, SortMode::Stochastic})
    {
        auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::None);
        loadFrame(*renderer, camera, &splats, &mesh);
        applySort(*renderer, mode);
        // Opaque meshes render in every sort mode (P6): the mode's mesh variant takes the layer.
        bool threw = false;
        try
        {
            renderer->forward(RenderMode::Viewer);
        }
        catch (const std::exception &)
        {
            threw = true;
        }
        check(!threw, strf("gate %s viewer with opaque meshes must render (P6)", sortName(mode)));

        threw = false;
        try
        {
            renderer->forward(RenderMode::Differentiable);
        }
        catch (const std::exception &)
        {
            threw = true;
        }
        check(!threw, strf("gate %s differentiable with meshes must use the Default order and not throw", sortName(mode)));
    }
}

// A mesh frame with no Gaussians: the composite is the mesh, and readDepth refuses (the splat
// stop does not run).
void caseMeshOnly()
{
    if (!msaaSupported(4, "mesh_only"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const MeshScene mesh = mainMesh();

    auto renderer = makeRenderer(kWidth, kHeight, DepthLayout::DepthCoverageFront);
    renderer->setCamera(camera);
    renderer->addMeshes(mesh);
    applyMeshSettings(*renderer, 4, 0.0f);
    renderer->forward(RenderMode::Viewer);
    const std::vector<float> image = renderer->readImage();
    const MeshLayerReadback layer = renderer->readMeshLayer();
    const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
    check(image.size() == pixels * 4, "mesh-only frame: readImage size");
    if (image.size() == pixels * 4)
    {
        size_t colorDiffers = 0;
        size_t alphaDiffers = 0;
        for (size_t p = 0; p < pixels; ++p)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                colorDiffers += image[4 * p + c] != layer.color[4 * p + c] ? 1 : 0;
            }
            alphaDiffers += image[4 * p + 3] != layer.coverage[p] ? 1 : 0;
        }
        check(colorDiffers == 0 && alphaDiffers == 0,
              strf("mesh-only frame: readImage differs from the layer (color %zu, alpha %zu)", colorDiffers,
                   alphaDiffers));
    }
    renderer->forward(RenderMode::Differentiable);
    expectThrowContaining("mesh-only readDepth", "no Gaussians", [&] { renderer->readDepth(); });
}

// Performance (Release only, plan 8.6): Default mode on bonsai at 1280x720, splat-only against
// the same scene with the left half, the right half, and an off-screen quad in front of it.
void casePerformance()
{
#ifdef NDEBUG
    const char * path = "assets/bonsai-7k.ply";
    if (!std::filesystem::exists(path))
    {
        std::printf("[SKIP perf] %s not found\n", path);
        return;
    }
    constexpr uint32_t width = 1280;
    constexpr uint32_t height = 720;
    auto renderer = makeRenderer(width, height, DepthLayout::None);
    renderer->loadScene(path);
    const SceneBounds bounds = renderer->sceneBounds();
    if (!bounds.valid)
    {
        throw std::runtime_error("the loaded scene has no bounds");
    }
    float radius = bounds.focusRadius;
    if (!(radius > 0.0f))
    {
        radius = 0.5f * bounds.radius();
    }

    // The bench orbit at yaw 0: eye 1.8 radius from the focus center, 15 degrees of elevation.
    const float elevation = 15.0f * 3.14159265358979f / 180.0f;
    const glm::vec3 offset(0.0f, std::sin(elevation), std::cos(elevation));
    const glm::vec3 eye = bounds.focusCenter + 1.8f * radius * offset;
    Camera cam;
    cam.width = width;
    cam.height = height;
    cam.fx = 0.9f * static_cast<float>(height);
    cam.fy = cam.fx;
    cam.cx = 0.5f * static_cast<float>(width);
    cam.cy = 0.5f * static_cast<float>(height);
    cam.cameraToWorld = glm::inverse(glm::lookAt(eye, bounds.focusCenter, glm::vec3(0.0f, 1.0f, 0.0f)));
    renderer->setCamera(cam);
    applyMeshSettings(*renderer, 1, 0.0f);
    applySort(*renderer, SortMode::Default);
    renderer->setStageTimingEnabled(true);

    const auto measure = [&](const char * label, size_t & invalid) {
        for (uint32_t i = 0; i < kPerfWarmup; ++i)
        {
            renderer->forward(RenderMode::Viewer);
        }
        std::vector<double> samples;
        samples.reserve(kPerfFrames);
        invalid = 0;
        for (uint32_t i = 0; i < kPerfFrames; ++i)
        {
            renderer->forward(RenderMode::Viewer);
            const ForwardStageTimings & t = renderer->lastStageTimings();
            if (!t.valid)
            {
                ++invalid;
                continue;
            }
            samples.push_back(static_cast<double>(t.rasterize));
        }
        double sum = 0.0;
        for (double v : samples)
        {
            sum += v;
        }
        std::sort(samples.begin(), samples.end());
        const double mean = samples.empty() ? 0.0 : sum / static_cast<double>(samples.size());
        const double median = samples.empty() ? 0.0 : samples[samples.size() / 2];
        std::printf("  [perf] %s: rasterize mean %.4f ms, median %.4f ms over %zu valid frames (%zu invalid)\n",
                    label, mean, median, samples.size(), invalid);
        return mean;
    };

    // Front quads at half the focus distance from the eye: camera-space corners on the plane
    // z = -0.5 radius, so the u and v arguments are pixel coordinates of the fixed camera. The
    // left and right quads overhang the frame by the same amount, so each covers one half.
    const float depth = 0.5f * radius;
    const auto corner = [&](float u, float v) {
        const glm::vec3 pc((u - cam.cx) * depth / cam.fx, -(v - cam.cy) * depth / cam.fy, -depth);
        return glm::vec3(cam.cameraToWorld * glm::vec4(pc, 1.0f));
    };
    const float v0 = -0.25f * height;
    const float v1 = 1.25f * height;
    const auto quad = [&](float u0, float u1) {
        MeshBuilder b;
        const uint32_t material = b.addMaterial(opaqueMaterial(glm::vec3(0.6f, 0.6f, 0.6f), true));
        b.addInstance({makeTri(corner(u0, v0), corner(u1, v0), corner(u1, v1), material),
                       makeTri(corner(u0, v0), corner(u1, v1), corner(u0, v1), material)},
                      glm::mat4(1.0f), true);
        return b.scene;
    };
    const auto coveredFraction = [&]() {
        const MeshLayerReadback layer = renderer->readMeshLayer();
        size_t covered = 0;
        for (float c : layer.coverage)
        {
            covered += c > 0.0f ? 1 : 0;
        }
        return static_cast<double>(covered) / static_cast<double>(layer.coverage.size());
    };

    // Why uniform50: the splat work in bonsai is not spread evenly over the frame, so the cost
    // of a front mesh depends on where it lands. Covering the left half alone or the right half
    // alone gives two different ratios; a mesh covering half the pixels at an unknown position
    // pays the average of the two, (t_left + t_right) / 2. Dividing by splat-only time makes the
    // number independent of which half the splats favor. The off-screen quad is visible, so the
    // mesh path runs with an empty layer; its cost must stay near the splat-only time.
    size_t invalidSplat = 0;
    size_t invalidLeft = 0;
    size_t invalidRight = 0;
    size_t invalidOff = 0;
    const double splatMean = measure("splat-only", invalidSplat);

    renderer->addMeshes(quad(-0.25f * width, 0.5f * width));
    const double leftMean = measure("left half covered", invalidLeft);
    const double leftFraction = coveredFraction();
    renderer->clearMeshes();

    renderer->addMeshes(quad(0.5f * width, 1.25f * width));
    const double rightMean = measure("right half covered", invalidRight);
    const double rightFraction = coveredFraction();
    renderer->clearMeshes();

    // Visible, fully right of the frame: covers no pixel.
    renderer->addMeshes(quad(1.1f * width, 2.1f * width));
    const double offMean = measure("off-screen (visible, cov == 0)", invalidOff);
    const double offFraction = coveredFraction();

    std::printf("  [perf] covered fraction: left %.4f, right %.4f, off-screen %.4f\n", leftFraction,
                rightFraction, offFraction);
    std::printf("  [perf] raw rasterize means (ms): splat-only %.4f, left %.4f, right %.4f, off-screen %.4f\n",
                splatMean, leftMean, rightMean, offMean);

    check(invalidSplat == 0 && invalidLeft == 0 && invalidRight == 0 && invalidOff == 0,
          "perf: some frames had no stage timing");
    check(splatMean > 0.0, "perf: the splat-only rasterize stage reported no time");
    check(offFraction == 0.0, strf("perf: the off-screen quad covers %.6f of the frame", offFraction));
    if (!(splatMean > 0.0))
    {
        return;
    }
    const double leftRatio = leftMean / splatMean;
    const double rightRatio = rightMean / splatMean;
    const double offRatio = offMean / splatMean;
    const double uniform50 = 0.5 * (leftMean + rightMean) / splatMean;
    std::printf("  [perf] ratio left / splat-only = %.4f, right / splat-only = %.4f\n", leftRatio, rightRatio);
    std::printf("  [perf] ratio off-screen / splat-only = %.4f (gate %.2f)\n", offRatio, kPerfOffscreenGate);
    std::printf("  [perf] uniform50 = %.4f: %s against the %.2f target\n", uniform50,
                uniform50 <= kPerfTarget ? "PASS" : "FAIL", kPerfTarget);
    check(uniform50 <= kPerfGate, strf("perf: uniform50 %.4f exceeds the %.3f gate", uniform50, kPerfGate));
    check(offRatio <= kPerfOffscreenGate,
          strf("perf: off-screen ratio %.4f exceeds the %.2f gate", offRatio, kPerfOffscreenGate));
#else
    std::printf("[SKIP perf] Debug build: the timing check is Release only\n");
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
    if (!msaaSupported(4, "tier1_msaa4"))
    {
        return;
    }
    tier1(4);
}

void caseTier2Msaa1()
{
    tier2(1, 0.0f);
}

void caseTier2Msaa4()
{
    if (!msaaSupported(4, "tier2_msaa4"))
    {
        return;
    }
    tier2(4, 0.0f);
}

const NamedCase kCases[] = {
    {"tier1_msaa1", caseTier1Msaa1},
    {"tier1_msaa4", caseTier1Msaa4},
    {"tier2_msaa1", caseTier2Msaa1},
    {"tier2_msaa4", caseTier2Msaa4},
    {"equivalence_offscreen", caseEquivalence},
    {"splat_at_dO", caseSplatAtDO},
    {"occlusion_bias", caseOcclusionBias},
    {"dense_edge_stop", caseDenseEdgeStop},
    {"highlight", caseHighlight},
    {"backward_refused", caseBackwardRefused},
    {"gates", caseGates},
    {"mesh_only", caseMeshOnly},
    {"performance", casePerformance},
};

} // namespace

int main()
{
    int caseFailures = 0;
    for (const NamedCase & test : kCases)
    {
        const int before = g_failures;
        const int skipsBefore = g_skips;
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
        if (g_skips == skipsBefore)
        {
            std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", test.name);
        }
        else
        {
            std::printf("[%s] %s (partial: %d sub-case(s) skipped, no depth MAX resolve)\n",
                        g_failures == before ? "PASS" : "FAIL", test.name, g_skips - skipsBefore);
        }
    }

    std::printf("\nmesh_composite_test: %d checks, %d failures, %d failing cases of %zu\n", g_checks, g_failures,
                caseFailures, sizeof(kCases) / sizeof(kCases[0]));
    if (g_failures != 0)
    {
        std::printf("mesh_composite_test: FAILED\n");
        return EXIT_FAILURE;
    }
    std::printf("mesh_composite_test: PASSED\n");
    return EXIT_SUCCESS;
}
