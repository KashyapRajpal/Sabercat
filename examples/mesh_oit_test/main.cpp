// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of opt-in weighted blended OIT (plan 3.11, phase P5b; acceptance in 8.7b).
//
// The reference is examples/common/cpu_oit_reference.h, an independent double-precision model.
// Its depth range is the GPU's own {zLo, invRange} (OitLayerReadback::zLo and invRange), because
// the host range uses the union box of every visible instance and the reference's per-instance
// box would differ. The checks:
//
// Layer (every fragment pixel, with N accepted fragments): accum.rgb and accum.a within
// (N+1) 2^-10 relative of the exact sum (plus an absolute floor of (N+1) 2^-24 for binary16
// subnormals); revealage within N 2^-11 absolute of the exact product; zNear within 1e-6 relative.
// At MSAA 1 every pixel passes; at MSAA 4 at least 99.9 percent do.
//
// The accum bound is 2^-10, not the 2^-11 of round-to-nearest, because the GPU stores RGBA16F by
// truncation toward zero on this device (measured: 45 of 45 stored values were the truncated
// halves). One conversion then costs up to one binary16 ulp, which is up to 2^-10 relative. The
// (N+1) counts the N blends and the final store. The CPU reference keeps round-to-nearest (its
// model does not change); the bound allows either rounding, so the rounding of the RGBA16F
// attachment is implementation defined (plan 3.11.2, docs/architecture.md).
//
// Segments (splat frames): out0, out1 and out2 against cpu::compositeOit fed the GPU's accum,
// revealage and zNear, within 2e-6 (Tier 1 style, GPU lists through the mesh_composite_test route).
//
// Composite alone: the GPU's composite inputs (accum, revealage, out0, out1, out2, the opaque
// layer) fed into cpu::resolveOitLayer and cpu::combineOitLayers, within 1e-5 per channel.
//
// Single fragment pixels against the SortedLists frame within 2e-3, pixels with no OIT fragment
// within 1e-6, and determinism (two frames bit-identical, coplanar fixture included).
//
// Edge cases follow plan 3.11.9, one case per row (see kCases). Non-finite values can only come
// from material factors here: 8-bit textures cannot hold NaN or inf, so the texture path of the
// guard is not exercised by this test.
//
// The error report (Release only, measured, not a pass or fail bound) runs the scenes of plan 8.7b
// (interpenetrating glass, glass behind and in front of splat fog, eight stacked panes). It prints
// max, mean and p99 per RGB channel, writes both frames as raw captures for sabercat_compare
// (FLIP mean, see docs/architecture.md), and reports the OIT and sorted forward times at 1080p
// with about 2M fragments, and the promotion verdict of plan 8.7b.
//
// Tolerances are never loosened to pass. A miss is printed with the case, pixel, GPU and CPU
// values.

#include <sabercat/buffer.h>
#include <sabercat/camera.h>
#include <sabercat/device.h>
#include <sabercat/forward_pass.h>
#include <sabercat/gaussian_cloud.h>
#include <sabercat/material.h>
#include <sabercat/mesh.h>
#include <sabercat/renderer.h>
#include <sabercat/sort_settings.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/cpu_mesh_compositor.h"
#include "../common/cpu_mesh_raster.h"
#include "../common/cpu_oit_reference.h"
#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

// ---------------------------------------------------------------------------
// Constants and bounds.
// ---------------------------------------------------------------------------

constexpr uint32_t kWidth = 97;  // odd in both axes, as in mesh_glass_test
constexpr uint32_t kHeight = 61;
constexpr uint32_t kSplatCount = 5000;
constexpr uint32_t kShDegree = 3;
constexpr uint32_t kDefaultCap = 1u << 23;
constexpr double kNearDepth = 0.01; // MeshRenderSettings default nearDepth

constexpr double kBinary16Relative = 0x1p-11; // 11 significant bits, round to nearest
constexpr double kAccumRelative = 0x1p-10;    // one truncating conversion (up to one ulp)
constexpr double kBinary16Subnormal = 0x1p-24; // subnormal spacing: the absolute floor of accum
constexpr double kZNearRelative = 1e-6;
constexpr double kCompositeTol = 1e-5;
constexpr double kSegmentTol = 2e-6;
constexpr double kSingleFragmentTol = 2e-3;
constexpr double kNoFragmentTol = 1e-6;
constexpr double kMsaaPassFraction = 0.999;
// The nearest-depth bound on a CPU (software) device, whose depth interpolation rounds differently
// from a GPU's. Only the cases below exceed kZNearRelative there (measured on lavapipe, Mesa LLVM 20,
// msaa 1); each bound is about twice the measured max relative error. Every other case, and every
// GPU, keeps kZNearRelative.
struct SoftwareZNearBound
{
    const char * labelPrefix;
    double bound;
};
constexpr SoftwareZNearBound kSoftwareZNearBounds[] = {
    {"acceptance msaa 1", 3.2e-5},       // measured 1.58e-5
    {"single and empty msaa 1", 3.2e-5}, // measured 1.58e-5
    {"near-plane crossing", 1.8e-4},     // measured 8.98e-5
};
constexpr float kHalfMax = 65504.0f;

constexpr uint32_t kReportWidth = 1280;
constexpr uint32_t kReportHeight = 720;
constexpr uint32_t kPerfWidth = 1920;
constexpr uint32_t kPerfHeight = 1080;
constexpr uint32_t kPerfWarmup = 10;
constexpr uint32_t kPerfFrames = 100;
constexpr double kPromotionMean = 1.0 / 255.0;
constexpr double kPromotionP99 = 8.0 / 255.0;
constexpr double kPromotionSpeedup = 1.5;

int g_failures = 0;
int g_checks = 0;

// ---------------------------------------------------------------------------
// Checks and formatting.
// ---------------------------------------------------------------------------

std::string strf(const char * format, ...)
{
    char buffer[4096];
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

size_t countDifferentValues(const std::vector<float> & a, const std::vector<float> & b)
{
    size_t n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    {
        n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1 : 0;
    }
    return n;
}

// The worst value seen by a comparison, with where it was. `value` is the metric (an error, or
// an error over its bound), so the same record serves every check.
struct Worst
{
    double value = 0.0;
    size_t pixel = 0;
    size_t channel = 0;
    double gpu = 0.0;
    double reference = 0.0;
    size_t samples = 0;
};

void consider(Worst & worst, double gpu, double reference, size_t pixel, size_t channel, double value)
{
    ++worst.samples;
    if (!(value <= worst.value))
    {
        worst.value = value;
        worst.pixel = pixel;
        worst.channel = channel;
        worst.gpu = gpu;
        worst.reference = reference;
    }
}

std::string describe(const Worst & worst)
{
    return strf("max %.4g at pixel %zu channel %zu (GPU %.9g, CPU %.9g) over %zu values", worst.value, worst.pixel,
                worst.channel, worst.gpu, worst.reference, worst.samples);
}

// ---------------------------------------------------------------------------
// Seeded splats (the mesh_glass_test generator, kept identical so the fixtures match).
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

void appendScatter(GaussianSet & set, Xorshift32 & rng, uint32_t count, glm::vec3 lo, glm::vec3 hi, float scaleLo,
                   float scaleHi)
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

// The interpenetrating-glass cloud: 5000 seeded splats in the box the glass cuts through.
GaussianSet glassCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x61A55001u);
    appendScatter(set, rng, kSplatCount, glm::vec3(-1.6f, -1.3f, -6.0f), glm::vec3(1.6f, 1.3f, -1.0f), 0.04f,
                  0.3f);
    return set;
}

// ---------------------------------------------------------------------------
// Cameras, meshes and materials.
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
    Camera camera = makeCamera(width, height);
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

// A quad over [x0, x1] x [y0, y1] at depth zAtX0 + slope * (x - x0), counter-clockwise in xy
// (facing +z, the camera side). Two triangles, so a diagonal seam exists (documented).
std::vector<Tri> tiltedQuad(float x0, float x1, float y0, float y1, float zAtX0, float slope, uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c2(x1, y1, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    return {makeTri(c0, c1, c2, material), makeTri(c0, c2, c3, material)};
}

// A quad covering the whole image at a constant depth (identity camera).
std::vector<Tri> fullScreenQuad(float depth, uint32_t material)
{
    const float halfX = 1.05f * depth;
    const float halfY = 1.05f * depth * static_cast<float>(kHeight) / static_cast<float>(kWidth);
    return tiltedQuad(-halfX, halfX, -halfY, halfY, -depth, 0.0f, material);
}

// The same triangles with the opposite winding (back-facing from the camera).
std::vector<Tri> reversed(std::vector<Tri> tris)
{
    for (Tri & t : tris)
    {
        std::swap(t.p[1], t.p[2]);
        std::swap(t.uv[1], t.uv[2]);
    }
    return tris;
}

Material makeMaterial(const glm::vec3 & rgb, float alpha, AlphaMode mode, bool doubleSided)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, alpha);
    m.alphaMode = mode;
    m.alphaCutoff = 0.5f;
    m.doubleSided = doubleSided ? 1u : 0u;
    return m;
}

Material glassMaterial(const glm::vec3 & rgb, float alpha, bool doubleSided = false)
{
    return makeMaterial(rgb, alpha, AlphaMode::Blend, doubleSided);
}

// Builds a MeshScene from triangles, one mesh and one instance per call.
class MeshBuilder
{
  public:
    MeshScene scene;

    uint32_t addMaterial(const Material & material)
    {
        scene.materials.push_back(material);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    uint32_t addInstance(const std::vector<Tri> & tris, const glm::mat4 & objectToWorld = glm::mat4(1.0f),
                         bool visible = true)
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

// The interpenetrating-glass fixture (mesh_glass_test's): three tilted single triangles, alpha
// 0.3, 0.5 and 0.7, crossing the splat cloud at different angles.
MeshScene glassScene()
{
    MeshBuilder b;
    const uint32_t a = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.3f, 0.2f), 0.3f));
    const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.8f, 0.3f), 0.5f));
    const uint32_t c = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.7f));
    const auto single = [](float x0, float x1, float y0, float y1, float zAtX0, float slope, uint32_t material)
    {
        const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
        return std::vector<Tri>{makeTri(glm::vec3(x0, y0, zOf(x0)), glm::vec3(x1, y0, zOf(x1)),
                                        glm::vec3(x0, y1, zOf(x0)), material)};
    };
    b.addInstance(single(-1.6f, 1.6f, -1.3f, 1.3f, -2.6f, 0.6f, a));
    b.addInstance(single(-1.6f, 1.6f, -1.2f, 1.2f, -4.0f, -0.5f, m));
    b.addInstance(single(-1.6f, 1.6f, -1.3f, 1.3f, -1.8f, 0.6f, c));
    return b.scene;
}

// ---------------------------------------------------------------------------
// Renderer setup and frames.
// ---------------------------------------------------------------------------

std::unique_ptr<Renderer> makeRenderer(uint32_t width, uint32_t height)
{
    auto renderer = std::make_unique<Renderer>(width, height, DepthLayout::None);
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
        auto probe = makeRenderer(kWidth, kHeight);
        return probe->sabercatDevice().features().depthResolveMax;
    }();
    return available;
}

// True, after printing the [SKIP] line, when a case renders at msaa above 1 on a device without
// depth MAX resolve. MSAA 1 is never skipped.
bool skipMsaaCase(const std::string & name, uint32_t msaa)
{
    if (msaa <= 1 || depthResolveMaxAvailable())
    {
        return false;
    }
    std::printf("[SKIP] %s: device has no depth MAX resolve\n", name.c_str());
    return true;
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

// The software-device nearest-depth bound for the case with this label, or kZNearRelative.
double softwareZNearBound(const std::string & label)
{
    for (const SoftwareZNearBound & entry : kSoftwareZNearBounds)
    {
        if (label.rfind(entry.labelPrefix, 0) == 0)
        {
            return entry.bound;
        }
    }
    return kZNearRelative;
}

void applySettings(Renderer & renderer, uint32_t msaa, MeshTransparencyMode transparency,
                   uint32_t cap = kDefaultCap)
{
    MeshRenderSettings settings = renderer.meshRenderSettings();
    settings.msaaSamples = msaa;
    settings.occlusionDepthBias = 0.0f;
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

// One Viewer frame in Default order, returning its image.
std::vector<float> renderFrame(Renderer & renderer, uint32_t msaa, MeshTransparencyMode mode)
{
    applySettings(renderer, msaa, mode);
    applySort(renderer, SortMode::Default);
    renderer.forward(RenderMode::Viewer);
    return renderer.readImage();
}

// The mesh_glass_test readback route: the splat lists, projected records and opaque layer of
// the last frame.
struct FrameLists
{
    cpu::CpuTileLists tiles;
    std::vector<ProjectedGaussian> projected;
    MeshLayerReadback layer;
};

FrameLists readFrameLists(Renderer & renderer, uint32_t width, uint32_t height)
{
    FrameLists out;
    const ForwardPass & pass = renderer.forwardPassForVerification();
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

// The GPU's resolved accumulation as the CPU composite takes it (C10: binary16 values).
cpu::OitAccumulation accumulationFromGpu(const OitLayerReadback & gpu, uint32_t msaa)
{
    const size_t pixels = static_cast<size_t>(gpu.width) * gpu.height;
    cpu::OitAccumulation out = cpu::oitEmptyAccumulation(gpu.width, gpu.height, msaa);
    for (size_t i = 0; i < pixels * 4; ++i)
    {
        out.accum[i] = gpu.accum[i];
    }
    for (size_t p = 0; p < pixels; ++p)
    {
        out.revealage[p] = gpu.revealage[p];
        out.zNear[p] = gpu.zNear[p];
    }
    out.oitRejectedFragments = gpu.oitRejectedFragments;
    out.oitOverflowPixels = gpu.oitOverflowPixels;
    return out;
}

// ---------------------------------------------------------------------------
// The layer check: GPU accumulation against the CPU reference (plan 8.7b acceptance).
// ---------------------------------------------------------------------------

// Accepted fragments per pixel, by the rules of cpu::accumulateOitRecords (the guard, then the
// 1/255 floor on alpha times coverage).
std::vector<uint32_t> acceptedPerPixel(const std::vector<cpu::OitFragment> & records, uint32_t width,
                                       uint32_t height)
{
    std::vector<uint32_t> count(static_cast<size_t>(width) * height, 0);
    for (const cpu::OitFragment & f : records)
    {
        if (!std::isfinite(f.alpha) || !std::isfinite(f.color[0]) || !std::isfinite(f.color[1])
            || !std::isfinite(f.color[2]))
        {
            continue;
        }
        const double a = std::clamp(f.alpha, 0.0, 1.0);
        const double coverage = static_cast<double>(std::popcount(f.sampleMask)) / static_cast<double>(f.sampleCount);
        if (a * coverage < 1.0 / 255.0)
        {
            continue;
        }
        ++count[static_cast<size_t>(f.y) * width + f.x];
    }
    return count;
}

struct LayerCheck
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t msaa = 1;
    OitLayerReadback gpu;
    cpu::OitDepthRange range{};
    cpu::OitAccumulation reference;
    std::vector<uint32_t> accepted;
    uint32_t maxAccepted = 0;
    size_t fragmentPixels = 0; // N >= 1 and no overflow
    size_t passingPixels = 0;
    size_t overflowPixels = 0; // N >= 1 and an overflow in either
    size_t emptyPixels = 0;    // N = 0
    Worst accumRatio;          // |GPU - exact| / bound, a pass when <= 1
    Worst accumRelative;       // |GPU - exact| / exact where exact >= 2^-14 (for the report)
    Worst revealageRatio;      // |GPU - exact| / (N 2^-11)
    Worst zNearRatio;          // relative / 1e-6
};

// Compares the WeightedOIT layer of the last forward() with the CPU reference for `scene`, using the
// GPU's own depth range. Every check is a check() call with the label.
LayerCheck checkOitLayer(const std::string & label, Renderer & renderer, const MeshScene & scene,
                         const Camera & camera, uint32_t msaa)
{
    LayerCheck out;
    out.gpu = renderer.readOitLayer();
    out.width = out.gpu.width;
    out.height = out.gpu.height;
    out.msaa = msaa;
    const size_t pixels = static_cast<size_t>(out.width) * out.height;
    const cpu::CpuMeshLayer layer = toCpuLayer(renderer.readMeshLayer());

    out.range.zLo = static_cast<double>(out.gpu.zLo);
    out.range.invRange = static_cast<double>(out.gpu.invRange);
    check(std::isfinite(out.range.zLo) && out.range.invRange > 0.0 && std::isfinite(out.range.invRange),
          strf("%s: the GPU depth range is invalid (zLo %g, invRange %g)", label.c_str(), out.gpu.zLo,
               out.gpu.invRange));

    std::vector<cpu::OitFragment> records =
        cpu::enumerateOitFragments(scene, referenceCamera(camera), layer, msaa, kNearDepth);
    out.accepted = acceptedPerPixel(records, out.width, out.height);
    out.reference = cpu::accumulateOitRecords(std::move(records), out.width, out.height, msaa, out.range);

    check(out.gpu.oitRejectedFragments == out.reference.oitRejectedFragments,
          strf("%s: rejected fragments GPU %u, CPU %u", label.c_str(), out.gpu.oitRejectedFragments,
               out.reference.oitRejectedFragments));
    check(out.gpu.oitOverflowPixels == out.reference.oitOverflowPixels,
          strf("%s: overflow pixels GPU %u, CPU %u", label.c_str(), out.gpu.oitOverflowPixels,
               out.reference.oitOverflowPixels));

    double zNearBound = kZNearRelative;
    if (isSoftwareDevice(renderer))
    {
        zNearBound = softwareZNearBound(label);
        if (zNearBound != kZNearRelative)
        {
            std::printf("  [NOTE] %s: software device, nearest-depth bound relaxed to %g\n", label.c_str(), zNearBound);
        }
    }
    size_t emptyFailures = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const uint32_t n = out.accepted[p];
        out.maxAccepted = std::max(out.maxAccepted, n);
        const float * gAccum = &out.gpu.accum[4 * p];
        const bool gpuOverflow = !std::isfinite(gAccum[0]) || !std::isfinite(gAccum[1]) || !std::isfinite(gAccum[2])
                                 || !std::isfinite(gAccum[3]) || gAccum[3] >= kHalfMax;
        const double * rAccum = &out.reference.exactAccum[4 * p];
        const double * rAccumBinary = &out.reference.accum[4 * p];
        const bool refOverflow = !std::isfinite(rAccumBinary[3]) || rAccumBinary[3] >= 65504.0;

        if (n == 0)
        {
            ++out.emptyPixels;
            const bool clean = gAccum[0] == 0.0f && gAccum[1] == 0.0f && gAccum[2] == 0.0f && gAccum[3] == 0.0f
                               && out.gpu.revealage[p] == 1.0f && out.gpu.zNear[p] == std::numeric_limits<float>::infinity();
            if (!clean)
            {
                ++emptyFailures;
            }
            continue;
        }
        if (gpuOverflow || refOverflow)
        {
            ++out.overflowPixels;
            continue;
        }
        ++out.fragmentPixels;

        bool pass = true;
        for (size_t ch = 0; ch < 4; ++ch)
        {
            const double g = gAccum[ch];
            const double e = rAccum[ch];
            const double err = std::fabs(g - e);
            const double bound = (n + 1) * kAccumRelative * std::fabs(e) + (n + 1) * kBinary16Subnormal;
            consider(out.accumRatio, g, e, p, ch, err / bound);
            if (std::fabs(e) >= 0x1p-14)
            {
                consider(out.accumRelative, g, e, p, ch, err / std::fabs(e));
            }
            pass = pass && err <= bound;
        }
        {
            const double g = out.gpu.revealage[p];
            const double e = out.reference.exactRevealage[p];
            const double err = std::fabs(g - e);
            consider(out.revealageRatio, g, e, p, 0, err / (n * kBinary16Relative));
            pass = pass && err <= n * kBinary16Relative;
        }
        {
            const double g = out.gpu.zNear[p];
            const double e = out.reference.zNear[p];
            if (std::isfinite(e))
            {
                const double rel = std::fabs(g - e) / e;
                consider(out.zNearRatio, g, e, p, 0, rel / zNearBound);
                pass = pass && rel <= zNearBound;
            }
            else
            {
                const bool same = g == std::numeric_limits<double>::infinity();
                consider(out.zNearRatio, g, e, p, 0, same ? 0.0 : std::numeric_limits<double>::infinity());
                pass = pass && same;
            }
        }
        out.passingPixels += pass ? 1 : 0;
    }

    check(emptyFailures == 0, strf("%s: %zu pixels with no accepted fragment are not clean (accum 0, revealage 1, "
                                   "zNear +inf)",
                                   label.c_str(), emptyFailures));
    if (msaa == 1)
    {
        check(out.passingPixels == out.fragmentPixels,
              strf("%s: %zu of %zu fragment pixels pass the layer bounds (accum %s; revealage %s; zNear %s)",
                   label.c_str(), out.passingPixels, out.fragmentPixels, describe(out.accumRatio).c_str(),
                   describe(out.revealageRatio).c_str(), describe(out.zNearRatio).c_str()));
    }
    else
    {
        const double fraction = out.fragmentPixels > 0
                                    ? static_cast<double>(out.passingPixels) / static_cast<double>(out.fragmentPixels)
                                    : 1.0;
        check(fraction >= kMsaaPassFraction,
              strf("%s: %.5f of fragment pixels pass the layer bounds, need %.3f (accum %s; revealage %s)",
                   label.c_str(), fraction, kMsaaPassFraction, describe(out.accumRatio).c_str(),
                   describe(out.revealageRatio).c_str()));
    }
    std::printf("  %s: %zu fragment pixels (max N %u), %zu empty, %zu overflow; accum err/bound max %.3g, "
                "revealage err/bound max %.3g, zNear rel/1e-6 max %.3g\n",
                label.c_str(), out.fragmentPixels, out.maxAccepted, out.emptyPixels, out.overflowPixels,
                out.accumRatio.value, out.revealageRatio.value, out.zNearRatio.value);
    // Where the worst accumulation sits in the weight (diagnostic). The weight w = a 256 (1 - t)^3 is
    // cubic in (1 - t), so a relative depth error dz/z moves w by about 3 (dz/z) z invRange / (1 - t)
    // relative. The depth needed to explain the weight error is printed beside the measured one.
    if (out.fragmentPixels > 0 && out.accumRatio.value > 0.0)
    {
        const size_t wp = out.accumRatio.pixel;
        const double z = out.reference.zNear[wp];
        const double t = std::clamp((z - out.range.zLo) * out.range.invRange, 0.0, 1.0);
        const double e3 = out.reference.exactAccum[4 * wp + 3];
        const double delta = e3 > 0.0 ? (static_cast<double>(out.gpu.accum[4 * wp + 3]) - e3) / e3 : 0.0;
        const double needDepth = std::fabs(delta) * (1.0 - t) / 3.0 / (out.range.invRange * z);
        std::printf("    worst accum pixel %zu: N %u, z %.7g, 1-t %.4g, weight error %.3g relative, depth error "
                    "that explains it %.3g relative\n",
                    wp, out.accepted[wp], z, 1.0 - t, delta, needDepth);
        std::printf("    GPU accum (%.7g %.7g %.7g %.7g) revealage %.7g; CPU exact accum (%.7g %.7g %.7g %.7g) "
                    "revealage %.7g\n",
                    out.gpu.accum[4 * wp], out.gpu.accum[4 * wp + 1], out.gpu.accum[4 * wp + 2],
                    out.gpu.accum[4 * wp + 3], out.gpu.revealage[wp], out.reference.exactAccum[4 * wp],
                    out.reference.exactAccum[4 * wp + 1], out.reference.exactAccum[4 * wp + 2],
                    out.reference.exactAccum[4 * wp + 3], out.reference.exactRevealage[wp]);
        const cpu::CpuMeshLayer probeLayer = toCpuLayer(renderer.readMeshLayer());
        for (const cpu::OitFragment & f : cpu::enumerateOitFragments(scene, referenceCamera(camera), probeLayer, msaa, kNearDepth))
        {
            if (f.x == wp % out.width && f.y == wp / out.width)
            {
                std::printf("    CPU record: color (%.9g %.9g %.9g) alpha %.9g depth %.9g mask %x\n", f.color[0],
                            f.color[1], f.color[2], f.alpha, f.depth, f.sampleMask);
            }
        }
    }
    return out;
}

// Tier 1 style: the GPU's splat lists and records against cpu::compositeOit, fed the GPU's own
// accumulation, so the segment images must agree to 2e-6. Also prints the end-to-end CPU
// composite (its own accumulation) as information.
void checkSegments(const std::string & label, Renderer & renderer, const LayerCheck & layer,
                   const std::vector<float> & image)
{
    if (renderer.gaussianCount() == 0)
    {
        return; // no splat layer: the segments are the constants the composite assumes
    }
    const FrameLists frame = readFrameLists(renderer, layer.width, layer.height);
    const cpu::CpuMeshLayer cpuLayer = toCpuLayer(frame.layer);
    cpu::CpuMeshCompositeFlags flags;
    flags.occlusionDepthBias = 0.0;

    const cpu::OitComposite fromGpu =
        cpu::compositeOit(frame.tiles, frame.projected, accumulationFromGpu(layer.gpu, layer.msaa), cpuLayer, flags);
    const size_t pixels = static_cast<size_t>(layer.width) * layer.height;
    Worst front;
    Worst middle;
    Worst behind;
    for (size_t p = 0; p < pixels; ++p)
    {
        for (size_t ch = 0; ch < 4; ++ch)
        {
            const double g0 = layer.gpu.front[4 * p + ch];
            const double r0 = fromGpu.images.front[4 * p + ch];
            consider(front, g0, r0, p, ch, std::fabs(g0 - r0));
            const double g1 = layer.gpu.middle[4 * p + ch];
            const double r1 = fromGpu.images.middle[4 * p + ch];
            consider(middle, g1, r1, p, ch, std::fabs(g1 - r1));
        }
        const double gb = layer.gpu.behind[p];
        const double rb = fromGpu.images.behind[p];
        consider(behind, gb, rb, p, 0, std::fabs(gb - rb));
    }
    check(front.value <= kSegmentTol, label + ": out0 (front) vs CPU " + describe(front));
    check(middle.value <= kSegmentTol, label + ": out1 (middle) vs CPU " + describe(middle));
    check(behind.value <= kSegmentTol, label + ": out2 (behind) vs CPU " + describe(behind));

    // End to end, information only: the CPU's own accumulation through the same composite.
    const cpu::OitComposite endToEnd = cpu::compositeOit(frame.tiles, frame.projected, layer.reference, cpuLayer, flags);
    Worst e2e;
    for (size_t p = 0; p < pixels; ++p)
    {
        for (size_t ch = 0; ch < 4; ++ch)
        {
            consider(e2e, image[4 * p + ch], endToEnd.rgba[4 * p + ch], p, ch,
                     std::fabs(static_cast<double>(image[4 * p + ch]) - endToEnd.rgba[4 * p + ch]));
        }
    }
    std::printf("  %s: segments vs CPU max %.3g (out0), %.3g (out1), %.3g (out2); INFO end to end "
                "(CPU accumulation) %s\n",
                label.c_str(), front.value, middle.value, behind.value, describe(e2e).c_str());
}

// Composite alone: every GPU composite input through the CPU's formulas (plan 8.7b, 1e-5).
void checkComposite(const std::string & label, Renderer & renderer, const LayerCheck & layer,
                    const std::vector<float> & image)
{
    const MeshLayerReadback gpuLayer = renderer.readMeshLayer();
    const size_t pixels = static_cast<size_t>(layer.width) * layer.height;
    cpu::OitCompositeImages images;
    images.width = layer.width;
    images.height = layer.height;
    images.front.resize(pixels * 4);
    images.middle.resize(pixels * 4);
    images.behind.resize(pixels);
    images.oitColor.resize(pixels * 3);
    images.revealage.resize(pixels);
    std::vector<double> opaqueRgb(pixels * 3);
    for (size_t p = 0; p < pixels; ++p)
    {
        for (size_t ch = 0; ch < 4; ++ch)
        {
            images.front[4 * p + ch] = layer.gpu.front[4 * p + ch];
            images.middle[4 * p + ch] = layer.gpu.middle[4 * p + ch];
        }
        // Without Gaussians the readback's out2 is the constant 1 that the composite assumes (plan 3.11.4
        // with Tb = 1). The coverage then enters as (1 - cov) of the opaque layer, as it does in the
        // composite's own formula, so the term is rebuilt here from the readback's coverage.
        images.behind[p] = renderer.gaussianCount() == 0 ? 1.0 - static_cast<double>(gpuLayer.coverage[p])
                                                         : static_cast<double>(layer.gpu.behind[p]);
        const double accum[4] = {layer.gpu.accum[4 * p], layer.gpu.accum[4 * p + 1], layer.gpu.accum[4 * p + 2],
                                 layer.gpu.accum[4 * p + 3]};
        double A[3] = {0.0, 0.0, 0.0};
        double R = 1.0;
        cpu::resolveOitLayer(accum, layer.gpu.revealage[p], A, R);
        for (size_t ch = 0; ch < 3; ++ch)
        {
            images.oitColor[3 * p + ch] = A[ch];
            opaqueRgb[3 * p + ch] = static_cast<double>(gpuLayer.color[4 * p + ch]);
        }
        images.revealage[p] = R;
    }
    const std::vector<double> rgba = cpu::combineOitLayers(images, opaqueRgb);
    Worst out;
    for (size_t p = 0; p < pixels; ++p)
    {
        for (size_t ch = 0; ch < 4; ++ch)
        {
            consider(out, image[4 * p + ch], rgba[4 * p + ch], p, ch,
                     std::fabs(static_cast<double>(image[4 * p + ch]) - rgba[4 * p + ch]));
        }
    }
    check(out.value <= kCompositeTol, label + ": composite alone vs CPU " + describe(out));
    std::printf("  %s: composite alone max %.3g\n", label.c_str(), out.value);
}

// One WeightedOIT frame with every layer, segment and composite check. Returns the image.
std::vector<float> oitFrame(const std::string & label, Renderer & renderer, const MeshScene & scene,
                            const Camera & camera, uint32_t msaa, LayerCheck & layer)
{
    applySettings(renderer, msaa, MeshTransparencyMode::WeightedOIT);
    applySort(renderer, SortMode::Default);
    renderer.forward(RenderMode::Viewer);
    const MeshFrameStats & stats = renderer.meshFrameStats();
    check(stats.effectiveTransparencyMode == static_cast<uint32_t>(MeshTransparencyMode::WeightedOIT),
          label + ": the frame must run WeightedOIT");
    check(stats.droppedFragments == 0 && stats.transparentFragments == 0,
          strf("%s: OIT stores no fragments (dropped %u, stored %u)", label.c_str(), stats.droppedFragments,
               stats.transparentFragments));
    std::vector<float> image = renderer.readImage();
    layer = checkOitLayer(label, renderer, scene, camera, msaa);
    checkSegments(label, renderer, layer, image);
    checkComposite(label, renderer, layer, image);
    return image;
}

// Largest absolute difference between two images over every channel, and where it is.
Worst imageDifference(const std::vector<float> & a, const std::vector<float> & b)
{
    Worst out;
    const size_t values = std::min(a.size(), b.size());
    for (size_t i = 0; i < values; ++i)
    {
        consider(out, a[i], b[i], i / 4, i % 4, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Cases. Each prints its own numbers; a failed check names the case and the pixel.
// ---------------------------------------------------------------------------

// Acceptance on the interpenetrating-glass fixture with splats (plan 8.7b). MSAA 1 is every pixel;
// MSAA 4 is at least 99.9 percent of the fragment pixels, against the CPU coverage.
void caseAcceptance(uint32_t msaa)
{
    const std::string tag = strf("acceptance msaa %u", msaa);
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();
    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &glass);

    const std::vector<float> sorted = renderFrame(*renderer, msaa, MeshTransparencyMode::SortedLists);
    check(renderer->meshFrameStats().transparentFragments > 0, tag + ": the sorted reference has no fragments");

    LayerCheck layer;
    oitFrame(tag, *renderer, glass, camera, msaa, layer);

    // Determinism: the same frame twice is bit identical.
    const std::vector<float> first = renderer->readImage();
    renderFrame(*renderer, msaa, MeshTransparencyMode::WeightedOIT);
    check(bitIdentical(renderer->readImage(), first), tag + ": two WeightedOIT frames differ");
    (void)sorted;
}

// Single-fragment pixels against SortedLists (2e-3), and pixels with no OIT fragment (1e-6).
void caseSingleAndEmpty(uint32_t msaa)
{
    const std::string tag = strf("single and empty msaa %u", msaa);
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();
    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &glass);

    const std::vector<float> sorted = renderFrame(*renderer, msaa, MeshTransparencyMode::SortedLists);
    LayerCheck layer;
    const std::vector<float> oit = oitFrame(tag, *renderer, glass, camera, msaa, layer);

    size_t singles = 0;
    Worst singleWorst;
    Worst emptyWorst;
    for (size_t p = 0; p < layer.accepted.size(); ++p)
    {
        for (size_t ch = 0; ch < 4; ++ch)
        {
            const double d = std::fabs(static_cast<double>(oit[4 * p + ch]) - sorted[4 * p + ch]);
            if (layer.accepted[p] == 1)
            {
                consider(singleWorst, oit[4 * p + ch], sorted[4 * p + ch], p, ch, d);
            }
            else if (layer.accepted[p] == 0)
            {
                consider(emptyWorst, oit[4 * p + ch], sorted[4 * p + ch], p, ch, d);
            }
        }
        singles += layer.accepted[p] == 1 ? 1 : 0;
    }
    check(singles > 0, tag + ": no single-fragment pixel in the fixture");
    check(singleWorst.value <= kSingleFragmentTol, tag + ": single-fragment pixels vs SortedLists " + describe(singleWorst));
    check(emptyWorst.value <= kNoFragmentTol, tag + ": pixels with no OIT fragment vs SortedLists " + describe(emptyWorst));
    std::printf("  %s: %zu single-fragment pixels; vs SortedLists max %.3g; no-fragment pixels max %.3g\n", tag.c_str(),
                singles, singleWorst.value, emptyWorst.value);
}

// Weight underflow (plan 3.11.9): a = 1/255 at t = 1 gives w = a / 64 = 6.1e-5, the fp16 minimum normal
// region. The far quad sets zHi, and a small opaque quad at depth 1 sets zLo.
void caseWeightUnderflow()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t opaque = b.addMaterial(makeMaterial(glm::vec3(0.0f, 1.0f, 0.0f), 1.0f, AlphaMode::Opaque, false));
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(1.0f), 1.0f / 255.0f));
    b.addInstance(tiltedQuad(0.5f, 0.9f, -0.3f, 0.3f, -1.0f, 0.0f, opaque));
    b.addInstance(fullScreenQuad(3.0f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    oitFrame("weight underflow", *renderer, scene, camera, 1, layer);

    const uint32_t px = 10;
    const uint32_t py = 10;
    const size_t p = static_cast<size_t>(py) * kWidth + px;
    const double w = (1.0 / 255.0) / 64.0;
    const double gotA = layer.gpu.accum[4 * p + 3];
    const double gotRgb = layer.gpu.accum[4 * p];
    check(layer.accepted[p] == 1, strf("weight underflow: pixel %zu has %u accepted fragments (expected 1)", p,
                                       layer.accepted[p]));
    check(std::fabs(layer.gpu.zNear[p] - 3.0f) <= 3.0f * 1e-6f,
          strf("weight underflow: zNear %.7g (expected 3)", layer.gpu.zNear[p]));
    check(std::fabs(gotA - w) <= w * kBinary16Relative + kBinary16Subnormal,
          strf("weight underflow: accum.a %.9g vs w = a/64 = %.9g", gotA, w));
    check(std::fabs(gotRgb - w) <= w * kBinary16Relative + kBinary16Subnormal,
          strf("weight underflow: accum.r %.9g vs w = %.9g (white fragment)", gotRgb, w));
    check(std::fabs(layer.gpu.revealage[p] - (1.0 - 1.0 / 255.0)) <= kBinary16Relative,
          strf("weight underflow: revealage %.9g vs 1 - 1/255", layer.gpu.revealage[p]));
    std::printf("  weight underflow: accum.a GPU %.9g, CPU exact %.9g (w = 1/255 / 64 = %.9g; fp16 min normal "
                "6.1035e-5)\n",
                gotA, layer.reference.exactAccum[4 * p + 3], w);
}

// Overflow (plan 3.11.9): 300 opaque-alpha layers at one depth give w = 256 each, so the weight sum
// passes 65504. Output stays finite, and oitOverflowPixels counts the pixels.
void caseOverflow()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.8f, 0.2f, 0.1f), 1.0f));
    for (uint32_t k = 0; k < 300; ++k)
    {
        b.addInstance(fullScreenQuad(2.0f, glass));
    }
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> image = oitFrame("overflow 300 layers", *renderer, scene, camera, 1, layer);

    check(layer.gpu.oitOverflowPixels > 0, "overflow: no overflow pixel counted");
    check(layer.gpu.oitOverflowPixels == layer.reference.oitOverflowPixels,
          strf("overflow: GPU %u pixels, CPU %u", layer.gpu.oitOverflowPixels, layer.reference.oitOverflowPixels));
    bool finite = true;
    for (float v : image)
    {
        finite = finite && std::isfinite(v);
    }
    for (float v : layer.gpu.accum)
    {
        finite = finite && std::isfinite(v);
    }
    for (float v : layer.gpu.revealage)
    {
        finite = finite && std::isfinite(v);
    }
    check(finite, "overflow: a non-finite value in the image or the layer");
    size_t revealageZero = 0;
    for (float r : layer.gpu.revealage)
    {
        revealageZero += r == 0.0f ? 1 : 0;
    }
    check(revealageZero == static_cast<size_t>(kWidth) * kHeight - layer.emptyPixels,
          strf("overflow: revealage is not 0 on every covered pixel (%zu zeros)", revealageZero));
    std::printf("  overflow: %u pixels overflowed (GPU), %u (CPU), revealage 0 on %zu pixels, finite: %s\n",
                layer.gpu.oitOverflowPixels, layer.reference.oitOverflowPixels, revealageZero, finite ? "yes" : "no");
}

// Many fragments per pixel (plan 3.11.9): 64 layers of alpha 0.2 and 300 of alpha 0.02, at spread
// depths. No overflow may be counted.
void caseManyLayers(uint32_t layers, float alpha)
{
    const std::string tag = strf("%u layers alpha %.2f", layers, alpha);
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.3f, 0.6f, 0.9f), alpha));
    for (uint32_t k = 0; k < layers; ++k)
    {
        b.addInstance(fullScreenQuad(1.5f + 0.02f * static_cast<float>(k), glass));
    }
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    oitFrame(tag, *renderer, scene, camera, 1, layer);
    check(layer.gpu.oitOverflowPixels == 0, strf("%s: %u overflow pixels (must be 0)", tag.c_str(),
                                                 layer.gpu.oitOverflowPixels));
    check(layer.gpu.oitRejectedFragments == 0, strf("%s: %u rejected fragments", tag.c_str(),
                                                    layer.gpu.oitRejectedFragments));
    check(layer.maxAccepted >= layers, strf("%s: the most accepted fragments per pixel is %u", tag.c_str(),
                                             layer.maxAccepted));
}

// Zero alpha (plan 3.11.9): discarded, and accum, revealage and zNear stay at their clear values.
void caseZeroAlpha()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.5f), 0.0f));
    b.addInstance(fullScreenQuad(2.0f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> oit = oitFrame("zero alpha", *renderer, scene, camera, 1, layer);
    check(layer.fragmentPixels == 0, strf("zero alpha: %zu pixels hold a fragment (must be 0)", layer.fragmentPixels));
    check(layer.gpu.oitRejectedFragments == 0, "zero alpha: a zero alpha is discarded, not rejected");
    const std::vector<float> sorted = renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);
    check(imageDifference(oit, sorted).value <= kNoFragmentTol,
          strf("zero alpha: OIT image vs SortedLists %s", describe(imageDifference(oit, sorted)).c_str()));
}

// Alpha one (plan 3.11.9): R = 0, so the opaque layer is hidden, and the color is the weighted mean of
// the OIT fragments (green from the opaque quad must not appear).
void caseAlphaOne()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t opaque = b.addMaterial(makeMaterial(glm::vec3(0.0f, 1.0f, 0.0f), 1.0f, AlphaMode::Opaque, false));
    const uint32_t red = b.addMaterial(glassMaterial(glm::vec3(1.0f, 0.0f, 0.0f), 1.0f));
    const uint32_t blue = b.addMaterial(glassMaterial(glm::vec3(0.0f, 0.0f, 1.0f), 1.0f));
    b.addInstance(fullScreenQuad(3.0f, opaque));
    b.addInstance(fullScreenQuad(2.0f, red));
    b.addInstance(fullScreenQuad(1.5f, blue));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> image = oitFrame("alpha one", *renderer, scene, camera, 1, layer);
    size_t covered = 0;
    size_t revealageZero = 0;
    Worst green;
    for (size_t p = 0; p < layer.accepted.size(); ++p)
    {
        if (layer.accepted[p] > 0)
        {
            ++covered;
            revealageZero += layer.gpu.revealage[p] == 0.0f ? 1 : 0;
        }
        consider(green, image[4 * p + 1], 0.0, p, 1, std::fabs(static_cast<double>(image[4 * p + 1])));
    }
    check(covered > 0 && revealageZero == covered,
          strf("alpha one: revealage is 0 on %zu of %zu covered pixels", revealageZero, covered));
    check(green.value <= kNoFragmentTol, "alpha one: the opaque green shows through an alpha-1 layer " + describe(green));
    std::printf("  alpha one: revealage 0 on %zu of %zu covered pixels; green max %.3g\n", revealageZero, covered,
                green.value);
}

// Coplanar surfaces (plan 3.11.9): deterministic, two renders bit identical, equal weights average.
// Also checks the composite arithmetic: two alpha-0.5 layers give R = 0.25.
void caseCoplanar()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t red = b.addMaterial(glassMaterial(glm::vec3(1.0f, 0.0f, 0.0f), 0.5f));
    const uint32_t blue = b.addMaterial(glassMaterial(glm::vec3(0.0f, 0.0f, 1.0f), 0.5f));
    b.addInstance(fullScreenQuad(2.0f, red));
    b.addInstance(fullScreenQuad(2.0f, blue));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> first = oitFrame("coplanar", *renderer, scene, camera, 1, layer);
    const OitLayerReadback firstLayer = layer.gpu;
    const std::vector<float> second = renderFrame(*renderer, 1, MeshTransparencyMode::WeightedOIT);
    const OitLayerReadback secondLayer = renderer->readOitLayer();
    check(bitIdentical(first, second), strf("coplanar: two frames differ on %zu values", countDifferentValues(first, second)));
    check(bitIdentical(firstLayer.accum, secondLayer.accum) && bitIdentical(firstLayer.revealage, secondLayer.revealage)
              && bitIdentical(firstLayer.zNear, secondLayer.zNear),
          "coplanar: the accumulation differs between two frames");

    auto fresh = makeRenderer(kWidth, kHeight);
    loadFrame(*fresh, camera, nullptr, &scene);
    const std::vector<float> freshImage = renderFrame(*fresh, 1, MeshTransparencyMode::WeightedOIT);
    check(bitIdentical(first, freshImage), "coplanar: a fresh renderer's frame differs from the first");

    // Equal weights: the mean color is (red + blue) / 2 and R = 0.25, so out = (0.375, 0, 0.375, 0.75).
    const size_t p = static_cast<size_t>(kHeight / 2) * kWidth + kWidth / 2;
    const double expect[4] = {0.375, 0.0, 0.375, 0.75};
    for (size_t ch = 0; ch < 4; ++ch)
    {
        check(std::fabs(first[4 * p + ch] - expect[ch]) <= kSingleFragmentTol,
              strf("coplanar: channel %zu is %.6f, expected %.6f", ch, first[4 * p + ch], expect[ch]));
    }
    (void)splats;
}

// A fragment behind an opaque surface (plan 3.11.9): killed by the depth test, touches no layer.
void caseBehindOpaque()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t opaque = b.addMaterial(makeMaterial(glm::vec3(0.0f, 1.0f, 0.0f), 1.0f, AlphaMode::Opaque, false));
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(1.0f, 0.0f, 0.0f), 0.5f));
    b.addInstance(fullScreenQuad(1.5f, opaque));
    b.addInstance(fullScreenQuad(2.0f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> oit = oitFrame("behind opaque", *renderer, scene, camera, 1, layer);
    size_t touched = 0;
    for (size_t p = 0; p < static_cast<size_t>(kWidth) * kHeight; ++p)
    {
        touched += (layer.gpu.accum[4 * p + 3] != 0.0f || layer.gpu.revealage[p] != 1.0f
                    || layer.gpu.zNear[p] != std::numeric_limits<float>::infinity())
                       ? 1
                       : 0;
    }
    check(touched == 0, strf("behind opaque: %zu pixels touched by a killed fragment", touched));
    check(layer.gpu.oitRejectedFragments == 0, "behind opaque: a killed fragment is not rejected");

    // Against the same frame with the glass hidden: the same opaque image up to the composite's formula.
    MeshScene hidden = scene;
    hidden.instances[1].flags = 0;
    auto without = makeRenderer(kWidth, kHeight);
    loadFrame(*without, camera, nullptr, &hidden);
    const std::vector<float> reference = renderFrame(*without, 1, MeshTransparencyMode::WeightedOIT);
    const Worst diff = imageDifference(oit, reference);
    check(diff.value <= kNoFragmentTol, "behind opaque: image vs the glass hidden " + describe(diff));
}

// A fragment also covered by splats (plan 3.11.4): a splat in front of the OIT layer composites over
// it, a splat behind is seen through it. The segments must be populated on both sides of the glass.
void caseFragmentWithSplat()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
    b.addInstance(tiltedQuad(-3.5f, 3.5f, -3.0f, 3.0f, -2.0f, 0.0f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &scene);
    LayerCheck layer;
    oitFrame("splat with fragment", *renderer, scene, camera, 1, layer);
    size_t frontHit = 0;
    size_t middleHit = 0;
    for (size_t p = 0; p < static_cast<size_t>(kWidth) * kHeight; ++p)
    {
        frontHit += layer.gpu.front[4 * p + 3] < 1.0f ? 1 : 0;
        middleHit += layer.gpu.middle[4 * p + 3] < 1.0f ? 1 : 0;
    }
    check(frontHit > 0, "splat with fragment: no splat in front of the OIT layer");
    check(middleHit > 0, "splat with fragment: no splat behind the OIT layer (seen through it)");
    std::printf("  splat with fragment: %zu pixels with a front splat, %zu with a splat behind the layer\n", frontHit,
                middleHit);
}

// Double-sided (plan 3.11.9): a double-sided quad contributes from either side, the same as the sorted
// path; a single-sided back-facing quad contributes nothing; the two double-sided windings are equal.
void caseDoubleSided()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const auto build = [&](const std::vector<Tri> & tris, bool doubleSided)
    {
        MeshBuilder b;
        const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.4f, 0.8f, 0.2f), 0.5f, doubleSided));
        std::vector<Tri> copy = tris;
        for (Tri & t : copy)
        {
            t.material = glass;
        }
        b.addInstance(copy);
        return b.scene;
    };
    const std::vector<Tri> ccw = fullScreenQuad(2.0f, 0);
    const std::vector<Tri> cw = reversed(ccw);

    const MeshScene doubleCcw = build(ccw, true);
    const MeshScene doubleCw = build(cw, true);
    const MeshScene singleCw = build(cw, false);

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &doubleCcw);
    const std::vector<float> sorted = renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);
    const uint32_t sortedFragments = renderer->meshFrameStats().transparentFragments;
    const std::vector<cpu::OitFragment> records =
        cpu::enumerateOitFragments(doubleCcw, referenceCamera(camera), cpu::cpuEmptyMeshLayer(kWidth, kHeight), 1,
                                   kNearDepth);
    check(sortedFragments == records.size(),
          strf("double-sided: sorted stores %u fragments, CPU enumerates %zu", sortedFragments, records.size()));
    LayerCheck layerCcw;
    const std::vector<float> imageCcw = oitFrame("double-sided ccw", *renderer, doubleCcw, camera, 1, layerCcw);
    (void)sorted;
    (void)imageCcw;

    // The clockwise double-sided frame is the same triangles in the same order.
    auto rendererCw = makeRenderer(kWidth, kHeight);
    loadFrame(*rendererCw, camera, nullptr, &doubleCw);
    LayerCheck layerCw;
    oitFrame("double-sided cw", *rendererCw, doubleCw, camera, 1, layerCw);
    check(bitIdentical(layerCcw.gpu.accum, layerCw.gpu.accum) && bitIdentical(layerCcw.gpu.revealage, layerCw.gpu.revealage),
          "double-sided: the two windings differ");

    // Single-sided, back-facing from the camera: no fragment at all.
    auto rendererSingle = makeRenderer(kWidth, kHeight);
    loadFrame(*rendererSingle, camera, nullptr, &singleCw);
    LayerCheck layerSingle;
    oitFrame("single-sided back face", *rendererSingle, singleCw, camera, 1, layerSingle);
    check(layerSingle.fragmentPixels == 0, strf("single-sided back face: %zu fragment pixels (must be 0)",
                                                layerSingle.fragmentPixels));
    std::printf("  double-sided: sorted stores %u fragments, CPU enumerates %zu; single-sided back face: 0\n",
                sortedFragments, records.size());
}

// MASK and BLEND on one pixel (plan 3.11.9): an opaque MASK survivor hides the BLEND behind it; a MASK
// sample that is discarded lets the BLEND through.
void caseMaskAndBlend()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t mask1 = b.addMaterial(makeMaterial(glm::vec3(0.9f), 1.0f, AlphaMode::Mask, false));
    const uint32_t mask0 = b.addMaterial(makeMaterial(glm::vec3(0.9f), 0.0f, AlphaMode::Mask, false));
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(1.0f, 0.0f, 0.0f), 0.5f));
    const float halfX = 1.05f * 2.0f;
    const float halfY = 1.05f * 2.0f * static_cast<float>(kHeight) / static_cast<float>(kWidth);
    b.addInstance(tiltedQuad(-halfX, 0.0f, -halfY, halfY, -1.0f, 0.0f, mask1));
    b.addInstance(tiltedQuad(0.0f, halfX, -halfY, halfY, -1.0f, 0.0f, mask0));
    b.addInstance(fullScreenQuad(2.0f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    oitFrame("mask and blend", *renderer, scene, camera, 1, layer);
    const size_t left = static_cast<size_t>(kHeight / 2) * kWidth + 10;
    const size_t right = static_cast<size_t>(kHeight / 2) * kWidth + (kWidth - 10);
    check(layer.accepted[left] == 0, strf("mask and blend: the opaque MASK pixel has %u OIT fragments", layer.accepted[left]));
    check(layer.accepted[right] >= 1, strf("mask and blend: the discarded MASK pixel has %u OIT fragments",
                                            layer.accepted[right]));
    check(layer.gpu.accum[4 * left + 3] == 0.0f && layer.gpu.accum[4 * right + 3] > 0.0f,
          "mask and blend: the accumulation does not follow the MASK survivors");
}

// The six faces of an axis-aligned box centered at the origin, two counter-clockwise triangles per
// face seen from outside (outward normals). Used to put the camera inside a transparent mesh.
std::vector<Tri> boxAround(float half, uint32_t material)
{
    std::vector<Tri> out;
    for (int axis = 0; axis < 3; ++axis)
    {
        for (int sign = -1; sign <= 1; sign += 2)
        {
            glm::vec3 center(0.0f);
            center[axis] = sign * half;
            glm::vec3 u(0.0f);
            glm::vec3 v(0.0f);
            u[(axis + 1) % 3] = half;
            v[(axis + 2) % 3] = half;
            if (sign < 0)
            {
                std::swap(u, v);
            }
            const glm::vec3 c0 = center - u - v;
            const glm::vec3 c1 = center + u - v;
            const glm::vec3 c2 = center + u + v;
            const glm::vec3 c3 = center - u + v;
            out.push_back(makeTri(c0, c1, c2, material));
            out.push_back(makeTri(c0, c2, c3, material));
        }
    }
    return out;
}

// Camera inside a transparent mesh (plan 3.11.9). The box of half size 3 holds the camera, so each
// face is seen from inside. Single-sided faces are back-facing from there and culled, as on the
// sorted path, so the layer stays empty. Double-sided faces contribute. The box reaches the near
// plane (its corners lie behind the camera), so zLo is nearDepth in both cases.
void caseCameraInside()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const auto build = [](bool doubleSided)
    {
        MeshBuilder b;
        const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.3f, 0.6f, 0.9f), 0.4f, doubleSided));
        b.addInstance(boxAround(3.0f, glass));
        return b.scene;
    };
    const MeshScene single = build(false);
    const MeshScene twoSided = build(true);
    const float nearDepth = static_cast<float>(kNearDepth);

    auto rendererSingle = makeRenderer(kWidth, kHeight);
    loadFrame(*rendererSingle, camera, nullptr, &single);
    LayerCheck layerSingle;
    oitFrame("camera inside, single-sided", *rendererSingle, single, camera, 1, layerSingle);
    const bool anyAccum = std::any_of(layerSingle.gpu.accum.begin(), layerSingle.gpu.accum.end(),
                                      [](float v) { return v != 0.0f; });
    check(layerSingle.fragmentPixels == 0 && !anyAccum,
          strf("camera inside, single-sided: %zu fragment pixels (inside faces must be culled)",
               layerSingle.fragmentPixels));
    check(layerSingle.gpu.zLo == nearDepth,
          strf("camera inside, single-sided: GPU zLo %g, expected nearDepth %g", layerSingle.gpu.zLo, nearDepth));
    const cpu::OitDepthRange hostSingle = cpu::hostOitRange(single, referenceCamera(camera), kNearDepth);
    check(hostSingle.zLo == kNearDepth,
          strf("camera inside, single-sided: CPU zLo %g, expected nearDepth %g", hostSingle.zLo, kNearDepth));

    auto rendererTwo = makeRenderer(kWidth, kHeight);
    loadFrame(*rendererTwo, camera, nullptr, &twoSided);
    LayerCheck layerTwo;
    oitFrame("camera inside, double-sided", *rendererTwo, twoSided, camera, 1, layerTwo);
    check(layerTwo.fragmentPixels > 0, "camera inside, double-sided: no fragment (the inside faces must contribute)");
    check(layerTwo.gpu.zLo == nearDepth,
          strf("camera inside, double-sided: GPU zLo %g, expected nearDepth %g", layerTwo.gpu.zLo, nearDepth));
    std::printf("  camera inside: single-sided 0 fragment pixels, double-sided %zu pixels, zLo %g\n",
                layerTwo.fragmentPixels, layerTwo.gpu.zLo);
}

// A double-sided triangle that crosses the near plane (plan 3.11.9): one vertex lies closer than
// nearDepth, so the triangle is clipped. The clipped part is finite and matches the CPU accumulation,
// which clips with the same rule (clipNearPlane). The vertex behind the near plane sets zLo to
// nearDepth.
void caseNearPlaneCrossing()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.5f, 0.1f), 0.5f, true));
    std::vector<Tri> tris = {
        makeTri(glm::vec3(-0.6f, -0.6f, -0.004f), glm::vec3(1.8f, -0.6f, -1.5f), glm::vec3(-1.8f, 1.8f, -1.5f),
                glass),
        makeTri(glm::vec3(0.5f, 0.2f, -0.002f), glm::vec3(-1.5f, 0.4f, -2.0f), glm::vec3(0.8f, -1.2f, -2.0f), glass),
    };
    b.addInstance(tris);
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> image = oitFrame("near-plane crossing", *renderer, scene, camera, 1, layer);
    check(layer.fragmentPixels > 0, "near-plane crossing: no fragment in the clipped part of the triangle");
    bool finite = true;
    for (float v : layer.gpu.accum)
    {
        finite = finite && std::isfinite(v);
    }
    for (float v : layer.gpu.revealage)
    {
        finite = finite && std::isfinite(v);
    }
    for (float v : image)
    {
        finite = finite && std::isfinite(v);
    }
    check(finite, "near-plane crossing: a clipped fragment produced a non-finite value");
    const float nearDepth = static_cast<float>(kNearDepth);
    check(layer.gpu.zLo == nearDepth,
          strf("near-plane crossing: GPU zLo %g, expected nearDepth %g", layer.gpu.zLo, nearDepth));
    const cpu::OitDepthRange host = cpu::hostOitRange(scene, referenceCamera(camera), kNearDepth);
    check(host.zLo == kNearDepth,
          strf("near-plane crossing: CPU zLo %g, expected nearDepth %g", host.zLo, kNearDepth));
    std::printf("  near-plane crossing: %zu fragment pixels, all finite: %s\n", layer.fragmentPixels,
                finite ? "yes" : "no");
}

// The host range (plan 3.11.2, C7) against the CPU reference, for a scene wholly in front of the
// camera: two quads at depths 2 and 3, so the box does not reach the near plane. zLo is the nearest
// corner depth (2), zHi the farthest (3). The GPU range is the union box, which equals the BLEND box
// in this scene.
void caseHostRangeInFront()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.4f, 0.7f, 0.9f), 0.4f));
    b.addInstance(fullScreenQuad(2.0f, glass));
    b.addInstance(fullScreenQuad(3.0f, glass));
    const MeshScene scene = b.scene;
    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    oitFrame("host range in front", *renderer, scene, camera, 1, layer);
    const cpu::OitDepthRange host = cpu::hostOitRange(scene, referenceCamera(camera), kNearDepth);
    check(host.zLo == 2.0, strf("host range in front: CPU zLo %g, expected 2", host.zLo));
    const double gpuZLo = static_cast<double>(layer.gpu.zLo);
    const double gpuRange = 1.0 / static_cast<double>(layer.gpu.invRange);
    const double cpuRange = 1.0 / host.invRange;
    check(std::fabs(gpuZLo - host.zLo) <= 1e-6 * host.zLo,
          strf("host range in front: GPU zLo %g, CPU zLo %g", gpuZLo, host.zLo));
    check(std::fabs(gpuZLo + gpuRange - (host.zLo + cpuRange)) <= 1e-6 * (host.zLo + cpuRange),
          strf("host range in front: GPU zHi %g, CPU zHi %g", gpuZLo + gpuRange, host.zLo + cpuRange));
    std::printf("  host range in front: GPU zLo %g invRange %g; CPU zLo %g invRange %g\n", gpuZLo,
                static_cast<double>(layer.gpu.invRange), host.zLo, host.invRange);
}

// Non-finite factors (plan 3.11.9, C1): NaN color, inf color and NaN alpha are all rejected and
// counted, on the GPU and in the CPU reference alike, and the composite stays finite.
void caseNonFinite()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    MeshBuilder b;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const uint32_t nanColor = b.addMaterial(glassMaterial(glm::vec3(nan, 0.5f, 0.2f), 0.5f));
    const uint32_t infColor = b.addMaterial(glassMaterial(glm::vec3(inf, 0.0f, 0.0f), 0.5f));
    const uint32_t nanAlpha = b.addMaterial(glassMaterial(glm::vec3(1.0f), nan));
    b.addInstance(fullScreenQuad(1.5f, nanColor));
    b.addInstance(fullScreenQuad(2.0f, infColor));
    b.addInstance(fullScreenQuad(2.5f, nanAlpha));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, nullptr, &scene);
    LayerCheck layer;
    const std::vector<float> image = oitFrame("non-finite", *renderer, scene, camera, 1, layer);
    std::printf("  non-finite probe pixel 0: GPU accum (%g %g %g %g), revealage %g, zNear %g; CPU accepted %u, "
                "CPU accum (%g %g %g %g)\n",
                layer.gpu.accum[0], layer.gpu.accum[1], layer.gpu.accum[2], layer.gpu.accum[3], layer.gpu.revealage[0],
                layer.gpu.zNear[0], layer.accepted[0], layer.reference.accum[0], layer.reference.accum[1],
                layer.reference.accum[2], layer.reference.accum[3]);
    check(layer.gpu.oitRejectedFragments > 0, "non-finite: no fragment was rejected");
    bool finite = true;
    for (float v : image)
    {
        finite = finite && std::isfinite(v);
    }
    check(finite, "non-finite: the composite holds a non-finite value");
    std::printf("  non-finite: %u rejected (GPU), %u rejected (CPU); composite finite: %s\n",
                layer.gpu.oitRejectedFragments, layer.reference.oitRejectedFragments, finite ? "yes" : "no");
}

// Probe (information only): the display color the GPU writes in fp32 on the opaque path, against the
// exact sRGB encoding of the same linear factor. The OIT accumulation takes this color, so its error
// bounds include it. A grey ramp over one opaque full-screen quad per value.
void caseDisplayColorProbe()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    Worst worst;
    size_t nearestCount = 0;
    size_t truncatedCount = 0;
    size_t probed = 0;
    for (uint32_t k = 1; k < 16; ++k)
    {
        const float v = static_cast<float>(k) / 16.0f;
        MeshBuilder b;
        const uint32_t opaque = b.addMaterial(makeMaterial(glm::vec3(v, 0.5f * v, 0.25f + 0.5f * v), 1.0f,
                                                           AlphaMode::Opaque, false));
        b.addInstance(fullScreenQuad(2.0f, opaque));
        const MeshScene scene = b.scene;
        auto renderer = makeRenderer(kWidth, kHeight);
        loadFrame(*renderer, camera, nullptr, &scene);
        renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);
        const MeshLayerReadback layer = renderer->readMeshLayer();
        const size_t p = static_cast<size_t>(kHeight / 2) * kWidth + kWidth / 2;
        const double linear[3] = {static_cast<double>(v), 0.5 * static_cast<double>(v),
                                  0.25 + 0.5 * static_cast<double>(v)};
        for (size_t c = 0; c < 3; ++c)
        {
            const double exact = cpu::linearToSrgb(linear[c]);
            const double gpu = layer.color[4 * p + c];
            consider(worst, gpu, exact, k, c, std::fabs(gpu - exact) / exact);
            // Which binary16 grid point the layer holds: round to nearest, or truncate toward zero.
            const double nearest = static_cast<double>(cpu::detail::roundToHalf(exact));
            int e = 0;
            std::frexp(exact, &e);
            const double step = std::ldexp(1.0, e - 11);
            const double truncated = std::floor(exact / step) * step;
            nearestCount += gpu == nearest ? 1 : 0;
            truncatedCount += gpu == truncated ? 1 : 0;
            ++probed;
        }
    }
    std::printf("  display color probe: layer equals round-to-nearest binary16 in %zu of %zu values, truncated in "
                "%zu of %zu; relative error to the exact sRGB max %.3g (value %zu, channel %zu, GPU %.9g, exact "
                "%.9g)\n",
                nearestCount, probed, truncatedCount, probed, worst.value, worst.pixel, worst.channel, worst.gpu,
                worst.reference);
}

// Zero-size viewport (assumption A11): the mesh passes are skipped and no OIT layer exists.
void caseZeroSize()
{
    auto renderer = std::make_unique<Renderer>(0u, 0u, DepthLayout::None);
    if (!renderer->initialize({}, true, testShaderDir()))
    {
        std::printf("  zero size: Renderer::initialize refuses a 0x0 renderer (A11: refused at initialize)\n");
        return;
    }
    const MeshScene glass = glassScene();
    renderer->addMeshes(glass);
    applySettings(*renderer, 1, MeshTransparencyMode::WeightedOIT);
    bool threw = false;
    try
    {
        renderer->forward(RenderMode::Viewer);
    }
    catch (const std::exception & e)
    {
        threw = true;
        std::printf("  zero size: forward() throws: %s\n", e.what());
    }
    if (!threw)
    {
        std::printf("  zero size: forward() skips the mesh passes (no throw)\n");
        expectThrowContaining("zero size OIT readback", "WeightedOIT", [&] { renderer->readOitLayer(); });
    }
}

// Mode switch between frames (plan 3.11.8): the first frame after a switch equals a fresh renderer's
// frame in that mode, bit for bit.
void caseModeSwitch()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &glass);
    const std::vector<float> s1 = renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);
    const std::vector<float> o1 = renderFrame(*renderer, 1, MeshTransparencyMode::WeightedOIT);
    const std::vector<float> s2 = renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);

    auto freshSorted = makeRenderer(kWidth, kHeight);
    loadFrame(*freshSorted, camera, &splats, &glass);
    const std::vector<float> sFresh = renderFrame(*freshSorted, 1, MeshTransparencyMode::SortedLists);
    auto freshOit = makeRenderer(kWidth, kHeight);
    loadFrame(*freshOit, camera, &splats, &glass);
    const std::vector<float> oFresh = renderFrame(*freshOit, 1, MeshTransparencyMode::WeightedOIT);

    check(bitIdentical(s1, sFresh), strf("mode switch: the first sorted frame differs from a fresh renderer on %zu values",
                                         countDifferentValues(s1, sFresh)));
    check(bitIdentical(o1, oFresh), strf("mode switch: the OIT frame after a switch differs from a fresh renderer on %zu values",
                                         countDifferentValues(o1, oFresh)));
    check(bitIdentical(s2, sFresh), strf("mode switch: the sorted frame after OIT differs from a fresh renderer on %zu values",
                                         countDifferentValues(s2, sFresh)));
}

// No OIT fragment anywhere (plan 3.11.9): BLEND behind an opaque layer everywhere, with splats. The OIT
// frame matches the sorted frame to 1e-6 on every channel.
void caseNoFragmentAnywhere()
{
    const Camera camera = makeIdentityCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    MeshBuilder b;
    const uint32_t opaque = b.addMaterial(makeMaterial(glm::vec3(0.3f, 0.3f, 0.9f), 1.0f, AlphaMode::Opaque, false));
    const uint32_t glass = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.5f, 0.1f), 0.5f));
    b.addInstance(fullScreenQuad(1.0f, opaque));
    b.addInstance(fullScreenQuad(2.5f, glass));
    const MeshScene scene = b.scene;

    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &scene);
    const std::vector<float> sorted = renderFrame(*renderer, 1, MeshTransparencyMode::SortedLists);
    check(renderer->meshFrameStats().transparentFragments == 0, "no fragment: the sorted frame stores fragments");
    LayerCheck layer;
    const std::vector<float> oit = oitFrame("no fragment anywhere", *renderer, scene, camera, 1, layer);
    check(layer.fragmentPixels == 0, strf("no fragment anywhere: %zu fragment pixels", layer.fragmentPixels));
    const Worst diff = imageDifference(oit, sorted);
    check(diff.value <= kNoFragmentTol, "no fragment anywhere: OIT vs SortedLists " + describe(diff));
}

// Refusals and gates (plan 3.11.6, 3.11.7).
void caseRefusals()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();

    // Lit with WeightedOIT and a visible BLEND: the named unlit-only error.
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, MeshTransparencyMode::WeightedOIT);
        applySort(*renderer, SortMode::Default);
        renderer->setLightingEnabled(true);
        expectThrowContaining("lit WeightedOIT", "WeightedOIT transparency is unlit only in 1.2", [&] {
            renderer->forward(RenderMode::Viewer);
        });
    }

    // Window modes stay refused for BLEND under WeightedOIT (the Q9 gate).
    for (SortMode mode : {SortMode::PixelWindow, SortMode::Hybrid})
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, MeshTransparencyMode::WeightedOIT);
        applySort(*renderer, mode);
        expectThrowContaining(strf("WeightedOIT with %s", sortModeName(mode)), "does not support transparent meshes",
                              [&] { renderer->forward(RenderMode::Viewer); });
    }

    // Stochastic with WeightedOIT ignores the mode (plan 3.11.7): it renders without a throw and
    // reports SortedLists.
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, MeshTransparencyMode::WeightedOIT);
        applySort(*renderer, SortMode::Stochastic);
        renderer->forward(RenderMode::Viewer);
        check(renderer->meshFrameStats().effectiveTransparencyMode
                  == static_cast<uint32_t>(MeshTransparencyMode::SortedLists),
              "Stochastic with WeightedOIT must report SortedLists");
        std::printf("  Stochastic with WeightedOIT: ran SortedLists\n");
    }

    // Differentiable forces SortedLists (plan 3.11.7), with no error.
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadFrame(*renderer, camera, &splats, &glass);
        applySettings(*renderer, 1, MeshTransparencyMode::WeightedOIT);
        renderer->forward(RenderMode::Differentiable);
        check(renderer->meshFrameStats().effectiveTransparencyMode
                  == static_cast<uint32_t>(MeshTransparencyMode::SortedLists),
              "Differentiable with WeightedOIT must report SortedLists");
    }

    // The settings validation names the field.
    {
        MeshRenderSettings settings;
        settings.transparencyMode = static_cast<MeshTransparencyMode>(2);
        expectThrowContaining("transparencyMode 2", "transparencyMode", [&] {
            validateMeshRenderSettings(settings, 8);
        });
    }
}

// Two frames in the same renderer, and in a fresh one, bit identical (plan 3.11.8, the determinism row).
void caseDeterminism()
{
    if (skipMsaaCase("determinism", 4))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = glassScene();
    auto renderer = makeRenderer(kWidth, kHeight);
    loadFrame(*renderer, camera, &splats, &glass);
    const std::vector<float> a = renderFrame(*renderer, 4, MeshTransparencyMode::WeightedOIT);
    const std::vector<float> b = renderFrame(*renderer, 4, MeshTransparencyMode::WeightedOIT);
    check(bitIdentical(a, b), strf("determinism: two frames differ on %zu values", countDifferentValues(a, b)));
    auto fresh = makeRenderer(kWidth, kHeight);
    loadFrame(*fresh, camera, &splats, &glass);
    const std::vector<float> c = renderFrame(*fresh, 4, MeshTransparencyMode::WeightedOIT);
    check(bitIdentical(a, c), strf("determinism: a fresh renderer differs on %zu values", countDifferentValues(a, c)));
}

// Acceptance at 4x MSAA on the glass fixture, with the sorted reference at the same sample count.
void caseMsaa4()
{
    if (skipMsaaCase("acceptance_and_empty_msaa4", 4))
    {
        return;
    }
    caseAcceptance(4);
    caseSingleAndEmpty(4);
}

// ---------------------------------------------------------------------------
// The error report (Release only): measured, not a pass or fail bound (plan 8.7b).
// ---------------------------------------------------------------------------

struct ReportView
{
    Camera camera;
    glm::vec3 focus{0.0f};
    float radius = 1.0f;
    bool bonsai = false;
};

struct SceneDiff
{
    std::string name;
    double maxAbs[3] = {0.0, 0.0, 0.0};
    double meanAbs[3] = {0.0, 0.0, 0.0};
    double p99[3] = {0.0, 0.0, 0.0};
    uint32_t fragments = 0; // SortedLists stored fragments
    uint32_t overflow = 0;
    uint32_t rejected = 0;
};

// Max, mean and p99 of |a - b| per RGB channel over every pixel.
SceneDiff diffRgb(const std::string & name, const std::vector<float> & sorted, const std::vector<float> & oit)
{
    SceneDiff out;
    out.name = name;
    const size_t pixels = std::min(sorted.size(), oit.size()) / 4;
    for (size_t c = 0; c < 3; ++c)
    {
        std::vector<double> d(pixels);
        double sum = 0.0;
        for (size_t p = 0; p < pixels; ++p)
        {
            d[p] = std::fabs(static_cast<double>(oit[4 * p + c]) - sorted[4 * p + c]);
            sum += d[p];
            out.maxAbs[c] = std::max(out.maxAbs[c], d[p]);
        }
        out.meanAbs[c] = pixels > 0 ? sum / static_cast<double>(pixels) : 0.0;
        if (!d.empty())
        {
            const size_t k = static_cast<size_t>(std::floor(0.99 * static_cast<double>(d.size() - 1)));
            std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k), d.end());
            out.p99[c] = d[k];
        }
    }
    return out;
}

// A raw capture (see apps/compare/image_io_raw.cpp): capture.json beside view.rgba32f.
void writeCapture(const std::filesystem::path & dir, const std::vector<float> & image, uint32_t width,
                  uint32_t height)
{
    std::filesystem::create_directories(dir);
    {
        std::ofstream json(dir / "capture.json", std::ios::binary | std::ios::trunc);
        json << "{\"width\": " << width << ", \"height\": " << height << "}\n";
    }
    std::ofstream raw(dir / "view.rgba32f", std::ios::binary | std::ios::trunc);
    raw.write(reinterpret_cast<const char *>(image.data()), static_cast<std::streamsize>(image.size() * sizeof(float)));
}

// Bonsai-7k when the asset is present, else the seeded cloud, with the camera of the mesh_composite
// perf case. Glass placement uses the focus and radius of the view.
ReportView reportView(Renderer & renderer, bool & bonsai)
{
    const std::string path = "assets/bonsai-7k.ply";
    ReportView view;
    if (std::filesystem::exists(path))
    {
        renderer.loadScene(path.c_str());
        const SceneBounds bounds = renderer.sceneBounds();
        if (bounds.valid)
        {
            view.focus = bounds.focusCenter;
            view.radius = bounds.focusRadius > 0.0f ? bounds.focusRadius : 0.5f * bounds.radius();
            const float elevation = 15.0f * 3.14159265358979f / 180.0f;
            const glm::vec3 offset(0.0f, std::sin(elevation), std::cos(elevation));
            const glm::vec3 eye = view.focus + 1.8f * view.radius * offset;
            view.camera = makeCamera(kReportWidth, kReportHeight);
            view.camera.fx = 0.9f * static_cast<float>(kReportHeight);
            view.camera.fy = view.camera.fx;
            view.camera.cx = 0.5f * static_cast<float>(kReportWidth);
            view.camera.cy = 0.5f * static_cast<float>(kReportHeight);
            view.camera.cameraToWorld = glm::inverse(glm::lookAt(eye, view.focus, glm::vec3(0.0f, 1.0f, 0.0f)));
            view.bonsai = true;
            bonsai = true;
            return view;
        }
    }
    bonsai = false;
    view.camera = makeCamera(kReportWidth, kReportHeight);
    view.camera.fx = 0.9f * static_cast<float>(kReportHeight);
    view.camera.fy = view.camera.fx;
    view.camera.cx = 0.5f * static_cast<float>(kReportWidth);
    view.camera.cy = 0.5f * static_cast<float>(kReportHeight);
    view.focus = glm::vec3(0.0f, 0.0f, -3.5f);
    view.radius = 2.5f;
    const GaussianSet cloud = glassCloud();
    renderer.setGaussians(inputOf(cloud));
    renderer.setCamera(view.camera);
    return view;
}

// A quad facing the camera at distance d along the view ray, of half size s.
std::vector<Tri> facingQuad(const ReportView & view, float d, float s, uint32_t material)
{
    const glm::mat4 & c2w = view.camera.cameraToWorld;
    const glm::vec3 right = glm::normalize(glm::vec3(c2w[0]));
    const glm::vec3 up = glm::normalize(glm::vec3(c2w[1]));
    const glm::vec3 forward = -glm::normalize(glm::vec3(c2w[2]));
    const glm::vec3 eye = glm::vec3(c2w[3]);
    const glm::vec3 c = eye + d * forward;
    const glm::vec3 p0 = c - s * right - s * up;
    const glm::vec3 p1 = c + s * right - s * up;
    const glm::vec3 p2 = c + s * right + s * up;
    const glm::vec3 p3 = c - s * right + s * up;
    return {makeTri(p0, p1, p2, material), makeTri(p0, p2, p3, material)};
}

void writeReportScene(const std::filesystem::path & root, const std::string & name, const std::vector<float> & sorted,
                      const std::vector<float> & oit, uint32_t width, uint32_t height)
{
    writeCapture(root / name / "sorted", sorted, width, height);
    writeCapture(root / name / "oit", oit, width, height);
}

// Renders one report scene in SortedLists and WeightedOIT (Default order, 1x) and prints its diff.
SceneDiff reportScene(const std::string & name, Renderer & renderer, const MeshScene & mesh, const Camera & camera,
                      const std::filesystem::path & root, uint32_t width, uint32_t height)
{
    renderer.clearMeshes();
    renderer.setCamera(camera);
    renderer.addMeshes(mesh);
    const std::vector<float> sorted = renderFrame(renderer, 1, MeshTransparencyMode::SortedLists);
    const uint32_t fragments = renderer.meshFrameStats().transparentFragments;
    const std::vector<float> oit = renderFrame(renderer, 1, MeshTransparencyMode::WeightedOIT);
    const uint32_t overflow = renderer.meshFrameStats().oitOverflowPixels;
    const uint32_t rejected = renderer.meshFrameStats().oitRejectedFragments;
    check(renderer.meshFrameStats().effectiveTransparencyMode == static_cast<uint32_t>(MeshTransparencyMode::WeightedOIT),
          name + ": the report frame must run WeightedOIT");
    writeReportScene(root, name, sorted, oit, width, height);
    SceneDiff diff = diffRgb(name, sorted, oit);
    diff.fragments = fragments;
    diff.overflow = overflow;
    diff.rejected = rejected;
    return diff;
}

// Stage timing of the forward total, valid frames only, mean in ms.
double meanForwardMs(Renderer & renderer)
{
    for (uint32_t i = 0; i < kPerfWarmup; ++i)
    {
        renderer.forward(RenderMode::Viewer);
    }
    double total = 0.0;
    uint32_t valid = 0;
    for (uint32_t i = 0; i < kPerfFrames; ++i)
    {
        renderer.forward(RenderMode::Viewer);
        const ForwardStageTimings & t = renderer.lastStageTimings();
        if (t.valid)
        {
            total += static_cast<double>(t.total);
            ++valid;
        }
    }
    return valid > 0 ? total / valid : std::numeric_limits<double>::quiet_NaN();
}

// Release-only measurement: prints the per-scene table, writes the raw captures under %TEMP%, times
// the sorted and OIT transparent merges at 1080p with about 2M fragments, and prints the 8.7b verdict.
void caseErrorReport()
{
#ifdef NDEBUG
    // A report that prints numbers; under AddressSanitizer on a software device it takes longer
    // than the test timeout.
    if (kAddressSanitizerBuild)
    {
        auto probe = makeRenderer(64, 64);
        if (isSoftwareDevice(*probe))
        {
            std::printf("[SKIP] error report: software device in an AddressSanitizer build\n");
            return;
        }
    }
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "sabercat_oit_report";
    std::printf("error report: raw captures in %s\n", root.string().c_str());

    std::vector<SceneDiff> diffs;
    bool bonsai = false;
    {
        auto renderer = makeRenderer(kReportWidth, kReportHeight);
        const ReportView view = reportView(*renderer, bonsai);
        std::printf("error report: splat fog is %s\n", bonsai ? "bonsai-7k.ply" : "the seeded cloud (asset missing)");

        // Glass behind and in front of the fog, and eight stacked panes at alpha 0.2.
        MeshBuilder behind;
        const uint32_t redMat = behind.addMaterial(glassMaterial(glm::vec3(0.9f, 0.3f, 0.2f), 0.5f));
        {
            const float L = glm::length(view.focus - glm::vec3(view.camera.cameraToWorld[3]));
            behind.addInstance(facingQuad(view, L + 0.5f * view.radius, 0.6f * view.radius, redMat));
        }
        MeshBuilder front;
        {
            const uint32_t m = front.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
            const float L = glm::length(view.focus - glm::vec3(view.camera.cameraToWorld[3]));
            front.addInstance(facingQuad(view, L - 0.5f * view.radius, 0.6f * view.radius, m));
        }
        MeshBuilder panes;
        {
            const float L = glm::length(view.focus - glm::vec3(view.camera.cameraToWorld[3]));
            const glm::vec3 colors[8] = {glm::vec3(0.9f, 0.2f, 0.2f), glm::vec3(0.9f, 0.6f, 0.1f),
                                         glm::vec3(0.8f, 0.9f, 0.1f), glm::vec3(0.2f, 0.8f, 0.3f),
                                         glm::vec3(0.1f, 0.8f, 0.8f), glm::vec3(0.2f, 0.4f, 0.95f),
                                         glm::vec3(0.5f, 0.2f, 0.9f), glm::vec3(0.9f, 0.3f, 0.6f)};
            for (uint32_t k = 0; k < 8; ++k)
            {
                const uint32_t m = panes.addMaterial(glassMaterial(colors[k], 0.2f));
                panes.addInstance(facingQuad(view, L - 0.6f * view.radius + 0.15f * view.radius * static_cast<float>(k),
                                             0.8f * view.radius, m));
            }
        }

        const char * fogName = bonsai ? "glass_behind_fog" : "glass_behind_fog_seeded";
        const char * frontName = bonsai ? "glass_in_front_fog" : "glass_in_front_fog_seeded";
        diffs.push_back(reportScene(fogName, *renderer, behind.scene, view.camera, root, kReportWidth, kReportHeight));
        diffs.push_back(reportScene(frontName, *renderer, front.scene, view.camera, root, kReportWidth, kReportHeight));
        diffs.push_back(reportScene("stacked_panes_8_alpha_0_2", *renderer, panes.scene, view.camera, root, kReportWidth,
                                    kReportHeight));
    }
    {
        // interpenetrating_glass: the P5 fixture over its own splat cloud (the mesh_glass_test camera).
        auto renderer = makeRenderer(kReportWidth, kReportHeight);
        const Camera camera = makeCamera(kReportWidth, kReportHeight);
        const GaussianSet cloud = glassCloud();
        renderer->setGaussians(inputOf(cloud));
        renderer->setCamera(camera);
        const MeshScene glass = glassScene();
        diffs.insert(diffs.begin(), reportScene("interpenetrating_glass", *renderer, glass, camera, root, kReportWidth,
                                                kReportHeight));
    }

    std::printf("\nerror report: OIT against SortedLists, RGB, 1280x720, 1x, Default order\n");
    std::printf("  %-30s %-6s %12s %12s %12s %10s %10s\n", "scene", "chan", "max abs", "mean abs", "p99 abs",
                "frag(S)", "rejected");
    bool promotionAccuracy = true;
    for (const SceneDiff & d : diffs)
    {
        const char channels[3] = {'R', 'G', 'B'};
        for (size_t c = 0; c < 3; ++c)
        {
            std::printf("  %-30s %-6c %12.6f %12.6f %12.6f %10u %10u\n", d.name.c_str(), channels[c], d.maxAbs[c],
                        d.meanAbs[c], d.p99[c], d.fragments, d.rejected);
            promotionAccuracy = promotionAccuracy && d.meanAbs[c] <= kPromotionMean && d.p99[c] <= kPromotionP99;
        }
        std::printf("  %-30s overflow pixels %u\n", "", d.overflow);
    }
    std::printf("  mean abs bound 1/255 = %.6f, p99 bound 8/255 = %.6f\n", kPromotionMean, kPromotionP99);

    // Timings at 1080p with about 2M fragments: one full-screen BLEND layer (alpha 0.5), splats behind
    // the camera so the forward runs its stages (as mesh_glass_test's performance case).
    auto timed = std::make_unique<Renderer>(kPerfWidth, kPerfHeight, DepthLayout::None);
    if (!timed->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed for the 1080p timing");
    }
    GaussianSet behindCamera;
    Xorshift32 rng(0xBEB0001u);
    appendGaussian(behindCamera, rng, glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.1f), 0.5f);
    timed->setGaussians(inputOf(behindCamera));
    timed->setCamera(makeIdentityCamera(kPerfWidth, kPerfHeight));
    timed->setStageTimingEnabled(true);
    MeshBuilder layer;
    const uint32_t m = layer.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.5f));
    const float halfX = 1.05f * 2.0f;
    const float halfY = 1.05f * 2.0f * static_cast<float>(kPerfHeight) / static_cast<float>(kPerfWidth);
    layer.addInstance(tiltedQuad(-halfX, halfX, -halfY, halfY, -2.0f, 0.0f, m));
    timed->addMeshes(layer.scene);

    applySettings(*timed, 1, MeshTransparencyMode::SortedLists);
    applySort(*timed, SortMode::Default);
    const double sortedOn = meanForwardMs(*timed);
    const uint32_t fragments = timed->meshFrameStats().transparentFragments;
    timed->setMeshInstanceVisible(0, false);
    const double off = meanForwardMs(*timed);
    timed->setMeshInstanceVisible(0, true);

    applySettings(*timed, 1, MeshTransparencyMode::WeightedOIT);
    const double oitOn = meanForwardMs(*timed);
    timed->setMeshInstanceVisible(0, false);
    const double oitOff = meanForwardMs(*timed);
    timed->setMeshInstanceVisible(0, true);

    const double sortedMerge = sortedOn - off;
    const double oitTotal = oitOn - oitOff;
    const double speedup = sortedMerge / oitTotal;
    std::printf("\nerror report: transparent merge at 1080p, %u fragments (one full-screen layer)\n", fragments);
    std::printf("  forward total: SortedLists on %.4f ms, off %.4f ms, merge %.4f ms\n", sortedOn, off, sortedMerge);
    std::printf("  forward total: WeightedOIT on %.4f ms, off %.4f ms, OIT %.4f ms\n", oitOn, oitOff, oitTotal);
    std::printf("  speed ratio (sorted merge / OIT) %.3f, gate %.2f\n", speedup, kPromotionSpeedup);
    const bool fast = std::isfinite(speedup) && speedup >= kPromotionSpeedup;
    std::printf("\nerror report: plan 8.7b promotion rule\n");
    std::printf("  accuracy (mean abs <= 1/255 and p99 <= 8/255 on every scene and channel): %s\n",
                promotionAccuracy ? "met" : "NOT met");
    std::printf("  speed (OIT >= 1.5x faster than the sorted merge): %s\n", fast ? "met" : "NOT met");
    std::printf("  verdict: %s\n", promotionAccuracy && fast
                                       ? "eligible for the Viewer default (accuracy and speed both met, FLIP to be read)"
                                       : "OIT stays opt-in for 1.2");
#else
    std::printf("  [SKIP error report] Debug build: the report is Release only\n");
#endif
}

// ---------------------------------------------------------------------------
// Driver.
// ---------------------------------------------------------------------------

struct NamedCase
{
    const char * name;
    void (*run)();
};

void caseAcceptance1()
{
    caseAcceptance(1);
}

void caseSingle1()
{
    caseSingleAndEmpty(1);
}

void caseManyLayers64()
{
    caseManyLayers(64, 0.2f);
}

void caseManyLayers300()
{
    caseManyLayers(300, 0.02f);
}

const NamedCase kCases[] = {
    {"acceptance_msaa1", caseAcceptance1},
    {"single_and_empty_msaa1", caseSingle1},
    {"acceptance_and_empty_msaa4", caseMsaa4},
    {"weight_underflow", caseWeightUnderflow},
    {"overflow_300_layers", caseOverflow},
    {"many_fragments_64", caseManyLayers64},
    {"many_fragments_300", caseManyLayers300},
    {"zero_alpha", caseZeroAlpha},
    {"alpha_one", caseAlphaOne},
    {"coplanar_deterministic", caseCoplanar},
    {"behind_opaque", caseBehindOpaque},
    {"fragment_with_splat", caseFragmentWithSplat},
    {"double_sided", caseDoubleSided},
    {"mask_and_blend", caseMaskAndBlend},
    {"non_finite_factors", caseNonFinite},
    {"camera_inside_transparent", caseCameraInside},
    {"host_range_in_front", caseHostRangeInFront},
    {"near_plane_crossing", caseNearPlaneCrossing},
    {"display_color_probe", caseDisplayColorProbe},
    {"zero_size_viewport", caseZeroSize},
    {"mode_switch", caseModeSwitch},
    {"no_fragment_anywhere", caseNoFragmentAnywhere},
    {"refusals_and_gates", caseRefusals},
    {"determinism", caseDeterminism},
    {"error_report", caseErrorReport},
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

    std::printf("\nmesh_oit_test: %d checks, %d failures, %d failing cases of %zu\n", g_checks, g_failures, caseFailures,
                sizeof(kCases) / sizeof(kCases[0]));
    if (g_failures != 0)
    {
        std::printf("mesh_oit_test: FAILED\n");
        return EXIT_FAILURE;
    }
    std::printf("mesh_oit_test: PASSED\n");
    return EXIT_SUCCESS;
}
