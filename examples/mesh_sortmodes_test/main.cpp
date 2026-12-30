// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of the window and stochastic sort modes with a triangle layer (plan 8.8, phase P6).
//
// Window modes (PixelWindow K16 and K32, Hybrid K8) with an opaque front triangle: the GPU image
// of each frame must match cpu::renderMeshWindowModel on the GPU-read lists and opaque layer, to
// kRayFormTolerance (1e-4 relative, floor 0.2, as sort_modes_test). Two overflow cases use a dense
// cloud whose tile lists are longer than the window. A visible mesh that covers no pixel (cov 0)
// must render bit-identically to the splat-only frame of the same mode.
//
// Stochastic modes (S4 and S8): frames 0..3 of a fresh renderer, with glass fragments, must match
// cpu::renderMeshStochasticModel frame by frame to kTileOrderTolerance (6e-7, absolute, per
// channel). Opaque seeding is deterministic: cov 0 renders as the splat-only frame, and interior
// pixels with cov 1 show the opaque color exactly. The temporal history restarts on a setting or
// mesh change, so the frame after is a fresh renderer's first frame. Two fresh renderers agree bit
// for bit with glass (the fragment threshold keys are record content, not atomic positions).
//
// Settings rules (plan 3.11.7): Stochastic ignores WeightedOIT, reports SortedLists and logs one
// warning, and its frames are bit-identical to the SortedLists frames. PixelWindow and Hybrid
// refuse visible BLEND primitives in both transparency modes. The window and stochastic kernels'
// shared memory fits the device limit (the fake-limit error is not reachable without a hook, so
// it is skipped and named as such).
//
// Failures print the case, the mode, the pixel, the GPU value and the CPU value. No tolerance is
// loosened to pass.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdarg>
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

#include "../common/cpu_mesh_sort_modes.h"
#include "../common/scratch_dir.h"
#include "../common/shader_dir.h"
#include "mesh_sort_modes_layout.h"
#include "sabercat/buffer.h"
#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/forward_pass.h"
#include "sabercat/logger.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"
#include "sabercat/sort_settings.h"

using namespace sabercat;

namespace
{

// 97 x 61 is odd in both axes, so tiles cross the image edges.
constexpr uint32_t kWidth = 97;
constexpr uint32_t kHeight = 61;
constexpr uint32_t kTile = 16;
constexpr uint32_t kSplatCount = 5000;
constexpr uint32_t kShDegree = 3;
constexpr uint32_t kFrames = 4;

// plan 8.8 tolerances. kRayFormTolerance and its floor are sort_modes_test's (line 765-769).
constexpr double kWindowTolerance = 1e-4;
constexpr double kScaleFloor = 0.2;
constexpr double kStochasticTolerance = 6e-7; // kTileOrderTolerance (float in sort_modes_test)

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

void note(const std::string & what)
{
    std::printf("  %s\n", what.c_str());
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
    return a.size() == b.size()
           && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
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

// ---------------------------------------------------------------------------
// Scenes. The splat generators and the mesh builder are mesh_glass_test's, copied (they live in
// that test's anonymous namespace).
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

void appendGaussian(GaussianSet & set, Xorshift32 & rng, glm::vec3 center, glm::vec3 scale,
                    float opacity)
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

// The glass fixture's splats: seeded splats in the box the glass triangles cut through (as
// mesh_glass_test).
GaussianSet glassCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x61A55001u);
    appendScatter(set,
                  rng,
                  kSplatCount,
                  glm::vec3(-1.6f, -1.3f, -6.0f),
                  glm::vec3(1.6f, 1.3f, -1.0f),
                  0.04f,
                  0.3f);
    return set;
}

// Splats all behind the full-screen opaque quad at depth 3 (none can replace an opaque sample).
GaussianSet behindCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x0B3B1D01u);
    appendScatter(
        set, rng, 2000, glm::vec3(-1.6f, -1.3f, -6.0f), glm::vec3(1.6f, 1.3f, -3.5f), 0.04f, 0.3f);
    return set;
}

// A dense cloud whose tile lists exceed the window: 900 splats in front of the opaque triangle of
// overflowScene() and 300 behind it, with large scales so many splats cover one pixel.
GaussianSet denseCloud()
{
    GaussianSet set;
    Xorshift32 rng(0xDE115E01u);
    appendScatter(
        set, rng, 900, glm::vec3(-1.6f, -1.3f, -2.8f), glm::vec3(1.6f, 1.3f, -0.8f), 0.15f, 0.35f);
    appendScatter(
        set, rng, 300, glm::vec3(-1.6f, -1.3f, -6.0f), glm::vec3(1.6f, 1.3f, -3.5f), 0.15f, 0.35f);
    return set;
}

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

// Counter-clockwise in xy (facing +z). Depth is zAtX0 + slope * (x - x0) over the lower-left half
// of the box, so its edges cross pixels (edge pixels with 0 < coverage < 1 at MSAA 4).
std::vector<Tri> tiltedTriangle(float x0, float x1, float y0, float y1, float zAtX0, float slope,
                                uint32_t material)
{
    const auto zOf = [&](float x)
    {
        return zAtX0 + slope * (x - x0);
    };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    return {makeTri(c0, c1, c3, material)};
}

// A quad covering the whole image at a constant depth, from the camera's pose of makeCamera().
std::vector<Tri> fullScreenQuad(float depth, uint32_t material)
{
    // Twice the screen half-extent at this depth (the camera sits 0.2 in front of the origin and is
    // rotated), so every pixel is covered.
    const float halfX = 2.0f * depth;
    const float halfY = 2.0f * depth * static_cast<float>(kHeight) / static_cast<float>(kWidth);
    const glm::vec3 c0(-halfX, -halfY, -depth);
    const glm::vec3 c1(halfX, -halfY, -depth);
    const glm::vec3 c2(halfX, halfY, -depth);
    const glm::vec3 c3(-halfX, halfY, -depth);
    return {makeTri(c0, c1, c2, material), makeTri(c0, c2, c3, material)};
}

Material opaqueMaterial(const glm::vec3 & rgb)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.alphaMode = AlphaMode::Opaque;
    m.doubleSided = 0;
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

    void addInstance(const std::vector<Tri> & tris, const glm::mat4 & objectToWorld, bool visible)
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
    }
};

// The opaque front triangle (depth -2.2 at its left edge), optionally moved sideways by `shift`, or
// moved off screen (visible but covering no pixel). Its instance is the first one of the scene.
// Glass: the three BLEND triangles of mesh_glass_test (alpha 0.3, 0.5, 0.7).
MeshScene sceneOf(bool front, bool glass, float shift = 0.0f, bool offscreen = false)
{
    MeshBuilder b;
    if (front)
    {
        const uint32_t m = b.addMaterial(opaqueMaterial(glm::vec3(0.6f, 0.5f, 0.9f)));
        const float dx = offscreen ? 100.0f : shift;
        b.addInstance(tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -2.2f, 0.4f, m),
                      glm::translate(glm::mat4(1.0f), glm::vec3(dx, 0.0f, 0.0f)),
                      true);
    }
    if (glass)
    {
        const uint32_t a = b.addMaterial(glassMaterial(glm::vec3(0.9f, 0.3f, 0.2f), 0.3f));
        const uint32_t m = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.8f, 0.3f), 0.5f));
        const uint32_t c = b.addMaterial(glassMaterial(glm::vec3(0.2f, 0.4f, 0.95f), 0.7f));
        b.addInstance(
            tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -2.6f, 0.6f, a), glm::mat4(1.0f), true);
        b.addInstance(
            tiltedTriangle(-1.6f, 1.6f, -1.2f, 1.2f, -4.0f, -0.5f, m), glm::mat4(1.0f), true);
        b.addInstance(
            tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -1.8f, 0.6f, c), glm::mat4(1.0f), true);
    }
    return b.scene;
}

// An opaque triangle at depth ~3 with a slope, for the overflow scene (splats are in front of it
// and behind it).
MeshScene overflowScene()
{
    MeshBuilder b;
    const uint32_t m = b.addMaterial(opaqueMaterial(glm::vec3(0.6f, 0.5f, 0.9f)));
    b.addInstance(tiltedTriangle(-1.6f, 1.6f, -1.3f, 1.3f, -3.0f, 0.3f, m), glm::mat4(1.0f), true);
    return b.scene;
}

// The full-screen opaque quad at depth 3, with dyadic color so the stochastic sums of identical
// samples are exact.
MeshScene fullScreenScene()
{
    MeshBuilder b;
    const uint32_t m = b.addMaterial(opaqueMaterial(glm::vec3(0.5f, 0.25f, 0.75f)));
    b.addInstance(fullScreenQuad(3.0f, m), glm::mat4(1.0f), true);
    return b.scene;
}

// ---------------------------------------------------------------------------
// Renderer setup and frame capture.
// ---------------------------------------------------------------------------

std::unique_ptr<Renderer> makeRenderer()
{
    auto renderer = std::make_unique<Renderer>(kWidth, kHeight, DepthLayout::None);
    if (!renderer->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }
    if (!renderer->meshesSupported())
    {
        throw std::runtime_error(
            "this device cannot run mesh rendering (meshesSupported() is false)");
    }
    return renderer;
}

// MSAA above 1 renders through MeshPass::renderLayer, which needs the depth MAX resolve. Software
// devices such as lavapipe lack it. Probed once, on a renderer built the way the cases build theirs.
bool deviceHasDepthResolveMax()
{
    static const bool available = makeRenderer()->deviceFeatures().depthResolveMax;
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

void applyMeshSettings(Renderer & renderer, uint32_t msaa, float bias,
                       MeshTransparencyMode transparency = MeshTransparencyMode::SortedLists)
{
    MeshRenderSettings settings = renderer.meshRenderSettings();
    settings.msaaSamples = msaa;
    settings.occlusionDepthBias = bias;
    settings.transparencyMode = transparency;
    renderer.setMeshRenderSettings(settings);
}

void applySort(Renderer & renderer, SortMode mode, uint32_t window = 16, uint32_t samples = 4,
               uint32_t temporalFrames = 1)
{
    SortSettings settings = renderer.sortSettings();
    settings.mode = mode;
    // Only PixelWindow takes a window size (16 or 32); Hybrid's K8 is fixed in the kernel.
    settings.pixelWindow = mode == SortMode::PixelWindow ? window : 16;
    settings.stochasticSamples = samples;
    settings.temporalFrames = temporalFrames;
    renderer.setSortSettings(settings);
}

// Splats (when given) and the mesh scene (when given), with the camera.
void loadFrame(Renderer & renderer, const Camera & camera, const GaussianSet * splats,
               const MeshScene * mesh)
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

std::vector<glm::vec4> toRgba(const std::vector<float> & values)
{
    std::vector<glm::vec4> out(values.size() / 4);
    for (size_t i = 0; i < out.size(); ++i)
    {
        out[i] = glm::vec4(values[4 * i], values[4 * i + 1], values[4 * i + 2], values[4 * i + 3]);
    }
    return out;
}

// What one mesh frame reads back: the image, the opaque layer as the CPU models take it, the
// tile lists with the ray-depth form (window and stochastic modes), and the fragments placed by
// their buffer index (the list values name that index).
struct Frame
{
    std::vector<float> raw;
    std::vector<glm::vec4> image;
    MeshLayerReadback layer;
    std::vector<cpu::MeshOpaquePixel> opaque;
    std::vector<cpu::MeshFragment> fragments;
    study::StudyCandidates candidates;
    uint32_t stochasticFrame = 0;
    uint32_t transparentFragments = 0;
};

std::vector<cpu::MeshOpaquePixel> opaqueOf(const MeshLayerReadback & layer)
{
    const size_t pixels = static_cast<size_t>(layer.width) * layer.height;
    std::vector<cpu::MeshOpaquePixel> out(pixels);
    for (size_t p = 0; p < pixels; ++p)
    {
        out[p].coverage = layer.coverage[p];
        out[p].depth = layer.depth[p];
        out[p].premulRgb =
            glm::vec3(layer.color[4 * p], layer.color[4 * p + 1], layer.color[4 * p + 2]);
    }
    return out;
}

// The GPU's tile lists of the last forward(), as study::captureCandidates downloads them for a
// ForwardPass, plus the mesh frame's fragments (appended after the splat entries, as readFrameLists
// of mesh_glass_test reads them). The ray-depth form is the one the frame computed.
study::StudyCandidates candidatesOf(Renderer & renderer, const Camera & camera)
{
    const ForwardPass & pass = renderer.forwardPassForVerification();
    study::StudyCandidates c;
    c.width = camera.width;
    c.height = camera.height;
    c.tilesX = (camera.width + kTile - 1) / kTile;
    c.tilesY = (camera.height + kTile - 1) / kTile;
    c.fx = camera.fx;
    c.fy = camera.fy;
    c.cx = camera.cx;
    c.cy = camera.cy;

    const uint32_t gaussians = renderer.gaussianCount();
    if (gaussians > 0)
    {
        c.projected.resize(gaussians);
        pass.projected().download(c.projected.data(), gaussians * sizeof(ProjectedGaussian));
    }

    const uint32_t instances =
        pass.lastInstanceCount() + renderer.meshFrameStats().transparentFragments;
    if (instances > 0)
    {
        c.sortedValues.resize(instances);
        pass.sortedValues().download(c.sortedValues.data(), instances * sizeof(uint32_t));
    }

    const size_t tiles = static_cast<size_t>(c.tilesX) * c.tilesY;
    c.tileRanges.resize(tiles);
    pass.tileRanges().download(c.tileRanges.data(), tiles * sizeof(TileRange));

    if (gaussians > 0)
    {
        c.rayForm.resize(static_cast<size_t>(gaussians) * 12);
        pass.rayDepthForm().download(c.rayForm.data(), c.rayForm.size() * sizeof(float));
    }
    return c;
}

std::vector<cpu::MeshFragment> fragmentsOf(Renderer & renderer, uint32_t width)
{
    const MeshTransparentReadback readback = renderer.readTransparentFragments();
    std::vector<cpu::MeshFragment> out(readback.fragments.size());
    std::vector<uint8_t> placed(readback.fragments.size(), 0);
    for (const MeshFragmentReadback & f : readback.fragments)
    {
        if (f.index >= out.size() || placed[f.index] != 0)
        {
            throw std::runtime_error(
                "readTransparentFragments: record index out of range or repeated");
        }
        placed[f.index] = 1;
        cpu::MeshFragment m;
        m.pixel = f.y * width + f.x;
        m.depth = f.depth;
        m.alpha = f.rgba[3]; // already multiplied by the MSAA coverage (plan 5)
        m.color = glm::vec3(f.rgba[0], f.rgba[1], f.rgba[2]);
        out[f.index] = m;
    }
    return out;
}

// Reads the last forward(). Lists and fragments are read only when asked, since they cost copies.
Frame captureFrame(Renderer & renderer, const Camera & camera, bool withLists, bool withFragments)
{
    Frame f;
    f.raw = renderer.readImage();
    f.image = toRgba(f.raw);
    f.layer = renderer.readMeshLayer();
    f.opaque = opaqueOf(f.layer);
    f.transparentFragments = renderer.meshFrameStats().transparentFragments;
    f.stochasticFrame = renderer.forwardPassForVerification().lastStochasticFrame();
    if (withLists)
    {
        f.candidates = candidatesOf(renderer, camera);
    }
    if (withFragments && f.transparentFragments > 0)
    {
        f.fragments = fragmentsOf(renderer, camera.width);
    }
    return f;
}

// ---------------------------------------------------------------------------
// Comparison and reporting.
// ---------------------------------------------------------------------------

struct Comparison
{
    size_t pixels = 0;
    size_t above = 0;       // pixels with any channel above the tolerance
    double worstNorm = 0.0; // worst channel error over its unit (relative: over max(|ref|, floor))
    double worstAbs = 0.0;
    size_t worstPixel = 0;
    int worstChannel = 0;
    double gpu = 0.0;
    double cpu = 0.0;
};

Comparison compareImages(const std::vector<glm::vec4> & gpu, const std::vector<glm::vec4> & ref,
                         bool relative, double tolerance)
{
    Comparison out;
    out.pixels = gpu.size();
    if (gpu.size() != ref.size())
    {
        out.above = out.pixels;
        out.worstNorm = std::numeric_limits<double>::infinity();
        return out;
    }
    for (size_t p = 0; p < gpu.size(); ++p)
    {
        bool pixelAbove = false;
        for (int c = 0; c < 4; ++c)
        {
            const double g = gpu[p][c];
            const double r = ref[p][c];
            double absolute = std::fabs(g - r);
            if (std::isnan(absolute))
            {
                absolute = std::numeric_limits<double>::infinity();
            }
            const double unit = relative ? std::max(std::fabs(r), kScaleFloor) : 1.0;
            const double norm = absolute / unit;
            if (!(norm <= tolerance))
            {
                pixelAbove = true;
            }
            if (!(norm <= out.worstNorm))
            {
                out.worstNorm = norm;
                out.worstAbs = absolute;
                out.worstPixel = p;
                out.worstChannel = c;
                out.gpu = g;
                out.cpu = r;
            }
        }
        if (pixelAbove)
        {
            ++out.above;
        }
    }
    return out;
}

void reportComparison(const std::string & label, const Comparison & c, uint32_t width,
                      bool relative, double tolerance)
{
    const std::string unit = relative ? "relative (floor 0.2)" : "absolute";
    const size_t x = c.pixels > 0 ? c.worstPixel % width : 0;
    const size_t y = c.pixels > 0 ? c.worstPixel / width : 0;
    note(strf(
        "%s: worst %s error %.3g (abs %.3g) at pixel (%zu, %zu) channel %d: GPU %.9g, CPU %.9g; "
        "%zu of %zu pixels above %.1e",
        label.c_str(),
        unit.c_str(),
        c.worstNorm,
        c.worstAbs,
        x,
        y,
        c.worstChannel,
        c.gpu,
        c.cpu,
        c.above,
        c.pixels,
        tolerance));
    check(c.above == 0, label + ": " + std::to_string(c.above) + " pixels above the tolerance");
}

std::string windowName(SortMode mode, uint32_t window)
{
    return std::string(mode == SortMode::Hybrid ? "Hybrid" : "PixelWindow") + " K"
           + std::to_string(window);
}

// ---------------------------------------------------------------------------
// Cases.
// ---------------------------------------------------------------------------

// Window modes with an opaque front triangle, MSAA 1 and 4, against the window model.
void caseWindowModel()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene front = sceneOf(true, false);
    struct Mode
    {
        SortMode mode;
        uint32_t window;
    };
    const Mode modes[] = {
        {SortMode::PixelWindow, 16}, {SortMode::PixelWindow, 32}, {SortMode::Hybrid, 8}};
    for (const Mode & m : modes)
    {
        for (uint32_t msaa : {1u, 4u})
        {
            const std::string label =
                strf("window %s MSAA %u", windowName(m.mode, m.window).c_str(), msaa);
            if (!msaaSupported(msaa, label.c_str()))
            {
                continue;
            }
            auto renderer = makeRenderer();
            loadFrame(*renderer, camera, &splats, &front);
            applyMeshSettings(*renderer, msaa, 0.0f);
            applySort(*renderer, m.mode, m.window);
            renderer->forward(RenderMode::Viewer);
            const Frame f = captureFrame(*renderer, camera, true, false);

            cpu::MeshWindowOptions options;
            options.window = m.window;
            options.occlusionDepthBias = 0.0f;
            const std::vector<glm::vec4> model =
                cpu::renderMeshWindowModel(f.candidates, f.opaque, options);
            const Comparison c = compareImages(f.image, model, true, kWindowTolerance);

            size_t edge = 0;
            for (float coverage : f.layer.coverage)
            {
                edge += (coverage > 0.0f && coverage < 1.0f) ? 1 : 0;
            }
            size_t covered = 0;
            for (float coverage : f.layer.coverage)
            {
                covered += coverage > 0.0f ? 1 : 0;
            }
            note(strf("%s: %zu covered pixels, %zu edge pixels with 0 < cov < 1",
                      label.c_str(),
                      covered,
                      edge));
            if (msaa == 4)
            {
                check(
                    edge > 0,
                    label
                        + ": no edge pixels with 0 < cov < 1, the fixture does not test the edges");
            }
            reportComparison(label, c, kWidth, true, kWindowTolerance);
        }
    }
}

// Overflow: the dense cloud's tile lists are longer than every window, so pops happen; opaque
// classification at arrival is exercised by the splats behind the triangle.
void caseWindowOverflow()
{
    if (!msaaSupported(4, "window_overflow"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = denseCloud();
    const MeshScene front = overflowScene();
    struct Mode
    {
        SortMode mode;
        uint32_t window;
    };
    const Mode modes[] = {
        {SortMode::PixelWindow, 16}, {SortMode::PixelWindow, 32}, {SortMode::Hybrid, 8}};
    for (const Mode & m : modes)
    {
        const std::string label = strf("overflow %s MSAA 4", windowName(m.mode, m.window).c_str());
        auto renderer = makeRenderer();
        loadFrame(*renderer, camera, &splats, &front);
        applyMeshSettings(*renderer, 4, 0.0f);
        applySort(*renderer, m.mode, m.window);
        renderer->forward(RenderMode::Viewer);
        const Frame f = captureFrame(*renderer, camera, true, false);

        uint32_t longest = 0;
        for (const TileRange & range : f.candidates.tileRanges)
        {
            longest = std::max(longest, range.last - range.first);
        }
        note(strf("%s: longest tile list %u entries", label.c_str(), longest));
        check(longest > m.window,
              label + ": no tile list exceeds the window, the overflow path is not exercised");

        cpu::MeshWindowOptions options;
        options.window = m.window;
        const std::vector<glm::vec4> model =
            cpu::renderMeshWindowModel(f.candidates, f.opaque, options);
        reportComparison(label,
                         compareImages(f.image, model, true, kWindowTolerance),
                         kWidth,
                         true,
                         kWindowTolerance);
    }
}

// cov 0: an offscreen visible mesh covers no pixel. Its frame must equal the splat-only frame of
// the same mode bit for bit.
void caseWindowCoverageZero()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene offscreen = sceneOf(true, false, 0.0f, true);
    struct Mode
    {
        SortMode mode;
        uint32_t window;
    };
    const Mode modes[] = {
        {SortMode::PixelWindow, 16}, {SortMode::PixelWindow, 32}, {SortMode::Hybrid, 8}};
    for (const Mode & m : modes)
    {
        for (uint32_t msaa : {1u, 4u})
        {
            const std::string label =
                strf("cov0 %s MSAA %u", windowName(m.mode, m.window).c_str(), msaa);
            if (!msaaSupported(msaa, label.c_str()))
            {
                continue;
            }
            auto meshRenderer = makeRenderer();
            loadFrame(*meshRenderer, camera, &splats, &offscreen);
            applyMeshSettings(*meshRenderer, msaa, 0.0f);
            applySort(*meshRenderer, m.mode, m.window);
            meshRenderer->forward(RenderMode::Viewer);
            const Frame f = captureFrame(*meshRenderer, camera, false, false);
            size_t covered = 0;
            for (float coverage : f.layer.coverage)
            {
                covered += coverage > 0.0f ? 1 : 0;
            }
            check(covered == 0,
                  label + ": the offscreen mesh covers " + std::to_string(covered) + " pixels");

            auto splatRenderer = makeRenderer();
            loadFrame(*splatRenderer, camera, &splats, nullptr);
            applyMeshSettings(*splatRenderer, msaa, 0.0f);
            applySort(*splatRenderer, m.mode, m.window);
            splatRenderer->forward(RenderMode::Viewer);
            const std::vector<float> splatOnly = splatRenderer->readImage();

            const size_t differing = countDifferent(f.raw, splatOnly);
            note(strf("%s: %zu of %zu values differ from the splat-only frame",
                      label.c_str(),
                      differing,
                      splatOnly.size()));
            check(bitIdentical(f.raw, splatOnly),
                  label + ": not bit-identical to the splat-only frame");
        }
    }
}

// Stochastic frames 0..3 against renderMeshStochasticModel, with glass fragments (fragments are on
// in the glass scenes), at MSAA 1 (glass) and 4 (front plus glass).
void caseStochasticModel()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const std::vector<uint16_t> ranks = sabercat::generateBlueNoiseRanks();
    struct Scene
    {
        const char * name;
        bool front;
        uint32_t msaa;
    };
    const Scene scenes[] = {{"glass", false, 1}, {"front+glass", true, 4}};
    for (uint32_t samples : {4u, 8u})
    {
        for (const Scene & s : scenes)
        {
            if (!msaaSupported(s.msaa, strf("stochastic model S%u %s", samples, s.name).c_str()))
            {
                continue;
            }
            const MeshScene mesh = sceneOf(s.front, true);
            auto renderer = makeRenderer();
            loadFrame(*renderer, camera, &splats, &mesh);
            applyMeshSettings(*renderer, s.msaa, 0.0f);
            applySort(*renderer, SortMode::Stochastic, 16, samples, 1);
            for (uint32_t k = 0; k < kFrames; ++k)
            {
                const std::string label = strf("stochastic S%u %s frame %u", samples, s.name, k);
                renderer->forward(RenderMode::Viewer);
                const Frame f = captureFrame(*renderer, camera, true, true);
                check(f.stochasticFrame == k,
                      label + ": the run used frame index " + std::to_string(f.stochasticFrame));
                if (k == 0)
                {
                    note(strf("stochastic S%u %s: %u transparent fragments in the frame",
                              samples,
                              s.name,
                              f.transparentFragments));
                    check(f.transparentFragments > 0,
                          label + ": the glass frame stored no fragments");
                }
                cpu::MeshStochasticOptions options;
                options.samples = samples;
                options.frameIndex = k;
                const std::vector<glm::vec4> model = cpu::renderMeshStochasticModel(
                    f.candidates, ranks, f.opaque, f.fragments, options);
                reportComparison(label,
                                 compareImages(f.image, model, false, kStochasticTolerance),
                                 kWidth,
                                 false,
                                 kStochasticTolerance);
            }
        }
    }
}

// Opaque seeding. cov 0: the offscreen mesh frame equals the splat-only Stochastic frame, bit for
// bit. cov 1: interior pixels show the opaque color exactly, alpha 1, and two renders agree.
void caseStochasticSeeding()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene offscreen = sceneOf(true, false, 0.0f, true);
    for (uint32_t samples : {4u, 8u})
    {
        const std::string label = strf("seeding cov0 S%u", samples);
        if (!msaaSupported(4, label.c_str()))
        {
            continue;
        }
        auto meshRenderer = makeRenderer();
        loadFrame(*meshRenderer, camera, &splats, &offscreen);
        applyMeshSettings(*meshRenderer, 4, 0.0f);
        applySort(*meshRenderer, SortMode::Stochastic, 16, samples, 1);
        meshRenderer->forward(RenderMode::Viewer);
        const Frame f = captureFrame(*meshRenderer, camera, false, false);
        size_t covered = 0;
        for (float coverage : f.layer.coverage)
        {
            covered += coverage > 0.0f ? 1 : 0;
        }
        check(covered == 0,
              label + ": the offscreen mesh covers " + std::to_string(covered) + " pixels");

        auto splatRenderer = makeRenderer();
        loadFrame(*splatRenderer, camera, &splats, nullptr);
        applyMeshSettings(*splatRenderer, 4, 0.0f);
        applySort(*splatRenderer, SortMode::Stochastic, 16, samples, 1);
        splatRenderer->forward(RenderMode::Viewer);
        const std::vector<float> splatOnly = splatRenderer->readImage();
        note(strf("%s: %zu of %zu values differ from the splat-only frame",
                  label.c_str(),
                  countDifferent(f.raw, splatOnly),
                  splatOnly.size()));
        check(bitIdentical(f.raw, splatOnly),
              label + ": not bit-identical to the splat-only frame");
    }

    // cov 1: the full-screen opaque quad at MSAA 1, all splats behind it.
    const GaussianSet behind = behindCloud();
    const MeshScene quad = fullScreenScene();
    for (uint32_t samples : {4u, 8u})
    {
        const std::string label = strf("seeding cov1 S%u", samples);
        auto renderer = makeRenderer();
        loadFrame(*renderer, camera, &behind, &quad);
        applyMeshSettings(*renderer, 1, 0.0f);
        applySort(*renderer, SortMode::Stochastic, 16, samples, 1);
        renderer->forward(RenderMode::Viewer);
        const Frame f = captureFrame(*renderer, camera, false, false);

        size_t interior = 0;
        size_t mismatched = 0;
        size_t alphaOff = 0;
        for (size_t p = 0; p < f.image.size(); ++p)
        {
            if (f.layer.coverage[p] != 1.0f)
            {
                continue;
            }
            ++interior;
            for (int c = 0; c < 3; ++c)
            {
                const float expected = f.layer.color[4 * p + c];
                mismatched += std::memcmp(&f.image[p][c], &expected, sizeof(float)) != 0 ? 1 : 0;
            }
            alphaOff += f.image[p].a != 1.0f ? 1 : 0;
        }
        note(strf("%s: %zu interior pixels (cov 1), %zu channels not equal to the opaque color, "
                  "%zu alpha not 1",
                  label.c_str(),
                  interior,
                  mismatched,
                  alphaOff));
        check(interior > 0, label + ": no pixel with cov 1");
        check(mismatched == 0, label + ": interior color is not the opaque color exactly");
        check(alphaOff == 0, label + ": interior alpha is not 1");

        // A fresh renderer's first frame must equal this one bit for bit (frame index 0 both).
        auto again = makeRenderer();
        loadFrame(*again, camera, &behind, &quad);
        applyMeshSettings(*again, 1, 0.0f);
        applySort(*again, SortMode::Stochastic, 16, samples, 1);
        again->forward(RenderMode::Viewer);
        const std::vector<float> second = again->readImage();
        note(strf("%s: %zu of %zu values differ between two fresh renderers",
                  label.c_str(),
                  countDifferent(f.raw, second),
                  second.size()));
        check(bitIdentical(f.raw, second), label + ": two fresh renderers differ");
    }
}

// The fragment threshold keys are record content, so two fresh renderers agree bit for bit on the
// first frame of a glass scene, and a repeat frame agrees with the first.
void caseStochasticDeterminism()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = sceneOf(false, true);
    for (uint32_t samples : {4u, 8u})
    {
        const std::string label = strf("determinism S%u glass", samples);
        std::vector<float> first;
        std::vector<float> second;
        {
            auto a = makeRenderer();
            loadFrame(*a, camera, &splats, &glass);
            applyMeshSettings(*a, 1, 0.0f);
            applySort(*a, SortMode::Stochastic, 16, samples, 1);
            a->forward(RenderMode::Viewer);
            first = a->readImage();
            const uint32_t fragments = a->meshFrameStats().transparentFragments;
            check(fragments > 0, label + ": no fragments in the frame");
        }
        {
            auto b = makeRenderer();
            loadFrame(*b, camera, &splats, &glass);
            applyMeshSettings(*b, 1, 0.0f);
            applySort(*b, SortMode::Stochastic, 16, samples, 1);
            b->forward(RenderMode::Viewer);
            second = b->readImage();
        }
        note(strf("%s: %zu of %zu values differ between two fresh renderers",
                  label.c_str(),
                  countDifferent(first, second),
                  first.size()));
        check(bitIdentical(first, second), label + ": two fresh renderers differ");
    }
}

// Reset rules (plan 3.11.8): after a setting or a mesh change, the next frame is a fresh renderer's
// first frame, bit for bit. The history uses temporalFrames 8 so earlier frames would differ.
void caseStochasticReset()
{
    if (!msaaSupported(4, "stochastic_reset"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene glass = sceneOf(true, true);

    // (a) The sample count changes (S4 to S8).
    {
        auto a = makeRenderer();
        loadFrame(*a, camera, &splats, &glass);
        applyMeshSettings(*a, 4, 0.0f);
        applySort(*a, SortMode::Stochastic, 16, 4, 8);
        for (int i = 0; i < 3; ++i)
        {
            a->forward(RenderMode::Viewer);
        }
        applySort(*a, SortMode::Stochastic, 16, 8, 8);
        a->forward(RenderMode::Viewer);
        const std::vector<float> after = a->readImage();

        auto b = makeRenderer();
        loadFrame(*b, camera, &splats, &glass);
        applyMeshSettings(*b, 4, 0.0f);
        applySort(*b, SortMode::Stochastic, 16, 8, 8);
        b->forward(RenderMode::Viewer);
        const std::vector<float> fresh = b->readImage();
        note(strf("reset on sample count: %zu of %zu values differ from a fresh first frame",
                  countDifferent(after, fresh),
                  fresh.size()));
        check(bitIdentical(after, fresh),
              "reset on sample count: the frame after is not a fresh first frame");
    }

    // (b) A mesh setting changes (the occlusion bias).
    {
        auto a = makeRenderer();
        loadFrame(*a, camera, &splats, &glass);
        applyMeshSettings(*a, 4, 0.0f);
        applySort(*a, SortMode::Stochastic, 16, 4, 8);
        for (int i = 0; i < 3; ++i)
        {
            a->forward(RenderMode::Viewer);
        }
        applyMeshSettings(*a, 4, 0.01f);
        a->forward(RenderMode::Viewer);
        const std::vector<float> after = a->readImage();

        auto b = makeRenderer();
        loadFrame(*b, camera, &splats, &glass);
        applyMeshSettings(*b, 4, 0.01f);
        applySort(*b, SortMode::Stochastic, 16, 4, 8);
        b->forward(RenderMode::Viewer);
        const std::vector<float> fresh = b->readImage();
        note(strf("reset on mesh settings: %zu of %zu values differ from a fresh first frame",
                  countDifferent(after, fresh),
                  fresh.size()));
        check(bitIdentical(after, fresh),
              "reset on mesh settings: the frame after is not a fresh first frame");
    }

    // (c) An instance moves: the mesh is cleared and re-added with its front triangle shifted.
    {
        const MeshScene moved = sceneOf(true, true, 0.05f);
        auto a = makeRenderer();
        loadFrame(*a, camera, &splats, &glass);
        applyMeshSettings(*a, 4, 0.0f);
        applySort(*a, SortMode::Stochastic, 16, 4, 8);
        for (int i = 0; i < 3; ++i)
        {
            a->forward(RenderMode::Viewer);
        }
        a->clearMeshes();
        a->addMeshes(moved);
        a->forward(RenderMode::Viewer);
        const std::vector<float> after = a->readImage();

        auto b = makeRenderer();
        loadFrame(*b, camera, &splats, &moved);
        applyMeshSettings(*b, 4, 0.0f);
        applySort(*b, SortMode::Stochastic, 16, 4, 8);
        b->forward(RenderMode::Viewer);
        const std::vector<float> fresh = b->readImage();
        note(strf("reset on instance move: %zu of %zu values differ from a fresh first frame",
                  countDifferent(after, fresh),
                  fresh.size()));
        check(bitIdentical(after, fresh),
              "reset on instance move: the frame after is not a fresh first frame");
    }
}

// WeightedOIT is ignored by Stochastic: the frame is bit-identical to the SortedLists frame, the
// effective mode is SortedLists, and one warning is logged (counted in the logger's mirror file).
void caseStochasticWeightedOit()
{
    if (!msaaSupported(4, "stochastic_weighted_oit"))
    {
        return;
    }
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene scene = sceneOf(true, true);
    examples::ScratchDir scratch("mesh_sortmodes_oit");
    const std::string logPath = (scratch.path() / "warnings.log").string();
    const bool opened = Logger::setLogFile(logPath);
    check(opened, "the warning log file could not be opened");

    auto sorted = makeRenderer();
    loadFrame(*sorted, camera, &splats, &scene);
    applyMeshSettings(*sorted, 4, 0.0f, MeshTransparencyMode::SortedLists);
    applySort(*sorted, SortMode::Stochastic, 16, 4, 1);
    sorted->forward(RenderMode::Viewer);
    const std::vector<float> sortedImage = sorted->readImage();

    auto oit = makeRenderer();
    loadFrame(*oit, camera, &splats, &scene);
    applyMeshSettings(*oit, 4, 0.0f, MeshTransparencyMode::WeightedOIT);
    applySort(*oit, SortMode::Stochastic, 16, 4, 1);
    oit->forward(RenderMode::Viewer);
    const std::vector<float> oitImage = oit->readImage();
    const uint32_t effective = oit->meshFrameStats().effectiveTransparencyMode;
    oit->forward(RenderMode::Viewer); // a second frame with the same settings must not warn again
    const std::vector<float> oitSecond = oit->readImage();
    sorted->forward(RenderMode::Viewer); // the SortedLists frame at the same frame index
    const std::vector<float> sortedSecond = sorted->readImage();

    Logger::setLogFile(""); // closes the mirror file before it is read
    size_t warnings = 0;
    {
        std::ifstream in(logPath);
        std::string line;
        while (std::getline(in, line))
        {
            warnings += line.find("not used with the Stochastic") != std::string::npos ? 1 : 0;
        }
    }

    note(strf("stochastic + WeightedOIT: %zu of %zu values differ from SortedLists; effective mode "
              "%u; %zu warnings",
              countDifferent(oitImage, sortedImage),
              sortedImage.size(),
              effective,
              warnings));
    check(bitIdentical(oitImage, sortedImage),
          "Stochastic with WeightedOIT is not bit-identical to SortedLists");
    check(bitIdentical(oitSecond, sortedSecond),
          "the second WeightedOIT frame is not bit-identical to SortedLists");
    check(effective == static_cast<uint32_t>(MeshTransparencyMode::SortedLists),
          "Stochastic with WeightedOIT did not report SortedLists");
    check(warnings == 1,
          "expected one warning for Stochastic with WeightedOIT, got " + std::to_string(warnings));
}

// PixelWindow and Hybrid refuse visible BLEND primitives in both transparency modes (plan 3.11.7).
void caseRefusals()
{
    const Camera camera = makeCamera(kWidth, kHeight);
    const GaussianSet splats = glassCloud();
    const MeshScene scene = sceneOf(false, true);
    check(!sortModeCompatibleWithMeshes(SortMode::PixelWindow, true),
          "PixelWindow reported compatible with BLEND");
    check(!sortModeCompatibleWithMeshes(SortMode::Hybrid, true),
          "Hybrid reported compatible with BLEND");
    check(sortModeCompatibleWithMeshes(SortMode::Stochastic, true),
          "Stochastic reported incompatible with BLEND");
    for (SortMode mode : {SortMode::PixelWindow, SortMode::Hybrid})
    {
        for (MeshTransparencyMode transparency :
             {MeshTransparencyMode::SortedLists, MeshTransparencyMode::WeightedOIT})
        {
            const char * name =
                transparency == MeshTransparencyMode::WeightedOIT ? "WeightedOIT" : "SortedLists";
            const std::string label =
                std::string("refused ") + sortModeName(mode) + " with BLEND, " + name;
            auto renderer = makeRenderer();
            loadFrame(*renderer, camera, &splats, &scene);
            applyMeshSettings(*renderer, 1, 0.0f, transparency);
            applySort(*renderer, mode, 16, 4, 1);
            expectThrowContaining(label,
                                  "does not support transparent meshes",
                                  [&] { renderer->forward(RenderMode::Viewer); });
        }
    }
}

// The window and stochastic kernels' static shared memory against the device limit. The
// compile-time sizes are in mesh_sort_modes_layout.h. The named error for a smaller device limit is
// raised by a file-local helper of forward_pass.cpp with no test hook, so that half is skipped.
void caseSharedMemory()
{
    using namespace sabercat::mesh_sort_gpu;
    auto renderer = makeRenderer();
    const uint32_t limit = renderer->deviceFeatures().maxComputeSharedMemory;
    note(strf("shared memory: window %u B, stochastic %u B, device limit %u B (kernel limit %u B)",
              kWindowMeshSharedBytes,
              kStochMeshSharedBytes,
              limit,
              kSharedMemoryLimitBytes));
    check(kWindowMeshSharedBytes <= kSharedMemoryLimitBytes,
          "window kernel exceeds the 32 KB plan limit");
    check(kStochMeshSharedBytes <= kSharedMemoryLimitBytes,
          "stochastic kernel exceeds the 32 KB plan limit");
    check(kWindowMeshSharedBytes <= limit,
          "window kernel exceeds this device's shared memory limit");
    check(kStochMeshSharedBytes <= limit,
          "stochastic kernel exceeds this device's shared memory limit");
    note("shared memory: the named error for a smaller device limit is not reachable from this "
         "test (SKIP)");
}

struct NamedCase
{
    const char * name;
    void (*run)();
};

const NamedCase kCases[] = {
    {"window_model", caseWindowModel},
    {"window_overflow", caseWindowOverflow},
    {"window_coverage_zero", caseWindowCoverageZero},
    {"stochastic_model", caseStochasticModel},
    {"stochastic_seeding", caseStochasticSeeding},
    {"stochastic_determinism", caseStochasticDeterminism},
    {"stochastic_reset", caseStochasticReset},
    {"stochastic_weighted_oit", caseStochasticWeightedOit},
    {"refused_window_modes", caseRefusals},
    {"shared_memory", caseSharedMemory},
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

    std::printf("\nmesh_sortmodes_test: %d checks, %d failures, %d failing cases of %zu\n",
                g_checks,
                g_failures,
                caseFailures,
                sizeof(kCases) / sizeof(kCases[0]));
    if (g_failures != 0)
    {
        std::printf("mesh_sortmodes_test: FAILED\n");
        return EXIT_FAILURE;
    }
    std::printf("mesh_sortmodes_test: PASSED\n");
    return EXIT_SUCCESS;
}
