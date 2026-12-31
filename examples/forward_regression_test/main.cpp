// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Forward-output regression test.
//
// Renders the fixed scenes built in code, plus the extended rows in kExtendedRows,
// and compares an FNV-1a 64-bit hash of each output's exact bytes with the stored
// constants in kExpected.
// Forward output is bitwise reproducible on a given device and driver, so any
// change to the forward pass's output bits fails this test until the change is
// acknowledged and documented. Backward is not covered: fp32 atomics make it
// non-reproducible.
//
// Coverage: the original rows hash readImage() (color and alpha). The extended
// rows add the lit image, the G-buffer planes, the depth output and the sort
// modes; each row says what it hashes in kExtendedRows. The P5 mesh rows
// (mesh_opaque_box, mesh_glass_sorted) add an opaque box and three BLEND
// triangles over the rotated_sh3 cloud, 1x, SortedLists; they skip without mesh
// support.
//
// Inputs come from a seeded xorshift32 generator. Every float is built with
// exact or correctly rounded operations only (integer to float by powers of
// two, +, -, *, /, sqrt); the host never calls a transcendental function. So
// the inputs are the same in Debug and Release and on any host byte order (the
// hash feeds each float's bytes least-significant first).
//
// Each scene is rendered twice, each time on a fresh Renderer. The two hashes
// must agree on every device; a disagreement is reported as nondeterminism,
// separately from a numerics change.
//
// Usage:
//   sabercat_forward_regression_test          check every scene against kExpected
//   sabercat_forward_regression_test --print  print the current hashes and device as table rows

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"

#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

// The stored hashes. This table is the only place the expected output lives.
//
// If this test fails after an intentional change to forward numerics, re-run
// with --print to get the new hashes, update this table in the same commit,
// and add a 'Numerics' entry to CHANGELOG.md describing the change and its
// measured effect.
//
// A failure that is not a deliberate numerics change is a bug. A
// NONDETERMINISM line means two renders of the same scene in one process
// disagreed (a driver, race or uninitialized-read problem), not a numerics
// change.
//
// Reference device. The hashes are comparable only on the device and driver
// they were recorded on (kReference). Other GPUs or driver versions can round
// exp() or contract FMA differently, so there the test still runs the
// determinism check, prints the hashes, and reports a [SKIP] line instead of
// comparing. To move the reference to another device or driver, run --print on
// that machine, then update kReference and kExpected in the same commit. If only
// the device or driver changed and Sabercat did not, no 'Numerics' entry is
// needed.
constexpr const char * kPolicy =
    "If this test fails after an intentional change to forward numerics, re-run "
    "with --print to get the new hashes, update this table in the same commit, "
    "and add a 'Numerics' entry to CHANGELOG.md describing the change and its "
    "measured effect.";

struct ReferenceDevice
{
    const char * name;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t driverVersion;
};

// Recorded with --print on the reference machine.
constexpr ReferenceDevice kReference = {"NVIDIA GeForce RTX 5070 Ti", 0x10deu, 0x2c05u, 0x98960000u};

struct ExpectedHash
{
    const char * scene;
    uint64_t hash;
};

constexpr ExpectedHash kExpected[] = {
    {"sparse_sh0", 0x2981e7d4c5d6ca3fULL},
    {"rotated_sh3", 0x84e0f48c68dd8c89ULL},
    {"rotated_sh3_aa", 0xe07019535b419da0ULL},
    {"edge_odd_sh3", 0xfa090278f0c41de1ULL},
    // P0.2 rows: recorded on 1.1.0 code (f3ade96) on the reference device.
    {"lit_env_dir", 0x195efe0312bc0ecdULL},
    {"lit_pcss", 0x37d410969ca7d403ULL},
    {"gbuffer_planes", 0xfac514cc9337c9b7ULL},
    {"depth_dcf", 0x2146034d42ad7f4bULL},
    {"sort_stable", 0xf8d5e32f036dde06ULL},
    {"sort_tileray", 0x6ee60d9bf70a1ea8ULL},
    // sort_window16 and sort_hybrid8 re-recorded for 1.3.0: with the Vulkan 1.4 instance the driver
    // fuses the color accumulation in tile_rasterize_window into an FMA (allowed, the SPIR-V has no
    // NoContraction). At most 3-4 ULP per channel, alpha bit-identical; the same in Release, Debug and ASan.
    {"sort_window16", 0x48296e5a0432d3acULL},
    {"sort_hybrid8", 0x3762cdbaafccbdd3ULL},
    {"sort_stochastic4", 0x7fe1a95c437e79e3ULL},
    {"lit_rt", 0xed0cb1ce0456074eULL},
    // P5 rows: triangle meshes over the rotated_sh3 cloud, recorded on the 1.2.0 tree.
    {"mesh_opaque_box", 0xa93d2cbb6085252bULL},
    {"mesh_glass_sorted", 0xe4e1dd201345df92ULL},
    // P5b row: the mesh_glass_sorted fixture with WeightedOIT, 1x, Viewer, Default order.
    {"mesh_glass_oit", 0xe1c25869b8eed9f2ULL},
};

// xorshift32 (Marsaglia, 2003). Its output is an exact function of the seed,
// and the seed must be nonzero.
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

// Host arrays in the GaussianHostInput layout. Each draw from the generator
// gets its own statement: the order of argument evaluation is unspecified in
// C++, so two draws inside one call expression could swap between builds.
struct GaussianSet
{
    std::vector<float> means;     // 4 per Gaussian (xyz, pad)
    std::vector<float> scales;    // 4 per Gaussian (linear, xyz, pad)
    std::vector<float> rotations; // 4 per Gaussian (unit quaternion, xyzw)
    std::vector<float> opacities; // 1 per Gaussian, in [0, 1]
    std::vector<float> sh;        // 64 per Gaussian: 16 coefficients x (rgb, pad)

    uint32_t count() const
    {
        return static_cast<uint32_t>(opacities.size());
    }
};

struct Scene
{
    const char * name = "";
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t shDegree = 0;
    bool antialiased = false;
    Camera camera;
    GaussianSet gaussians;
};

// Identity of the device a renderer runs on, as Vulkan reports it.
struct DeviceIdentity
{
    uint32_t vendorID = 0;
    uint32_t deviceID = 0;
    uint32_t driverVersion = 0;
    std::string name;
};

DeviceIdentity identify(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties {};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    DeviceIdentity id;
    id.vendorID = properties.vendorID;
    id.deviceID = properties.deviceID;
    id.driverVersion = properties.driverVersion;
    id.name = properties.deviceName;
    return id;
}

bool matchesReference(const DeviceIdentity & id)
{
    return id.vendorID == kReference.vendorID && id.deviceID == kReference.deviceID
           && id.driverVersion == kReference.driverVersion;
}

glm::vec3 drawBox(Xorshift32 & rng, glm::vec3 lo, glm::vec3 hi)
{
    glm::vec3 v;
    v.x = rng.range(lo.x, hi.x);
    v.y = rng.range(lo.y, hi.y);
    v.z = rng.range(lo.z, hi.z);
    return v;
}

// Appends one Gaussian: the given center and linear scale, a random unit
// rotation, the given opacity, and random SH (wide DC, small higher bands).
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
            const float coefficient = rng.range(-spread, spread);
            set.sh.push_back(coefficient);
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

// Camera-to-world transform for a unit quaternion (xyzw) and a position.
// Columns are written out from the standard quaternion-to-matrix formulas.
glm::mat4 makePose(float x, float y, float z, float w, glm::vec3 position)
{
    const float norm = std::sqrt(x * x + y * y + z * z + w * w);
    x /= norm;
    y /= norm;
    z /= norm;
    w /= norm;

    glm::mat4 m(1.0f);
    m[0] = glm::vec4(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + z * w), 2.0f * (x * z - y * w), 0.0f);
    m[1] = glm::vec4(2.0f * (x * y - z * w), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + x * w), 0.0f);
    m[2] = glm::vec4(2.0f * (x * z + y * w), 2.0f * (y * z - x * w), 1.0f - 2.0f * (x * x + y * y), 0.0f);
    m[3] = glm::vec4(position, 1.0f);
    return m;
}

Camera makeCamera(uint32_t width, uint32_t height, float fx, float fy, float cx, float cy,
                  const glm::mat4 & cameraToWorld)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;
    camera.cameraToWorld = cameraToWorld;
    return camera;
}

// Scenes (b) and (c): the same cloud, rotated and translated camera, off-center
// principal point, fx != fy. Only the antialiasing flag differs.
Scene buildRotatedScene(const char * name, bool antialiased)
{
    Scene scene;
    scene.name = name;
    scene.width = 256;
    scene.height = 192;
    scene.shDegree = 3;
    scene.antialiased = antialiased;
    scene.camera = makeCamera(256, 192, 310.0f, 290.0f, 119.5f, 101.25f,
                              makePose(0.04f, -0.06f, 0.02f, 1.0f, glm::vec3(0.4f, -0.3f, 5.0f)));

    Xorshift32 rng(0x2C0FFEE1u);
    appendScatter(scene.gaussians, rng, 5000, glm::vec3(-1.2f, -1.2f, -1.2f), glm::vec3(1.2f, 1.2f, 1.2f),
                  0.03f, 0.2f);
    return scene;
}

// Scene (d): splats at and past the near plane, behind the camera, partly
// off-screen, coincident overlaps, and opacities at the 1/255 threshold.
// Image 97x61 (odd sizes, not tile multiples).
Scene buildEdgeScene()
{
    Scene scene;
    scene.name = "edge_odd_sh3";
    scene.width = 97;
    scene.height = 61;
    scene.shDegree = 3;
    scene.antialiased = false;
    scene.camera = makeCamera(97, 61, 55.0f, 60.0f, 48.5f, 30.5f, glm::mat4(1.0f));

    GaussianSet & set = scene.gaussians;
    Xorshift32 rng(0x0DDBA11u);

    // Near plane: centers 0.02 to 0.5 in front of the camera, small scales.
    for (uint32_t i = 0; i < 120; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-0.3f, -0.3f, -0.5f), glm::vec3(0.3f, 0.3f, -0.02f));
        const glm::vec3 scale = drawBox(rng, glm::vec3(0.005f), glm::vec3(0.08f));
        const float opacity = rng.range(0.3f, 1.0f);
        appendGaussian(set, rng, center, scale, opacity);
    }

    // Behind the camera (positive z): must contribute nothing.
    for (uint32_t i = 0; i < 60; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-1.0f, -1.0f, 0.2f), glm::vec3(1.0f, 1.0f, 2.0f));
        const glm::vec3 scale = drawBox(rng, glm::vec3(0.05f), glm::vec3(0.5f));
        const float opacity = rng.range(0.5f, 1.0f);
        appendGaussian(set, rng, center, scale, opacity);
    }

    // Scatter, partly off-screen, with large scales.
    appendScatter(set, rng, 200, glm::vec3(-4.0f, -3.0f, -6.0f), glm::vec3(4.0f, 3.0f, -1.0f), 0.05f, 1.5f);

    // Overlaps: 15 clusters of 10 Gaussians with identical centers.
    for (uint32_t c = 0; c < 15; ++c)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-1.0f, -0.8f, -3.0f), glm::vec3(1.0f, 0.8f, -2.0f));
        for (uint32_t k = 0; k < 10; ++k)
        {
            const glm::vec3 scale = drawBox(rng, glm::vec3(0.3f), glm::vec3(0.6f));
            const float opacity = rng.range(0.5f, 1.0f);
            appendGaussian(set, rng, center, scale, opacity);
        }
    }

    // Opacity at the 1/255 threshold: k/255 for k = 0..3 (exact integer
    // over 255, correctly rounded).
    for (uint32_t i = 0; i < 40; ++i)
    {
        const uint32_t k = rng.next() % 4u;
        const glm::vec3 center = drawBox(rng, glm::vec3(-0.5f, -0.5f, -3.0f), glm::vec3(0.5f, 0.5f, -1.0f));
        const glm::vec3 scale = drawBox(rng, glm::vec3(0.2f), glm::vec3(0.6f));
        const float opacity = static_cast<float>(k) / 255.0f;
        appendGaussian(set, rng, center, scale, opacity);
    }

    // Near-opaque: 254/255 and fully opaque.
    for (uint32_t i = 0; i < 30; ++i)
    {
        const glm::vec3 center = drawBox(rng, glm::vec3(-1.5f, -1.0f, -4.0f), glm::vec3(1.5f, 1.0f, -2.0f));
        const glm::vec3 scale = drawBox(rng, glm::vec3(0.1f), glm::vec3(0.4f));
        const float opacity = (i % 2 == 0) ? 1.0f : 254.0f / 255.0f;
        appendGaussian(set, rng, center, scale, opacity);
    }

    return scene;
}

std::vector<Scene> buildScenes()
{
    std::vector<Scene> scenes;

    // (a) Identity camera, SH degree 0, no antialiasing.
    Scene sparse;
    sparse.name = "sparse_sh0";
    sparse.width = 256;
    sparse.height = 192;
    sparse.shDegree = 0;
    sparse.antialiased = false;
    sparse.camera = makeCamera(256, 192, 200.0f, 200.0f, 128.0f, 96.0f, glm::mat4(1.0f));
    {
        Xorshift32 rng(0x1A2B3C01u);
        appendScatter(sparse.gaussians, rng, 2000, glm::vec3(-2.0f, -1.5f, -8.0f), glm::vec3(2.0f, 1.5f, -3.0f),
                      0.02f, 0.15f);
    }
    scenes.push_back(std::move(sparse));

    // (b) Rotated and translated camera, SH degree 3, antialiasing off.
    scenes.push_back(buildRotatedScene("rotated_sh3", false));

    // (c) As (b), with antialiasing on.
    scenes.push_back(buildRotatedScene("rotated_sh3_aa", true));

    // (d) Edge cases, 97x61.
    scenes.push_back(buildEdgeScene());

    return scenes;
}

// FNV-1a 64 over the image's float bit patterns. Each float contributes its
// four bytes least-significant first, so the hash is the same on any host
// byte order.
uint64_t fnv1a64(const std::vector<float> & values)
{
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (float value : values)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        for (int shift = 0; shift < 32; shift += 8)
        {
            hash ^= static_cast<uint64_t>((bits >> shift) & 0xffu);
            hash *= 0x100000001b3ULL;
        }
    }
    return hash;
}

struct Rendered
{
    std::vector<float> image;
    DeviceIdentity device;
};

// Renders one scene on a fresh headless Renderer and returns readImage() and
// the device it ran on.
Rendered renderScene(const Scene & scene)
{
    Renderer renderer(scene.width, scene.height);
    if (!renderer.initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }

    GaussianHostInput input;
    input.count = scene.gaussians.count();
    input.means = scene.gaussians.means.data();
    input.scales = scene.gaussians.scales.data();
    input.rotations = scene.gaussians.rotations.data();
    input.opacities = scene.gaussians.opacities.data();
    input.shCoefficients = scene.gaussians.sh.data();
    input.shDegree = scene.shDegree;
    input.antialiased = scene.antialiased;

    renderer.setGaussians(input);
    renderer.setCamera(scene.camera);
    renderer.forward();

    Rendered result;
    result.image = renderer.readImage();
    result.device = identify(renderer);
    const size_t expected = static_cast<size_t>(scene.width) * scene.height * 4;
    if (result.image.size() != expected)
    {
        throw std::runtime_error("readImage() returned " + std::to_string(result.image.size()) + " floats, expected "
                                 + std::to_string(expected));
    }
    return result;
}

// Context only, not part of the check: the mean over every RGBA value, and the
// fraction of pixels with any coverage (alpha > 0).
void imageStats(const std::vector<float> & image, double & mean, double & coverage)
{
    double sum = 0.0;
    for (float v : image)
    {
        sum += static_cast<double>(v);
    }
    const size_t pixels = image.size() / 4;
    size_t covered = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        if (image[4 * p + 3] > 0.0f)
        {
            ++covered;
        }
    }
    mean = image.empty() ? 0.0 : sum / static_cast<double>(image.size());
    coverage = pixels == 0 ? 0.0 : static_cast<double>(covered) / static_cast<double>(pixels);
}

const ExpectedHash * findExpected(const char * scene)
{
    for (const ExpectedHash & entry : kExpected)
    {
        if (std::strcmp(entry.scene, scene) == 0)
        {
            return &entry;
        }
    }
    return nullptr;
}

// ---- Extended rows (P0.2) ----
//
// Rows beyond the original four. They share one scene (rotated_sh3, built once
// in main) and differ only in what they render and how it is configured. Each
// render uses a fresh Renderer, as renderScene() does, so no state carries over
// from one render to the next.

// What one row renders. `hashed` is the data the row freezes. `context` is an
// RGBA image for the mean and coverage columns, which are context only.
struct RowRender
{
    std::vector<float> hashed;
    std::vector<float> context;
    DeviceIdentity device;
    bool skipped = false; // the device lacks a feature the row needs
    const char * skipReason = nullptr; // what a skipped row names; null means no ray query
};

RowRender fromRendered(Rendered rendered)
{
    RowRender out;
    out.context = rendered.image;
    out.hashed = std::move(rendered.image);
    out.device = std::move(rendered.device);
    return out;
}

// One row as main() runs it. `render` makes one fresh render. main() calls it
// `renders` times and compares the hashes of the results.
struct RowCheck
{
    const char * name;
    uint32_t width;
    uint32_t height;
    uint32_t renders;
    // A disagreement excludes the row from the compared set instead of failing
    // the test. Only lit_rt uses this; its determinism is not yet established.
    bool excludeIfNondeterministic;
    std::function<RowRender()> render;
};

// What an extended row renders and hashes.
enum class RowKind : uint32_t
{
    Lit,     // readLitImage() of a Viewer forward with lighting on
    GBuffer, // the three readGBuffer() planes of the same forward
    Depth,   // readDepth() of a Differentiable forward with DepthCoverageFront
    Viewer,  // readImage() of a Viewer forward with a SortSettings mode
};

struct ExtendedRow
{
    const char * name;
    RowKind kind;
    ShadowMode shadows; // Lit: the shadow source (ShadowMode::None where unused)
    SortMode sort;      // Viewer: the sort order (SortMode::Default where unused)
    uint32_t renders;
    bool excludeIfNondeterministic;
};

// The extended rows, in the order --print lists them.
constexpr ExtendedRow kExtendedRows[] = {
    {"lit_env_dir", RowKind::Lit, ShadowMode::None, SortMode::Default, 2, false},
    {"lit_pcss", RowKind::Lit, ShadowMode::PCSS, SortMode::Default, 2, false},
    {"gbuffer_planes", RowKind::GBuffer, ShadowMode::None, SortMode::Default, 2, false},
    {"depth_dcf", RowKind::Depth, ShadowMode::None, SortMode::Default, 2, false},
    {"sort_stable", RowKind::Viewer, ShadowMode::None, SortMode::Stable, 2, false},
    {"sort_tileray", RowKind::Viewer, ShadowMode::None, SortMode::TileRayDepth, 2, false},
    {"sort_window16", RowKind::Viewer, ShadowMode::None, SortMode::PixelWindow, 2, false},
    {"sort_hybrid8", RowKind::Viewer, ShadowMode::None, SortMode::Hybrid, 2, false},
    {"sort_stochastic4", RowKind::Viewer, ShadowMode::None, SortMode::Stochastic, 2, false},
    {"lit_rt", RowKind::Lit, ShadowMode::RayTraced, SortMode::Default, 3, true},
};

// Host input for a scene's Gaussians. renderScene() builds the same thing inline;
// it is kept as is so the original rows' code path does not change.
GaussianHostInput gaussianInput(const Scene & scene)
{
    GaussianHostInput input;
    input.count = scene.gaussians.count();
    input.means = scene.gaussians.means.data();
    input.scales = scene.gaussians.scales.data();
    input.rotations = scene.gaussians.rotations.data();
    input.opacities = scene.gaussians.opacities.data();
    input.shCoefficients = scene.gaussians.sh.data();
    input.shDegree = scene.shDegree;
    input.antialiased = scene.antialiased;
    return input;
}

// A fresh headless renderer with the scene and camera set, before any forward.
std::unique_ptr<Renderer> makeRenderer(const Scene & scene, DepthLayout depthLayout)
{
    auto renderer = std::make_unique<Renderer>(scene.width, scene.height, depthLayout);
    if (!renderer->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }
    renderer->setGaussians(gaussianInput(scene));
    renderer->setCamera(scene.camera);
    return renderer;
}

// Throws if a readback is not the size the row expects, so a short or long
// readback cannot be hashed silently.
void requireSize(const std::vector<float> & values, size_t expected, const char * what)
{
    if (values.size() != expected)
    {
        throw std::runtime_error(std::string(what) + " returned " + std::to_string(values.size())
                                 + " floats, expected " + std::to_string(expected));
    }
}

// Appends a G-buffer plane as x, y, z, w per pixel.
void appendPlane(std::vector<float> & out, const std::vector<glm::vec4> & plane)
{
    for (const glm::vec4 & v : plane)
    {
        out.insert(out.end(), {v.x, v.y, v.z, v.w});
    }
}

// Literal lights for the lit rows. The direction is a unit vector in exact
// arithmetic (0.6^2 + 0.8^2 = 1), and every value is a literal, never computed
// from trig, so the inputs are the same in Debug and Release.
void enableLighting(Renderer & renderer, ShadowMode shadows)
{
    Light sun;
    sun.type = LightType::Directional;
    sun.direction = glm::vec3(0.6f, -0.8f, 0.0f);
    sun.color = glm::vec3(1.0f);
    sun.intensity = 2.0f;
    sun.castsShadows = 1;
    renderer.setLights({sun});

    // Radiance SH of degree 2: small multiples of 1/32 in the lower bands.
    EnvironmentLight environment;
    environment.sh[0] = glm::vec3(0.5f);
    environment.sh[1] = glm::vec3(0.125f, 0.0f, 0.0f);
    environment.sh[2] = glm::vec3(0.0f, 0.125f, 0.0f);
    environment.sh[3] = glm::vec3(0.0f, 0.0f, 0.125f);
    environment.sh[4] = glm::vec3(0.0625f, 0.0f, 0.0f);
    environment.sh[5] = glm::vec3(0.0f, 0.0625f, 0.0f);
    environment.sh[6] = glm::vec3(0.0f, 0.0f, 0.0625f);
    environment.sh[7] = glm::vec3(0.03125f, 0.0f, 0.0f);
    environment.sh[8] = glm::vec3(0.0f, 0.03125f, 0.0f);
    environment.intensity = 1.0f;
    renderer.setEnvironment(environment);

    // The light cameras frame this sphere. It must hold the whole cloud: its
    // corners sit about 2.08 from the origin, plus the splats' extent.
    ShadowSettings shadowSettings;
    shadowSettings.mode = shadows;
    shadowSettings.focusCenter = glm::vec3(0.0f);
    shadowSettings.focusRadius = 2.5f;
    renderer.setShadowSettings(shadowSettings);

    renderer.setLightingEnabled(true);
}

// Lit Viewer forward; hashes readLitImage(). A ray-traced row without ray query
// is skipped, not failed.
RowRender renderLit(const Scene & scene, ShadowMode shadows)
{
    const std::unique_ptr<Renderer> renderer = makeRenderer(scene, DepthLayout::None);
    RowRender out;
    out.device = identify(*renderer);
    if (shadows == ShadowMode::RayTraced && !renderer->deviceFeatures().rayQuery)
    {
        out.skipped = true;
        return out;
    }

    enableLighting(*renderer, shadows);
    renderer->forward(RenderMode::Viewer);
    out.hashed = renderer->readLitImage();
    requireSize(out.hashed, static_cast<size_t>(scene.width) * scene.height * 4, "readLitImage()");
    out.context = out.hashed;
    return out;
}

// The same lit configuration as lit_env_dir (no shadows); hashes the three G-buffer
// planes in plane order, each as x, y, z, w per pixel.
RowRender renderGBuffer(const Scene & scene)
{
    const std::unique_ptr<Renderer> renderer = makeRenderer(scene, DepthLayout::None);
    enableLighting(*renderer, ShadowMode::None);
    renderer->forward(RenderMode::Viewer);

    const Renderer::GBufferData planes = renderer->readGBuffer();
    const size_t pixels = static_cast<size_t>(scene.width) * scene.height;
    RowRender out;
    out.device = identify(*renderer);
    appendPlane(out.hashed, planes.normalDepth);
    appendPlane(out.hashed, planes.baseRoughness);
    appendPlane(out.hashed, planes.metalAmbientCoverage);
    requireSize(out.hashed, pixels * 3 * 4, "readGBuffer() planes");
    out.context = renderer->readLitImage();
    return out;
}

// Differentiable forward with DepthCoverageFront (4 floats per pixel); hashes
// readDepth(). The image is context.
RowRender renderDepth(const Scene & scene)
{
    const std::unique_ptr<Renderer> renderer = makeRenderer(scene, DepthLayout::DepthCoverageFront);
    renderer->forward(RenderMode::Differentiable);

    RowRender out;
    out.device = identify(*renderer);
    out.hashed = renderer->readDepth();
    requireSize(out.hashed, static_cast<size_t>(scene.width) * scene.height * 4, "readDepth()");
    out.context = renderer->readImage();
    return out;
}

// The settings a sort row uses. The fields a mode does not read keep their
// defaults, and the ones it reads are set explicitly, so a change to a default
// shows up in this row. Hybrid runs its own 8-pixel window and ignores
// pixelWindow.
SortSettings sortSettingsFor(SortMode mode)
{
    SortSettings settings;
    settings.mode = mode;
    settings.pixelWindow = 16;
    settings.stochasticSamples = 4;
    return settings;
}

// Viewer forward with a sort mode; hashes readImage(). The Stochastic row is
// the first frame of its renderer. The Stochastic history restarts on a new
// scene's first forward, and a fresh renderer has never run one, so the frame is
// frame 0 with no accumulated history (the public API has no resetStochastic();
// ForwardPass has one, and Renderer calls it internally).
RowRender renderViewer(const Scene & scene, SortMode mode)
{
    const std::unique_ptr<Renderer> renderer = makeRenderer(scene, DepthLayout::None);
    renderer->setSortSettings(sortSettingsFor(mode));
    renderer->forward(RenderMode::Viewer);

    RowRender out;
    out.device = identify(*renderer);
    out.hashed = renderer->readImage();
    requireSize(out.hashed, static_cast<size_t>(scene.width) * scene.height * 4, "readImage()");
    out.context = out.hashed;
    return out;
}

RowRender renderExtended(const ExtendedRow & row, const Scene & scene)
{
    switch (row.kind)
    {
    case RowKind::Lit:
        return renderLit(scene, row.shadows);
    case RowKind::GBuffer:
        return renderGBuffer(scene);
    case RowKind::Depth:
        return renderDepth(scene);
    case RowKind::Viewer:
        return renderViewer(scene, row.sort);
    }
    throw std::logic_error("renderExtended: unknown RowKind");
}

// Adds every extended row to `rows`. Each copies its table entry and refers to
// the shared scene, which outlives main's loop.
void appendExtendedRows(std::vector<RowCheck> & rows, const Scene & scene)
{
    for (const ExtendedRow & row : kExtendedRows)
    {
        rows.push_back({row.name, scene.width, scene.height, row.renders, row.excludeIfNondeterministic,
                        [row, &scene]() { return renderExtended(row, scene); }});
    }
}

// ---- Mesh rows (P5) ----
//
// Rows that render triangle meshes over the rotated_sh3 cloud, on a fresh renderer each, as the
// other rows do. Both are 1x Viewer frames with the default mesh settings (SortedLists, Default).
// A device without mesh support skips the row, as a device without ray query skips lit_rt.

// One triangle of a row's mesh, with its index into the row's materials.
struct MeshTriangle
{
    glm::vec3 p[3];
    uint32_t material;
};

// One tilted triangle over the lower-left half of [x0, x1] x [y0, y1], with depth zAtX0 + slope *
// (x - x0), counter-clockwise in xy so it faces +z. Glass uses single triangles: two triangles that
// share an edge tie in depth along it, which gives exact and bucket ties at MSAA seams (plan A6).
void appendTriangle(std::vector<MeshTriangle> & out, float x0, float x1, float y0, float y1, float zAtX0, float slope,
                    uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    out.push_back({{c0, c1, c3}, material});
}

// One visible instance with the identity transform. Each triangle is its own primitive, with the
// flat normal of its face.
MeshScene buildMeshScene(const std::vector<MeshTriangle> & triangles, const std::vector<Material> & materials)
{
    MeshScene scene;
    scene.materials = materials;
    for (size_t t = 0; t < triangles.size(); ++t)
    {
        const MeshTriangle & tri = triangles[t];
        glm::vec3 normal = glm::cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0]);
        const float length = glm::length(normal);
        normal = length > 0.0f ? normal / length : glm::vec3(0.0f, 0.0f, 1.0f);

        MeshPrimitive primitive{};
        primitive.firstIndex = static_cast<uint32_t>(scene.indices.size());
        primitive.indexCount = 3;
        primitive.material = tri.material;
        primitive.baseVertex = 0;
        for (uint32_t k = 0; k < 3; ++k)
        {
            MeshVertex vertex{};
            vertex.position[0] = tri.p[k].x;
            vertex.position[1] = tri.p[k].y;
            vertex.position[2] = tri.p[k].z;
            vertex.normal[0] = normal.x;
            vertex.normal[1] = normal.y;
            vertex.normal[2] = normal.z;
            scene.vertices.push_back(vertex);
            scene.indices.push_back(static_cast<uint32_t>(3 * t + k));
        }
        scene.primitives.push_back(primitive);
    }

    Mesh mesh;
    mesh.name = "row";
    mesh.firstPrimitive = 0;
    mesh.primitiveCount = static_cast<uint32_t>(triangles.size());
    scene.meshes.push_back(mesh);

    MeshInstance instance{};
    instance.mesh = 0;
    instance.flags = kMeshInstanceVisible;
    scene.instances.push_back(instance);
    return scene;
}

// mesh_opaque_box: an opaque axis-aligned box centered in the cloud. Double-sided, so the
// winding of its faces does not decide what is drawn.
MeshScene boxScene()
{
    Material material;
    material.name = "box";
    material.baseColorFactor = glm::vec4(0.85f, 0.45f, 0.25f, 1.0f);
    material.alphaMode = AlphaMode::Opaque;
    material.doubleSided = 1;

    const glm::vec3 lo(-0.35f, -0.25f, -0.3f);
    const glm::vec3 hi(0.35f, 0.25f, 0.3f);
    glm::vec3 c[8];
    for (uint32_t i = 0; i < 8; ++i)
    {
        c[i] = glm::vec3((i & 1u) != 0 ? hi.x : lo.x, (i & 2u) != 0 ? hi.y : lo.y, (i & 4u) != 0 ? hi.z : lo.z);
    }
    const uint32_t faces[6][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    std::vector<MeshTriangle> triangles;
    for (const uint32_t * f : faces)
    {
        triangles.push_back({{c[f[0]], c[f[1]], c[f[2]]}, 0});
        triangles.push_back({{c[f[0]], c[f[2]], c[f[3]]}, 0});
    }
    return buildMeshScene(triangles, {material});
}

// mesh_glass_sorted: three BLEND triangles with alpha 0.3, 0.5 and 0.7, each crossing the front of the
// cloud at its own tilt, so the fragments sort between the splats in different places. The surfaces
// are 0.8 apart in depth where they overlap on screen (C in front of A, B behind A), so no two
// fragments share a depth or a Stable bucket at a pixel (plan A6).
MeshScene glassScene()
{
    const float alphas[3] = {0.3f, 0.5f, 0.7f};
    const glm::vec3 colors[3] = {glm::vec3(0.9f, 0.3f, 0.2f), glm::vec3(0.2f, 0.8f, 0.3f),
                                 glm::vec3(0.2f, 0.4f, 0.95f)};
    std::vector<Material> materials;
    for (uint32_t m = 0; m < 3; ++m)
    {
        Material material;
        material.name = "glass";
        material.baseColorFactor = glm::vec4(colors[m], alphas[m]);
        material.alphaMode = AlphaMode::Blend;
        materials.push_back(material);
    }
    std::vector<MeshTriangle> triangles;
    appendTriangle(triangles, -1.0f, 1.0f, -0.9f, 0.9f, 0.6f, 0.5f, 0);
    appendTriangle(triangles, -1.0f, 1.0f, -0.8f, 0.8f, 0.1f, -0.4f, 1);
    appendTriangle(triangles, -0.8f, 0.8f, -0.9f, 0.9f, 1.4f, 0.5f, 2);
    return buildMeshScene(triangles, materials);
}

// A mesh row: the meshes over the scene's cloud, one Viewer forward, hashes readImage(). The
// transparency mode is SortedLists unless a row asks for WeightedOIT (mesh_glass_oit).
RowRender renderMeshRow(const Scene & scene, const MeshScene & mesh,
                        MeshTransparencyMode transparency = MeshTransparencyMode::SortedLists)
{
    const std::unique_ptr<Renderer> renderer = makeRenderer(scene, DepthLayout::None);
    RowRender out;
    out.device = identify(*renderer);
    if (!renderer->meshesSupported())
    {
        out.skipped = true;
        out.skipReason = "the device cannot run mesh rendering (meshesSupported() is false)";
        return out;
    }
    if (transparency != MeshTransparencyMode::SortedLists)
    {
        MeshRenderSettings settings = renderer->meshRenderSettings();
        settings.transparencyMode = transparency;
        renderer->setMeshRenderSettings(settings);
    }
    renderer->addMeshes(mesh);
    renderer->forward(RenderMode::Viewer);
    out.hashed = renderer->readImage();
    requireSize(out.hashed, static_cast<size_t>(scene.width) * scene.height * 4, "readImage()");
    out.context = out.hashed;
    return out;
}

// The word the timing line uses. "two" is what the original rows always printed.
const char * renderCountWord(uint32_t renders)
{
    return renders == 3 ? "three" : "two";
}

bool allEqual(const std::vector<uint64_t> & values)
{
    for (uint64_t value : values)
    {
        if (value != values.front())
        {
            return false;
        }
    }
    return true;
}

// Marks the kExpected entry named `name`, if there is one, as seen. A skipped row
// is still a row of this test, so the STALE check must not flag its entry.
void markSeen(std::vector<bool> & seen, const char * name)
{
    const ExpectedHash * entry = findExpected(name);
    if (entry != nullptr)
    {
        seen[static_cast<size_t>(entry - kExpected)] = true;
    }
}

} // namespace

int main(int argc, char ** argv)
{
    bool printOnly = false;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--print") == 0)
        {
            printOnly = true;
        }
        else
        {
            std::fprintf(stderr, "usage: %s [--print]\n", argv[0]);
            return 1;
        }
    }

    try
    {
        const std::vector<Scene> scenes = buildScenes();
        // The extended rows' scene, built once here (the same scene as the rotated_sh3 row).
        const Scene litScene = buildRotatedScene("rotated_sh3", false);

        std::vector<RowCheck> rows;
        for (const Scene & scene : scenes)
        {
            rows.push_back({scene.name, scene.width, scene.height, 2, false,
                            [&scene]() { return fromRendered(renderScene(scene)); }});
        }
        appendExtendedRows(rows, litScene);

        const MeshScene boxMesh = boxScene();
        const MeshScene glassMesh = glassScene();
        rows.push_back({"mesh_opaque_box", litScene.width, litScene.height, 2, false,
                        [&litScene, &boxMesh]() { return renderMeshRow(litScene, boxMesh); }});
        rows.push_back({"mesh_glass_sorted", litScene.width, litScene.height, 2, false,
                        [&litScene, &glassMesh]() { return renderMeshRow(litScene, glassMesh); }});
        rows.push_back({"mesh_glass_oit", litScene.width, litScene.height, 2, false,
                        [&litScene, &glassMesh]()
                        { return renderMeshRow(litScene, glassMesh, MeshTransparencyMode::WeightedOIT); }});

        bool failed = false;
        bool mismatched = false;
        bool haveDevice = false;
        bool onReference = false;
        std::vector<bool> seen(sizeof(kExpected) / sizeof(kExpected[0]), false);

        if (printOnly)
        {
            std::printf("// Rows for kExpected (scene, hash, then mean and coverage as context):\n");
        }
        else
        {
            std::printf("forward_regression_test: %zu rows, each rendered twice on fresh renderers "
                        "(lit_rt three times)\n",
                        rows.size());
        }

        for (const RowCheck & row : rows)
        {
            const auto start = std::chrono::steady_clock::now();
            const RowRender first = row.render();
            std::vector<uint64_t> hashes{fnv1a64(first.hashed)};
            for (uint32_t i = 1; i < row.renders && !first.skipped; ++i)
            {
                hashes.push_back(fnv1a64(row.render().hashed));
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

            if (!haveDevice)
            {
                haveDevice = true;
                onReference = matchesReference(first.device);
                const DeviceIdentity & id = first.device;
                if (printOnly)
                {
                    std::printf("// Recorded on: %s (vendor 0x%04x, device 0x%04x, driver 0x%08x)\n",
                                id.name.c_str(), id.vendorID, id.deviceID, id.driverVersion);
                    std::printf("// Paste as kReference:\n");
                    std::printf("constexpr ReferenceDevice kReference = {\"%s\", 0x%04xu, 0x%04xu, 0x%08xu};\n",
                                id.name.c_str(), id.vendorID, id.deviceID, id.driverVersion);
                }
                else if (!onReference)
                {
                    std::printf("[SKIP] hash comparison: running on %s (vendor 0x%04x, device 0x%04x, driver 0x%08x) "
                                "but the stored hashes were recorded on %s (vendor 0x%04x, device 0x%04x, driver "
                                "0x%08x); determinism checked only. Re-record with --print on the reference machine "
                                "if the reference changes.\n",
                                id.name.c_str(), id.vendorID, id.deviceID, id.driverVersion, kReference.name,
                                kReference.vendorID, kReference.deviceID, kReference.driverVersion);
                }
            }

            if (first.skipped)
            {
                markSeen(seen, row.name);
                std::printf("%s[SKIP] %s: %s; row not run\n", printOnly ? "// " : "", row.name,
                            first.skipReason != nullptr
                                ? first.skipReason
                                : "the device has no ray query, which ShadowMode::RayTraced needs");
                continue;
            }

            const uint64_t hash = hashes[0];
            if (!allEqual(hashes))
            {
                if (row.excludeIfNondeterministic)
                {
                    std::printf("%s: NONDETERMINISTIC (%u renders differ); row excluded\n", row.name, row.renders);
                    continue;
                }
                failed = true;
                std::printf("NONDETERMINISM scene '%s': two renders in one process gave 0x%016llx and 0x%016llx. "
                            "This is a driver, race or uninitialized-read problem, not a numerics change.\n",
                            row.name, static_cast<unsigned long long>(hashes[0]),
                            static_cast<unsigned long long>(hashes[1]));
                continue;
            }

            double mean = 0.0;
            double coverage = 0.0;
            imageStats(first.context, mean, coverage);

            if (printOnly)
            {
                std::printf("    {\"%s\", 0x%016llxULL},  // %ux%u mean %.6f coverage %.6f\n", row.name,
                            static_cast<unsigned long long>(hash), row.width, row.height, mean, coverage);
                continue;
            }

            if (!onReference)
            {
                std::printf("  %-16s %3ux%-3u hash 0x%016llx  mean %.6f  coverage %.6f  not compared  (%.2f s for %s renders)\n",
                            row.name, row.width, row.height, static_cast<unsigned long long>(hash), mean,
                            coverage, seconds, renderCountWord(row.renders));
                continue;
            }

            const ExpectedHash * expected = findExpected(row.name);
            const char * status = "ok";
            if (expected == nullptr)
            {
                failed = true;
                mismatched = true;
                status = "NO STORED HASH";
                std::printf("MISMATCH scene '%s': no entry in kExpected (actual 0x%016llx)\n", row.name,
                            static_cast<unsigned long long>(hash));
            }
            else
            {
                seen[static_cast<size_t>(expected - kExpected)] = true;
                if (expected->hash == 0)
                {
                    // A 0 is the placeholder a new row carries until its hash is pasted from --print.
                    failed = true;
                    mismatched = true;
                    status = "PLACEHOLDER";
                    std::printf("PLACEHOLDER scene '%s': kExpected holds the placeholder 0x0; paste the hash from --print\n",
                                row.name);
                }
                else if (expected->hash != hash)
                {
                    failed = true;
                    mismatched = true;
                    status = "MISMATCH";
                    std::printf("MISMATCH scene '%s': expected 0x%016llx, actual 0x%016llx\n", row.name,
                                static_cast<unsigned long long>(expected->hash),
                                static_cast<unsigned long long>(hash));
                }
            }

            std::printf("  %-16s %3ux%-3u hash 0x%016llx  mean %.6f  coverage %.6f  %s  (%.2f s for %s renders)\n",
                        row.name, row.width, row.height, static_cast<unsigned long long>(hash), mean,
                        coverage, status, seconds, renderCountWord(row.renders));
        }

        if (printOnly)
        {
            return failed ? 1 : 0;
        }

        if (onReference)
        {
            for (size_t i = 0; i < seen.size(); ++i)
            {
                if (!seen[i])
                {
                    failed = true;
                    std::printf("STALE kExpected entry '%s' names no scene in this test\n", kExpected[i].scene);
                }
            }
        }

        if (mismatched)
        {
            std::printf("\n%s\n", kPolicy);
        }
        if (failed)
        {
            std::printf("\nforward_regression_test: FAILED\n");
        }
        else if (onReference)
        {
            std::printf("\nforward_regression_test: PASSED\n");
        }
        else
        {
            std::printf("\nforward_regression_test: PASSED (determinism only; hashes not compared on this device)\n");
        }
        return failed ? 1 : 0;
    }
    catch (const std::exception & e)
    {
        std::fprintf(stderr, "forward_regression_test: %s\n", e.what());
        return 1;
    }
}
