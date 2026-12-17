// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Hybrid benchmark: GPU stage times of the forward pass, on one scene, along a fixed orbit. A manual
// benchmark, not a CTest test. Two modes.
//
// Splat mode (--scene, the default): per-stage GPU times of the splat forward pass for one sort mode.
// The GPU numbers come only from what the library already reports: Renderer::setStageTimingEnabled()
// and Renderer::lastStageTimings(). No timer of its own is added to the library.
//
// Mesh mode (--mesh, plan 6 and 8.10 P8): the MeshStageTimings of the triangle passes (opaque,
// resolve, transparent, rateImage, colorPass, composite, oitAccumulate, oitComposite, total) for a
// triangle mesh, optionally inside a splat scene, with MSAA and variable rate shading chosen by flags.
// The mesh is a generated UV sphere (--mesh generated:grid:<triangles>, two primitives: a textured half
// with a high-frequency checker and a flat half) or a glTF, GLB or OBJ file. --lit lights the mesh with one
// directional sun and the sky SH environment (Lit output, shadows off, so the timed passes are the color
// passes and not the shadow passes). Without --lit the frame is unlit.
//
// Each frame calls renderer.forward(RenderMode::Viewer), the same call the Viewer app makes each frame
// (Viewer is the default mode), so the numbers can be set against the forward figure in PERFORMANCE.md.
// The wall time for a frame is a std::chrono::steady_clock interval around that one forward() call.
// forward() submits its command buffers and waits on their fences before it returns, so the wall
// interval covers CPU recording, submission and the GPU work. The camera update is outside the
// interval, and readImage() is never called.
//
// Usage:
//   sabercat_hybrid_bench --scene <path> [--size WxH] [--frames N] [--warmup W]
//                         [--sort <default|stable|tileray|window16|window32|hybrid|stochastic>]
//                         [--json <out>]
//   sabercat_hybrid_bench [--scene <path>] --mesh <generated:grid:N | path> [--msaa N] [--lit]
//                         [--vrs <off|adaptive>] [--tau T] [--size WxH] [--frames N] [--warmup W]
//                         [--json <out>]
//
//   --size    image size, default 1280x720
//   --frames  measured frames, default 200 (must be at least 1)
//   --warmup  frames run before measuring, default 10 (0 is allowed)
//   --sort    sort mode, default "default". window16 and window32 are
//             SortMode::PixelWindow with pixelWindow 16 or 32. The other knobs
//             stay at their SortSettings defaults (stochasticSamples 4, and so on).
//   --mesh    mesh mode: generated:grid:N for a UV sphere of about N triangles (N >= 8), or a file
//             path. Placed at the splat scene's focus center (0.35 of its focus radius) when --scene
//             is given, otherwise at the origin with radius 1. --sort is not used in mesh mode.
//   --msaa    mesh MSAA samples: 1, 2, 4 or 8. Default 1. Mesh mode only.
//   --vrs     off or adaptive, default off. Mesh mode only.
//   --tau     the Adaptive threshold, in (0, 1], default 0.05. Mesh mode only.
//   --lit     lit frame: one directional sun and the sky SH environment, shadows off. Mesh mode only.
//   --json    also write the results as JSON to this file
//
// Statistics: over the valid measured frames only. A frame whose stage timings are invalid (a capacity
// or instance re-run, or no stamp) is left out of every row, including wall time, and counted in
// invalidFrames. In mesh mode a field that is NaN in a valid frame (the stage did not run) is left out
// of that field's row only. The mean is the arithmetic mean. The median is the middle sample, or the mean
// of the two middle samples for an even count. The p95 is the nearest-rank value: the sample at rank
// ceil(0.95 * n).

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/lighting.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_bounds.h"
#include "sabercat/sort_settings.h"

#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kElevationDegrees = 15.0;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

constexpr uint32_t kDefaultWidth = 1280;
constexpr uint32_t kDefaultHeight = 720;
constexpr uint32_t kDefaultFrames = 200;
constexpr uint32_t kDefaultWarmup = 10;
constexpr uint32_t kMaxGeneratedTriangles = 16000000;
constexpr float kMeshRadiusOfFocus = 0.35f; // a generated sphere inside a splat scene, in focus radii

// Stage names, in the order of the ForwardStageTimings fields. The last one is
// the total.
constexpr size_t kStageCount = 9;
constexpr const char * kStageNames[kStageCount] = {"project", "scan",     "binning", "sortKeys", "sort",
                                                   "ranges",  "rasterize", "resolve", "total"};

// Mesh stage names, in the order of the MeshStageTimings fields (fragmentBinning is always NaN in 1.2,
// so its row is n/a). The last one is the total.
constexpr size_t kMeshStageCount = 10;
constexpr const char * kMeshStageNames[kMeshStageCount] = {"opaque",       "resolve",     "transparent",
                                                           "fragmentBin", "rateImage",   "colorPass",
                                                           "composite",   "oitAccumulate", "oitComposite",
                                                           "total"};

// The camera rule, printed and written to JSON so a run can be reproduced.
constexpr const char * kOrbitRule =
    "center = focusCenter (median), radius = focusRadius (90th percentile; 0.5 * radius() if degenerate); "
    "eye at distance 1.8 * radius, elevation 15 deg, yaw = 2*pi*k/frames for measured frame k (one full "
    "revolution over the measured frames); a warm-up frame j takes k = j - warmup, the angles just before the "
    "revolution; fx = fy = 0.9 * height, principal point at the image center";

// CLI name, SortMode, and the PixelWindow size where it differs from the
// SortSettings default (0 keeps the default).
struct SortChoice
{
    const char * name;
    SortMode mode;
    uint32_t pixelWindow;
};

constexpr SortChoice kSortChoices[] = {
    {"default", SortMode::Default, 0},
    {"stable", SortMode::Stable, 0},
    {"tileray", SortMode::TileRayDepth, 0},
    {"window16", SortMode::PixelWindow, 16},
    {"window32", SortMode::PixelWindow, 32},
    {"hybrid", SortMode::Hybrid, 0},
    {"stochastic", SortMode::Stochastic, 0},
};

struct BenchOptions
{
    std::string scenePath;
    uint32_t width = kDefaultWidth;
    uint32_t height = kDefaultHeight;
    uint32_t frames = kDefaultFrames;
    uint32_t warmup = kDefaultWarmup;
    std::string sortName = "default";
    std::string jsonPath;
    // Mesh mode. meshSpec empty means splat mode.
    std::string meshSpec;
    uint32_t msaa = 1;
    bool adaptive = false;
    float tau = 0.05f;
    bool lit = false;
    bool meshFlagGiven = false; // --msaa, --vrs, --tau or --lit was passed
};

struct DeviceInfo
{
    std::string name;
    uint32_t vendorID = 0;
    uint32_t deviceID = 0;
    uint32_t driverVersion = 0;
};

// Mean, median and p95 of one series of samples (ms). NaN with count 0 when
// there are no samples.
struct Stats
{
    size_t count = 0;
    double mean = kNaN;
    double median = kNaN;
    double p95 = kNaN;
};

// The orbit's fixed geometry, derived from the scene's bounds.
struct OrbitRule
{
    glm::vec3 center {0.0f};
    float radius = 0.0f;
    float distance = 0.0f;
    float focal = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
};

struct Report
{
    DeviceInfo device;
    std::string scenePath;
    std::string sortName;
    SortSettings sort;
    uint32_t gaussians = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t frames = 0;
    uint32_t warmup = 0;
    size_t validFrames = 0;
    size_t invalidFrames = 0;
    OrbitRule orbit;
    std::array<Stats, kStageCount> stages {};
    Stats wall;
    // Mesh mode only.
    bool meshMode = false;
    std::string meshSpec;
    uint64_t meshTriangles = 0; // 0 when the file's count is not known here
    uint32_t msaa = 1;
    bool adaptive = false;
    float tau = 0.0f;
    bool lit = false;
    std::array<Stats, kMeshStageCount> meshStages {};
    // The rate image of the last measured frame: whether Adaptive ran, the coarse texel counts, and the
    // number of rate texels (the rest are 1x1).
    uint32_t lastShadingActive = 0;
    uint32_t lastCoarse2x2 = 0;
    uint32_t lastCoarse4x4 = 0;
    uint64_t rateTexels = 0;
};

void printUsage(std::FILE * out, const char * program)
{
    std::fprintf(out,
                 "usage: %s --scene <path> [--size WxH] [--frames N] [--warmup W]\n"
                 "       [--sort <default|stable|tileray|window16|window32|hybrid|stochastic>] [--json <out>]\n"
                 "       %s [--scene <path>] --mesh <generated:grid:N|path> [--msaa N] [--lit] [--vrs <off|adaptive>]\n"
                 "       [--tau T] [--size WxH] [--frames N] [--warmup W] [--json <out>]\n"
                 "  defaults: --size 1280x720 --frames 200 --warmup 10 --sort default --msaa 1 --vrs off --tau 0.05\n",
                 program, program);
}

// Decimal digits only, so a sign or a space is refused.
bool parseUnsigned(const char * text, uint32_t & value)
{
    if (text == nullptr || *text < '0' || *text > '9')
    {
        return false;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (*end != '\0' || parsed > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }
    value = static_cast<uint32_t>(parsed);
    return true;
}

bool parseSize(const char * text, uint32_t & width, uint32_t & height)
{
    const std::string s(text);
    const size_t x = s.find('x');
    if (x == std::string::npos)
    {
        return false;
    }
    uint32_t w = 0;
    uint32_t h = 0;
    if (!parseUnsigned(s.substr(0, x).c_str(), w) || !parseUnsigned(s.substr(x + 1).c_str(), h))
    {
        return false;
    }
    if (w == 0 || h == 0)
    {
        return false;
    }
    width = w;
    height = h;
    return true;
}

// The threshold: a decimal number in (0, 1].
bool parseTau(const char * text, float & value)
{
    if (text == nullptr || *text == '\0' || *text == ' ' || *text == '+' || *text == '-')
    {
        return false;
    }
    char * end = nullptr;
    const double parsed = std::strtod(text, &end);
    if (*end != '\0' || !(parsed > 0.0 && parsed <= 1.0))
    {
        return false;
    }
    value = static_cast<float>(parsed);
    return true;
}

const SortChoice * findSortChoice(const std::string & name)
{
    for (const SortChoice & choice : kSortChoices)
    {
        if (name == choice.name)
        {
            return &choice;
        }
    }
    return nullptr;
}

bool isGeneratedSpec(const std::string & spec)
{
    return spec.rfind("generated:grid:", 0) == 0;
}

// The triangle count of a generated spec, or false when it is malformed or out of range.
bool parseGeneratedSpec(const std::string & spec, uint32_t & triangles)
{
    const std::string prefix = "generated:grid:";
    if (!isGeneratedSpec(spec) || !parseUnsigned(spec.c_str() + prefix.size(), triangles))
    {
        return false;
    }
    return triangles >= 8 && triangles <= kMaxGeneratedTriangles;
}

bool parseArguments(int argc, char ** argv, BenchOptions & options)
{
    for (int i = 1; i < argc; ++i)
    {
        const char * flag = argv[i];
        if (std::strcmp(flag, "--lit") == 0)
        {
            options.lit = true; // the one flag without a value
            options.meshFlagGiven = true;
            continue;
        }
        if (i + 1 >= argc)
        {
            return false; // every other flag takes a value
        }
        const char * value = argv[i + 1];

        if (std::strcmp(flag, "--scene") == 0)
        {
            options.scenePath = value;
        }
        else if (std::strcmp(flag, "--size") == 0)
        {
            if (!parseSize(value, options.width, options.height))
            {
                return false;
            }
        }
        else if (std::strcmp(flag, "--frames") == 0)
        {
            if (!parseUnsigned(value, options.frames) || options.frames == 0)
            {
                return false;
            }
        }
        else if (std::strcmp(flag, "--warmup") == 0)
        {
            if (!parseUnsigned(value, options.warmup))
            {
                return false;
            }
        }
        else if (std::strcmp(flag, "--sort") == 0)
        {
            if (findSortChoice(value) == nullptr)
            {
                std::fprintf(stderr, "sabercat_hybrid_bench: unknown sort mode '%s'\n", value);
                return false;
            }
            options.sortName = value;
        }
        else if (std::strcmp(flag, "--json") == 0)
        {
            options.jsonPath = value;
        }
        else if (std::strcmp(flag, "--mesh") == 0)
        {
            options.meshSpec = value;
            if (isGeneratedSpec(options.meshSpec))
            {
                uint32_t triangles = 0;
                if (!parseGeneratedSpec(options.meshSpec, triangles))
                {
                    std::fprintf(stderr, "sabercat_hybrid_bench: --mesh %s needs N in 8..%u\n", value,
                                 kMaxGeneratedTriangles);
                    return false;
                }
            }
        }
        else if (std::strcmp(flag, "--msaa") == 0)
        {
            uint32_t samples = 0;
            if (!parseUnsigned(value, samples) || (samples != 1 && samples != 2 && samples != 4 && samples != 8))
            {
                return false;
            }
            options.msaa = samples;
            options.meshFlagGiven = true;
        }
        else if (std::strcmp(flag, "--vrs") == 0)
        {
            if (std::strcmp(value, "off") == 0)
            {
                options.adaptive = false;
            }
            else if (std::strcmp(value, "adaptive") == 0)
            {
                options.adaptive = true;
            }
            else
            {
                return false;
            }
            options.meshFlagGiven = true;
        }
        else if (std::strcmp(flag, "--tau") == 0)
        {
            if (!parseTau(value, options.tau))
            {
                return false;
            }
            options.meshFlagGiven = true;
        }
        else
        {
            return false;
        }
        ++i;
    }
    if (options.meshSpec.empty())
    {
        // Mesh flags mean nothing without a mesh, and splat mode needs a scene.
        return !options.meshFlagGiven && !options.scenePath.empty();
    }
    return true;
}

DeviceInfo queryDevice(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties {};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    DeviceInfo info;
    info.name = properties.deviceName;
    info.vendorID = properties.vendorID;
    info.deviceID = properties.deviceID;
    info.driverVersion = properties.driverVersion;
    return info;
}

OrbitRule makeOrbitRule(const SceneBounds & bounds, uint32_t width, uint32_t height)
{
    if (!bounds.valid)
    {
        throw std::runtime_error("the scene has no bounds");
    }
    OrbitRule rule;
    rule.center = bounds.focusCenter;
    rule.radius = bounds.focusRadius;
    if (!(rule.radius > 0.0f))
    {
        rule.radius = 0.5f * bounds.radius();
    }
    if (!(rule.radius > 0.0f))
    {
        throw std::runtime_error("the scene has a degenerate extent");
    }
    rule.distance = 1.8f * rule.radius;
    rule.focal = 0.9f * static_cast<float>(height);
    rule.cx = 0.5f * static_cast<float>(width);
    rule.cy = 0.5f * static_cast<float>(height);
    return rule;
}

// The camera for orbit step `step`: yaw = 2 pi step / frames. Measured frames
// use step 0 to frames - 1; warm-up frames use the negative steps before them.
Camera orbitCamera(const OrbitRule & rule, uint32_t width, uint32_t height, int64_t step, uint32_t frames)
{
    const double yaw = 2.0 * kPi * static_cast<double>(step) / static_cast<double>(frames);
    const double elevation = kElevationDegrees * kPi / 180.0;
    const glm::vec3 offset(static_cast<float>(std::cos(elevation) * std::sin(yaw)),
                           static_cast<float>(std::sin(elevation)),
                           static_cast<float>(std::cos(elevation) * std::cos(yaw)));
    const glm::vec3 eye = rule.center + rule.distance * offset;
    const glm::mat4 view = glm::lookAt(eye, rule.center, glm::vec3(0.0f, 1.0f, 0.0f));

    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = rule.focal;
    camera.fy = rule.focal;
    camera.cx = rule.cx;
    camera.cy = rule.cy;
    camera.cameraToWorld = glm::inverse(view);
    return camera;
}

// Sorts the samples in place. Nearest-rank p95; the median averages the two
// middle samples when the count is even.
Stats summarize(std::vector<double> & samples)
{
    Stats stats;
    stats.count = samples.size();
    if (samples.empty())
    {
        return stats;
    }
    std::sort(samples.begin(), samples.end());

    const size_t n = samples.size();
    double sum = 0.0;
    for (double value : samples)
    {
        sum += value;
    }
    stats.mean = sum / static_cast<double>(n);
    stats.median = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);

    size_t rank = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n)));
    rank = std::min(std::max<size_t>(rank, 1), n);
    stats.p95 = samples[rank - 1];
    return stats;
}

// A checker texture of single-texel cells: the highest frequency the base texture can carry.
MeshTexture checkerTexture(uint32_t size)
{
    MeshTexture texture;
    texture.width = size;
    texture.height = size;
    texture.rgba8.resize(static_cast<size_t>(size) * size * 4);
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            const bool on = ((x + y) & 1u) != 0;
            uint8_t * px = &texture.rgba8[(static_cast<size_t>(y) * size + x) * 4];
            px[0] = on ? 235 : 20;
            px[1] = on ? 180 : 40;
            px[2] = on ? 60 : 200;
            px[3] = 255;
        }
    }
    return texture;
}

Material plainOpaqueMaterial(const glm::vec3 & rgb)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.alphaMode = AlphaMode::Opaque;
    return m;
}

// A closed UV sphere of about `triangles` triangles, as one mesh with one instance. Its first half of
// the segments is textured (material 0, the checker), the rest is flat (material 1), so the mesh has a
// detailed region and a flat one. The instance places it at `center` with `radius`. The triangle count
// actually emitted is returned in `emitted`.
MeshScene generatedSphere(uint32_t triangles, const glm::vec3 & center, float radius, uint64_t & emitted)
{
    // Square cells on the sphere: segments = 2 rings, so triangles = 4 rings^2 (about).
    const double quads = std::max(1.0, std::round(triangles / 2.0));
    const uint32_t rings = std::max<uint32_t>(2, static_cast<uint32_t>(std::lround(std::sqrt(quads / 2.0))));
    const uint32_t segments = std::max<uint32_t>(4, static_cast<uint32_t>(std::lround(quads / rings)));

    MeshScene scene;
    scene.textures.push_back(checkerTexture(256));
    Material textured = plainOpaqueMaterial(glm::vec3(1.0f));
    textured.baseColorTexture.texture = 0;
    scene.materials.push_back(textured);
    scene.materials.push_back(plainOpaqueMaterial(glm::vec3(0.8f, 0.3f, 0.2f)));

    scene.vertices.reserve(static_cast<size_t>(rings + 1) * (segments + 1));
    for (uint32_t i = 0; i <= rings; ++i)
    {
        const double theta = kPi * static_cast<double>(i) / static_cast<double>(rings);
        for (uint32_t j = 0; j <= segments; ++j)
        {
            const double phi = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(segments);
            const glm::vec3 n(static_cast<float>(std::sin(theta) * std::cos(phi)),
                              static_cast<float>(std::cos(theta)),
                              static_cast<float>(std::sin(theta) * std::sin(phi)));
            MeshVertex v{};
            v.position[0] = n.x;
            v.position[1] = n.y;
            v.position[2] = n.z;
            v.normal[0] = n.x;
            v.normal[1] = n.y;
            v.normal[2] = n.z;
            v.uv0[0] = 64.0f * static_cast<float>(j) / static_cast<float>(segments);
            v.uv0[1] = 32.0f * static_cast<float>(i) / static_cast<float>(rings);
            scene.vertices.push_back(v);
        }
    }

    // Each triangle is wound so that its geometric normal points out of the sphere (the vertices are unit
    // normals, so the sign of the dot product with the first vertex decides). Degenerate pole triangles
    // have no area and are kept as they are.
    const auto emit = [&](uint32_t a, uint32_t b, uint32_t c)
    {
        const glm::vec3 pa(scene.vertices[a].position[0], scene.vertices[a].position[1],
                           scene.vertices[a].position[2]);
        const glm::vec3 pb(scene.vertices[b].position[0], scene.vertices[b].position[1],
                           scene.vertices[b].position[2]);
        const glm::vec3 pc(scene.vertices[c].position[0], scene.vertices[c].position[1],
                           scene.vertices[c].position[2]);
        const bool outward = glm::dot(glm::cross(pb - pa, pc - pa), pa) >= 0.0f;
        scene.indices.push_back(a);
        scene.indices.push_back(outward ? b : c);
        scene.indices.push_back(outward ? c : b);
    };
    const auto vertexAt = [&](uint32_t i, uint32_t j) { return i * (segments + 1) + j; };
    const uint32_t texturedEnd = segments / 2;

    MeshPrimitive texturedPrimitive{};
    texturedPrimitive.firstIndex = 0;
    texturedPrimitive.material = 0;
    MeshPrimitive flatPrimitive{};
    for (uint32_t half = 0; half < 2; ++half)
    {
        MeshPrimitive & primitive = half == 0 ? texturedPrimitive : flatPrimitive;
        if (half == 1)
        {
            flatPrimitive.firstIndex = static_cast<uint32_t>(scene.indices.size());
            flatPrimitive.material = 1;
        }
        const uint32_t jBegin = half == 0 ? 0 : texturedEnd;
        const uint32_t jEnd = half == 0 ? texturedEnd : segments;
        for (uint32_t i = 0; i < rings; ++i)
        {
            for (uint32_t j = jBegin; j < jEnd; ++j)
            {
                const uint32_t a = vertexAt(i, j);
                const uint32_t b = vertexAt(i, j + 1);
                const uint32_t c = vertexAt(i + 1, j);
                const uint32_t d = vertexAt(i + 1, j + 1);
                emit(a, c, b);
                emit(b, c, d);
            }
        }
        primitive.indexCount = static_cast<uint32_t>(scene.indices.size()) - primitive.firstIndex;
    }
    scene.primitives.push_back(texturedPrimitive);
    scene.primitives.push_back(flatPrimitive);

    Mesh mesh;
    mesh.name = "sphere";
    mesh.firstPrimitive = 0;
    mesh.primitiveCount = 2;
    scene.meshes.push_back(mesh);

    MeshInstance instance;
    instance.objectToWorld = glm::translate(glm::mat4(1.0f), center) * glm::scale(glm::mat4(1.0f), glm::vec3(radius));
    instance.mesh = 0;
    scene.instances.push_back(instance);

    emitted = scene.indices.size() / 3;
    return scene;
}

// The eight MeshStageTimings fields of one valid frame, in kMeshStageNames order.
std::array<double, kMeshStageCount> meshValues(const MeshStageTimings & t)
{
    return {t.opaque,        t.resolve,        t.transparent, t.fragmentBinning, t.rateImage,
            t.colorPass,     t.composite,      t.oitAccumulate, t.oitComposite, t.total};
}

// Runs the orbit on a fresh renderer and returns everything the report needs.
Report runBenchmark(const BenchOptions & options, const SortChoice * choice)
{
    const bool meshMode = !options.meshSpec.empty();
    std::error_code ec;
    if (!options.scenePath.empty() && !std::filesystem::is_regular_file(std::filesystem::path(options.scenePath), ec))
    {
        throw std::runtime_error("scene file not found: " + options.scenePath);
    }
    if (meshMode && !isGeneratedSpec(options.meshSpec)
        && !std::filesystem::is_regular_file(std::filesystem::path(options.meshSpec), ec))
    {
        throw std::runtime_error("mesh file not found: " + options.meshSpec);
    }

    Renderer renderer(options.width, options.height);
    if (!renderer.initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.3 device is required)");
    }

    Report report;
    report.device = queryDevice(renderer);
    std::printf("sabercat_hybrid_bench\n");
    std::printf("GPU: %s (vendor 0x%04x, device 0x%04x, driver 0x%08x)\n", report.device.name.c_str(),
                report.device.vendorID, report.device.deviceID, report.device.driverVersion);

    if (!options.scenePath.empty())
    {
        renderer.loadScene(options.scenePath.c_str());
    }

    SortSettings settings;
    SceneBounds bounds;
    uint64_t meshTriangles = 0;
    if (meshMode)
    {
        if (isGeneratedSpec(options.meshSpec))
        {
            uint32_t requested = 0;
            parseGeneratedSpec(options.meshSpec, requested);
            glm::vec3 center(0.0f);
            float radius = 1.0f;
            if (!options.scenePath.empty())
            {
                bounds = renderer.sceneBounds();
                if (bounds.valid && bounds.focusRadius > 0.0f)
                {
                    center = bounds.focusCenter;
                    radius = kMeshRadiusOfFocus * bounds.focusRadius;
                }
            }
            renderer.addMeshes(generatedSphere(requested, center, radius, meshTriangles));
            if (!bounds.valid)
            {
                bounds.valid = true;
                bounds.focusCenter = center;
                bounds.focusRadius = radius;
            }
        }
        else
        {
            renderer.loadMeshes(options.meshSpec);
            if (options.scenePath.empty())
            {
                bounds = renderer.meshBounds();
            }
            else
            {
                bounds = renderer.sceneBounds();
            }
        }
        MeshRenderSettings meshSettings = renderer.meshRenderSettings();
        meshSettings.msaaSamples = options.msaa;
        meshSettings.shadingRate = options.adaptive ? 1u : 0u;
        meshSettings.shadingRateThreshold = options.tau;
        renderer.setMeshRenderSettings(meshSettings);
        report.meshTriangles = meshTriangles;
        if (options.lit)
        {
            // One directional sun and the sky SH environment, Lit output. Shadows are off, so the timed
            // color passes are the triangle passes and not the shadow passes.
            Light sun;
            sun.type = LightType::Directional;
            sun.direction = glm::normalize(glm::vec3(-0.3f, -1.0f, -0.4f));
            sun.color = glm::vec3(1.0f);
            sun.intensity = 2.0f;
            sun.castsShadows = 0;
            renderer.setLights({sun});
            renderer.setEnvironment(EnvironmentLight::sky(glm::vec3(0.5f, 0.6f, 0.8f), glm::vec3(0.4f),
                                                          glm::vec3(0.15f), glm::vec3(0.0f, 1.0f, 0.0f)));
            ShadowSettings shadows = renderer.shadowSettings();
            shadows.mode = ShadowMode::None;
            renderer.setShadowSettings(shadows);
            LightingSettings lighting = renderer.lightingSettings();
            lighting.output = LightingOutput::Lit;
            lighting.background = glm::vec3(0.1f, 0.15f, 0.2f);
            lighting.exposure = 1.0f;
            renderer.setLightingSettings(lighting);
            renderer.setLightingEnabled(true);
        }
    }
    else
    {
        bounds = renderer.sceneBounds();
        settings.mode = choice->mode;
        if (choice->pixelWindow != 0)
        {
            settings.pixelWindow = choice->pixelWindow;
        }
        renderer.setSortSettings(settings);
    }
    report.orbit = makeOrbitRule(bounds, options.width, options.height);
    renderer.setStageTimingEnabled(true);

    // Reserved up front so the measured loop does not allocate.
    std::vector<double> wallSamples;
    wallSamples.reserve(options.frames);
    std::array<std::vector<double>, kStageCount> stageSamples;
    std::array<std::vector<double>, kMeshStageCount> meshSamples;
    for (std::vector<double> & samples : stageSamples)
    {
        samples.reserve(options.frames);
    }
    for (std::vector<double> & samples : meshSamples)
    {
        samples.reserve(options.frames);
    }
    size_t invalidFrames = 0;

    const uint32_t total = options.warmup + options.frames;
    for (uint32_t i = 0; i < total; ++i)
    {
        const int64_t step = static_cast<int64_t>(i) - static_cast<int64_t>(options.warmup);
        renderer.setCamera(orbitCamera(report.orbit, options.width, options.height, step, options.frames));

        const auto start = std::chrono::steady_clock::now();
        renderer.forward(RenderMode::Viewer);
        const auto stop = std::chrono::steady_clock::now();

        if (step < 0)
        {
            continue; // warm-up: run, not measured
        }

        if (meshMode)
        {
            const MeshStageTimings & t = renderer.lastMeshStageTimings();
            if (!t.valid)
            {
                ++invalidFrames;
                continue;
            }
            wallSamples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
            const std::array<double, kMeshStageCount> values = meshValues(t);
            for (size_t s = 0; s < kMeshStageCount; ++s)
            {
                if (!std::isnan(values[s]))
                {
                    meshSamples[s].push_back(values[s]);
                }
            }
            continue;
        }

        const ForwardStageTimings & t = renderer.lastStageTimings();
        if (!t.valid)
        {
            ++invalidFrames;
            continue;
        }
        wallSamples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        const std::array<double, kStageCount> values = {t.project, t.scan,     t.binning,
                                                        t.sortKeys, t.sort,    t.ranges,
                                                        t.rasterize, t.resolve, t.total};
        for (size_t s = 0; s < kStageCount; ++s)
        {
            stageSamples[s].push_back(values[s]);
        }
    }

    report.scenePath = options.scenePath;
    report.sortName = options.sortName;
    report.sort = settings;
    report.gaussians = renderer.gaussianCount();
    report.width = options.width;
    report.height = options.height;
    report.frames = options.frames;
    report.warmup = options.warmup;
    report.validFrames = wallSamples.size();
    report.invalidFrames = invalidFrames;
    report.wall = summarize(wallSamples);
    if (meshMode)
    {
        report.meshMode = true;
        report.meshSpec = options.meshSpec;
        report.msaa = options.msaa;
        report.adaptive = options.adaptive;
        report.tau = options.tau;
        report.lit = options.lit;
        for (size_t s = 0; s < kMeshStageCount; ++s)
        {
            report.meshStages[s] = summarize(meshSamples[s]);
        }
        const MeshFrameStats & last = renderer.meshFrameStats();
        report.lastShadingActive = last.shadingRateActive;
        report.lastCoarse2x2 = last.coarseTexels2x2;
        report.lastCoarse4x4 = last.coarseTexels4x4;
        const DeviceFeatures & features = renderer.sabercatDevice().features();
        if (features.shadingRateTexelWidth > 0 && features.shadingRateTexelHeight > 0)
        {
            const uint64_t columns = (options.width + features.shadingRateTexelWidth - 1) / features.shadingRateTexelWidth;
            const uint64_t rows = (options.height + features.shadingRateTexelHeight - 1) / features.shadingRateTexelHeight;
            report.rateTexels = columns * rows;
        }
    }
    else
    {
        for (size_t s = 0; s < kStageCount; ++s)
        {
            report.stages[s] = summarize(stageSamples[s]);
        }
    }
    return report;
}

void printStatsRow(const char * label, const Stats & stats)
{
    if (stats.count == 0)
    {
        std::printf("  %-14s %12s %12s %12s\n", label, "n/a", "n/a", "n/a");
        return;
    }
    std::printf("  %-14s %12.4f %12.4f %12.4f\n", label, stats.mean, stats.median, stats.p95);
}

void printReport(const Report & r)
{
    if (r.meshMode)
    {
        std::printf("mesh: %s%s, %ux%u, msaa %u, %s, vrs %s (tau %.4f), %s\n", r.meshSpec.c_str(),
                    r.meshTriangles > 0 ? (" (" + std::to_string(r.meshTriangles) + " triangles)").c_str() : "",
                    r.width, r.height, r.msaa, r.lit ? "lit" : "unlit", r.adaptive ? "adaptive" : "off",
                    static_cast<double>(r.tau),
                    r.scenePath.empty() ? "no splats" : ("splats: " + r.scenePath).c_str());
    }
    else
    {
        std::printf("scene: %s (%u Gaussians), %ux%u, sort: %s (pixelWindow %u, stochasticSamples %u)\n",
                    r.scenePath.c_str(), r.gaussians, r.width, r.height, sortModeName(r.sort.mode),
                    r.sort.pixelWindow, r.sort.stochasticSamples);
    }
    std::printf("orbit: center (%.4f, %.4f, %.4f), radius %.4f, distance %.4f, elevation %.1f deg, focal %.2f px\n",
                r.orbit.center.x, r.orbit.center.y, r.orbit.center.z, r.orbit.radius, r.orbit.distance,
                kElevationDegrees, r.orbit.focal);
    std::printf("orbit rule: %s\n", kOrbitRule);
    std::printf("frames: %u measured (%u warm-up), %zu valid, %zu invalid (excluded from all statistics)\n", r.frames,
                r.warmup, r.validFrames, r.invalidFrames);
    if (r.validFrames == 0)
    {
        std::printf("no valid frames: stage timings are unsupported on this queue, or no frame stamped\n");
    }
    std::printf("\n  %-14s %12s %12s %12s   (ms)\n", "stage", "mean", "median", "p95");
    if (r.meshMode)
    {
        for (size_t s = 0; s < kMeshStageCount; ++s)
        {
            printStatsRow(kMeshStageNames[s], r.meshStages[s]);
        }
    }
    else
    {
        for (size_t s = 0; s < kStageCount; ++s)
        {
            printStatsRow(kStageNames[s], r.stages[s]);
        }
    }
    printStatsRow("wall (CPU)", r.wall);
    if (r.meshMode)
    {
        std::printf("last frame rate image: shadingRateActive %u, coarse 2x2 %u, coarse 4x4 %u of %llu texels\n",
                    r.lastShadingActive, r.lastCoarse2x2, r.lastCoarse4x4,
                    static_cast<unsigned long long>(r.rateTexels));
    }
}

// JSON with no library: values are written with printf, and strings are escaped
// by hand. A NaN (no valid frames) is written as null.
std::string jsonString(const std::string & text)
{
    std::string out = "\"";
    for (const char c : text)
    {
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '"')
        {
            out += "\\\"";
        }
        else if (c == '\\')
        {
            out += "\\\\";
        }
        else if (u < 0x20)
        {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned int>(u));
            out += buf;
        }
        else
        {
            out += c;
        }
    }
    out += '"';
    return out;
}

void writeNumber(std::FILE * out, double value)
{
    if (std::isnan(value))
    {
        std::fputs("null", out);
    }
    else
    {
        std::fprintf(out, "%.6f", value);
    }
}

void writeStats(std::FILE * out, const char * key, const Stats & stats, bool trailingComma)
{
    std::fprintf(out, "    \"%s\": {\"count\": %zu, \"mean\": ", key, stats.count);
    writeNumber(out, stats.mean);
    std::fputs(", \"median\": ", out);
    writeNumber(out, stats.median);
    std::fputs(", \"p95\": ", out);
    writeNumber(out, stats.p95);
    std::fprintf(out, "}%s\n", trailingComma ? "," : "");
}

void writeJson(const std::string & path, const Report & r)
{
    std::FILE * out = std::fopen(path.c_str(), "w");
    if (out == nullptr)
    {
        throw std::runtime_error("cannot open JSON output for writing: " + path);
    }

    std::fprintf(out, "{\n");
    std::fprintf(out, "  \"tool\": \"sabercat_hybrid_bench\",\n");
    std::fprintf(out, "  \"device\": {\"name\": %s, \"vendorID\": %u, \"deviceID\": %u, \"driverVersion\": %u},\n",
                 jsonString(r.device.name).c_str(), r.device.vendorID, r.device.deviceID, r.device.driverVersion);
    std::fprintf(out, "  \"scene\": %s,\n", jsonString(r.scenePath).c_str());
    std::fprintf(out, "  \"gaussians\": %u,\n", r.gaussians);
    std::fprintf(out, "  \"size\": {\"width\": %u, \"height\": %u},\n", r.width, r.height);
    std::fprintf(out, "  \"frames\": %u,\n", r.frames);
    std::fprintf(out, "  \"warmup\": %u,\n", r.warmup);
    std::fprintf(out, "  \"validFrames\": %zu,\n", r.validFrames);
    std::fprintf(out, "  \"invalidFrames\": %zu,\n", r.invalidFrames);
    if (r.meshMode)
    {
        std::fprintf(out,
                     "  \"mesh\": {\"spec\": %s, \"triangles\": %llu, \"msaa\": %u, \"lit\": %s, \"vrs\": %s, \"tau\": %.6f, "
                     "\"lastFrameRate\": {\"shadingRateActive\": %u, \"coarse2x2\": %u, \"coarse4x4\": %u, "
                     "\"rateTexels\": %llu}},\n",
                     jsonString(r.meshSpec).c_str(), static_cast<unsigned long long>(r.meshTriangles), r.msaa,
                     r.lit ? "true" : "false", r.adaptive ? "\"adaptive\"" : "\"off\"", static_cast<double>(r.tau),
                     r.lastShadingActive,
                     r.lastCoarse2x2, r.lastCoarse4x4, static_cast<unsigned long long>(r.rateTexels));
    }
    else
    {
        std::fprintf(out,
                     "  \"sort\": {\"name\": %s, \"mode\": %s, \"pixelWindow\": %u, \"stochasticSamples\": %u},\n",
                     jsonString(r.sortName).c_str(), jsonString(sortModeName(r.sort.mode)).c_str(),
                     r.sort.pixelWindow, r.sort.stochasticSamples);
    }
    std::fprintf(out,
                 "  \"orbit\": {\"rule\": %s, \"center\": [%.6f, %.6f, %.6f], \"radius\": %.6f, \"distance\": %.6f, "
                 "\"elevationDegrees\": %.1f, \"focal\": %.6f, \"principalPoint\": [%.6f, %.6f]},\n",
                 jsonString(kOrbitRule).c_str(), r.orbit.center.x, r.orbit.center.y, r.orbit.center.z, r.orbit.radius,
                 r.orbit.distance, kElevationDegrees, r.orbit.focal, r.orbit.cx, r.orbit.cy);
    if (r.meshMode)
    {
        std::fprintf(out, "  \"meshStages\": {\n");
        for (size_t s = 0; s < kMeshStageCount; ++s)
        {
            writeStats(out, kMeshStageNames[s], r.meshStages[s], true);
        }
    }
    else
    {
        std::fprintf(out, "  \"stages\": {\n");
        for (size_t s = 0; s < kStageCount; ++s)
        {
            writeStats(out, kStageNames[s], r.stages[s], true);
        }
    }
    writeStats(out, "wall", r.wall, false);
    std::fprintf(out, "  }\n");
    std::fprintf(out, "}\n");

    if (std::fclose(out) != 0)
    {
        throw std::runtime_error("failed to write JSON output: " + path);
    }
}

} // namespace

int main(int argc, char ** argv)
{
    BenchOptions options;
    if (!parseArguments(argc, argv, options))
    {
        printUsage(stderr, argv[0]);
        return 1;
    }

    try
    {
        const SortChoice * choice = findSortChoice(options.sortName);
        if (choice == nullptr)
        {
            throw std::invalid_argument("unknown sort mode '" + options.sortName + "'");
        }

        const Report report = runBenchmark(options, choice);
        printReport(report);
        if (!options.jsonPath.empty())
        {
            writeJson(options.jsonPath, report);
            std::printf("json: %s\n", options.jsonPath.c_str());
        }
        return 0;
    }
    catch (const std::exception & e)
    {
        std::fprintf(stderr, "sabercat_hybrid_bench: %s\n", e.what());
        return 1;
    }
}
