// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Wider test scenes (plan 7, phase P11): runs a caller-supplied scene suite through the Viewer
// path. The suite holds scenes the caller owns (phone captures, optional meshes), so nothing it
// loads is committed or redistributed. For every scene, size, orbit pose and sort mode:
//   1. the scene loads with splats, a count above zero and finite bounds (and its meshes, when
//      given, add instances);
//   2. a Viewer forward is bit-identical over two renders, every output value is finite, and some
//      pixel is covered. The zero "[validation]" rule is not checked here (the layer's messages
//      reach only the process log): ctest's FAIL_REGULAR_EXPRESSION does that, as in every gpu test;
//   3. the generic hybrid invariant: an opaque box at the bounds center, 20% of the bounds
//      diameter on a side. Pixels the opaque layer does not cover must equal the splat-only render
//      (every mesh hidden) bit for bit; if they do not, the largest difference must be within 1e-6,
//      and the run says so. Pixels the layer fully covers must have alpha exactly 1;
//   4. stage timings: the means of the ForwardStageTimings and MeshStageTimings over `frames`
//      forwards, written to the JSON report;
//   5. a hash of the output bytes (readImage, or readLitImage for a lit scene). With --record it
//      is written to baseline.json beside the suite; later runs on the same device and driver
//      compare against it, and a change is a failure ("numerics changed since baseline").
//
// Where the suite is: $SABERCAT_SCENE_SUITE (a suite.json, or a folder that holds one), else
// assets/scene-suite/suite.json under the repository root. Without a suite the program prints
// "[SKIP] no scene suite" and exits 77, which ctest reports as skipped.
//
// Usage: sabercat_scene_suite_test [--record] [--report <path>]
// The report defaults to scene_suite_report.json in the current directory. The format of
// suite.json is documented in docs/testing.md.

#include <nlohmann/json.hpp>
#include <vulkan/vulkan.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sabercat/camera.h"
#include "sabercat/gltf_reader.h"
#include "sabercat/lighting.h"
#include "sabercat/logger.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/obj_reader.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_bounds.h"
#include "sabercat/sort_settings.h"

#include "../common/shader_dir.h"

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace sabercat;

namespace
{

constexpr int kExitPass = 0;
constexpr int kExitFail = 1;
constexpr int kExitSkip = 77;

constexpr double kPi = 3.14159265358979323846;
constexpr double kOrbitElevationDegrees = 15.0;
constexpr float kOrbitDistanceInRadii = 1.8f;
constexpr float kOrbitFocalPerRow = 0.9f;
// Box side as a fraction of the bounds diameter (two focus radii).
constexpr float kBoxSideOfDiameter = 0.2f;
// Largest difference accepted for an uncovered pixel when the bit-exact compare fails (plan 9.1).
constexpr double kFallbackTolerance = 1e-6;
constexpr uint32_t kDefaultFrames = 20;
constexpr uint32_t kDefaultPoses = 8;
constexpr uint32_t kMaxFrames = 1000000;
constexpr uint32_t kMaxPoses = 4096;

constexpr std::array<const char *, 9> kForwardStageNames = {
    "project", "scan", "binning", "sortKeys", "sort", "ranges", "rasterize", "resolve", "total"};
constexpr std::array<const char *, 10> kMeshStageNames = {"opaque",        "resolve",      "transparent",
                                                          "fragmentBinning", "rateImage", "colorPass",
                                                          "composite",     "oitAccumulate", "oitComposite",
                                                          "total"};

// Tally of every check in the run. A skip is a combination the renderer does not support
// (for example a non-default sort on a lit scene), reported and not counted as a failure.
int g_checks = 0;
int g_failures = 0;
int g_skips = 0;

void check(bool ok, const std::string & what)
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void skip(const std::string & what)
{
    ++g_skips;
    std::printf("  [SKIP] %s\n", what.c_str());
}

std::string hex64(uint64_t value)
{
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "0x%016llx", static_cast<unsigned long long>(value));
    return buffer;
}

// FNV-1a over the bytes of the output (the readback's float bit patterns).
uint64_t fnv1a(const std::vector<float> & values)
{
    uint64_t hash = 14695981039346656037ull;
    const auto * bytes = reinterpret_cast<const unsigned char *>(values.data());
    const size_t count = values.size() * sizeof(float);
    for (size_t i = 0; i < count; ++i)
    {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

bool allFinite(const std::vector<float> & values)
{
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

bool anyPositiveAlpha(const std::vector<float> & rgba)
{
    for (size_t i = 3; i < rgba.size(); i += 4)
    {
        if (rgba[i] > 0.0f)
        {
            return true;
        }
    }
    return false;
}

bool finiteVec(const glm::vec3 & v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

std::string lowerAlnum(const std::string & text)
{
    std::string out;
    for (char c : text)
    {
        if (c == '-' || c == '_' || c == ' ')
        {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

// Sort mode names are matched case-insensitively, ignoring '-', '_' and spaces, so "TileRayDepth",
// "tile-ray-depth" and "tile_ray_depth" all name TileRayDepth.
std::optional<SortMode> parseSortMode(const std::string & text)
{
    const std::string wanted = lowerAlnum(text);
    for (SortMode mode : {SortMode::Default, SortMode::Stable, SortMode::TileRayDepth, SortMode::PixelWindow,
                          SortMode::Hybrid, SortMode::Stochastic})
    {
        if (wanted == lowerAlnum(sortModeName(mode)))
        {
            return mode;
        }
    }
    return std::nullopt;
}

// Mean of the valid samples of each stage. A stage with no valid sample reports null.
template <size_t N>
class StageMeans
{
  public:
    explicit StageMeans(std::array<const char *, N> names) : m_names(names) {}

    void add(const std::array<float, N> & values)
    {
        ++m_frames;
        for (size_t i = 0; i < N; ++i)
        {
            if (std::isfinite(values[i]))
            {
                m_sum[i] += static_cast<double>(values[i]);
                ++m_count[i];
            }
        }
    }

    json toJson() const
    {
        json out = json::object();
        for (size_t i = 0; i < N; ++i)
        {
            out[m_names[i]] = m_count[i] > 0 ? json(m_sum[i] / static_cast<double>(m_count[i])) : json(nullptr);
        }
        out["frames"] = m_frames;
        return out;
    }

  private:
    std::array<const char *, N> m_names;
    std::array<double, N> m_sum{};
    std::array<uint32_t, N> m_count{};
    uint32_t m_frames = 0;
};

// ---------------------------------------------------------------------------------------------
// suite.json
// ---------------------------------------------------------------------------------------------

struct MeshSpec
{
    std::string path;
    bool hasTransform = false;
    glm::mat4 transform{1.0f};
};

struct SceneSpec
{
    std::string name;
    std::string path;
    std::vector<MeshSpec> meshes;
    std::vector<std::pair<uint32_t, uint32_t>> sizes;
    uint32_t poses = kDefaultPoses;
    std::vector<SortMode> sortModes;
    bool lit = false;
    uint32_t frames = kDefaultFrames;
};

struct SuiteSpec
{
    fs::path file;
    fs::path folder;
    std::vector<SceneSpec> scenes;
};

const json * field(const json & object, const char * key)
{
    const auto it = object.find(key);
    if (it == object.end() || it->is_null())
    {
        return nullptr;
    }
    return &*it;
}

std::string textField(const json & object, const char * key, const std::string & where)
{
    const json * value = field(object, key);
    if (value == nullptr || !value->is_string() || value->get<std::string>().empty())
    {
        throw std::runtime_error(where + ": \"" + key + "\" must be a non-empty string");
    }
    return value->get<std::string>();
}

uint32_t positiveInt(const json & value, const std::string & what, uint32_t maximum)
{
    if (!value.is_number_integer())
    {
        throw std::runtime_error(what + " must be an integer");
    }
    const int64_t n = value.get<int64_t>();
    if (n < 1 || n > static_cast<int64_t>(maximum))
    {
        throw std::runtime_error(what + " must be between 1 and " + std::to_string(maximum));
    }
    return static_cast<uint32_t>(n);
}

glm::mat4 parseTransform(const json & value, const std::string & where)
{
    if (!value.is_array() || value.size() != 16)
    {
        throw std::runtime_error(where + ": \"transform\" must be 16 numbers (a 4x4 matrix, column-major)");
    }
    glm::mat4 matrix(1.0f);
    for (size_t i = 0; i < 16; ++i)
    {
        if (!value[i].is_number())
        {
            throw std::runtime_error(where + ": \"transform\" holds a value that is not a number");
        }
        const double v = value[i].get<double>();
        if (!std::isfinite(v))
        {
            throw std::runtime_error(where + ": \"transform\" holds a value that is not finite");
        }
        matrix[static_cast<int>(i / 4)][static_cast<int>(i % 4)] = static_cast<float>(v);
    }
    return matrix;
}

SceneSpec parseScene(const json & entry, size_t index)
{
    const std::string indexed = "scene suite entry " + std::to_string(index);
    if (!entry.is_object())
    {
        throw std::runtime_error(indexed + " must be an object");
    }
    SceneSpec spec;
    spec.name = textField(entry, "name", indexed);
    const std::string where = indexed + " (" + spec.name + ")";
    spec.path = textField(entry, "path", where);

    if (const json * meshes = field(entry, "meshes"))
    {
        if (!meshes->is_array())
        {
            throw std::runtime_error(where + ": \"meshes\" must be an array");
        }
        for (const json & item : *meshes)
        {
            MeshSpec mesh;
            if (item.is_string())
            {
                mesh.path = item.get<std::string>();
                if (mesh.path.empty())
                {
                    throw std::runtime_error(where + ": a mesh path is empty");
                }
            }
            else if (item.is_object())
            {
                mesh.path = textField(item, "path", where + " mesh");
                if (const json * transform = field(item, "transform"))
                {
                    mesh.transform = parseTransform(*transform, where);
                    mesh.hasTransform = true;
                }
            }
            else
            {
                throw std::runtime_error(where + ": each mesh is a path or an object with \"path\"");
            }
            spec.meshes.push_back(mesh);
        }
    }

    if (const json * sizes = field(entry, "sizes"))
    {
        if (!sizes->is_array() || sizes->empty())
        {
            throw std::runtime_error(where + ": \"sizes\" must be a non-empty array of [width, height]");
        }
        for (const json & size : *sizes)
        {
            if (!size.is_array() || size.size() != 2)
            {
                throw std::runtime_error(where + ": each size is [width, height]");
            }
            spec.sizes.emplace_back(positiveInt(size[0], where + " size width", 16384),
                                    positiveInt(size[1], where + " size height", 16384));
        }
    }
    else
    {
        spec.sizes = {{960u, 540u}, {1920u, 1080u}};
    }

    if (const json * poses = field(entry, "poses"))
    {
        spec.poses = positiveInt(*poses, where + " \"poses\"", kMaxPoses);
    }

    if (const json * modes = field(entry, "sortModes"))
    {
        if (!modes->is_array() || modes->empty())
        {
            throw std::runtime_error(where + ": \"sortModes\" must be a non-empty array of names");
        }
        for (const json & item : *modes)
        {
            if (!item.is_string())
            {
                throw std::runtime_error(where + ": each sort mode is a name");
            }
            const std::optional<SortMode> mode = parseSortMode(item.get<std::string>());
            if (!mode)
            {
                throw std::runtime_error(where + ": unknown sort mode \"" + item.get<std::string>() + "\"");
            }
            spec.sortModes.push_back(*mode);
        }
    }
    else
    {
        spec.sortModes = {SortMode::Default};
    }

    if (const json * lit = field(entry, "lit"))
    {
        if (!lit->is_boolean())
        {
            throw std::runtime_error(where + ": \"lit\" must be true or false");
        }
        spec.lit = lit->get<bool>();
    }

    if (const json * frames = field(entry, "frames"))
    {
        spec.frames = positiveInt(*frames, where + " \"frames\"", kMaxFrames);
    }
    return spec;
}

SuiteSpec loadSuite(const fs::path & file)
{
    std::ifstream in(file);
    if (!in)
    {
        throw std::runtime_error("cannot open scene suite " + file.string());
    }
    json root;
    try
    {
        root = json::parse(in);
    }
    catch (const json::exception & e)
    {
        throw std::runtime_error("scene suite " + file.string() + " is not valid JSON: " + e.what());
    }

    const json * list = &root;
    if (root.is_object())
    {
        list = field(root, "scenes");
        if (list == nullptr)
        {
            throw std::runtime_error("scene suite " + file.string() + " has no \"scenes\" array");
        }
    }
    if (!list->is_array())
    {
        throw std::runtime_error("scene suite " + file.string() + ": the scenes must be an array");
    }

    SuiteSpec suite;
    suite.file = file;
    suite.folder = file.parent_path();
    for (size_t i = 0; i < list->size(); ++i)
    {
        suite.scenes.push_back(parseScene((*list)[i], i));
    }
    for (size_t i = 0; i < suite.scenes.size(); ++i)
    {
        for (size_t j = 0; j < i; ++j)
        {
            if (suite.scenes[i].name == suite.scenes[j].name)
            {
                throw std::runtime_error("scene suite " + file.string() + ": duplicate scene name \""
                                         + suite.scenes[i].name + "\"");
            }
        }
    }
    return suite;
}

// Relative paths in the suite are relative to the folder that holds suite.json.
fs::path resolveSuitePath(const fs::path & folder, const std::string & text)
{
    const fs::path path(text);
    return path.is_absolute() ? path : (folder / path).lexically_normal();
}

// ---------------------------------------------------------------------------------------------
// Scene content
// ---------------------------------------------------------------------------------------------

std::shared_ptr<MeshScene> readMeshFile(const fs::path & path)
{
    std::string extension = path.extension().string();
    for (char & c : extension)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    std::shared_ptr<MeshScene> scene;
    if (extension == ".obj")
    {
        scene = ObjReader::read(path.string());
    }
    else if (extension == ".gltf" || extension == ".glb")
    {
        scene = GltfReader::readMeshes(path.string());
    }
    else
    {
        throw std::runtime_error("unsupported mesh file " + path.string() + " (expected .obj, .gltf or .glb)");
    }
    for (const std::string & warning : scene->warnings)
    {
        Logger::warning(path.string() + ": " + warning);
    }
    return scene;
}

// An axis-aligned opaque box centered on the origin, outward normals, counter-clockwise seen from
// outside (the front face of the mesh pipeline). The instance places it at the bounds center.
MeshScene boxScene(const glm::vec3 & center, float half)
{
    struct Face
    {
        glm::vec3 normal;
        glm::vec3 u;
        glm::vec3 v; // cross(u, v) == normal
    };
    const std::array<Face, 6> faces = {{
        {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
        {{-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
        {{0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
        {{0.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
        {{0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}},
        {{0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}},
    }};

    MeshScene scene;
    scene.vertices.reserve(24);
    scene.indices.reserve(36);
    for (uint32_t f = 0; f < faces.size(); ++f)
    {
        const Face & face = faces[f];
        const glm::vec3 n = face.normal * half;
        const glm::vec3 u = face.u * half;
        const glm::vec3 v = face.v * half;
        const std::array<glm::vec3, 4> corners = {n - u - v, n + u - v, n + u + v, n - u + v};
        for (const glm::vec3 & c : corners)
        {
            MeshVertex vertex{};
            vertex.position[0] = c.x;
            vertex.position[1] = c.y;
            vertex.position[2] = c.z;
            vertex.normal[0] = face.normal.x;
            vertex.normal[1] = face.normal.y;
            vertex.normal[2] = face.normal.z;
            scene.vertices.push_back(vertex);
        }
        const uint32_t base = 4 * f;
        const std::array<uint32_t, 6> triangles = {base, base + 1, base + 2, base, base + 2, base + 3};
        scene.indices.insert(scene.indices.end(), triangles.begin(), triangles.end());
    }

    Material material;
    material.name = "scene_suite_box";
    scene.materials.push_back(material);

    MeshPrimitive primitive{};
    primitive.firstIndex = 0;
    primitive.indexCount = 36;
    primitive.material = 0;
    primitive.baseVertex = 0;
    scene.primitives.push_back(primitive);

    Mesh mesh;
    mesh.name = "scene_suite_box";
    mesh.firstPrimitive = 0;
    mesh.primitiveCount = 1;
    scene.meshes.push_back(mesh);

    MeshInstance instance{};
    instance.objectToWorld = glm::translate(glm::mat4(1.0f), center);
    instance.mesh = 0;
    scene.instances.push_back(instance);
    return scene;
}

// The center and the radius that frame the scene: the splat focus (which ignores a distant shell),
// grown to include the meshes when there are some.
struct FrameBounds
{
    glm::vec3 center{0.0f};
    float radius = 0.0f;
};

FrameBounds frameBounds(const Renderer & renderer, bool hasMeshes)
{
    const SceneBounds scene = renderer.sceneBounds();
    FrameBounds frame;
    frame.center = scene.focusCenter;
    frame.radius = scene.focusRadius;
    if (!(frame.radius > 0.0f))
    {
        frame.radius = 0.5f * scene.radius();
    }
    if (hasMeshes)
    {
        const SceneBounds meshes = renderer.meshBounds();
        if (meshes.valid)
        {
            float meshRadius = meshes.focusRadius;
            if (!(meshRadius > 0.0f))
            {
                meshRadius = 0.5f * meshes.radius();
            }
            frame.radius = std::max(frame.radius, glm::length(meshes.focusCenter - frame.center) + meshRadius);
        }
    }
    return frame;
}

// Orbit pose k of n: yaw 2 pi k / n at a fixed elevation, looking at the frame center.
Camera orbitCamera(const FrameBounds & frame, uint32_t pose, uint32_t poseCount, uint32_t width, uint32_t height)
{
    const double yaw = 2.0 * kPi * static_cast<double>(pose) / static_cast<double>(poseCount);
    const double elevation = kOrbitElevationDegrees * kPi / 180.0;
    const glm::vec3 offset(static_cast<float>(std::cos(elevation) * std::sin(yaw)),
                           static_cast<float>(std::sin(elevation)),
                           static_cast<float>(std::cos(elevation) * std::cos(yaw)));
    const glm::vec3 eye = frame.center + kOrbitDistanceInRadii * frame.radius * offset;
    const glm::mat4 view = glm::lookAt(eye, frame.center, glm::vec3(0.0f, 1.0f, 0.0f));

    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = kOrbitFocalPerRow * static_cast<float>(height);
    camera.fy = camera.fx;
    camera.cx = 0.5f * static_cast<float>(width);
    camera.cy = 0.5f * static_cast<float>(height);
    camera.cameraToWorld = glm::inverse(view);
    return camera;
}

// The default lighting of a lit scene: one sun (no shadows) and the sky SH environment, Lit output.
void applyDefaultLighting(Renderer & renderer)
{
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

std::vector<float> readOutput(Renderer & renderer, bool lit)
{
    return lit ? renderer.readLitImage() : renderer.readImage();
}

// ---------------------------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------------------------

struct DeviceInfo
{
    std::string name;
    uint32_t driverVersion = 0;
};

DeviceInfo queryDevice(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    DeviceInfo info;
    info.name = properties.deviceName;
    info.driverVersion = properties.driverVersion;
    return info;
}

struct RunContext
{
    fs::path folder;
    DeviceInfo device;
    bool deviceKnown = false;
    // Baseline key to hash, filled by every entry that ran.
    std::map<std::string, std::string> hashes;
    json scenes = json::array();
};

std::string entryKey(const SceneSpec & scene, uint32_t width, uint32_t height, uint32_t pose, SortMode mode)
{
    return scene.name + "|" + std::to_string(width) + "x" + std::to_string(height) + "|pose " + std::to_string(pose)
           + "|" + sortModeName(mode) + (scene.lit ? "|lit" : "|unlit");
}

struct SceneRun
{
    const SceneSpec & spec;
    Renderer & renderer;
    RunContext & ctx;
    FrameBounds frame;
    uint32_t boxInstance = 0;
    uint32_t sceneInstances = 0;
    json entries = json::array();
};

void runEntry(SceneRun & run, uint32_t width, uint32_t height, uint32_t pose, SortMode mode)
{
    const SceneSpec & spec = run.spec;
    Renderer & renderer = run.renderer;
    const std::string label = spec.name + " " + std::to_string(width) + "x" + std::to_string(height) + " pose "
                              + std::to_string(pose) + " " + sortModeName(mode);

    if (spec.lit && sortModeIncompatibleWithLighting(mode))
    {
        skip(label + ": lit scenes do not take this sort mode");
        return;
    }
    SortSettings settings;
    settings.mode = mode;
    renderer.setSortSettings(settings);
    if (!sortModeCompatibleWithMeshes(mode, renderer.hasVisibleTransparentMeshes()))
    {
        skip(label + ": the sort mode cannot order the visible transparent meshes");
        return;
    }

    renderer.setCamera(orbitCamera(run.frame, pose, spec.poses, width, height));
    renderer.setMeshInstanceVisible(run.boxInstance, false);
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t values = pixels * 4;

    // Check 2: two renders of the same frame.
    renderer.forward(RenderMode::Viewer);
    const std::vector<float> first = readOutput(renderer, spec.lit);
    renderer.forward(RenderMode::Viewer);
    const std::vector<float> second = readOutput(renderer, spec.lit);
    check(first.size() == values, label + ": output has " + std::to_string(first.size()) + " values, expected "
                                      + std::to_string(values));
    check(first.size() == second.size()
              && std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0,
          label + ": two Viewer renders differ");
    check(allFinite(first), label + ": output has a value that is not finite");
    check(anyPositiveAlpha(first), label + ": no pixel is covered");

    // Timing: the means over `frames` forwards of this frame (no readback).
    StageMeans<kForwardStageNames.size()> forwardMeans(kForwardStageNames);
    StageMeans<kMeshStageNames.size()> meshMeans(kMeshStageNames);
    for (uint32_t f = 0; f < spec.frames; ++f)
    {
        renderer.forward(RenderMode::Viewer);
        const ForwardStageTimings & t = renderer.lastStageTimings();
        if (t.valid)
        {
            forwardMeans.add({t.project, t.scan, t.binning, t.sortKeys, t.sort, t.ranges, t.rasterize, t.resolve,
                              t.total});
        }
        const MeshStageTimings & m = renderer.lastMeshStageTimings();
        if (m.valid)
        {
            meshMeans.add({m.opaque, m.resolve, m.transparent, m.fragmentBinning, m.rateImage, m.colorPass,
                           m.composite, m.oitAccumulate, m.oitComposite, m.total});
        }
    }

    // Check 3: the opaque box. The boxed frame is compared with the splat-only frame (every mesh
    // hidden) on the pixels the box does not cover.
    renderer.setMeshInstanceVisible(run.boxInstance, true);
    renderer.forward(RenderMode::Viewer);
    const MeshLayerReadback layer = renderer.readMeshLayer();
    const std::vector<float> boxed = readOutput(renderer, spec.lit);

    const uint32_t totalInstances = renderer.meshInstanceCount();
    for (uint32_t i = 0; i < totalInstances; ++i)
    {
        renderer.setMeshInstanceVisible(i, false);
    }
    renderer.forward(RenderMode::Viewer);
    const std::vector<float> reference = readOutput(renderer, spec.lit);

    for (uint32_t i = 0; i < run.sceneInstances; ++i)
    {
        renderer.setMeshInstanceVisible(i, true);
    }
    renderer.setMeshInstanceVisible(run.boxInstance, false);

    check(layer.width == width && layer.height == height && layer.coverage.size() == pixels,
          label + ": mesh layer readback has the wrong size");
    check(boxed.size() == values && reference.size() == values, label + ": boxed or splat-only readback has the wrong size");
    if (!(layer.coverage.size() == pixels && boxed.size() == values && reference.size() == values))
    {
        return;
    }

    size_t uncovered = 0;
    size_t fullyCovered = 0;
    size_t differingBits = 0;
    size_t alphaFailures = 0;
    double maxDifference = 0.0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const float coverage = layer.coverage[p];
        const float * b = &boxed[p * 4];
        const float * r = &reference[p * 4];
        if (coverage == 0.0f)
        {
            ++uncovered;
            if (std::memcmp(b, r, 4 * sizeof(float)) != 0)
            {
                ++differingBits;
                for (size_t c = 0; c < 4; ++c)
                {
                    maxDifference = std::max(maxDifference, std::fabs(static_cast<double>(b[c]) - static_cast<double>(r[c])));
                }
            }
        }
        else if (coverage == 1.0f)
        {
            ++fullyCovered;
            if (b[3] != 1.0f)
            {
                ++alphaFailures;
            }
        }
    }

    std::string boxResult = "bit-identical to splat-only";
    if (differingBits > 0)
    {
        if (maxDifference <= kFallbackTolerance)
        {
            boxResult = "within 1e-6 of splat-only (fallback needed: " + std::to_string(differingBits)
                        + " px, max abs " + std::to_string(maxDifference) + ")";
        }
        else
        {
            boxResult = "differs from splat-only";
            check(false, label + ": " + std::to_string(differingBits) + " uncovered pixels differ from splat-only (max abs "
                             + std::to_string(maxDifference) + ")");
        }
    }
    check(fullyCovered > 0, label + ": the box covers no pixel, so the invariant is not tested");
    check(alphaFailures == 0, label + ": " + std::to_string(alphaFailures)
                                  + " fully covered pixels do not have alpha exactly 1");

    // Check 5: the hash of the output (the scene without the box).
    const std::string hash = hex64(fnv1a(first));
    run.ctx.hashes[entryKey(spec, width, height, pose, mode)] = hash;

    const json forwardJson = forwardMeans.toJson();
    const json meshJson = meshMeans.toJson();
    const double forwardTotal = forwardJson["total"].is_number() ? forwardJson["total"].get<double>() : -1.0;
    std::printf("  %s: hash %s, box %s, %zu px covered by the box, forward total %.3f ms\n", label.c_str(), hash.c_str(),
                boxResult.c_str(), fullyCovered, forwardTotal);

    run.entries.push_back({
        {"size", {width, height}},
        {"pose", pose},
        {"sortMode", sortModeName(mode)},
        {"lit", spec.lit},
        {"hash", hash},
        {"frames", spec.frames},
        {"forwardMs", forwardJson},
        {"meshMs", meshJson},
        {"boxUncoveredPixels", uncovered},
        {"boxCoveredPixels", fullyCovered},
        {"boxResult", boxResult},
    });
}

void runScene(RunContext & ctx, const SceneSpec & spec, json & sceneReport)
{
    const fs::path scenePath = resolveSuitePath(ctx.folder, spec.path);
    if (!fs::exists(scenePath))
    {
        check(false, "scene '" + spec.name + "': scene file missing: " + scenePath.string());
        return;
    }
    for (const MeshSpec & mesh : spec.meshes)
    {
        const fs::path meshPath = resolveSuitePath(ctx.folder, mesh.path);
        if (!fs::exists(meshPath))
        {
            check(false, "scene '" + spec.name + "': mesh file missing: " + meshPath.string());
            return;
        }
    }

    std::printf("scene %s: %s\n", spec.name.c_str(), scenePath.string().c_str());
    Renderer renderer(spec.sizes.front().first, spec.sizes.front().second);
    if (!renderer.initialize({}, true, testShaderDir()))
    {
        check(false, "scene '" + spec.name + "': Renderer::initialize failed (a Vulkan 1.3 device is required)");
        return;
    }
    if (!ctx.deviceKnown)
    {
        ctx.device = queryDevice(renderer);
        ctx.deviceKnown = true;
    }
    renderer.setStageTimingEnabled(true);
    renderer.loadScene(scenePath.string().c_str());

    // Check 1: the splats load with a positive count and finite bounds.
    const SceneBounds bounds = renderer.sceneBounds();
    const uint32_t count = renderer.gaussianCount();
    const bool loaded = count > 0 && bounds.valid && finiteVec(bounds.min) && finiteVec(bounds.max);
    check(loaded, "scene '" + spec.name + "': expected a count above zero and finite bounds (count "
                      + std::to_string(count) + ")");
    if (!loaded)
    {
        return;
    }

    for (const MeshSpec & mesh : spec.meshes)
    {
        const fs::path meshPath = resolveSuitePath(ctx.folder, mesh.path);
        const std::shared_ptr<MeshScene> meshes = readMeshFile(meshPath);
        if (mesh.hasTransform)
        {
            for (MeshInstance & instance : meshes->instances)
            {
                instance.objectToWorld = mesh.transform * instance.objectToWorld;
            }
        }
        const MeshLoadResult added = renderer.addMeshes(*meshes);
        check(added.instanceCount > 0, "scene '" + spec.name + "': mesh file " + meshPath.string() + " has no instances");
    }
    const uint32_t sceneInstances = renderer.meshInstanceCount();
    const bool hasMeshes = sceneInstances > 0;
    check(!hasMeshes || renderer.meshBounds().valid, "scene '" + spec.name + "': meshes have no finite bounds");

    SceneRun run{spec, renderer, ctx, frameBounds(renderer, hasMeshes)};
    run.sceneInstances = sceneInstances;
    if (!(run.frame.radius > 0.0f) || !std::isfinite(run.frame.radius) || !finiteVec(run.frame.center))
    {
        check(false, "scene '" + spec.name + "': the bounds have no usable radius");
        return;
    }

    // The opaque box is added once and kept hidden: every check that does not use it sees the scene alone.
    // Side = kBoxSideOfDiameter of the diameter (2 radii), so the half side is kBoxSideOfDiameter * radius.
    const MeshLoadResult boxRange = renderer.addMeshes(boxScene(run.frame.center, kBoxSideOfDiameter * run.frame.radius));
    run.boxInstance = boxRange.firstInstance;
    renderer.setMeshInstanceVisible(run.boxInstance, false);

    if (spec.lit)
    {
        applyDefaultLighting(renderer);
    }

    for (const std::pair<uint32_t, uint32_t> & size : spec.sizes)
    {
        renderer.setImageSize(size.first, size.second);
        for (uint32_t pose = 0; pose < spec.poses; ++pose)
        {
            for (SortMode mode : spec.sortModes)
            {
                runEntry(run, size.first, size.second, pose, mode);
            }
        }
    }

    sceneReport = json{{"name", spec.name},
                       {"path", scenePath.string()},
                       {"gaussians", count},
                       {"meshInstances", sceneInstances},
                       {"lit", spec.lit},
                       {"entries", run.entries}};
    ctx.scenes.push_back(sceneReport);
}

// ---------------------------------------------------------------------------------------------
// Baseline
// ---------------------------------------------------------------------------------------------

void compareBaseline(const fs::path & baselinePath, const RunContext & ctx)
{
    json baseline;
    try
    {
        std::ifstream in(baselinePath);
        baseline = json::parse(in);
    }
    catch (const json::exception & e)
    {
        check(false, "baseline " + baselinePath.string() + " is not valid JSON: " + e.what());
        return;
    }

    const std::string recordedDevice = baseline.value("device", std::string());
    const uint32_t recordedDriver = baseline.value("driverVersion", 0u);
    if (recordedDevice != ctx.device.name || recordedDriver != ctx.device.driverVersion)
    {
        skip("baseline was recorded on " + recordedDevice + " (driver " + std::to_string(recordedDriver) + "); this run is on "
             + ctx.device.name + " (driver " + std::to_string(ctx.device.driverVersion) + "): drift comparison skipped");
        return;
    }

    const json entries = baseline.value("entries", json::object());
    for (const auto & [key, value] : entries.items())
    {
        const auto found = ctx.hashes.find(key);
        if (found == ctx.hashes.end())
        {
            std::printf("  [NOTE] baseline entry not produced by this run: %s\n", key.c_str());
            continue;
        }
        const std::string recorded = value.get<std::string>();
        check(found->second == recorded, "numerics changed since baseline: " + key + " (recorded " + recorded
                                             + ", now " + found->second + ")");
    }
    for (const auto & [key, hash] : ctx.hashes)
    {
        if (!entries.contains(key))
        {
            std::printf("  [NOTE] no baseline entry for %s (run with --record to add it)\n", key.c_str());
        }
    }
}

struct Options
{
    bool record = false;
    bool help = false;
    std::string reportPath = "scene_suite_report.json";
};

Options parseOptions(int argc, char ** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--record")
        {
            options.record = true;
        }
        else if (arg == "--report" && i + 1 < argc)
        {
            options.reportPath = argv[++i];
        }
        else if (arg == "--help" || arg == "-h")
        {
            options.help = true;
        }
        else
        {
            throw std::runtime_error("unknown argument '" + arg + "' (usage: --record, --report <path>)");
        }
    }
    return options;
}

std::optional<fs::path> findSuite()
{
    const char * env = std::getenv("SABERCAT_SCENE_SUITE");
    if (env != nullptr && *env != '\0')
    {
        fs::path path(env);
        if (fs::is_directory(path))
        {
            path /= "suite.json";
        }
        return path;
    }
    const fs::path fallback = fs::path(SABERCAT_REPO_ROOT) / "assets" / "scene-suite" / "suite.json";
    if (fs::exists(fallback))
    {
        return fallback;
    }
    return std::nullopt;
}

} // namespace

int main(int argc, char ** argv)
{
    try
    {
        const Options options = parseOptions(argc, argv);
        if (options.help)
        {
            std::printf("usage: sabercat_scene_suite_test [--record] [--report <path>]\n");
            return kExitPass;
        }

        const std::optional<fs::path> file = findSuite();
        if (!file)
        {
            std::printf("[SKIP] no scene suite\n");
            return kExitSkip;
        }
        if (!fs::exists(*file))
        {
            std::printf("[FAIL] scene suite not found: %s\n", file->string().c_str());
            return kExitFail;
        }

        const SuiteSpec suite = loadSuite(*file);
        std::printf("scene suite: %s (%zu scenes)\n", file->string().c_str(), suite.scenes.size());

        RunContext ctx;
        ctx.folder = suite.folder;
        for (const SceneSpec & spec : suite.scenes)
        {
            json sceneReport;
            try
            {
                runScene(ctx, spec, sceneReport);
            }
            catch (const std::exception & e)
            {
                check(false, "scene '" + spec.name + "': " + e.what());
            }
        }

        const fs::path baselinePath = suite.folder / "baseline.json";
        if (options.record)
        {
            if (g_failures == 0 && !ctx.hashes.empty() && ctx.deviceKnown)
            {
                json entries = json::object();
                for (const auto & [key, hash] : ctx.hashes)
                {
                    entries[key] = hash;
                }
                json baseline{{"device", ctx.device.name},
                              {"driverVersion", ctx.device.driverVersion},
                              {"entries", entries}};
                std::ofstream out(baselinePath);
                out << baseline.dump(2) << "\n";
                std::printf("[RECORD] wrote %s (%zu entries)\n", baselinePath.string().c_str(), ctx.hashes.size());
            }
            else
            {
                std::printf("[RECORD] baseline not written (%d failures)\n", g_failures);
            }
        }
        else if (fs::exists(baselinePath) && ctx.deviceKnown)
        {
            compareBaseline(baselinePath, ctx);
        }
        else if (!fs::exists(baselinePath))
        {
            std::printf("[NOTE] no baseline.json beside the suite (run with --record to create one)\n");
        }

        const fs::path reportPath(options.reportPath);
        if (reportPath.has_parent_path())
        {
            fs::create_directories(reportPath.parent_path());
        }
        json report{{"suite", file->string()},
                    {"device", ctx.device.name},
                    {"driverVersion", ctx.device.driverVersion},
                    {"checks", g_checks},
                    {"failures", g_failures},
                    {"skips", g_skips},
                    {"scenes", ctx.scenes}};
        std::ofstream out(reportPath);
        out << report.dump(2) << "\n";

        std::printf("scene suite: %d checks, %d failures, %d skips; report %s\n", g_checks, g_failures, g_skips,
                    reportPath.string().c_str());
        return g_failures == 0 ? kExitPass : kExitFail;
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] %s\n", e.what());
        return kExitFail;
    }
}
