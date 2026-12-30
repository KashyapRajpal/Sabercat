// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of the lit hybrid path with triangle meshes (plan 8.9 P7, plan 3.3).
//
// Every lit mesh frame is checked against cpu::cpuDeferredLightingMesh (examples/common/
// cpu_lighting_mesh.h). The CPU reference is fed with the GPU's own intermediate planes: layer A
// (readGBuffer, the fourth emission plane and Tf from readLitMeshLayer), layer B (B0..B2 from
// readLitMeshLayer, dO and coverage from readMeshLayer) and the visibilities (readVisibility for
// layer A, readVisibilityLayerB for layer B, or 1 with ShadowMode::None). The reference therefore
// checks the lighting, the encode and the alpha; the planes themselves are checked where the
// cases say so (base color, emission, double-sided normals, coverage).
//
// Tolerance (plan 8.9, as relight_test): 1e-4 * max(1, scale) per channel for roughness >= 0.3,
// 2e-3 * max(1, scale) for glossy pixels (roughness < 0.3), scale being the largest linear
// composite channel of the pixel. Alpha uses the same bound without the scale. Nothing here is
// loosened: a disagreement prints the case, the pixel, the GPU and the CPU value.
//
// Cases (each prints its own numbers):
//   layer B only (mesh-only lit), equivalence (invisible and off-screen meshes give the splat-only
//   image bit for bit), edge pixels with the behind mix (MSAA 4), emission on opaque and on a
//   transparent pane, double-sided normals seen from behind, metallic and dielectric, textured base,
//   Stable and TileRayDepth, the lighting sort-mode gate, lit + WeightedOIT + BLEND refusal,
//   Differentiable refusal, alpha and coverage consistency, resize between frames, and External
//   visibility applied to both layers.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/buffer.h"
#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/lighting.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"
#include "sabercat/sort_settings.h"

#include "../common/color_space.h"
#include "../common/cpu_lighting_mesh.h"
#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

// Odd in both axes, so tiles cross the image edges.
constexpr uint32_t kW = 97;
constexpr uint32_t kH = 61;
constexpr uint32_t kShDegree = 3;
constexpr uint32_t kSplatCount = 160;

constexpr float kFloorY = -0.5f;
constexpr float kFloorHalf = 4.0f;
constexpr float kBoxHalf = 0.25f;
constexpr float kPaneY = 0.45f;
constexpr float kPaneHalf = 0.8f;

const glm::vec3 kSunTravel = glm::normalize(glm::vec3(-0.3f, -1.0f, -0.4f));

int g_failures = 0;
int g_checks = 0;
int g_skips = 0;

std::string strf(const char * format, ...)
{
    char buffer[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    return buffer;
}

void check(bool ok, const std::string & what)
{
    ++g_checks;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
    {
        ++g_failures;
    }
}

// Runs fn and returns the exception message, or an empty string when it did not throw.
template <typename Fn>
std::string thrownBy(Fn && fn)
{
    try
    {
        fn();
    }
    catch (const std::exception & e)
    {
        return e.what();
    }
    return std::string();
}

bool contains(const std::string & text, const char * needle)
{
    return text.find(needle) != std::string::npos;
}

// ---- Camera ----

// Looks at the origin from above (fromBelow = false) or from under the floor, the back side of
// the floor then faces the camera (the double-sided case).
Camera makeCamera(bool fromBelow = false)
{
    Camera camera;
    camera.width = kW;
    camera.height = kH;
    camera.fx = 0.5f * static_cast<float>(kW);
    camera.fy = camera.fx;
    camera.cx = 0.5f * static_cast<float>(kW);
    camera.cy = 0.5f * static_cast<float>(kH);
    const glm::vec3 eye = fromBelow ? glm::vec3(0.0f, -4.0f, 1.2f) : glm::vec3(0.0f, 4.0f, 1.2f);
    const glm::mat4 worldToCamera = glm::lookAt(eye, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    camera.cameraToWorld = glm::inverse(worldToCamera);
    return camera;
}

// ---- Scene builders ----

struct Builder
{
    MeshScene scene;

    uint32_t addMaterial(const Material & material)
    {
        scene.materials.push_back(material);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    uint32_t addMesh(const std::vector<MeshVertex> & vertices, const std::vector<uint32_t> & indices,
                     uint32_t material, const glm::mat4 & objectToWorld)
    {
        const uint32_t baseVertex = static_cast<uint32_t>(scene.vertices.size());
        const uint32_t firstIndex = static_cast<uint32_t>(scene.indices.size());
        scene.vertices.insert(scene.vertices.end(), vertices.begin(), vertices.end());
        for (uint32_t index : indices)
        {
            scene.indices.push_back(index);
        }
        MeshPrimitive primitive{};
        primitive.firstIndex = firstIndex;
        primitive.indexCount = static_cast<uint32_t>(indices.size());
        primitive.material = material;
        primitive.baseVertex = baseVertex;
        scene.primitives.push_back(primitive);
        Mesh mesh;
        mesh.name = "part";
        mesh.firstPrimitive = static_cast<uint32_t>(scene.primitives.size() - 1);
        mesh.primitiveCount = 1;
        scene.meshes.push_back(mesh);
        MeshInstance instance;
        instance.mesh = static_cast<uint32_t>(scene.meshes.size() - 1);
        instance.objectToWorld = objectToWorld;
        scene.instances.push_back(instance);
        return static_cast<uint32_t>(scene.instances.size() - 1);
    }
};

MeshVertex vertexAt(const glm::vec3 & p, const glm::vec3 & n, float u, float v)
{
    MeshVertex vertex{};
    vertex.position[0] = p.x;
    vertex.position[1] = p.y;
    vertex.position[2] = p.z;
    vertex.normal[0] = n.x;
    vertex.normal[1] = n.y;
    vertex.normal[2] = n.z;
    vertex.uv0[0] = u;
    vertex.uv0[1] = v;
    return vertex;
}

// Horizontal square at height y, half size h, normal +y.
void quadHorizontal(float y, float h, std::vector<MeshVertex> & v, std::vector<uint32_t> & idx)
{
    const glm::vec3 corner[4] = {{-h, y, -h}, {h, y, -h}, {h, y, h}, {-h, y, h}};
    const float uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int k = 0; k < 4; ++k)
    {
        v.push_back(vertexAt(corner[k], glm::vec3(0.0f, 1.0f, 0.0f), uv[k][0], uv[k][1]));
    }
    const uint32_t tri[6] = {0, 1, 2, 0, 2, 3};
    for (uint32_t i : tri)
    {
        idx.push_back(base + i);
    }
}

// Six faces of a cube of half size h with outward normals.
void cubeGeometry(float h, std::vector<MeshVertex> & v, std::vector<uint32_t> & idx)
{
    const float n[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int f = 0; f < 6; ++f)
    {
        const glm::vec3 nrm(n[f][0], n[f][1], n[f][2]);
        const glm::vec3 t = std::abs(nrm.x) > 0.5f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        const glm::vec3 b = glm::cross(nrm, t);
        const glm::vec3 corner[4] = {nrm * h - t * h - b * h, nrm * h + t * h - b * h,
                                     nrm * h + t * h + b * h, nrm * h - t * h + b * h};
        const float uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        const uint32_t base = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k)
        {
            v.push_back(vertexAt(corner[k], nrm, uv[k][0], uv[k][1]));
        }
        const uint32_t tri[6] = {0, 1, 2, 0, 2, 3};
        for (uint32_t i : tri)
        {
            idx.push_back(base + i);
        }
    }
}

Material material(const char * name, glm::vec3 rgb, float roughness, float metallic)
{
    Material m;
    m.name = name;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.roughnessFactor = roughness;
    m.metallicFactor = metallic;
    m.doubleSided = 1;
    return m;
}

// Floor (material 0), an opaque box (material 1, optionally emissive), and an optional BLEND pane
// (emissive, alpha 0.5) above the box.
MeshScene floorAndBox(bool emissiveBox = false, bool glassPane = false)
{
    Builder b;
    const uint32_t floor = b.addMaterial(material("floor", glm::vec3(0.6f), 0.8f, 0.0f));
    Material box = material("box", glm::vec3(1.0f, 0.6f, 0.3f), 0.4f, 0.0f);
    box.emissiveFactor = emissiveBox ? glm::vec3(0.5f, 0.2f, 0.05f) : glm::vec3(0.0f);
    const uint32_t boxMaterial = b.addMaterial(box);
    std::vector<MeshVertex> v;
    std::vector<uint32_t> idx;
    quadHorizontal(kFloorY, kFloorHalf, v, idx);
    b.addMesh(v, idx, floor, glm::mat4(1.0f));
    v.clear();
    idx.clear();
    cubeGeometry(kBoxHalf, v, idx);
    b.addMesh(v, idx, boxMaterial, glm::mat4(1.0f));
    if (glassPane)
    {
        Material pane = material("pane", glm::vec3(0.8f, 0.9f, 1.0f), 0.2f, 0.0f);
        pane.baseColorFactor.a = 0.5f;
        pane.alphaMode = AlphaMode::Blend;
        pane.emissiveFactor = glm::vec3(0.3f, 0.3f, 0.6f);
        const uint32_t paneMaterial = b.addMaterial(pane);
        v.clear();
        idx.clear();
        quadHorizontal(kPaneY, kPaneHalf, v, idx);
        b.addMesh(v, idx, paneMaterial, glm::mat4(1.0f));
    }
    return b.scene;
}

// ---- Splats (layer A) ----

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
        q[0] = q[1] = q[2] = 0.0f;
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

// A seeded cloud over the scene: the box, the floor and the pane are partly in front of and behind
// it, so layer A carries both front and behind entries against the opaque layer.
GaussianSet cloud()
{
    GaussianSet set;
    Xorshift32 rng(0x7A11u);
    for (uint32_t i = 0; i < kSplatCount; ++i)
    {
        const glm::vec3 center(rng.range(-0.9f, 0.9f), rng.range(-0.45f, 0.7f), rng.range(-0.9f, 0.9f));
        const glm::vec3 scale(rng.range(0.05f, 0.16f), rng.range(0.05f, 0.16f), rng.range(0.05f, 0.16f));
        appendGaussian(set, rng, center, scale, rng.range(0.2f, 0.9f));
    }
    return set;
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

// ---- Renderer setup and capture ----

std::vector<Light> sunLight()
{
    Light sun;
    sun.type = LightType::Directional;
    sun.direction = kSunTravel;
    sun.color = glm::vec3(1.0f);
    sun.intensity = 2.0f;
    sun.castsShadows = 1;
    return {sun};
}

struct Setup
{
    ShadowMode shadows = ShadowMode::RayTraced;
    uint32_t msaa = 1;
    SortMode sort = SortMode::Default;
    bool fromBelow = false;
    std::vector<Light> lights = sunLight();
};

// The camera of a width x height image (the focal length follows the width).
Camera cameraFor(uint32_t width, uint32_t height, bool fromBelow)
{
    Camera camera = makeCamera(fromBelow);
    camera.width = width;
    camera.height = height;
    camera.fx = camera.fy = 0.5f * static_cast<float>(width);
    camera.cx = 0.5f * static_cast<float>(width);
    camera.cy = 0.5f * static_cast<float>(height);
    return camera;
}

// A renderer of its own device, or, with borrowFrom, on borrowFrom's device (External reads that
// renderer's visibility buffer, which only exists on the same device).
std::unique_ptr<Renderer> makeRenderer(uint32_t width, uint32_t height, const Setup & setup,
                                       const Renderer * borrowFrom = nullptr)
{
    auto renderer = std::make_unique<Renderer>(width, height, DepthLayout::None);
    if (borrowFrom != nullptr)
    {
        renderer->initializeBorrowed(borrowFrom->vulkanContext(), borrowFrom->enabledDeviceFeatures(),
                                     testShaderDir());
    }
    else if (!renderer->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }
    renderer->setCamera(cameraFor(width, height, setup.fromBelow));
    renderer->setLights(setup.lights);
    renderer->setEnvironment(EnvironmentLight::sky(glm::vec3(0.5f, 0.6f, 0.8f), glm::vec3(0.4f),
                                                   glm::vec3(0.15f), glm::vec3(0.0f, 1.0f, 0.0f)));
    ShadowSettings shadows = renderer->shadowSettings();
    shadows.mode = setup.shadows;
    shadows.raySamplesPerAxis = 1;
    shadows.sunAngularRadius = 0.0f;
    shadows.pointLightRadius = 0.0f;
    shadows.progressiveSamplesPerFrame = 0;
    shadows.cacheAcrossFrames = 1;
    renderer->setShadowSettings(shadows);
    LightingSettings lighting = renderer->lightingSettings();
    lighting.output = LightingOutput::Lit;
    lighting.background = glm::vec3(0.1f, 0.15f, 0.2f);
    lighting.exposure = 1.0f;
    renderer->setLightingSettings(lighting);
    renderer->setLightingEnabled(true);
    MeshRenderSettings mesh = renderer->meshRenderSettings();
    mesh.msaaSamples = setup.msaa;
    renderer->setMeshRenderSettings(mesh);
    SortSettings sort = renderer->sortSettings();
    sort.mode = setup.sort;
    renderer->setSortSettings(sort);
    return renderer;
}

// MSAA above 1 renders through MeshPass::renderLayer, which needs the depth MAX resolve. Software
// devices such as lavapipe lack it. Probed once, on a renderer built the way the cases build theirs.
bool deviceHasDepthResolveMax()
{
    static const bool available = makeRenderer(kW, kH, Setup{})->deviceFeatures().depthResolveMax;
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

// Everything one lit frame exposes, read back after forward().
struct Capture
{
    uint32_t width = 0;
    uint32_t height = 0;
    size_t lights = 0;
    std::vector<float> image;      // readLitImage(): rgba, display-referred
    Renderer::GBufferData gbuffer; // layer A planes
    std::vector<float> visA;       // lights * n
    std::vector<float> visB;       // lights * n (ones with ShadowMode::None)
    bool mesh = false;
    MeshLayerReadback layer;       // dO and coverage (mesh frames)
    LitMeshLayerReadback lit;      // emission A, layer B, Tf (mesh frames)
};

Capture capture(Renderer & renderer, const Setup & setup, bool meshFrame)
{
    renderer.forward(RenderMode::Viewer);
    Capture c;
    c.width = renderer.width();
    c.height = renderer.height();
    c.lights = setup.lights.size();
    const size_t n = static_cast<size_t>(c.width) * c.height;
    c.image = renderer.readLitImage();
    c.gbuffer = renderer.readGBuffer();
    c.visA = renderer.readVisibility();
    c.visA.resize(c.lights * n);
    if (meshFrame)
    {
        c.mesh = true;
        c.layer = renderer.readMeshLayer();
        c.lit = renderer.readLitMeshLayer();
        if (setup.shadows != ShadowMode::None)
        {
            c.visB = renderer.readVisibilityLayerB();
            c.visB.resize(c.lights * n);
        }
        else
        {
            c.visB.assign(c.lights * n, 1.0f);
        }
    }
    else
    {
        c.visB.assign(c.lights * n, 1.0f);
    }
    return c;
}

// The CPU reference of a mesh capture, fed with the GPU's planes (see the header comment).
std::vector<glm::vec4> cpuLit(const Capture & c, const Setup & setup, const LightingSettings & settings,
                              const EnvironmentLight & env, const Camera & camera, std::vector<float> * linear)
{
    const size_t n = static_cast<size_t>(c.width) * c.height;
    std::vector<glm::vec4> resolvedEmission(n);
    for (size_t i = 0; i < n; ++i)
    {
        resolvedEmission[i] = glm::vec4(glm::vec3(c.lit.layerB2[i]), c.layer.coverage[i]);
    }
    cpu::LitMeshInputs in;
    in.camera = camera;
    in.settings = settings;
    in.environment = env;
    in.lights = std::span<const Light>(setup.lights.data(), setup.lights.size());
    in.normalDepthA = c.gbuffer.normalDepth;
    in.baseRoughnessA = c.gbuffer.baseRoughness;
    in.metalAmbientCoverageA = c.gbuffer.metalAmbientCoverage;
    std::vector<glm::vec3> emissionA(n);
    for (size_t i = 0; i < n; ++i)
    {
        emissionA[i] = glm::vec3(c.lit.emissionA[i]);
    }
    in.emissionA = emissionA;
    in.transmittanceA = c.lit.transmittance;
    in.resolvedNormalRoughness = c.lit.layerB0;
    in.resolvedBaseMetallic = c.lit.layerB1;
    in.resolvedEmissionCoverage = resolvedEmission;
    in.opaqueDepth = c.layer.depth;
    in.visibilityA = c.visA;
    in.visibilityB = c.visB;
    std::vector<glm::vec4> out = cpu::cpuDeferredLightingMesh(in);
    if (linear != nullptr)
    {
        linear->assign(n, 0.0f);
        for (size_t p = 0; p < n; ++p)
        {
            glm::vec3 lin(0.0f);
            cpu::cpuDeferredLightingMeshPixel(in, p, &lin);
            (*linear)[p] = std::max(1.0f, std::max(lin.x, std::max(lin.y, lin.z)));
        }
    }
    return out;
}

// ---- Comparison ----

struct Worst
{
    double ratio = 0.0; // |GPU - CPU| / tolerance, the largest over the image
    double error = 0.0;
    size_t pixel = 0;
    int channel = 0;
    float gpu = 0.0f;
    float cpu = 0.0f;
    size_t violations = 0;
    size_t glossyPixels = 0;
    size_t covered = 0;
};

// Compares the GPU lit image with the CPU reference, per pixel and channel (the rgb and alpha).
// The roughness of the pixel picks the bound: layer B's where it is covered, else layer A's.
Worst compareImage(const Capture & c, const std::vector<glm::vec4> & cpuOut, const std::vector<float> & scale)
{
    Worst w;
    const size_t n = static_cast<size_t>(c.width) * c.height;
    for (size_t p = 0; p < n; ++p)
    {
        const float covB = c.mesh ? c.layer.coverage[p] : 0.0f;
        const float covA = c.gbuffer.metalAmbientCoverage[p].z;
        float rough = 1.0f;
        if (covB > 0.0f)
        {
            rough = c.lit.layerB0[p].w;
        }
        else if (covA > 1e-6f)
        {
            rough = c.gbuffer.baseRoughness[p].w / covA;
        }
        const bool glossy = rough < 0.3f;
        w.glossyPixels += glossy && (covA > 0.0f || covB > 0.0f) ? 1 : 0;
        w.covered += (covA > 0.0f || covB > 0.0f) ? 1 : 0;
        for (int ch = 0; ch < 4; ++ch)
        {
            const double gpu = c.image[4 * p + ch];
            const double cpu = cpuOut[p][ch];
            const double err = std::fabs(gpu - cpu);
            const double base = glossy ? 2e-3 : 1e-4;
            const double tol = ch < 3 ? base * scale[p] : base;
            const double ratio = err / tol;
            if (err > tol)
            {
                ++w.violations;
            }
            if (ratio > w.ratio)
            {
                w.ratio = ratio;
                w.error = err;
                w.pixel = p;
                w.channel = ch;
                w.gpu = static_cast<float>(gpu);
                w.cpu = static_cast<float>(cpu);
            }
        }
    }
    return w;
}

std::string describe(const Worst & w, const Capture & c)
{
    return strf("worst |GPU-CPU| %.3g at pixel (%u,%u) channel %d: GPU %.7g CPU %.7g; %zu violations",
                w.error, static_cast<unsigned>(w.pixel % c.width), static_cast<unsigned>(w.pixel / c.width),
                w.channel, static_cast<double>(w.gpu), static_cast<double>(w.cpu), w.violations);
}

// Runs one lit mesh frame and checks it against the CPU reference.
Capture checkLitFrame(const std::string & label, Renderer & renderer, const Setup & setup)
{
    Capture c = capture(renderer, setup, true);
    const Camera camera = makeCamera(setup.fromBelow);
    Camera sized = camera;
    sized.width = c.width;
    sized.height = c.height;
    sized.fx = sized.fy = 0.5f * static_cast<float>(c.width);
    sized.cx = 0.5f * static_cast<float>(c.width);
    sized.cy = 0.5f * static_cast<float>(c.height);
    const EnvironmentLight env = EnvironmentLight::sky(glm::vec3(0.5f, 0.6f, 0.8f), glm::vec3(0.4f),
                                                       glm::vec3(0.15f), glm::vec3(0.0f, 1.0f, 0.0f));
    LightingSettings settings = renderer.lightingSettings();
    std::vector<float> scale;
    const std::vector<glm::vec4> cpuOut = cpuLit(c, setup, settings, env, sized, &scale);
    const Worst w = compareImage(c, cpuOut, scale);
    std::printf("  %s: %zu covered pixels (%zu glossy), %s\n", label.c_str(), w.covered, w.glossyPixels,
                describe(w, c).c_str());
    check(w.violations == 0, label + ": GPU lit image == cpuDeferredLightingMesh on the GPU planes");
    return c;
}

size_t countPartialCoverage(const Capture & c)
{
    size_t partial = 0;
    for (float cov : c.layer.coverage)
    {
        partial += (cov > 0.0f && cov < 1.0f) ? 1 : 0;
    }
    return partial;
}

// ---- Cases ----

// Layer B only: a mesh-only lit frame. Layer A is empty, so the image is layer B and the background.
void caseLayerBOnly()
{
    std::printf("== layer B only (mesh-only lit, ShadowMode::None) ==\n");
    Setup setup;
    setup.shadows = ShadowMode::None;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(floorAndBox());
    const Capture c = checkLitFrame("mesh-only, ShadowMode::None", *r, setup);
    bool layerAEmpty = true;
    for (const glm::vec4 & p : c.gbuffer.metalAmbientCoverage)
    {
        layerAEmpty = layerAEmpty && p.z == 0.0f;
    }
    check(layerAEmpty, "mesh-only: layer A coverage is zero everywhere");
    size_t covered = 0;
    for (float cov : c.layer.coverage)
    {
        covered += cov > 0.0f ? 1 : 0;
    }
    check(covered > kW * kH / 4, "mesh-only: layer B covers the floor (" + strf("%zu pixels", covered) + ")");
    bool visibilityOne = true;
    for (float v : c.visB)
    {
        visibilityOne = visibilityOne && v == 1.0f;
    }
    check(visibilityOne, "ShadowMode::None: layer B visibility is one");

    // Shadowed layer B: the box shadows the floor under the sun (RayTraced).
    Setup traced;
    traced.shadows = ShadowMode::RayTraced;
    auto rt = makeRenderer(kW, kH, traced);
    rt->addMeshes(floorAndBox());
    const Capture ct = checkLitFrame("mesh-only, RayTraced", *rt, traced);
    size_t shadowed = 0;
    for (float v : ct.visB)
    {
        shadowed += v < 0.5f ? 1 : 0;
    }
    check(shadowed > 0, "RayTraced: layer B is shadowed by the box (" + strf("%zu pixels", shadowed) + ")");
}

// Equivalence: meshes that are invisible, or visible but off screen, leave the splat-only lit image
// unchanged, bit for bit.
// The shadow focus is pinned for this comparison. With meshes present, the automatic focus unites
// the splat sphere with the mesh bounds (plan 3.3), so a mesh far off screen would stretch the
// shadow rays (8 focus radii) and the normal offset. Pinning the focus leaves the mesh outside
// every shadow ray, so the test checks the path itself.
void pinShadowFocus(Renderer & renderer)
{
    ShadowSettings shadows = renderer.shadowSettings();
    shadows.focusCenter = glm::vec3(0.0f);
    shadows.focusRadius = 1.0f;
    renderer.setShadowSettings(shadows);
}

void caseEquivalence()
{
    std::printf("== equivalence: no visible covering mesh == splat-only lit image ==\n");
    const GaussianSet splats = cloud();
    Setup setup;
    setup.shadows = ShadowMode::RayTraced;

    auto plain = makeRenderer(kW, kH, setup);
    pinShadowFocus(*plain);
    plain->setGaussians(inputOf(splats));
    plain->forward(RenderMode::Viewer);
    const std::vector<float> reference = plain->readLitImage();

    auto hidden = makeRenderer(kW, kH, setup);
    pinShadowFocus(*hidden);
    hidden->setGaussians(inputOf(splats));
    hidden->addMeshes(floorAndBox(true, true));
    for (uint32_t i = 0; i < hidden->meshInstanceCount(); ++i)
    {
        hidden->setMeshInstanceVisible(i, false);
    }
    hidden->forward(RenderMode::Viewer);
    check(hidden->readLitImage() == reference, "all meshes invisible: readLitImage bit-identical to splat-only");

    auto offscreen = makeRenderer(kW, kH, setup);
    pinShadowFocus(*offscreen);
    offscreen->setGaussians(inputOf(splats));
    offscreen->addMeshes(floorAndBox(true, true));
    for (uint32_t i = 0; i < offscreen->meshInstanceCount(); ++i)
    {
        offscreen->setMeshInstanceTransform(i, glm::translate(glm::mat4(1.0f), glm::vec3(1000.0f, 0.0f, 0.0f)));
    }
    offscreen->forward(RenderMode::Viewer);
    const std::vector<float> image = offscreen->readLitImage();
    size_t differing = 0;
    for (size_t i = 0; i < image.size(); ++i)
    {
        differing += image[i] != reference[i] ? 1 : 0;
    }
    double maxDiff = 0.0;
    size_t maxAt = 0;
    for (size_t i = 0; i < image.size(); ++i)
    {
        const double d = std::fabs(static_cast<double>(image[i]) - static_cast<double>(reference[i]));
        if (d > maxDiff)
        {
            maxDiff = d;
            maxAt = i;
        }
    }
    std::printf("  off-screen meshes: max |diff| %.3g at value %zu (pixel (%zu,%zu) channel %zu): %.9g vs %.9g\n",
                maxDiff, maxAt, (maxAt / 4) % kW, (maxAt / 4) / kW, maxAt % 4,
                static_cast<double>(image[maxAt]), static_cast<double>(reference[maxAt]));
    check(differing == 0, "visible meshes off screen: readLitImage bit-identical to splat-only (" +
                              strf("%zu of %zu values differ", differing, image.size()) + ")");

}

// Edge pixels with the behind mix: splats in front of and behind the box, MSAA 4, so layer B has
// partial coverage and layer A's behind entries mix with it.
void caseEdgesBehindMix()
{
    if (!msaaSupported(4, "edges_behind_mix"))
    {
        return;
    }
    std::printf("== edge pixels with the behind mix (MSAA 4, splats around the box) ==\n");
    const GaussianSet splats = cloud();
    Setup setup;
    setup.msaa = 4;
    auto r = makeRenderer(kW, kH, setup);
    r->setGaussians(inputOf(splats));
    r->addMeshes(floorAndBox());
    const Capture c = checkLitFrame("MSAA 4, splats + box", *r, setup);
    const size_t partial = countPartialCoverage(c);
    check(partial > 0, "MSAA 4: layer B has partial-coverage edge pixels (" + strf("%zu", partial) + ")");
    size_t behind = 0;
    for (size_t p = 0; p < c.gbuffer.metalAmbientCoverage.size(); ++p)
    {
        const float covA = c.gbuffer.metalAmbientCoverage[p].z;
        behind += (covA > 0.0f && c.layer.coverage[p] > 0.0f) ? 1 : 0;
    }
    check(behind > 0, "splats and triangles share pixels (" + strf("%zu", behind) + ")");
}

// Emission on the opaque box (layer B2) and on the transparent pane (layer A plane 4).
void caseEmission()
{
    std::printf("== emission: opaque (layer B2) and transparent (layer A plane 4) ==\n");
    Setup setup;
    setup.msaa = 1;
    auto r = makeRenderer(kW, kH, setup);
    r->setGaussians(inputOf(cloud()));
    r->addMeshes(floorAndBox(true, true));
    const Capture c = checkLitFrame("emissive box and pane", *r, setup);
    float emissiveB = 0.0f;
    for (const glm::vec4 & e : c.lit.layerB2)
    {
        emissiveB += std::fabs(e.x) + std::fabs(e.y) + std::fabs(e.z);
    }
    check(emissiveB > 0.0f, "opaque emission reaches layer B2");
    float emissiveA = 0.0f;
    for (const glm::vec4 & e : c.lit.emissionA)
    {
        emissiveA += std::fabs(e.x) + std::fabs(e.y) + std::fabs(e.z);
    }
    check(emissiveA > 0.0f, "transparent emission reaches layer A's fourth plane");
    bool alphaZero = true;
    for (const glm::vec4 & e : c.lit.emissionA)
    {
        alphaZero = alphaZero && e.w == 0.0f;
    }
    check(alphaZero, "layer A plane 4 has zero w (sum w emission, 0)");
}

// Double-sided normals: the floor seen from under it is the back face. The GPU flips the normal
// toward the camera, so every covered pixel has dot(N, V) >= 0, and the lit image matches the CPU.
void caseDoubleSided()
{
    std::printf("== double-sided normals seen from behind ==\n");
    Setup setup;
    setup.shadows = ShadowMode::None;
    setup.fromBelow = true;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(floorAndBox());
    const Capture c = checkLitFrame("floor seen from behind", *r, setup);
    const Camera camera = makeCamera(true);
    const glm::vec3 eye = glm::vec3(camera.cameraToWorld[3]);
    const glm::mat3 rotation = glm::mat3(camera.cameraToWorld);
    float worstFacing = 1.0f;
    size_t covered = 0;
    for (size_t p = 0; p < c.layer.coverage.size(); ++p)
    {
        if (c.layer.coverage[p] <= 0.0f)
        {
            continue;
        }
        ++covered;
        // The receiver of layer B: the pixel's ray at the opaque depth dO (linear view depth).
        const float u = static_cast<float>(p % kW) - camera.cx;
        const float v = camera.cy - static_cast<float>(p / kW);
        const glm::vec3 P = eye + c.layer.depth[p] * (rotation * glm::vec3(u / camera.fx, v / camera.fy, -1.0f));
        const glm::vec3 V = glm::normalize(eye - P);
        const glm::vec3 N = glm::normalize(glm::vec3(c.lit.layerB0[p]));
        worstFacing = std::min(worstFacing, glm::dot(N, V));
    }
    check(covered > 0, "the back face is covered (" + strf("%zu pixels", covered) + ")");
    check(worstFacing >= -1e-6f, "back face normals face the eye (worst dot " + strf("%.4f", worstFacing) + ")");
}

// Metallic and dielectric: the same geometry and base color, roughness 0.3, metallic 1 and 0.
void caseMetallicDielectric()
{
    std::printf("== metallic and dielectric surfaces ==\n");
    Builder b;
    const uint32_t floor = b.addMaterial(material("floor", glm::vec3(0.6f), 0.8f, 0.0f));
    const uint32_t metal = b.addMaterial(material("metal", glm::vec3(0.9f, 0.7f, 0.3f), 0.3f, 1.0f));
    const uint32_t dielectric = b.addMaterial(material("dielectric", glm::vec3(0.9f, 0.7f, 0.3f), 0.3f, 0.0f));
    std::vector<MeshVertex> v;
    std::vector<uint32_t> idx;
    quadHorizontal(kFloorY, kFloorHalf, v, idx);
    b.addMesh(v, idx, floor, glm::mat4(1.0f));
    for (int side = 0; side < 2; ++side)
    {
        v.clear();
        idx.clear();
        cubeGeometry(kBoxHalf * 0.6f, v, idx);
        const float x = side == 0 ? -0.5f : 0.5f;
        b.addMesh(v, idx, side == 0 ? metal : dielectric, glm::translate(glm::mat4(1.0f), glm::vec3(x, 0.0f, 0.0f)));
    }
    Setup setup;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(b.scene);
    const Capture c = checkLitFrame("metallic (left) and dielectric (right)", *r, setup);
    // Layer B1 holds the metallic factor per pixel: 1 on the metal, 0 on the dielectric.
    size_t metalPixels = 0;
    size_t dielectricPixels = 0;
    size_t other = 0;
    for (size_t p = 0; p < c.lit.layerB1.size(); ++p)
    {
        if (c.layer.coverage[p] <= 0.0f)
        {
            continue;
        }
        const float m = c.lit.layerB1[p].w;
        metalPixels += m == 1.0f ? 1 : 0;
        dielectricPixels += m == 0.0f ? 1 : 0;
        other += (m != 1.0f && m != 0.0f) ? 1 : 0;
    }
    check(metalPixels > 0 && dielectricPixels > 0,
          "layer B1 metallic: " + strf("%zu pixels at 1 (metal), %zu at 0 (dielectric)", metalPixels, dielectricPixels));
    check(other == 0, "layer B1 metallic: no other value (" + strf("%zu", other) + ")");
}

// Textured base: a uniform 2x2 texture on a quad. Layer B1 holds the decoded base color, which is
// the texel's linear value (4e-3 covers the hardware sRGB decode and the bilinear weights).
void caseTexturedBase()
{
    std::printf("== textured base color ==\n");
    Builder b;
    const uint8_t texel[3] = {204, 77, 26}; // (0.8, 0.3, 0.1) sRGB
    MeshTexture texture;
    texture.width = 2;
    texture.height = 2;
    texture.rgba8 = {texel[0], texel[1], texel[2], 255, texel[0], texel[1], texel[2], 255,
                     texel[0], texel[1], texel[2], 255, texel[0], texel[1], texel[2], 255};
    b.scene.textures.push_back(texture);
    Material textured = material("textured", glm::vec3(1.0f), 0.5f, 0.0f);
    textured.baseColorTexture.texture = 0;
    const uint32_t tm = b.addMaterial(textured);
    std::vector<MeshVertex> v;
    std::vector<uint32_t> idx;
    quadHorizontal(kFloorY, kFloorHalf, v, idx);
    b.addMesh(v, idx, tm, glm::mat4(1.0f));
    Setup setup;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(b.scene);
    const Capture c = checkLitFrame("uniform texture on the floor", *r, setup);
    const glm::vec3 expected(srgbToLinear(texel[0] / 255.0), srgbToLinear(texel[1] / 255.0),
                             srgbToLinear(texel[2] / 255.0));
    double worst = 0.0;
    size_t covered = 0;
    for (size_t p = 0; p < c.layer.coverage.size(); ++p)
    {
        if (c.layer.coverage[p] < 1.0f)
        {
            continue;
        }
        ++covered;
        for (int ch = 0; ch < 3; ++ch)
        {
            worst = std::max(worst, std::fabs(static_cast<double>(c.lit.layerB1[p][ch]) - expected[ch]));
        }
    }
    check(covered > 0 && worst <= 4e-3, "layer B1 base == the texel's linear value (" +
                                            strf("%zu pixels, worst %.3g, bound 4e-3", covered, worst) + ")");
}

// Stable and TileRayDepth lit frames: the lighting follows the planes, whatever the order.
void caseSortModes()
{
    std::printf("== lit with Stable and TileRayDepth ==\n");
    const GaussianSet splats = cloud();
    for (SortMode mode : {SortMode::Stable, SortMode::TileRayDepth})
    {
        Setup setup;
        setup.sort = mode;
        auto r = makeRenderer(kW, kH, setup);
        r->setGaussians(inputOf(splats));
        r->addMeshes(floorAndBox(false, true));
        checkLitFrame(strf("%s, splats + box + pane", mode == SortMode::Stable ? "Stable" : "TileRayDepth"), *r,
                      setup);
    }
}

// The lighting gate: PixelWindow, Hybrid and Stochastic are refused with the lighting on.
void caseLightingGate()
{
    std::printf("== lighting sort-mode gate ==\n");
    for (SortMode mode : {SortMode::PixelWindow, SortMode::Hybrid, SortMode::Stochastic})
    {
        Setup setup;
        auto r = makeRenderer(kW, kH, setup);
        r->addMeshes(floorAndBox());
        SortSettings sort = r->sortSettings();
        sort.mode = mode;
        r->setSortSettings(sort);
        const std::string message = thrownBy([&] { r->forward(RenderMode::Viewer); });
        check(!message.empty(), std::string("lit ") + sortModeName(mode) + " frame refuses (" + message + ")");
    }
}

// Lit + WeightedOIT + BLEND: a named refusal. Without BLEND the lit frame runs.
void caseOitRefusal()
{
    std::printf("== lit + WeightedOIT + BLEND refusal ==\n");
    Setup setup;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(floorAndBox(false, true));
    MeshRenderSettings mesh = r->meshRenderSettings();
    mesh.transparencyMode = MeshTransparencyMode::WeightedOIT;
    r->setMeshRenderSettings(mesh);
    const std::string message = thrownBy([&] { r->forward(RenderMode::Viewer); });
    check(contains(message, "unlit only"), "lit + WeightedOIT + BLEND names the refusal (" + message + ")");

    auto opaque = makeRenderer(kW, kH, setup);
    opaque->addMeshes(floorAndBox(false, false));
    MeshRenderSettings oitOpaque = opaque->meshRenderSettings();
    oitOpaque.transparencyMode = MeshTransparencyMode::WeightedOIT;
    opaque->setMeshRenderSettings(oitOpaque);
    const std::string none = thrownBy([&] { opaque->forward(RenderMode::Viewer); });
    check(none.empty(), "lit + WeightedOIT without BLEND runs");
}

// Differentiable + lit: refused, naming the reason.
void caseDifferentiableRefusal()
{
    std::printf("== Differentiable + lit refusal ==\n");
    Setup setup;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(floorAndBox());
    const std::string message = thrownBy([&] { r->forward(RenderMode::Differentiable); });
    check(contains(message, "Differentiable"), "lit meshes refuse Differentiable (" + message + ")");
}

// Alpha and coverage: the lit alpha is covA + Tf * covB, from the GPU's own planes.
void caseAlphaCoverage()
{
    if (!msaaSupported(4, "alpha_coverage"))
    {
        return;
    }
    std::printf("== alpha and coverage consistency ==\n");
    const GaussianSet splats = cloud();
    Setup setup;
    setup.msaa = 4;
    auto r = makeRenderer(kW, kH, setup);
    r->setGaussians(inputOf(splats));
    r->addMeshes(floorAndBox(false, true));
    const Capture c = capture(*r, setup, true);
    double worst = 0.0;
    for (size_t p = 0; p < c.layer.coverage.size(); ++p)
    {
        const double covA = c.gbuffer.metalAmbientCoverage[p].z;
        const double expected = covA + static_cast<double>(c.lit.transmittance[p]) * c.layer.coverage[p];
        worst = std::max(worst, std::fabs(static_cast<double>(c.image[4 * p + 3]) - expected));
    }
    check(worst <= 1e-4, "alpha == covA + Tf * coverage (worst " + strf("%.3g", worst) + ", bound 1e-4)");
}

// Resize between frames: the lit mesh frame follows the new size and still matches the CPU.
void caseResize()
{
    if (!msaaSupported(4, "resize"))
    {
        return;
    }
    std::printf("== resize between lit mesh frames ==\n");
    const GaussianSet splats = cloud();
    Setup setup;
    setup.msaa = 4;
    auto r = makeRenderer(kW, kH, setup);
    r->setGaussians(inputOf(splats));
    r->addMeshes(floorAndBox(false, true));
    checkLitFrame("before resize", *r, setup);
    r->setImageSize(64, 48);
    r->setCamera(cameraFor(64, 48, false));
    checkLitFrame("after resize to 64x48", *r, setup);
}

// External: the same visibility buffer is applied to both layers. Renderer B takes A's visibility
// as its External source; its layer A and layer B visibilities must then equal the source.
void caseExternal()
{
    std::printf("== External visibility applied to both layers ==\n");
    const GaussianSet splats = cloud();
    Setup setup;
    auto source = makeRenderer(kW, kH, setup);
    source->setGaussians(inputOf(splats));
    source->addMeshes(floorAndBox(false, true));
    const Capture a = capture(*source, setup, true);

    Setup external = setup;
    external.shadows = ShadowMode::External;
    auto r = makeRenderer(kW, kH, external, source.get());
    r->setGaussians(inputOf(splats));
    r->addMeshes(floorAndBox(false, true));
    r->setExternalVisibility(source->visibilityView());
    const Capture b = checkLitFrame("External (source = RayTraced of the same scene)", *r, external);
    const size_t n = static_cast<size_t>(b.width) * b.height;
    bool layerAEqual = std::equal(b.visA.begin(), b.visA.begin() + static_cast<std::ptrdiff_t>(n),
                                  a.visA.begin());
    bool layerBEqual = b.visB.size() == a.visA.size() && std::equal(b.visB.begin(), b.visB.begin() + static_cast<std::ptrdiff_t>(n),
                                                                  a.visA.begin());
    check(layerAEqual, "External: layer A visibility == the source, bit for bit");
    check(layerBEqual, "External: layer B visibility == the source, bit for bit");
    r->setExternalVisibility(BufferView{});
}

} // namespace

// Mesh-only lit frame with a BLEND pane and no splats (no splat stop, Tf = 1).
void caseMeshOnlyBlend()
{
    std::printf("== mesh-only lit frame with a BLEND pane ==\n");
    Setup setup;
    auto r = makeRenderer(kW, kH, setup);
    r->addMeshes(floorAndBox(false, true));
    const Capture c = checkLitFrame("mesh-only, BLEND pane, RayTraced", *r, setup);
    check(c.image.size() == static_cast<size_t>(kW) * kH * 4, "mesh-only BLEND frame returns an image");
}

int main()
{
    try
    {
        caseMeshOnlyBlend();
        caseLayerBOnly();
        caseEquivalence();
        caseEdgesBehindMix();
        caseEmission();
        caseDoubleSided();
        caseMetallicDielectric();
        caseTexturedBase();
        caseSortModes();
        caseLightingGate();
        caseOitRefusal();
        caseDifferentiableRefusal();
        caseAlphaCoverage();
        caseResize();
        caseExternal();
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] threw: %s\n", e.what());
        ++g_failures;
    }
    std::printf("mesh_lit_test: %d checks, %d failures, %d cases skipped (no depth MAX resolve)\n", g_checks,
                g_failures, g_skips);
    return g_failures == 0 ? 0 : 1;
}
