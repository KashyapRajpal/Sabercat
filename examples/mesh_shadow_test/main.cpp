// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of the triangle shadows (plan 8.9 P7, plan 3.3): shadow_rt_mesh against the brute-force
// CPU visibility of examples/common/cpu_ray_mesh.h, for layer A (splat receivers) and layer B
// (triangle receivers).
//
// Acceptance: a ray-traced value must lie within 1e-4 (absolute) of the CPU value, and where the
// CPU reports a near-tie (a ray at a triangle edge, a ray end, a MASK cutoff, or a Gaussian boundary)
// the GPU value must lie in the CPU's [lo, hi] interval (with 1e-6 of float slack). PCSS with
// triangle blockers is compared with RT (mean |diff| <= 0.08, the existing PCSS bound). The other
// cases are GPU-internal properties: a repeated traced frame is bit-equal, progressive accumulation
// equals the full grid bit for bit, the frame cache is reused only while the mesh state is unchanged,
// BakedSH is unaffected by the meshes, External is copied to both layers.
//
// Shadow settings for the RT checks: one ray per receiver (raySamplesPerAxis 1, no area lights), the
// normal offset is ShadowSettings::normalOffset * focusRadius = 1e-3 (focusRadius 1), so the GPU
// offset equals the CPU model's max(meshShadowBias * d, normalOffset). The meshes use nearest
// sampling, so the textured MASK alpha has no bilinear seam to model.
//
// Timings (Release only, printed): the 1M-triangle BLAS build and the TLAS rebuild, measured as the
// wall clock of a forward() after the change minus a steady forward(). The BLAS number fails the
// test only above 15 ms (plan 9.2 target 10 ms), and not on a CPU (software) device or in an
// AddressSanitizer build, where the bound is skipped and the build still runs. The TLAS number is
// printed and never fails.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/camera.h"
#include "sabercat/lighting.h"
#include "sabercat/material.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"
#include "sabercat/sort_settings.h"

#include "../common/cpu_ray_mesh.h"
#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

// Odd in both axes, so tiles cross the image edges.
constexpr uint32_t kW = 97;
constexpr uint32_t kH = 61;
constexpr uint32_t kShDegree = 3;
constexpr uint32_t kSplatCount = 160;
constexpr double kAbs = 1e-4;     // per value, exact receivers
constexpr double kSlack = 1e-6;   // float slack on a near-tie interval
constexpr double kPcssBound = 0.08;
constexpr double kBlasTargetMs = 10.0;
constexpr double kBlasFailMs = 15.0;

// Sanitizer builds (GCC and Clang with -fsanitize=address, and MSVC /fsanitize=address) run the
// build several times slower, so the BLAS timing bound does not apply to them.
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

constexpr float kFloorY = -0.5f;
constexpr float kFloorHalf = 4.0f;
constexpr float kBoxHalf = 0.25f;
constexpr float kPaneY = 0.45f;
constexpr float kPaneHalf = 0.8f;
constexpr float kNormalOffset = 1e-3f;

const glm::vec3 kSunTravel = glm::normalize(glm::vec3(-0.3f, -1.0f, -0.4f));

int g_failures = 0;
int g_checks = 0;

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

// ---- Camera and light ----

Camera makeCamera()
{
    Camera camera;
    camera.width = kW;
    camera.height = kH;
    camera.fx = camera.fy = 0.5f * static_cast<float>(kW);
    camera.cx = 0.5f * static_cast<float>(kW);
    camera.cy = 0.5f * static_cast<float>(kH);
    const glm::mat4 worldToCamera = glm::lookAt(glm::vec3(0.0f, 4.0f, 1.2f), glm::vec3(0.0f),
                                                glm::vec3(0.0f, 1.0f, 0.0f));
    camera.cameraToWorld = glm::inverse(worldToCamera);
    return camera;
}

Light sunLight()
{
    Light sun;
    sun.type = LightType::Directional;
    sun.direction = kSunTravel;
    sun.color = glm::vec3(1.0f);
    sun.intensity = 2.0f;
    sun.castsShadows = 1;
    return sun;
}

Light pointLight()
{
    Light light;
    light.type = LightType::Point;
    light.position = glm::vec3(0.6f, 3.0f, 0.3f);
    light.color = glm::vec3(1.0f);
    light.intensity = 2.0f;
    light.castsShadows = 1;
    return light;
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

Material material(const char * name, glm::vec3 rgb, float roughness)
{
    Material m;
    m.name = name;
    m.baseColorFactor = glm::vec4(rgb, 1.0f);
    m.roughnessFactor = roughness;
    m.doubleSided = 1;
    return m;
}

// The blocker above the floor: none, an opaque box, a BLEND pane (alpha 0.5), a MASK quad with
// factor alpha 0.7 (passes the cutoff, blocks) or 0.3 (discarded), or a MASK quad whose texture is
// opaque on the left half and transparent on the right.
enum class Blocker
{
    None,
    Box,
    Pane,
    MaskFactor07,
    MaskFactor03,
    MaskTextured,
};

struct SceneSpec
{
    Blocker blocker = Blocker::None;
    bool floor = true;
    float boxX = 0.0f; // the box's x offset (TLAS transform checks)
};

// The floor is material 0, the blocker is material 1 (with its texture when textured).
MeshScene makeScene(const SceneSpec & spec)
{
    Builder b;
    if (spec.floor)
    {
        const uint32_t floor = b.addMaterial(material("floor", glm::vec3(0.6f), 0.8f));
        std::vector<MeshVertex> v;
        std::vector<uint32_t> idx;
        quadHorizontal(kFloorY, kFloorHalf, v, idx);
        b.addMesh(v, idx, floor, glm::mat4(1.0f));
    }
    if (spec.blocker == Blocker::Box)
    {
        const uint32_t box = b.addMaterial(material("box", glm::vec3(1.0f, 0.6f, 0.3f), 0.4f));
        std::vector<MeshVertex> v;
        std::vector<uint32_t> idx;
        cubeGeometry(kBoxHalf, v, idx);
        b.addMesh(v, idx, box, glm::translate(glm::mat4(1.0f), glm::vec3(spec.boxX, 0.0f, 0.0f)));
    }
    if (spec.blocker != Blocker::None && spec.blocker != Blocker::Box)
    {
        Material m = material("blocker", glm::vec3(0.9f), 0.5f);
        switch (spec.blocker)
        {
        case Blocker::Pane:
            m.baseColorFactor.a = 0.5f;
            m.alphaMode = AlphaMode::Blend;
            break;
        case Blocker::MaskFactor07:
            m.baseColorFactor.a = 0.7f;
            m.alphaMode = AlphaMode::Mask;
            m.alphaCutoff = 0.5f;
            break;
        case Blocker::MaskFactor03:
            m.baseColorFactor.a = 0.3f;
            m.alphaMode = AlphaMode::Mask;
            m.alphaCutoff = 0.5f;
            break;
        case Blocker::MaskTextured:
        {
            m.alphaMode = AlphaMode::Mask;
            m.alphaCutoff = 0.5f;
            // Nearest sampling (magFilter 0): the texel alpha is exact, with no bilinear seam.
            MeshSampler nearest{};
            nearest.magFilter = 0;
            nearest.minFilter = 0;
            nearest.mipmap = 0;
            b.scene.samplers.push_back(nearest);
            MeshTexture texture;
            texture.width = 2;
            texture.height = 1;
            texture.sampler = 0;
            texture.rgba8 = {255, 255, 255, 255, 255, 255, 255, 0};
            b.scene.textures.push_back(texture);
            m.baseColorTexture.texture = 0;
            break;
        }
        default:
            break;
        }
        const uint32_t blocker = b.addMaterial(m);
        std::vector<MeshVertex> v;
        std::vector<uint32_t> idx;
        quadHorizontal(kPaneY, kPaneHalf, v, idx);
        b.addMesh(v, idx, blocker, glm::mat4(1.0f));
    }
    return b.scene;
}

// ---- Splats ----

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

// A seeded cloud over and around the floor, so its splats are both receivers (layer A) and
// occluders for each other. The count and seed differ for the BLAS rebuild case.
GaussianSet cloud(uint32_t count, uint32_t seed)
{
    GaussianSet set;
    Xorshift32 rng(seed);
    for (uint32_t i = 0; i < count; ++i)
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

std::vector<cpu::CpuGaussianRay> gaussiansOf(const GaussianSet & set)
{
    std::vector<cpu::CpuGaussianRay> out;
    out.reserve(set.count());
    for (uint32_t i = 0; i < set.count(); ++i)
    {
        const float * q = &set.rotations[4 * i];
        const float * s = &set.scales[4 * i];
        const float * m = &set.means[4 * i];
        out.push_back(cpu::cpuGaussianRay(glm::vec4(q[0], q[1], q[2], q[3]), glm::vec3(s[0], s[1], s[2]),
                                          glm::vec3(m[0], m[1], m[2]), set.opacities[i]));
    }
    return out;
}

// ---- Renderer ----

struct Setup
{
    ShadowMode mode = ShadowMode::RayTraced;
    Light light = sunLight();
    bool progressive = false;
    uint32_t raySamples = 1;
    bool cache = true;
};

// A renderer of its own device, or, with borrowFrom, on borrowFrom's device (External reads that
// renderer's visibility buffer, which only exists on the same device).
std::unique_ptr<Renderer> makeRenderer(const Setup & setup, const Renderer * borrowFrom = nullptr)
{
    auto renderer = std::make_unique<Renderer>(kW, kH, DepthLayout::None);
    if (borrowFrom != nullptr)
    {
        renderer->initializeBorrowed(borrowFrom->vulkanContext(), borrowFrom->enabledDeviceFeatures(),
                                     testShaderDir());
    }
    else if (!renderer->initialize({}, true, testShaderDir()))
    {
        throw std::runtime_error("Renderer::initialize failed (a Vulkan 1.4 device is required)");
    }
    renderer->setCamera(makeCamera());
    renderer->setLights({setup.light});
    renderer->setEnvironment(EnvironmentLight::sky(glm::vec3(0.5f, 0.6f, 0.8f), glm::vec3(0.4f),
                                                   glm::vec3(0.15f), glm::vec3(0.0f, 1.0f, 0.0f)));
    ShadowSettings shadows = renderer->shadowSettings();
    shadows.mode = setup.mode;
    shadows.focusCenter = glm::vec3(0.0f);
    shadows.focusRadius = 1.0f;
    shadows.normalOffset = kNormalOffset;
    shadows.raySamplesPerAxis = setup.raySamples;
    shadows.sunAngularRadius = 0.0f;
    shadows.pointLightRadius = 0.0f;
    shadows.progressiveSamplesPerFrame = setup.progressive ? 1 : 0;
    shadows.cacheAcrossFrames = setup.cache ? 1 : 0;
    renderer->setShadowSettings(shadows);
    LightingSettings lighting = renderer->lightingSettings();
    lighting.output = LightingOutput::Lit;
    lighting.background = glm::vec3(0.0f);
    lighting.exposure = 1.0f;
    renderer->setLightingSettings(lighting);
    renderer->setLightingEnabled(true);
    return renderer;
}

// What one lit frame exposes. Layer B's visibility is empty for ShadowMode::None.
struct Frame
{
    std::vector<float> visA;
    std::vector<float> visB;
    MeshFrameStats stats{};
    ShadowFrameStats shadow{};
    Renderer::GBufferData gbuffer;
    std::vector<float> depthB; // dO, linear depth, for layer B receivers
    std::vector<float> coverageB;
    std::vector<glm::vec4> normalB; // layer B's normal (B0.xyz), for layer B receivers
};

Frame runFrame(Renderer & renderer, bool hasMeshes)
{
    renderer.forward(RenderMode::Viewer);
    Frame f;
    f.visA = renderer.readVisibility();
    if (hasMeshes)
    {
        f.visB = renderer.readVisibilityLayerB();
        f.stats = renderer.meshFrameStats();
        const MeshLayerReadback layer = renderer.readMeshLayer();
        f.depthB = layer.depth;
        f.coverageB = layer.coverage;
        const LitMeshLayerReadback lit = renderer.readLitMeshLayer();
        f.normalB = lit.layerB0;
    }
    f.gbuffer = renderer.readGBuffer();
    f.shadow = renderer.shadowFrameStats();
    return f;
}

// ---- The CPU model of a receiver ----

// The pixel's ray at linear depth d, the lit CPU port's reconstruction.
glm::dvec3 pixelPoint(const Camera & camera, size_t p, double depth)
{
    const glm::dmat3 rotation(camera.cameraToWorld);
    const double u = static_cast<double>(p % kW) - camera.cx;
    const double v = static_cast<double>(camera.cy) - static_cast<double>(p / kW);
    const glm::dvec3 eye(camera.cameraToWorld[3]);
    return eye + depth * (rotation * glm::dvec3(u / camera.fx, v / camera.fy, -1.0));
}

// The shadow query of one receiver of one layer. Layer B receivers are the resolved opaque layer
// (dO, normal B0); layer A receivers are the splat planes (depth and normal of the planes).
bool layerBReceiver(const Frame & f, size_t p)
{
    return !f.coverageB.empty() && f.coverageB[p] > 0.0f;
}

bool layerAReceiver(const Frame & f, size_t p)
{
    return f.gbuffer.metalAmbientCoverage[p].z > 1e-6f;
}

cpu::ShadowRayQuery queryFor(const Camera & camera, const Setup & setup, const Frame & f, size_t p, bool layerB,
                             const glm::vec3 & gpuNormal)
{
    cpu::ShadowRayQuery q;
    const double depth = layerB ? static_cast<double>(f.depthB[p])
                                : static_cast<double>(f.gbuffer.normalDepth[p].w)
                                      / static_cast<double>(f.gbuffer.metalAmbientCoverage[p].z);
    q.receiver = pixelPoint(camera, p, depth);
    q.normal = glm::normalize(glm::dvec3(gpuNormal));
    q.viewDepth = depth;
    if (setup.light.type == LightType::Directional)
    {
        q.toLight = glm::normalize(-glm::dvec3(setup.light.direction));
        q.lightDistance = std::numeric_limits<double>::infinity();
    }
    else
    {
        const glm::dvec3 to = glm::dvec3(setup.light.position) - q.receiver;
        q.lightDistance = glm::length(to);
        q.toLight = to / q.lightDistance;
        q.pointLight = true;
        q.lightPosition = glm::dvec3(setup.light.position);
    }
    q.meshShadowBias = 1e-4;
    q.normalOffset = static_cast<double>(kNormalOffset);
    return q;
}

struct RtStats
{
    size_t receivers = 0;
    size_t nearTie = 0;
    size_t mismatches = 0;
    double worst = 0.0;
    size_t worstPixel = 0;
    double worstGpu = 0.0;
    double worstCpu = 0.0;
    size_t shadowed = 0; // CPU lo < 1
};

// Compares a layer of GPU visibility with the CPU brute force over that layer's receivers.
RtStats compareRt(const std::vector<float> & gpu, const Frame & f, const Camera & camera, const Setup & setup,
                  const cpu::CpuShadowScene & scene, bool layerB)
{
    RtStats out;
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p)
    {
        const bool receiver = layerB ? layerBReceiver(f, p) : layerAReceiver(f, p);
        if (!receiver)
        {
            continue;
        }
        // Layer B's receiver normal is the GPU's B0 normal; layer A's is its plane normal.
        const cpu::ShadowRayQuery q =
            layerB ? queryFor(camera, setup, f, p, true, glm::vec3(f.normalB[p]))
                   : queryFor(camera, setup, f, p, false, glm::vec3(f.gbuffer.normalDepth[p]));
        ++out.receivers;
        const cpu::ShadowInterval iv = cpu::cpuShadowVisibility(scene, q);
        out.nearTie += iv.nearTie ? 1 : 0;
        out.shadowed += iv.lo < 1.0 ? 1 : 0;
        const double v = gpu[p];
        const bool ok = iv.nearTie ? (v >= iv.lo - kSlack && v <= iv.hi + kSlack) : std::fabs(v - iv.lo) <= kAbs;
        if (!ok)
        {
            ++out.mismatches;
        }
        const double err = iv.nearTie ? std::max(0.0, std::max(iv.lo - v, v - iv.hi)) : std::fabs(v - iv.lo);
        if (err > out.worst)
        {
            out.worst = err;
            out.worstPixel = p;
            out.worstGpu = v;
            out.worstCpu = iv.lo;
        }
    }
    return out;
}

void printRt(const char * label, const RtStats & s)
{
    std::printf("  %s: %zu receivers, %zu shadowed, %zu near-tie, %zu mismatches, worst %.3g at pixel (%u,%u) "
                "GPU %.7g CPU %.7g\n",
                label, s.receivers, s.shadowed, s.nearTie, s.mismatches, s.worst,
                static_cast<unsigned>(s.worstPixel % kW), static_cast<unsigned>(s.worstPixel / kW), s.worstGpu,
                s.worstCpu);
}

// ---- Cases ----

// The CPU scene of a mesh scene plus the splat cloud, with the mesh transforms as they are now.
cpu::CpuShadowScene cpuSceneOf(const MeshScene & scene, const GaussianSet * splats)
{
    return cpu::buildCpuShadowScene(scene, splats != nullptr ? gaussiansOf(*splats)
                                                             : std::vector<cpu::CpuGaussianRay>{});
}

// The RT contract on both layers: the box shadows the floor (layer B), the box and the cloud shadow
// the splats (layer A). Sun and point light.
void caseRtBoxBothLayers(const char * label, const Setup & setup)
{
    std::printf("== RT: opaque box, layer B on the floor and layer A on the splats (%s) ==\n", label);
    const GaussianSet splats = cloud(kSplatCount, 0x5EEDu);
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    auto r = makeRenderer(setup);
    r->setGaussians(inputOf(splats));
    r->addMeshes(scene);
    const Frame f = runFrame(*r, true);
    const Camera camera = makeCamera();
    const cpu::CpuShadowScene cpuScene = cpuSceneOf(scene, &splats);
    const RtStats b = compareRt(f.visB, f, camera, setup, cpuScene, true);
    const RtStats a = compareRt(f.visA, f, camera, setup, cpuScene, false);
    printRt("layer B (triangle receivers)", b);
    printRt("layer A (splat receivers)", a);
    check(b.shadowed > 0, std::string("RT ") + label + ": the box shadows the floor (layer B)");
    check(b.mismatches == 0, std::string("RT ") + label + ": layer B agrees with the brute force within 1e-4");
    check(a.mismatches == 0, std::string("RT ") + label + ": layer A agrees with the brute force within 1e-4");
}

// Blockers without splats: BLEND pane V = 0.5, MASK factor alpha 0.7 and 0.3, and the textured MASK.
void caseBlockers()
{
    std::printf("== RT: BLEND pane, MASK factor and textured MASK on the floor ==\n");
    struct Case
    {
        const char * name;
        Blocker blocker;
    };
    const Case cases[] = {{"BLEND pane alpha 0.5", Blocker::Pane},
                          {"MASK factor alpha 0.7 (blocks)", Blocker::MaskFactor07},
                          {"MASK factor alpha 0.3 (discarded)", Blocker::MaskFactor03},
                          {"MASK textured (left opaque, right transparent)", Blocker::MaskTextured}};
    for (const Case & c : cases)
    {
        SceneSpec spec;
        spec.blocker = c.blocker;
        const MeshScene scene = makeScene(spec);
        Setup setup;
        auto r = makeRenderer(setup);
        r->addMeshes(scene);
        const Frame f = runFrame(*r, true);
        const RtStats s = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
        printRt(c.name, s);
        check(s.mismatches == 0, std::string(c.name) + ": layer B agrees with the brute force within 1e-4");
        if (c.blocker == Blocker::Pane)
        {
            size_t half = 0;
            size_t exact = 0;
            const cpu::CpuShadowScene cpuScene = cpuSceneOf(scene, nullptr);
            for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p)
            {
                if (!layerBReceiver(f, p))
                {
                    continue;
                }
                const cpu::ShadowInterval iv = cpu::cpuShadowVisibility(
                    cpuScene, queryFor(makeCamera(), setup, f, p, true, glm::vec3(f.normalB[p])));
                if (std::fabs(iv.lo - 0.5) < 1e-9)
                {
                    ++half;
                    exact += std::fabs(f.visB[p] - 0.5f) <= kAbs ? 1 : 0;
                }
            }
            check(half > 0 && exact == half,
                  strf("BLEND pane: V = 0.5 within 1e-4 under the pane (%zu of %zu)", exact, half));
        }
        if (c.blocker == Blocker::MaskTextured || c.blocker == Blocker::MaskFactor07 || c.blocker == Blocker::MaskFactor03)
        {
            const uint32_t expected = c.blocker == Blocker::MaskTextured ? 1u : 0u;
            check(f.stats.texturedShadowAlpha == expected,
                  std::string(c.name) + ": MeshFrameStats::texturedShadowAlpha == " + std::to_string(expected));
        }
    }
}

// PCSS with triangle blockers against RT: the mean absolute difference over the floor.
void casePcss()
{
    std::printf("== PCSS with triangle blockers vs RT ==\n");
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    Setup rt;
    auto rtRenderer = makeRenderer(rt);
    rtRenderer->addMeshes(scene);
    const Frame a = runFrame(*rtRenderer, true);
    Setup pcss;
    pcss.mode = ShadowMode::PCSS;
    auto pcssRenderer = makeRenderer(pcss);
    pcssRenderer->addMeshes(scene);
    const Frame b = runFrame(*pcssRenderer, true);
    double sum = 0.0;
    size_t n = 0;
    size_t shadowedPcss = 0;
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p)
    {
        if (!layerBReceiver(a, p))
        {
            continue;
        }
        sum += std::fabs(static_cast<double>(a.visB[p]) - static_cast<double>(b.visB[p]));
        shadowedPcss += b.visB[p] < 0.5f ? 1 : 0;
        ++n;
    }
    const double mean = n > 0 ? sum / static_cast<double>(n) : 1.0;
    std::printf("  floor receivers %zu, PCSS shadowed %zu, mean |PCSS - RT| %.5f\n", n, shadowedPcss, mean);
    check(shadowedPcss > 0, "PCSS: the triangle box shadows the floor");
    check(mean <= kPcssBound, strf("PCSS vs RT mean |diff| %.5f <= %.2f", mean, kPcssBound));
}

// Point light: the exact emitter, layer B against the brute force.
void casePointLight()
{
    std::printf("== RT: point light over the box ==\n");
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    Setup setup;
    setup.light = pointLight();
    auto r = makeRenderer(setup);
    r->addMeshes(scene);
    const Frame f = runFrame(*r, true);
    const RtStats s = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
    printRt("point light, layer B", s);
    check(s.shadowed > 0 && s.mismatches == 0, "point light: the box shadows the floor, layer B within 1e-4");
}

// The TLAS after a transform change: the moved box, the brute force on the moved box, and no frame
// cache reuse. Then the frame cache is reused while the mesh state is unchanged.
void caseTransformAndCache()
{
    std::printf("== TLAS rebuilt after a transform change; frame cache reuse ==\n");
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    MeshScene scene = makeScene(spec);
    Setup setup;
    auto r = makeRenderer(setup);
    r->addMeshes(scene);
    const Frame first = runFrame(*r, true);
    const Frame again = runFrame(*r, true);
    check(again.shadow.reusedFrame == 1 && again.visB == first.visB && again.visA == first.visA,
          "unchanged mesh state: the frame is reused and bit-equal");

    r->setMeshInstanceTransform(1, glm::translate(glm::mat4(1.0f), glm::vec3(0.6f, 0.0f, 0.0f)));
    const Frame moved = runFrame(*r, true);
    check(moved.shadow.reusedFrame == 0, "transform change invalidates the frame cache");
    scene.instances[1].objectToWorld = glm::translate(glm::mat4(1.0f), glm::vec3(0.6f, 0.0f, 0.0f));
    const RtStats s = compareRt(moved.visB, moved, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
    printRt("moved box, layer B", s);
    check(s.shadowed > 0 && s.mismatches == 0, "moved box: the TLAS follows the transform, layer B within 1e-4");
    r->setMeshInstanceVisible(1, false);
    const Frame hidden = runFrame(*r, true);
    bool anyShadow = false;
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p)
    {
        anyShadow = anyShadow || (layerBReceiver(hidden, p) && hidden.visB[p] < 1.0f);
    }
    check(!anyShadow, "hidden box: no shadow remains (the instance left the TLAS)");
}

// The box pose of the rotation cases: a 37 degree rotation about an arbitrary axis, then a
// translation. The box stays above the floor: its half diagonal (0.43) is less than the 0.5 gap.
glm::mat4 rotatedPose()
{
    const glm::mat4 rotation =
        glm::rotate(glm::mat4(1.0f), glm::radians(37.0f), glm::normalize(glm::vec3(1.0f, 2.0f, 3.0f)));
    return glm::translate(glm::mat4(1.0f), glm::vec3(0.35f, 0.0f, -0.2f)) * rotation;
}

// A rotated box instance (U-L1.1): the TLAS follows the rotation, and layer B matches the brute
// force on the same transformed geometry within 1e-4.
void caseRotatedBox()
{
    std::printf("== TLAS after a rotated box (37 degrees, arbitrary axis) ==\n");
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    MeshScene scene = makeScene(spec);
    Setup setup;
    auto r = makeRenderer(setup);
    r->addMeshes(scene);
    runFrame(*r, true);

    const glm::mat4 pose = rotatedPose();
    r->setMeshInstanceTransform(1, pose);
    const Frame f = runFrame(*r, true);
    check(f.shadow.reusedFrame == 0, "rotated box: the transform change invalidates the frame cache");
    scene.instances[1].objectToWorld = pose;
    const RtStats s = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
    printRt("rotated box, layer B", s);
    check(s.shadowed > 0 && s.mismatches == 0, "rotated box: layer B agrees with the brute force within 1e-4");
}

// Three transform calls with no forward in between, then one forward (U-L1.2): the frame traces the
// last transform, not the earlier ones.
void caseMultiCall()
{
    std::printf("== three transform calls, then one forward ==\n");
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    MeshScene scene = makeScene(spec);
    Setup setup;
    auto r = makeRenderer(setup);
    r->addMeshes(scene);
    runFrame(*r, true);

    const glm::mat4 first = glm::translate(glm::mat4(1.0f), glm::vec3(-0.7f, 0.0f, 0.0f));
    const glm::mat4 second =
        glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, 0.6f))
        * glm::rotate(glm::mat4(1.0f), glm::radians(-25.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 last = rotatedPose();
    r->setMeshInstanceTransform(1, first);
    r->setMeshInstanceTransform(1, second);
    r->setMeshInstanceTransform(1, last);
    const Frame f = runFrame(*r, true);
    check(f.shadow.reusedFrame == 0, "three transform calls: the frame is traced, not reused");

    scene.instances[1].objectToWorld = last;
    const RtStats s = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
    printRt("last transform, layer B", s);
    check(s.shadowed > 0 && s.mismatches == 0,
          "three transform calls, one forward: layer B agrees with the last transform within 1e-4");

    scene.instances[1].objectToWorld = first;
    const RtStats stale = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, nullptr), true);
    printRt("first transform as reference, layer B", stale);
    check(stale.mismatches > 0,
          "three transform calls: the first transform's reference differs from the traced frame");
}

// A Gaussian BLAS rebuild: the cloud is replaced by one of a different size. The shadow of the
// triangles and of the new splats follows the new scene.
void caseGaussianRebuild()
{
    std::printf("== TLAS rebuilt after a Gaussian BLAS rebuild ==\n");
    const GaussianSet first = cloud(kSplatCount, 0x5EEDu);
    const GaussianSet second = cloud(kSplatCount / 2, 0xBEEFu);
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    Setup setup;
    auto r = makeRenderer(setup);
    r->setGaussians(inputOf(first));
    r->addMeshes(scene);
    runFrame(*r, true);
    r->setGaussians(inputOf(second));
    const Frame f = runFrame(*r, true);
    check(f.shadow.accelerationBuilds > 0, "a new Gaussian cloud rebuilds the acceleration structure");
    const RtStats a = compareRt(f.visA, f, makeCamera(), setup, cpuSceneOf(scene, &second), false);
    const RtStats b = compareRt(f.visB, f, makeCamera(), setup, cpuSceneOf(scene, &second), true);
    printRt("new cloud, layer A", a);
    printRt("new cloud, layer B", b);
    check(a.mismatches == 0 && b.mismatches == 0, "after the Gaussian rebuild: both layers follow the new scene (1e-4)");
}

// BakedSH: the bake with meshes loaded is bit-identical to the bake without, and layer B is one.
void caseBakedSh()
{
    std::printf("== BakedSH: meshes do not change the bake; layer B is one ==\n");
    const GaussianSet splats = cloud(kSplatCount, 0x5EEDu);
    Setup setup;
    setup.mode = ShadowMode::BakedSH;

    auto plain = makeRenderer(setup);
    plain->setGaussians(inputOf(splats));
    plain->bakeVisibility();
    plain->forward(RenderMode::Viewer);
    const std::vector<float> reference = plain->readVisibility();

    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    auto withMeshes = makeRenderer(setup);
    withMeshes->setGaussians(inputOf(splats));
    withMeshes->addMeshes(scene);
    withMeshes->bakeVisibility();
    const Frame f = runFrame(*withMeshes, true);
    // The bake traces the Gaussian-only acceleration structure, so it is the same with meshes. The
    // frame's layer A changes only where a mesh covers the pixel (the splats behind the mesh leave
    // the front layer, plan 3.3), so the bake is compared at the uncovered pixels, one value per
    // light layer (all kMaxLights layers).
    const size_t pixels = static_cast<size_t>(kW) * kH;
    double freeDiff = 0.0;
    size_t freeCompared = 0;
    size_t freeDiffering = 0;
    size_t coveredDiffering = 0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        const size_t p = i % pixels;
        const double d = std::fabs(static_cast<double>(f.visA[i]) - static_cast<double>(reference[i]));
        if (f.coverageB[p] > 0.0f)
        {
            coveredDiffering += d != 0.0 ? 1 : 0;
            continue;
        }
        ++freeCompared;
        freeDiff = std::max(freeDiff, d);
        freeDiffering += d != 0.0 ? 1 : 0;
    }
    std::printf("  BakedSH layer A with meshes vs without: uncovered pixels max |diff| %.3g, %zu of %zu values differ; "
                "covered values differing %zu\n",
                freeDiff, freeDiffering, freeCompared, coveredDiffering);
    check(freeCompared > 0 && freeDiffering == 0,
          "BakedSH: the bake with meshes loaded == the bake without, bit for bit at uncovered pixels");
    bool ones = true;
    for (float v : f.visB)
    {
        ones = ones && v == 1.0f;
    }
    check(ones, "BakedSH: layer B is one everywhere");
}

// External: the same buffer is applied to both layers (layer A and layer B equal the source).
void caseExternal()
{
    std::printf("== External visibility on both layers ==\n");
    const GaussianSet splats = cloud(kSplatCount, 0x5EEDu);
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);
    Setup rt;
    auto source = makeRenderer(rt);
    source->setGaussians(inputOf(splats));
    source->addMeshes(scene);
    const Frame a = runFrame(*source, true);

    Setup ext;
    ext.mode = ShadowMode::External;
    auto r = makeRenderer(ext, source.get());
    r->setGaussians(inputOf(splats));
    r->addMeshes(scene);
    r->setExternalVisibility(source->visibilityView());
    const Frame b = runFrame(*r, true);
    const size_t n = static_cast<size_t>(kW) * kH;
    check(std::equal(b.visA.begin(), b.visA.begin() + static_cast<std::ptrdiff_t>(n), a.visA.begin()),
          "External: layer A == the source, bit for bit");
    check(std::equal(b.visB.begin(), b.visB.begin() + static_cast<std::ptrdiff_t>(n), a.visA.begin()),
          "External: layer B == the source, bit for bit");
    r->setExternalVisibility(BufferView{});
}

// Repeated traced frames: with the cache off, two RT frames are bit-equal on both layers.
void caseRepeatedFrames()
{
    std::printf("== repeated traced frames ==\n");
    const GaussianSet splats = cloud(kSplatCount, 0x5EEDu);
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    Setup setup;
    setup.cache = false;
    auto r = makeRenderer(setup);
    r->setGaussians(inputOf(splats));
    r->addMeshes(makeScene(spec));
    const Frame first = runFrame(*r, true);
    const Frame second = runFrame(*r, true);
    check(first.shadow.reusedFrame == 0 && second.shadow.reusedFrame == 0, "cache off: both frames are traced");
    check(first.visA == second.visA && first.visB == second.visB, "a repeated traced frame has bit-equal visibility");
}

// Progressive accumulation: with one emitter sample per frame over a 4x4 grid, the converged result
// equals the full grid bit for bit, on both layers.
void caseProgressive()
{
    std::printf("== progressive accumulation vs the full grid ==\n");
    const GaussianSet splats = cloud(kSplatCount, 0x5EEDu);
    SceneSpec spec;
    spec.blocker = Blocker::Box;
    const MeshScene scene = makeScene(spec);

    Setup full;
    full.raySamples = 4;
    full.cache = false;
    auto reference = makeRenderer(full);
    reference->setGaussians(inputOf(splats));
    reference->addMeshes(scene);
    const Frame ref = runFrame(*reference, true);

    Setup prog;
    prog.raySamples = 4;
    prog.progressive = true;
    auto r = makeRenderer(prog);
    r->setGaussians(inputOf(splats));
    r->addMeshes(scene);
    Frame last;
    for (int i = 0; i < 16; ++i)
    {
        last = runFrame(*r, true);
    }
    check(last.visA == ref.visA && last.visB == ref.visB,
          "progressive 1 sample/frame: after 16 frames == the full 4x4 grid, bit for bit (both layers)");
    check(last.shadow.convergedLights == 1 && last.shadow.pendingLights == 0,
          "progressive: the light is converged after 16 frames");
}

// The BLAS and TLAS timings (wall clock of a forward() after the change, minus a steady forward()).
double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

double timedForward(Renderer & r)
{
    const auto t0 = std::chrono::steady_clock::now();
    r.forward(RenderMode::Viewer);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

MeshScene gridScene(uint32_t nx, uint32_t nz)
{
    Builder b;
    const uint32_t m = b.addMaterial(material("grid", glm::vec3(0.5f), 0.6f));
    std::vector<MeshVertex> v;
    std::vector<uint32_t> idx;
    for (uint32_t j = 0; j <= nz; ++j)
    {
        for (uint32_t i = 0; i <= nx; ++i)
        {
            const glm::vec3 p(static_cast<float>(i) * 0.01f, std::sin(0.05f * static_cast<float>(i)) * 0.1f,
                              static_cast<float>(j) * 0.01f);
            v.push_back(vertexAt(p, glm::vec3(0.0f, 1.0f, 0.0f), 0.0f, 0.0f));
        }
    }
    for (uint32_t j = 0; j < nz; ++j)
    {
        for (uint32_t i = 0; i < nx; ++i)
        {
            const uint32_t a = j * (nx + 1) + i;
            const uint32_t b0 = a + 1;
            const uint32_t c = a + (nx + 1);
            const uint32_t d = c + 1;
            const uint32_t tri[6] = {a, b0, d, a, d, c};
            idx.insert(idx.end(), tri, tri + 6);
        }
    }
    b.addMesh(v, idx, m, glm::mat4(1.0f));
    return b.scene;
}

// True when the renderer runs on a CPU (software) Vulkan device, such as lavapipe.
bool isSoftwareDevice(const Renderer & renderer)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(renderer.physicalDevice(), &properties);
    return properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

void caseTimings()
{
    std::printf("== acceleration structure timings (1M triangles) ==\n");
    Setup setup;
    auto r = makeRenderer(setup);
    r->addMeshes(gridScene(1000, 500));
    r->forward(RenderMode::Viewer); // warm-up: the first build creates the pools
    std::vector<double> steady;
    for (int i = 0; i < 5; ++i)
    {
        steady.push_back(timedForward(*r));
    }
    const double base = median(steady);

    // A geometry change (a new instance) rebuilds the BLAS of the new mesh and the TLAS.
    std::vector<double> blas;
    for (int i = 0; i < 5; ++i)
    {
        r->addMeshes(gridScene(1, 1));
        const double t = timedForward(*r);
        blas.push_back(t - base);
    }
    const double blasMs = median(blas);

    std::vector<double> tlas;
    for (int i = 0; i < 20; ++i)
    {
        r->setMeshInstanceTransform(0, glm::translate(glm::mat4(1.0f), glm::vec3(0.001f * i, 0.0f, 0.0f)));
        tlas.push_back(timedForward(*r) - base);
    }
    const double tlasMs = median(tlas);

#ifdef NDEBUG
    const bool release = true;
#else
    const bool release = false;
#endif
    std::printf("  steady frame %.3f ms; BLAS build (new instance, wall clock minus steady) median %.3f ms; "
                "TLAS rebuild (transform edit) median %.3f ms; instances %u\n",
                base, blasMs, tlasMs, r->meshInstanceCount());
    if (release)
    {
        std::printf("  Release: BLAS %.3f ms vs target %.1f ms: %s; TLAS %.4f ms vs target 0.1 ms (printed, not gated)\n",
                    blasMs, kBlasTargetMs, blasMs <= kBlasTargetMs ? "PASS" : "OVER TARGET", tlasMs);
        if (kAddressSanitizerBuild || isSoftwareDevice(*r))
        {
            std::printf("[SKIP] BLAS build timing bound: software device or sanitizer build\n");
        }
        else
        {
            check(blasMs <= kBlasFailMs, strf("1M-triangle BLAS build %.3f ms <= %.1f ms", blasMs, kBlasFailMs));
        }
    }
    else
    {
        std::printf("  Debug build: timings printed only (the targets are Release numbers)\n");
    }
}

} // namespace

int main()
{
    try
    {
        caseRtBoxBothLayers("sun", Setup{});
        {
            Setup point;
            point.light = pointLight();
            caseRtBoxBothLayers("point", point);
        }
        caseBlockers();
        casePcss();
        casePointLight();
        caseTransformAndCache();
        caseRotatedBox();
        caseMultiCall();
        caseGaussianRebuild();
        caseBakedSh();
        caseExternal();
        caseRepeatedFrames();
        caseProgressive();
        caseTimings();
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] threw: %s\n", e.what());
        ++g_failures;
    }
    std::printf("mesh_shadow_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
