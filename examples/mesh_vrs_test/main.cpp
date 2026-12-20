// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// GPU test of adaptive variable rate shading for the mesh color pass (plan 6, phase P8, acceptance in
// 8.10 and gate G1 of plan section 6). The reference is the same renderer with
// MeshRenderSettings::shadingRate Off, the default path. Checks:
//
// G1 identity. Adaptive with the smallest threshold (1e-6) renders a final image bit-identical to Off,
// at MSAA 1 and 4, for a mesh-only frame and a splat frame over the mesh. For every threshold the
// per-pixel opaque depth and coverage (readMeshLayer dO and coverage) are bit-identical to Off.
//
// Error bound. For unlit frames the max abs error of the final image against Off is at most tau, for
// tau 0.02, 0.05, 0.2 and 1.0 (all four channels). The rate image must coarsen: at tau 1.0 some pixels
// differ from Off, or the test proves nothing (reported as a failure).
//
// Stats. shadingRateActive is 1 on a device that supports the rate, and the coarse texel counts are
// nonzero where the frame has texels below the threshold.
//
// MASK. Every scene has a MASK quad with holes in front of the panel. The prepass and the color passes
// must keep the same fragments, so a texel where the prepass kept a MASK fragment is 1x1 whatever its
// weight (the discard is decided per pixel). The opaque coverage and the image are compared with Off at
// every tau, lit and unlit, at MSAA 1 and 4.
//
// Transparent pass. A BLEND pane in front of the scene: bit-identical to Off at 1e-6, the same
// transparent fragment count, and the error bound holds at tau 0.2. The pane is a triangle at
// MSAA 1 and 4, and a quad split on its diagonal at MSAA 4 (its seam fragments tie in depth; the
// tie word of the sorted transparent path orders them, mesh_common.slangh).
//
// Lit frames (plan 3.3, 6). Adaptive applies to lit frames (the 1.2 opt-in feature): against Off with the
// same lighting, tau 1e-6 gives a lit image bit-identical to Off (readLitImage), the lit triangle
// layer B planes, transmittance and emission are bit-identical, the opaque depth and coverage are
// identical, and for taus 0.02, 0.05, 0.2 and 1.0 the max abs error of the lit image is at most
// tau + 1e-3 (measured in the encoded output). Textured fog and a BLEND pane, MSAA 1 and 4.
//
// WeightedOIT frames (plan 3.11, 6). Adaptive with WeightedOIT: tau 1e-6 bit-identical to Off, the
// opaque depth and coverage identical, and max error at most tau for the four taus.
//
// Modes that stay Off (1.2 named limitations). The Stochastic sort and Differentiable forwards report
// shadingRateActive 0 and render bit-identical to Off.
//
// Resize. A new image size reallocates the rate image: bit-identical to Off at 1e-6 and bounded at
// tau 0.2 at the new size, with a size that is not a multiple of the texel.
//
// Texel. The device texel size is reported (16 on NVIDIA, 8 on AMD); the test image 97 x 61 is not a
// multiple of it.
//
// Fallback. A renderer that borrows the device but does not declare fragmentShadingRate renders
// Adaptive exactly as Off (bit-identical), with shadingRateActive 0 and no coarse texels.
//
// Stage timings. With timing on, the stages of an Adaptive frame are finite and non-negative, and with
// timing off every MeshStageTimings field is NaN (plan 3.6).
//
// Tolerances are never loosened: a miss is printed with the case and its numbers.

#include <sabercat/camera.h>
#include <sabercat/device.h>
#include <sabercat/gaussian_cloud.h>
#include <sabercat/lighting.h>
#include <sabercat/material.h>
#include <sabercat/mesh.h>
#include <sabercat/renderer.h>
#include <sabercat/sort_settings.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

constexpr uint32_t kWidth = 97; // not a multiple of the 16-pixel texel
constexpr uint32_t kHeight = 61;
constexpr uint32_t kWidth2 = 131;
constexpr uint32_t kHeight2 = 77;
constexpr uint32_t kSplatCount = 400;
constexpr uint32_t kShDegree = 3;
constexpr float kTauFloor = 1e-6f; // the smallest legal threshold, (0, 1]
constexpr float kTaus[] = {0.02f, 0.05f, 0.2f, 1.0f};

int g_failures = 0;
int g_checks = 0;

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
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

void note(const std::string & what)
{
    std::printf("[note] %s\n", what.c_str());
}

// Deterministic generator for the splat cloud.
class Xorshift32
{
  public:
    explicit Xorshift32(uint32_t seed) : m_state(seed) {}
    float unit()
    {
        m_state ^= m_state << 13;
        m_state ^= m_state >> 17;
        m_state ^= m_state << 5;
        return static_cast<float>(m_state) * (1.0f / 4294967296.0f);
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
    set.rotations.insert(set.rotations.end(), {0.0f, 0.0f, 0.0f, 1.0f});
    set.opacities.push_back(opacity);
    for (uint32_t k = 0; k < 16; ++k)
    {
        const float spread = (k == 0) ? 1.0f : 0.1f;
        for (int c = 0; c < 3; ++c)
        {
            set.sh.push_back(rng.range(-spread, spread));
        }
        set.sh.push_back(0.0f);
    }
}

// Fog: seeded splats in a box in front of the mesh, with opacities scaled so that the
// transmittance varies across the image (the rate image needs T between 0 and 1 to coarsen).
GaussianSet fogCloud()
{
    GaussianSet set;
    Xorshift32 rng(0x5EED1234u);
    for (uint32_t i = 0; i < kSplatCount; ++i)
    {
        const glm::vec3 center(rng.range(-1.4f, 1.4f), rng.range(-1.0f, 1.0f), rng.range(-2.6f, -0.8f));
        const float s = rng.range(0.15f, 0.35f);
        appendGaussian(set, rng, center, glm::vec3(s), 0.35f * rng.unit());
    }
    // A veil of broad splats in front of the mesh: three layers at opacity 0.5, so the transmittance
    // over the opaque area is about 0.1 to 0.5 and the rate image coarsens across a large covered
    // area (a texel coarsens only when every pixel in it has a small T * cov).
    for (const float z : {-1.2f, -1.4f, -1.6f})
    {
        for (int gx = -2; gx <= 2; ++gx)
        {
            for (int gy = -1; gy <= 1; ++gy)
            {
                appendGaussian(set, rng, glm::vec3(0.7f * static_cast<float>(gx), 0.6f * static_cast<float>(gy), z),
                               glm::vec3(1.0f), 0.5f);
            }
        }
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

struct Tri
{
    glm::vec3 p[3];
    glm::vec2 uv[3];
    uint32_t material;
};

Tri makeTri(const glm::vec3 & a, const glm::vec3 & b, const glm::vec3 & c, const glm::vec2 & uvA,
            const glm::vec2 & uvB, const glm::vec2 & uvC, uint32_t material)
{
    Tri t{};
    t.p[0] = a;
    t.p[1] = b;
    t.p[2] = c;
    t.uv[0] = uvA;
    t.uv[1] = uvB;
    t.uv[2] = uvC;
    t.material = material;
    return t;
}

// A quad over [x0, x1] x [y0, y1] at depth zAtX0 + slope * (x - x0), facing the camera, with its
// texture coordinates repeated `repeat` times over the quad.
std::vector<Tri> tiltedQuad(float x0, float x1, float y0, float y1, float zAtX0, float slope,
                            uint32_t material, float repeat)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c2(x1, y1, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    const glm::vec2 u0(0.0f, 0.0f);
    const glm::vec2 u1(repeat, 0.0f);
    const glm::vec2 u2(repeat, repeat);
    const glm::vec2 u3(0.0f, repeat);
    return {makeTri(c0, c1, c2, u0, u1, u2, material), makeTri(c0, c2, c3, u0, u2, u3, material)};
}

// A quad over the whole image at a constant depth (identity camera).
std::vector<Tri> fullScreenQuad(float depth, uint32_t material, float repeat)
{
    const float halfX = 1.05f * depth;
    const float halfY = 1.05f * depth * static_cast<float>(kHeight) / static_cast<float>(kWidth);
    return tiltedQuad(-halfX, halfX, -halfY, halfY, -depth, 0.0f, material, repeat);
}

// One triangle over the lower-left half of [x0, x1] x [y0, y1], at depth zAtX0 + slope * (x - x0),
// counter-clockwise in xy (facing +z). The triangle pane has no diagonal seam. The quad pane (the
// same fixture as tiltedQuad) has one, where the fragments of the two triangles tie in depth. Before
// the tie word (1.2 P8-C), the sorted composite followed the atomic buffer order there (6e-8 at four
// pixels, plan A6), so the quad pane was replaced by the triangle; both variants are checked now.
std::vector<Tri> tiltedTriangle(float x0, float x1, float y0, float y1, float zAtX0, float slope,
                                uint32_t material)
{
    const auto zOf = [&](float x) { return zAtX0 + slope * (x - x0); };
    const glm::vec3 c0(x0, y0, zOf(x0));
    const glm::vec3 c1(x1, y0, zOf(x1));
    const glm::vec3 c3(x0, y1, zOf(x0));
    const glm::vec2 uv(0.0f, 0.0f);
    return {makeTri(c0, c1, c3, uv, uv, uv, material)};
}

// A high-frequency sRGB checkerboard: 1-texel cells, so the shading rate changes the sampled color.
MeshTexture checkerTexture(uint32_t size, uint32_t cell)
{
    MeshTexture texture;
    texture.width = size;
    texture.height = size;
    texture.rgba8.resize(static_cast<size_t>(size) * size * 4);
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            const bool on = ((x / cell) + (y / cell)) & 1u;
            uint8_t * px = &texture.rgba8[(static_cast<size_t>(y) * size + x) * 4];
            px[0] = on ? 235 : 20;
            px[1] = on ? 180 : 40;
            px[2] = on ? 60 : 200;
            px[3] = 255;
        }
    }
    return texture;
}

Material plainMaterial(const glm::vec3 & rgb, float alpha, AlphaMode mode)
{
    Material m;
    m.baseColorFactor = glm::vec4(rgb, alpha);
    m.alphaMode = mode;
    m.alphaCutoff = 0.5f;
    return m;
}

// Builds the mesh scene: one primitive per triangle, one mesh per call, one instance.
class SceneBuilder
{
  public:
    MeshScene scene;

    uint32_t addMaterial(const Material & material)
    {
        scene.materials.push_back(material);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    void addTriangles(const std::vector<Tri> & tris)
    {
        Mesh mesh;
        mesh.name = "vrs";
        mesh.firstPrimitive = static_cast<uint32_t>(scene.primitives.size());
        mesh.primitiveCount = static_cast<uint32_t>(tris.size());
        for (const Tri & tri : tris)
        {
            glm::vec3 normal = glm::cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0]);
            const float length = glm::length(normal);
            normal = length > 0.0f ? normal / length : glm::vec3(0.0f, 0.0f, 1.0f);
            const uint32_t first = static_cast<uint32_t>(scene.vertices.size());
            for (int k = 0; k < 3; ++k)
            {
                MeshVertex v{};
                v.position[0] = tri.p[k].x;
                v.position[1] = tri.p[k].y;
                v.position[2] = tri.p[k].z;
                v.normal[0] = normal.x;
                v.normal[1] = normal.y;
                v.normal[2] = normal.z;
                v.uv0[0] = tri.uv[k].x;
                v.uv0[1] = tri.uv[k].y;
                scene.vertices.push_back(v);
            }
            MeshPrimitive prim{};
            prim.firstIndex = static_cast<uint32_t>(scene.indices.size());
            prim.indexCount = 3;
            prim.material = tri.material;
            prim.baseVertex = 0;
            scene.indices.push_back(first);
            scene.indices.push_back(first + 1);
            scene.indices.push_back(first + 2);
            scene.primitives.push_back(prim);
        }
        scene.meshes.push_back(mesh);
        MeshInstance instance;
        instance.mesh = static_cast<uint32_t>(scene.meshes.size() - 1);
        scene.instances.push_back(instance);
    }
};

// Textured background (high frequency), a plain tilted panel in front of it, and the opaque
// texture scene the tests render. With `pane`, a BLEND pane is added in front of the fog: a
// triangle, or with `quadPane` the quad split on its diagonal.
// An RGBA checker whose off cells are transparent: a MASK surface with holes at alpha cutoff 0.5.
MeshTexture maskTexture(uint32_t size, uint32_t cell)
{
    MeshTexture texture = checkerTexture(size, cell);
    for (size_t p = 0; p < texture.rgba8.size(); p += 4)
    {
        texture.rgba8[p + 3] = texture.rgba8[p] > 128 ? 255 : 0; // the "on" cells are the red-heavy ones
    }
    return texture;
}

MeshScene texturedScene(bool pane, bool quadPane = false)
{
    SceneBuilder b;
    MeshTexture checker = checkerTexture(128, 1);
    b.scene.textures.push_back(checker);
    Material textured = plainMaterial(glm::vec3(1.0f), 1.0f, AlphaMode::Opaque);
    textured.baseColorTexture.texture = 0;
    const uint32_t mTextured = b.addMaterial(textured);
    const uint32_t mPanel = b.addMaterial(plainMaterial(glm::vec3(0.8f, 0.3f, 0.2f), 1.0f, AlphaMode::Opaque));
    // A MASK quad with holes in the middle of the view, in front of the panel: the holes show the panel, and
    // the background around it stays visible, so textured background texels can coarsen at tau 1.0. The
    // discard must keep the same fragments in the prepass and in the color passes (lit and unlit), or the
    // opaque coverage and the image would differ from Off.
    b.scene.textures.push_back(maskTexture(64, 4));
    Material masked = plainMaterial(glm::vec3(1.0f), 1.0f, AlphaMode::Mask);
    masked.baseColorTexture.texture = 1;
    const uint32_t mMask = b.addMaterial(masked);
    b.addTriangles(fullScreenQuad(3.0f, mTextured, 40.0f));
    b.addTriangles(tiltedQuad(-0.6f, 0.6f, -0.5f, 0.5f, -1.3f, 0.0f, mMask, 8.0f));
    b.addTriangles(tiltedQuad(-1.2f, 1.2f, -0.9f, 0.9f, -1.5f, 0.3f, mPanel, 1.0f));
    if (pane)
    {
        // In front of the opaque panel (which is at depth 1.5 to 2.1 over this range), so its
        // fragments pass the GREATER test against the opaque depth.
        const uint32_t mGlass = b.addMaterial(plainMaterial(glm::vec3(0.9f, 0.2f, 0.2f), 0.4f, AlphaMode::Blend));
        if (quadPane)
        {
            b.addTriangles(tiltedQuad(-0.8f, 0.8f, -0.6f, 0.6f, -1.0f, 0.0f, mGlass, 1.0f));
        }
        else
        {
            b.addTriangles(tiltedTriangle(-0.8f, 0.8f, -0.6f, 0.6f, -1.0f, 0.0f, mGlass));
        }
    }
    return b.scene;
}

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

// One rendered frame: the final image, the opaque layer (dO and coverage) and the stats.
struct Frame
{
    std::vector<float> image; // readImage(), or readLitImage() for a lit frame
    MeshLayerReadback layer;  // the opaque layer (dO and coverage), Viewer frames
    LitMeshLayerReadback litLayer; // the lit triangle layer, lit frames
    MeshFrameStats stats{};
};

// Renders one frame with the given shading rate mode and threshold. The defaults are a Viewer frame with
// the Default sort and SortedLists; `lit` reads the lit image and layer (lighting must be enabled).
Frame renderWith(Renderer & renderer, uint32_t msaa, uint32_t shadingRate, float tau, bool lit = false,
                 MeshTransparencyMode transparency = MeshTransparencyMode::SortedLists,
                 SortMode sortMode = SortMode::Default, RenderMode mode = RenderMode::Viewer)
{
    MeshRenderSettings settings = renderer.meshRenderSettings();
    settings.msaaSamples = msaa;
    settings.occlusionDepthBias = 0.0f;
    settings.transparencyMode = transparency;
    settings.shadingRate = shadingRate;
    settings.shadingRateThreshold = tau;
    renderer.setMeshRenderSettings(settings);
    SortSettings sort = renderer.sortSettings();
    sort.mode = sortMode;
    renderer.setSortSettings(sort);
    renderer.forward(mode);
    Frame frame;
    frame.image = lit ? renderer.readLitImage() : renderer.readImage();
    if (mode == RenderMode::Viewer)
    {
        frame.layer = renderer.readMeshLayer();
    }
    if (lit)
    {
        frame.litLayer = renderer.readLitMeshLayer();
    }
    frame.stats = renderer.meshFrameStats();
    return frame;
}

void loadScene(Renderer & renderer, const Camera & camera, const GaussianSet * splats, const MeshScene & mesh)
{
    if (splats != nullptr)
    {
        renderer.setGaussians(inputOf(*splats));
    }
    renderer.setCamera(camera);
    renderer.addMeshes(mesh);
}

bool bitIdentical(const std::vector<float> & a, const std::vector<float> & b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

double maxAbsDiff(const std::vector<float> & a, const std::vector<float> & b)
{
    double worst = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
    {
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return worst;
}

// Pixels (of 4 channels) where any channel differs.
size_t differingPixels(const std::vector<float> & a, const std::vector<float> & b)
{
    size_t count = 0;
    const size_t pixels = std::min(a.size(), b.size()) / 4;
    for (size_t p = 0; p < pixels; ++p)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            if (a[p * 4 + c] != b[p * 4 + c])
            {
                ++count;
                break;
            }
        }
    }
    return count;
}

// The opaque layer's dO and coverage, bit for bit.
bool layerGeometryIdentical(const MeshLayerReadback & a, const MeshLayerReadback & b)
{
    return a.width == b.width && a.height == b.height && bitIdentical(a.depth, b.depth)
           && bitIdentical(a.coverage, b.coverage);
}

// Bit equality of a vec4 plane (the lit layer B planes, the emission plane).
bool bitIdenticalVec4(const std::vector<glm::vec4> & a, const std::vector<glm::vec4> & b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(glm::vec4)) == 0);
}

// The largest component difference over the lit layer B planes, the emission plane and Tf (reported).
double maxAbsDiffPlanes(const LitMeshLayerReadback & a, const LitMeshLayerReadback & b)
{
    double worst = 0.0;
    const auto scan = [&worst](const std::vector<glm::vec4> & x, const std::vector<glm::vec4> & y)
    {
        const size_t n = std::min(x.size(), y.size());
        for (size_t i = 0; i < n; ++i)
        {
            for (int c = 0; c < 4; ++c)
            {
                worst = std::max(worst, static_cast<double>(std::fabs(x[i][c] - y[i][c])));
            }
        }
    };
    scan(a.layerB0, b.layerB0);
    scan(a.layerB1, b.layerB1);
    scan(a.layerB2, b.layerB2);
    return std::max(worst, maxAbsDiff(a.transmittance, b.transmittance));
}

// The lit layer B planes, the emission plane and Tf, bit for bit (plan 3.3). Adaptive keeps these
// identical at tau 1e-6: the lit shaded pass is the same draw at the same depth, at 1x rate.
bool litPlanesIdentical(const LitMeshLayerReadback & a, const LitMeshLayerReadback & b)
{
    return a.width == b.width && a.height == b.height && bitIdenticalVec4(a.layerB0, b.layerB0)
           && bitIdenticalVec4(a.layerB1, b.layerB1) && bitIdenticalVec4(a.layerB2, b.layerB2)
           && bitIdenticalVec4(a.emissionA, b.emissionA) && bitIdentical(a.transmittance, b.transmittance);
}

uint32_t coarseTexels(const MeshFrameStats & stats)
{
    return stats.coarseTexels2x2 + stats.coarseTexels4x4;
}

// Plan section 6 G1 and the bound on one scene: the identity at 1e-6 and the per-tau bound.
void checkSceneAgainstOff(const std::string & label, Renderer & renderer, uint32_t msaa, bool expectActive)
{
    const Frame off = renderWith(renderer, msaa, 0, 0.5f);
    check(off.stats.shadingRateActive == 0 && coarseTexels(off.stats) == 0,
          label + ": Off reports shading-rate counters");

    const Frame tiny = renderWith(renderer, msaa, 1, kTauFloor);
    check(bitIdentical(tiny.image, off.image), label + ": Adaptive at tau 1e-6 is not bit-identical to Off");
    check(layerGeometryIdentical(tiny.layer, off.layer), label + ": opaque depth or coverage differs from Off at tau 1e-6");
    if (expectActive)
    {
        check(tiny.stats.shadingRateActive == 1, label + ": shadingRateActive is 0 on a supporting device");
    }

    for (const float tau : kTaus)
    {
        const Frame adaptive = renderWith(renderer, msaa, 1, tau);
        const double err = maxAbsDiff(adaptive.image, off.image);
        const size_t differ = differingPixels(adaptive.image, off.image);
        note(strf("%s msaa=%u tau=%.2f maxErr=%.6g (bound %.2f) differingPixels=%zu coarse2x2=%u coarse4x4=%u",
                  label.c_str(), msaa, static_cast<double>(tau), err, static_cast<double>(tau), differ,
                  adaptive.stats.coarseTexels2x2, adaptive.stats.coarseTexels4x4));
        check(err <= static_cast<double>(tau), strf("%s msaa=%u tau=%.2f: max error %.6g exceeds tau",
                                                    label.c_str(), msaa, static_cast<double>(tau), err));
        check(layerGeometryIdentical(adaptive.layer, off.layer),
              strf("%s msaa=%u tau=%.2f: opaque depth or coverage differs from Off", label.c_str(), msaa,
                   static_cast<double>(tau)));
        if (expectActive)
        {
            check(adaptive.stats.shadingRateActive == 1,
                  strf("%s msaa=%u tau=%.2f: shadingRateActive is 0", label.c_str(), msaa,
                       static_cast<double>(tau)));
        }
    }
}

// Splats over the textured mesh, and the mesh alone, at MSAA 1 and 4.
void runOpaqueCases(const MeshScene & mesh, const GaussianSet & fog, uint32_t msaa, bool expectActive)
{
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), nullptr, mesh);
    checkSceneAgainstOff(strf("mesh-only"), *renderer, msaa, expectActive);

    auto splat = makeRenderer(kWidth, kHeight);
    loadScene(*splat, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
    checkSceneAgainstOff(strf("fog+mesh"), *splat, msaa, expectActive);

    // The rate must coarsen in the splat frame at the loosest threshold (1.0: w <= 1 is 2x2 or
    // coarser everywhere). Reported, not a bound.
    const Frame loose = renderWith(*splat, msaa, 1, 1.0f);
    check(coarseTexels(loose.stats) > 0, strf("fog+mesh msaa=%u: no coarse texels at tau 1.0", msaa));
}

// A BLEND pane in front: the transparent pass runs at 1x1 and its fragments are unchanged.
void runTransparentCase(const GaussianSet & fog, uint32_t msaa, bool expectActive, bool quadPane)
{
    const std::string tag = quadPane ? "transparent quad pane" : "transparent pane";
    const MeshScene mesh = texturedScene(true, quadPane);
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
    const Frame off = renderWith(*renderer, msaa, 0, 0.5f);
    check(off.stats.transparentFragments > 0, tag + ": Off stored no fragments");
    // Reference noise: a second Off frame of the same scene. Measured for the report, not assumed.
    const Frame offAgain = renderWith(*renderer, msaa, 0, 0.5f);
    note(strf("%s msaa=%u: Off vs Off maxDiff=%.6g differingPixels=%zu identical=%d", tag.c_str(), msaa,
              maxAbsDiff(offAgain.image, off.image), differingPixels(offAgain.image, off.image),
              bitIdentical(offAgain.image, off.image) ? 1 : 0));
    {
        std::string where;
        size_t listed = 0;
        for (size_t p = 0; p * 4 < off.image.size() && listed < 8; ++p)
        {
            if (offAgain.image[p * 4] != off.image[p * 4] || offAgain.image[p * 4 + 1] != off.image[p * 4 + 1]
                || offAgain.image[p * 4 + 2] != off.image[p * 4 + 2] || offAgain.image[p * 4 + 3] != off.image[p * 4 + 3])
            {
                where += strf(" (%zu,%zu)", p % kWidth, p / kWidth);
                ++listed;
            }
        }
        note(tag + " msaa=" + std::to_string(msaa) + ": Off-vs-Off differing pixels at" + where);
    }
    const Frame tiny = renderWith(*renderer, msaa, 1, kTauFloor);
    note(strf("%s msaa=%u tau=1e-6 maxErr=%.6g differingPixels=%zu coarse2x2=%u coarse4x4=%u", tag.c_str(), msaa,
              maxAbsDiff(tiny.image, off.image), differingPixels(tiny.image, off.image),
              tiny.stats.coarseTexels2x2, tiny.stats.coarseTexels4x4));
    check(bitIdentical(tiny.image, off.image),
          strf("%s msaa=%u: Adaptive at 1e-6 is not bit-identical to Off", tag.c_str(), msaa));
    check(tiny.stats.transparentFragments == off.stats.transparentFragments
              && tiny.stats.droppedFragments == off.stats.droppedFragments,
          tag + ": fragment counts differ from Off");
    const Frame adaptive = renderWith(*renderer, msaa, 1, 0.2f);
    const double err = maxAbsDiff(adaptive.image, off.image);
    note(strf("%s tau=0.20 maxErr=%.6g fragments=%u", tag.c_str(), err, adaptive.stats.transparentFragments));
    check(err <= 0.2, strf("%s: max error %.6g exceeds tau 0.2", tag.c_str(), err));
    check(adaptive.stats.transparentFragments == off.stats.transparentFragments,
          tag + ": fragment count changed at tau 0.2");
    if (expectActive)
    {
        check(adaptive.stats.shadingRateActive == 1, tag + ": shadingRateActive is 0");
    }
}

// MeshStageTimings (plan 3.6). With timing on, an Adaptive frame reports every stage it ran as a finite,
// non-negative time, the Off frame's color pass repeats its opaque draw, and total is valid. With
// timing off, every field is NaN and valid is false. The case needs a queue that writes timestamps, as
// the test device has; the record of a frame after a regrow is invalid, so the timed frame is the second.
void runStageTimingCase(const GaussianSet & fog, uint32_t msaa)
{
    const MeshScene mesh = texturedScene(true);
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
    renderer->setStageTimingEnabled(true);

    const auto finiteNonNegative = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    const auto isNaN = [](float v) { return std::isnan(v); };

    // The first frame of a renderer may regrow the instance buffers, which invalidates its timings (plan 3.6),
    // so the timed frame is the second one.
    renderWith(*renderer, msaa, 1, 0.2f);
    renderWith(*renderer, msaa, 1, 0.2f);
    const MeshStageTimings adaptive = renderer->lastMeshStageTimings();
    check(adaptive.valid, strf("stage timings msaa=%u Adaptive: the timed frame is invalid", msaa));
    if (adaptive.valid)
    {
        check(finiteNonNegative(adaptive.opaque) && finiteNonNegative(adaptive.resolve)
                  && finiteNonNegative(adaptive.rateImage) && finiteNonNegative(adaptive.colorPass)
                  && finiteNonNegative(adaptive.composite) && finiteNonNegative(adaptive.total),
              strf("stage timings msaa=%u Adaptive: an expected stage is not finite and non-negative", msaa));
        check(isNaN(adaptive.oitAccumulate) && isNaN(adaptive.oitComposite),
              strf("stage timings msaa=%u Adaptive: WeightedOIT stages are set in a SortedLists frame", msaa));
        check(finiteNonNegative(adaptive.transparent),
              strf("stage timings msaa=%u Adaptive: transparent is not finite and non-negative", msaa));
        note(strf("stage timings msaa=%u Adaptive (ms): opaque %.4f resolve %.4f transparent %.4f rate %.4f "
                  "color %.4f composite %.4f total %.4f",
                  msaa, adaptive.opaque, adaptive.resolve, adaptive.transparent, adaptive.rateImage,
                  adaptive.colorPass, adaptive.composite, adaptive.total));
    }

    renderWith(*renderer, msaa, 0, 0.5f);
    const MeshStageTimings off = renderer->lastMeshStageTimings();
    check(off.valid, strf("stage timings msaa=%u Off: the timed frame is invalid", msaa));
    if (off.valid)
    {
        check(finiteNonNegative(off.opaque) && finiteNonNegative(off.resolve)
                  && finiteNonNegative(off.colorPass) && finiteNonNegative(off.total),
              strf("stage timings msaa=%u Off: an expected stage is not finite and non-negative", msaa));
        check(off.colorPass == off.opaque, "stage timings: Off colorPass is not the opaque draw interval");
        check(isNaN(off.rateImage), "stage timings: Off frame has a rate image time");
    }

    // The record is for the frame only: a disabled timer leaves every field NaN and valid false.
    renderer->setStageTimingEnabled(false);
    renderWith(*renderer, msaa, 1, 0.2f);
    const MeshStageTimings disabled = renderer->lastMeshStageTimings();
    check(!disabled.valid && isNaN(disabled.opaque) && isNaN(disabled.resolve) && isNaN(disabled.rateImage)
              && isNaN(disabled.colorPass) && isNaN(disabled.transparent) && isNaN(disabled.composite)
              && isNaN(disabled.total),
          strf("stage timings msaa=%u: timing disabled but a field is set", msaa));
}

// Lighting as the lit tests use it (mesh_lit_test): one directional sun that casts ray-traced shadows
// (the layer B visibility is exercised), the sky SH environment, and Lit output. Without a light the lit
// image is black, and no lit comparison would test anything.
void enableLighting(Renderer & renderer)
{
    Light sun;
    sun.type = LightType::Directional;
    sun.direction = glm::normalize(glm::vec3(-0.3f, -1.0f, -0.4f));
    sun.color = glm::vec3(1.0f);
    sun.intensity = 2.0f;
    sun.castsShadows = 1;
    renderer.setLights({sun});
    renderer.setEnvironment(EnvironmentLight::sky(glm::vec3(0.5f, 0.6f, 0.8f), glm::vec3(0.4f),
                                                  glm::vec3(0.15f), glm::vec3(0.0f, 1.0f, 0.0f)));
    ShadowSettings shadows = renderer.shadowSettings();
    shadows.mode = ShadowMode::RayTraced;
    shadows.raySamplesPerAxis = 1;
    shadows.sunAngularRadius = 0.0f;
    shadows.pointLightRadius = 0.0f;
    shadows.progressiveSamplesPerFrame = 0;
    shadows.cacheAcrossFrames = 1;
    renderer.setShadowSettings(shadows);
    LightingSettings lighting = renderer.lightingSettings();
    lighting.output = LightingOutput::Lit;
    lighting.background = glm::vec3(0.1f, 0.15f, 0.2f);
    lighting.exposure = 1.0f;
    renderer.setLightingSettings(lighting);
    renderer.setLightingEnabled(true);
}

// The lit error bound is tau + 1e-3, measured in the encoded (sRGB) output: the coarse shading of layer B
// is composed in linear light and encoded after it (plan 6, lit rule).
constexpr double kLitSlack = 1e-3;

// Plan 3.3 and 6 on a lit frame, against Off with the same lighting: the identity at 1e-6 (the lit image,
// the lit planes and the opaque layer), and the lit bound for each tau.
void checkLitAgainstOff(const std::string & label, Renderer & renderer, uint32_t msaa, bool expectActive)
{
    const Frame off = renderWith(renderer, msaa, 0, 0.5f, true);
    check(off.stats.shadingRateActive == 0 && coarseTexels(off.stats) == 0,
          label + ": lit Off reports shading-rate counters");
    // The comparisons below are meaningful only when the lit image has content (a black frame matches anything).
    double litPeak = 0.0;
    for (size_t i = 0; i < off.image.size(); i += 4)
    {
        litPeak = std::max(litPeak, static_cast<double>(std::max(off.image[i], std::max(off.image[i + 1], off.image[i + 2]))));
    }
    check(litPeak > 0.2, strf("%s msaa=%u: the lit Off image is nearly black (peak %.4f)", label.c_str(), msaa, litPeak));

    const Frame tiny = renderWith(renderer, msaa, 1, kTauFloor, true);
    check(bitIdentical(tiny.image, off.image), label + ": lit Adaptive at tau 1e-6 is not bit-identical to Off");
    check(layerGeometryIdentical(tiny.layer, off.layer),
          label + ": lit opaque depth or coverage differs from Off at tau 1e-6");
    check(litPlanesIdentical(tiny.litLayer, off.litLayer),
          label + ": lit layer B, emission or Tf differs from Off at tau 1e-6");
    if (expectActive)
    {
        check(tiny.stats.shadingRateActive == 1, label + ": lit shadingRateActive is 0 on a supporting device");
    }

    for (const float tau : kTaus)
    {
        const Frame adaptive = renderWith(renderer, msaa, 1, tau, true);
        const double err = maxAbsDiff(adaptive.image, off.image);
        const size_t differ = differingPixels(adaptive.image, off.image);
        note(strf("%s msaa=%u tau=%.2f maxErr=%.6g (bound %.3f) differingPixels=%zu coarse2x2=%u coarse4x4=%u "
                  "layerB planesMaxDiff=%.6g",
                  label.c_str(), msaa, static_cast<double>(tau), err, static_cast<double>(tau) + kLitSlack, differ,
                  adaptive.stats.coarseTexels2x2, adaptive.stats.coarseTexels4x4,
                  maxAbsDiffPlanes(adaptive.litLayer, off.litLayer)));
        check(err <= static_cast<double>(tau) + kLitSlack,
              strf("%s msaa=%u tau=%.2f: lit max error %.6g exceeds tau + 1e-3", label.c_str(), msaa,
                   static_cast<double>(tau), err));
        check(layerGeometryIdentical(adaptive.layer, off.layer),
              strf("%s msaa=%u tau=%.2f: lit opaque depth or coverage differs from Off", label.c_str(), msaa,
                   static_cast<double>(tau)));
        if (expectActive)
        {
            check(adaptive.stats.shadingRateActive == 1,
                  strf("%s msaa=%u tau=%.2f: lit shadingRateActive is 0", label.c_str(), msaa,
                       static_cast<double>(tau)));
        }
    }
}

// Lit frames: a mesh-only frame (no splat stop, so Tf comes from the clear), textured fog over the mesh, and
// fog with a BLEND pane (the lit transparent pass runs before the lit shaded pass). At MSAA 1 and 4.
void runLitCases(const GaussianSet & fog, uint32_t msaa, bool expectActive)
{
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), nullptr, texturedScene(false));
        enableLighting(*renderer);
        checkLitAgainstOff("lit mesh-only", *renderer, msaa, expectActive);
        renderer->setLightingEnabled(false);
    }
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, texturedScene(false));
        enableLighting(*renderer);
        checkLitAgainstOff("lit fog+mesh", *renderer, msaa, expectActive);
        // The rate must coarsen somewhere at the loosest threshold (reported as a failure otherwise).
        const Frame loose = renderWith(*renderer, msaa, 1, 1.0f, true);
        check(!expectActive || coarseTexels(loose.stats) > 0,
              strf("lit fog+mesh msaa=%u: no coarse texels at tau 1.0", msaa));
        renderer->setLightingEnabled(false);
    }
    {
        auto renderer = makeRenderer(kWidth, kHeight);
        loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, texturedScene(true));
        enableLighting(*renderer);
        checkLitAgainstOff("lit fog+mesh+pane", *renderer, msaa, expectActive);
        renderer->setLightingEnabled(false);
    }
}

// A lit resize: the lit identity at 1e-6 and the lit bound at the new size.
void runLitResizeCase(const GaussianSet & fog, bool expectActive)
{
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, texturedScene(false));
    enableLighting(*renderer);
    const Frame first = renderWith(*renderer, 1, 1, 0.2f, true);
    check(first.stats.shadingRateActive == (expectActive ? 1u : 0u), "lit resize: first frame shadingRateActive");
    renderer->setImageSize(kWidth2, kHeight2);
    renderer->setCamera(makeIdentityCamera(kWidth2, kHeight2));
    const Frame off = renderWith(*renderer, 1, 0, 0.5f, true);
    const Frame tiny = renderWith(*renderer, 1, 1, kTauFloor, true);
    check(bitIdentical(tiny.image, off.image), "lit resize: Adaptive at 1e-6 is not bit-identical to Off at the new size");
    check(litPlanesIdentical(tiny.litLayer, off.litLayer), "lit resize: lit planes differ from Off at 1e-6");
    const Frame adaptive = renderWith(*renderer, 1, 1, 0.2f, true);
    const double err = maxAbsDiff(adaptive.image, off.image);
    note(strf("lit resize %ux%u tau=0.20 maxErr=%.6g", kWidth2, kHeight2, err));
    check(err <= 0.2 + kLitSlack, strf("lit resize: max error %.6g exceeds tau + 1e-3 at the new size", err));
    renderer->setLightingEnabled(false);
}

// WeightedOIT frames (plan 3.11, 6): the BLEND pane is accumulated, the rate weight is Tf R Tm cov. Against
// the WeightedOIT Off frame: tau 1e-6 bit-identical, the opaque layer identical, and error at most tau.
void runOitCases(const GaussianSet & fog, uint32_t msaa, bool expectActive)
{
    const auto oit = MeshTransparencyMode::WeightedOIT;
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, texturedScene(true));
    const Frame off = renderWith(*renderer, msaa, 0, 0.5f, false, oit);
    check(off.stats.effectiveTransparencyMode == static_cast<uint32_t>(oit) && off.stats.transparentDraws > 0,
          strf("WeightedOIT msaa=%u: the Off frame did not run WeightedOIT", msaa));
    const Frame tiny = renderWith(*renderer, msaa, 1, kTauFloor, false, oit);
    check(bitIdentical(tiny.image, off.image),
          strf("WeightedOIT msaa=%u: Adaptive at 1e-6 is not bit-identical to Off", msaa));
    check(layerGeometryIdentical(tiny.layer, off.layer),
          strf("WeightedOIT msaa=%u: opaque depth or coverage differs from Off at 1e-6", msaa));
    check(tiny.stats.effectiveTransparencyMode == static_cast<uint32_t>(oit),
          strf("WeightedOIT msaa=%u: the Adaptive frame did not run WeightedOIT", msaa));
    if (expectActive)
    {
        check(tiny.stats.shadingRateActive == 1, strf("WeightedOIT msaa=%u: shadingRateActive is 0", msaa));
    }
    for (const float tau : kTaus)
    {
        const Frame adaptive = renderWith(*renderer, msaa, 1, tau, false, oit);
        const double err = maxAbsDiff(adaptive.image, off.image);
        note(strf("WeightedOIT msaa=%u tau=%.2f maxErr=%.6g differingPixels=%zu coarse2x2=%u coarse4x4=%u",
                  msaa, static_cast<double>(tau), err, differingPixels(adaptive.image, off.image),
                  adaptive.stats.coarseTexels2x2, adaptive.stats.coarseTexels4x4));
        check(err <= static_cast<double>(tau),
              strf("WeightedOIT msaa=%u tau=%.2f: max error %.6g exceeds tau", msaa, static_cast<double>(tau), err));
        check(layerGeometryIdentical(adaptive.layer, off.layer),
              strf("WeightedOIT msaa=%u tau=%.2f: opaque depth or coverage differs from Off", msaa,
                   static_cast<double>(tau)));
        if (expectActive)
        {
            check(adaptive.stats.shadingRateActive == 1,
                  strf("WeightedOIT msaa=%u tau=%.2f: shadingRateActive is 0", msaa, static_cast<double>(tau)));
        }
    }
}

// The modes that stay Off in 1.2 (named limitations): the Stochastic sort and a Differentiable forward
// render exactly as Off with shadingRateActive 0. Each Off and Adaptive frame is on its own renderer, so the
// Stochastic history of one does not reach the other.
void runStayOffCases(const GaussianSet & fog)
{
    const MeshScene mesh = texturedScene(true);
    struct Mode
    {
        const char * name;
        SortMode sort;
        RenderMode render;
    };
    const Mode modes[] = {{"Stochastic", SortMode::Stochastic, RenderMode::Viewer},
                          {"Differentiable", SortMode::Default, RenderMode::Differentiable}};
    for (const Mode & mode : modes)
    {
        auto offRenderer = makeRenderer(kWidth, kHeight);
        loadScene(*offRenderer, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
        const Frame off = renderWith(*offRenderer, 1, 0, 0.5f, false, MeshTransparencyMode::SortedLists, mode.sort,
                                     mode.render);

        auto onRenderer = makeRenderer(kWidth, kHeight);
        loadScene(*onRenderer, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
        const Frame adaptive = renderWith(*onRenderer, 1, 1, 0.2f, false, MeshTransparencyMode::SortedLists,
                                          mode.sort, mode.render);
        check(bitIdentical(adaptive.image, off.image),
              strf("%s: Adaptive is not bit-identical to Off (the mode stays Off)", mode.name));
        check(adaptive.stats.shadingRateActive == 0 && coarseTexels(adaptive.stats) == 0,
              strf("%s: Adaptive reports shading-rate counters (the mode stays Off)", mode.name));
    }
}

// Resize reallocates the rate image: the identity and the bound hold at the new size.
void runResizeCase(const GaussianSet & fog, bool expectActive)
{
    const MeshScene mesh = texturedScene(false);
    auto renderer = makeRenderer(kWidth, kHeight);
    loadScene(*renderer, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
    const Frame first = renderWith(*renderer, 1, 1, 0.2f);
    check(first.stats.shadingRateActive == (expectActive ? 1u : 0u), "resize: first frame shadingRateActive");

    renderer->setImageSize(kWidth2, kHeight2);
    renderer->setCamera(makeIdentityCamera(kWidth2, kHeight2));
    const Frame off = renderWith(*renderer, 1, 0, 0.5f);
    const Frame tiny = renderWith(*renderer, 1, 1, kTauFloor);
    check(bitIdentical(tiny.image, off.image), "resize: Adaptive at 1e-6 is not bit-identical to Off at the new size");
    const Frame adaptive = renderWith(*renderer, 1, 1, 0.2f);
    const double err = maxAbsDiff(adaptive.image, off.image);
    note(strf("resize %ux%u tau=0.20 maxErr=%.6g differingPixels=%zu", kWidth2, kHeight2, err,
              differingPixels(adaptive.image, off.image)));
    check(err <= 0.2, strf("resize: max error %.6g exceeds tau 0.2 at the new size", err));
}

// A renderer that borrows the device without declaring fragmentShadingRate renders Adaptive as Off.
void runFallbackCase(const GaussianSet & fog)
{
    const MeshScene mesh = texturedScene(false);
    auto owner = makeRenderer(kWidth, kHeight);
    EnabledDeviceFeatures declared = owner->enabledDeviceFeatures();
    declared.fragmentShadingRate = false;
    const VulkanContext context = owner->vulkanContext();

    auto borrowed = std::make_unique<Renderer>(kWidth, kHeight, DepthLayout::None);
    borrowed->initializeBorrowed(context, declared, testShaderDir());
    loadScene(*borrowed, makeIdentityCamera(kWidth, kHeight), &fog, mesh);
    const Frame off = renderWith(*borrowed, 1, 0, 0.5f);
    const Frame adaptive = renderWith(*borrowed, 1, 1, 0.2f);
    check(bitIdentical(adaptive.image, off.image), "fallback: borrowed Adaptive is not bit-identical to Off");
    check(adaptive.stats.shadingRateActive == 0 && coarseTexels(adaptive.stats) == 0,
          "fallback: borrowed Adaptive reports shading-rate counters");
    check(layerGeometryIdentical(adaptive.layer, off.layer), "fallback: borrowed opaque layer differs");
    note("fallback: borrowed renderer without fragmentShadingRate renders Adaptive as Off");
    borrowed->shutdown();
    borrowed.reset();
    owner->shutdown();
}

} // namespace

int main()
{
    try
    {
        auto probe = makeRenderer(kWidth, kHeight);
        const DeviceFeatures & features = probe->sabercatDevice().features();
        const bool expectActive = features.fragmentShadingRate;
        note(strf("device: fragmentShadingRate=%d texel=%ux%u (16x16 expected on NVIDIA, 8x8 on AMD)",
                  features.fragmentShadingRate ? 1 : 0, features.shadingRateTexelWidth,
                  features.shadingRateTexelHeight));
        check(!expectActive || features.shadingRateTexelWidth == 16 || features.shadingRateTexelWidth == 8,
              "texel size is neither 16 nor 8");
        probe.reset();

        if (!expectActive)
        {
            std::printf("[SKIP] device has no fragmentShadingRate: only the fallback case runs\n");
        }

        const GaussianSet fog = fogCloud();
        const MeshScene opaque = texturedScene(false);
        for (const uint32_t msaa : {1u, 4u})
        {
            if (expectActive)
            {
                runOpaqueCases(opaque, fog, msaa, true);
            }
        }
        if (expectActive)
        {
            runTransparentCase(fog, 1, true, false);
            runTransparentCase(fog, 4, true, false);
            runTransparentCase(fog, 4, true, true);
            runResizeCase(fog, true);
            runStageTimingCase(fog, 1);
            runStageTimingCase(fog, 4);
        }
        if (expectActive)
        {
            for (const uint32_t msaa : {1u, 4u})
            {
                runLitCases(fog, msaa, true);
                runOitCases(fog, msaa, true);
            }
            runLitResizeCase(fog, true);
        }
        runStayOffCases(fog);
        runFallbackCase(fog);
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] exception: %s\n", e.what());
        ++g_failures;
    }

    std::printf("mesh_vrs_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
