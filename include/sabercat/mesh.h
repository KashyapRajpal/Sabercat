// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sabercat/material.h>

#include <glm/glm.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sabercat
{

// One vertex of a triangle mesh in its rest pose. 32 B, no padding.
struct MeshVertex
{
    float position[3];
    float normal[3];
    float uv0[2];
};
static_assert(sizeof(MeshVertex) == 32, "MeshVertex must be 32 B");

// A run of triangle indices with one material. baseVertex is added to every index
// to address MeshScene::vertices.
struct MeshPrimitive // 16 B
{
    uint32_t firstIndex;
    uint32_t indexCount;
    uint32_t material;
    uint32_t baseVertex;
};
static_assert(sizeof(MeshPrimitive) == 16, "MeshPrimitive must be 16 B");

constexpr uint32_t kMeshInstanceVisible = 1u;
constexpr uint32_t kMeshInstanceFlipWinding = 2u; // set when det(objectToWorld) < 0

// A placed copy of a Mesh. Shared meshes are referenced by many instances, not copied.
struct MeshInstance // 80 B
{
    glm::mat4 objectToWorld{1.0f};
    uint32_t mesh;
    uint32_t flags = kMeshInstanceVisible;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(MeshInstance) == 80, "MeshInstance must be 80 B");

// A named group of primitives. Mesh::firstPrimitive indexes MeshScene::primitives.
struct Mesh
{
    std::string name;
    uint32_t firstPrimitive = 0;
    uint32_t primitiveCount = 0;
};

// Texture sampler state. Encoding:
//   wrapS, wrapT: 0 repeat, 1 clamp to edge, 2 mirrored repeat.
//   magFilter, minFilter: 0 nearest, 1 linear.
//   mipmap: 0 off, 1 on.
struct MeshSampler
{
    uint32_t wrapS = 0;
    uint32_t wrapT = 0;
    uint32_t magFilter = 1;
    uint32_t minFilter = 1;
    uint32_t mipmap = 1;
};

// A decoded 8-bit RGBA texture. Color is sRGB-encoded with straight alpha.
struct MeshTexture
{
    uint32_t width = 0;
    uint32_t height = 0;
    // Index into MeshScene::samplers. 0xFFFFFFFF selects the default sampler.
    uint32_t sampler = 0xFFFFFFFFu;
    std::vector<uint8_t> rgba8;
};

// Host-side triangle scene produced by the mesh readers. It holds no GPU state.
struct MeshScene
{
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Mesh> meshes;             // MeshInstance::mesh indexes this
    std::vector<MeshPrimitive> primitives; // Mesh::firstPrimitive indexes this
    std::vector<MeshInstance> instances;
    std::vector<Material> materials;
    std::vector<MeshTexture> textures;
    std::vector<MeshSampler> samplers;
    std::vector<std::string> warnings;
};

// Limits applied while reading meshes. Each limit is checked before the matching
// allocation, with a named error on violation. 64-bit fields come first so the
// struct has no interior padding.
struct MeshReadOptions
{
    uint64_t maxFileBytes = 4ull << 30;
    uint64_t maxVertices = 1ull << 28;
    uint64_t maxTriangles = 1ull << 28;
    uint64_t maxTexturePixels = 1ull << 26;
    uint64_t maxTotalTextureBytes = 2ull << 30;
    uint32_t maxMaterials = 65535;
    uint32_t maxTextures = 4096;
    uint32_t maxTextureDimension = 16384;
    uint32_t maxPolygonVertices = 1024;
    uint32_t maxNodeDepth = 256;
    // Rejects scene-relative references that escape the scene folder by
    // default. Setting this is an explicit opt-in.
    bool allowPathsOutsideSceneFolder = false;
};

// How transparent triangles are composited. SortedLists is the exact default.
// WeightedOIT is an opt-in approximation for unlit BLEND primitives.
enum class MeshTransparencyMode : uint32_t
{
    SortedLists = 0,
    WeightedOIT = 1,
};

// Mesh rendering settings. 32 B, no padding. Validate with
// validateMeshRenderSettings() before use.
struct MeshRenderSettings
{
    float nearDepth = 0.01f;            // (0, 0.2]
    float occlusionDepthBias = 0.0f;    // [0, inf), view-z units
    float meshShadowBias = 1e-4f;       // relative to view depth, [0, 0.1]
    float shadingRateThreshold = 0.05f; // tau in (0, 1]
    uint32_t msaaSamples = 1;           // 1, 2, 4 or 8, and at most the device limit
    // 0 Off, 1 Adaptive: lit or unlit, SortedLists or WeightedOIT. Named 1.2 limitations that render as Off
    // with shadingRateActive 0: the Stochastic sort (its splat stop folds the opaque color per sample before
    // the shaded pass can run, and it does not produce the front transmittance the rate needs), and the
    // Differentiable forward (it is for gradients).
    uint32_t shadingRate = 0;
    uint32_t maxTransparentFragments = 1u << 23; // [1, 2^28]; SortedLists only
    MeshTransparencyMode transparencyMode = MeshTransparencyMode::SortedLists;
};
static_assert(sizeof(MeshRenderSettings) == 32, "MeshRenderSettings must be 32 B");

// Throws std::invalid_argument naming the offending field if any setting is out
// of range. maxMsaaSamples is the device limit for msaaSamples.
void validateMeshRenderSettings(const MeshRenderSettings & settings, uint32_t maxMsaaSamples);

// Per-frame mesh counters. Every field is uint32_t, so the struct has no padding.
struct MeshFrameStats
{
    uint32_t visibleInstances = 0;
    uint32_t opaqueDraws = 0;
    uint32_t transparentDraws = 0;
    uint32_t transparentFragments = 0;
    uint32_t droppedFragments = 0;
    uint32_t fragmentCapacity = 0;
    uint32_t msaaSamples = 0;
    // 1 when the frame rendered Adaptive with the rate image. 0 when shadingRate was Off, or when Adaptive
    // was asked but the frame ran as Off (no fragmentShadingRate, a sample count without the 2x2 rate, the
    // Stochastic sort, or a Differentiable forward; see MeshRenderSettings::shadingRate).
    uint32_t shadingRateActive = 0;
    uint32_t coarseTexels2x2 = 0;
    uint32_t coarseTexels4x4 = 0;
    uint32_t texturedShadowAlpha = 0; // 0 or 1
    uint32_t regrowSubmissions = 0;
    uint32_t effectiveTransparencyMode = 0; // MeshTransparencyMode value
    uint32_t oitOverflowPixels = 0;
    uint32_t oitRejectedFragments = 0;
};
static_assert(sizeof(MeshFrameStats) == 60, "MeshFrameStats must be 60 B, all uint32_t");

// GPU stage timings of the last mesh frame, in milliseconds (plan 3.6). Each field is NaN
// when its stage did not run in that frame. The stages:
//   opaque          the opaque color and depth draw (Off), or the depth prepass (Adaptive)
//   resolve         mesh_resolve of the opaque layer
//   transparent     the sorted BLEND pass (SortedLists)
//   fragmentBinning always NaN in 1.2: the fragment dispatch and binning run inside the
//                   splat chain's ForwardPass submission, which is not split out
//   rateImage       shading_rate_build (Adaptive)
//   colorPass       the color passes of the frame, so the two modes compare: in Off the opaque draw
//                   interval (plus the lit opaque draw of a lit frame); in Adaptive the unlit shaded
//                   pass (plus the lit shaded pass of a lit frame)
//   composite       mesh_composite (SortedLists)
//   oitAccumulate   the WeightedOIT accumulation pass
//   oitComposite    the WeightedOIT composite
//   total           the sum of the valid stages above, where colorPass counts only in Adaptive
// The lit resolve is not timed in 1.2 (the lit color passes are). valid is false when timing is off or unsupported, and after
// a regrow re-ran the transparent pass or the splat chain. The 10 floats plus the bool give
// 44 B with 3 B of tail padding. The struct is not memcmp-compared.
struct MeshStageTimings
{
    float opaque = std::numeric_limits<float>::quiet_NaN();
    float resolve = std::numeric_limits<float>::quiet_NaN();
    float transparent = std::numeric_limits<float>::quiet_NaN();
    float fragmentBinning = std::numeric_limits<float>::quiet_NaN();
    float rateImage = std::numeric_limits<float>::quiet_NaN();
    float colorPass = std::numeric_limits<float>::quiet_NaN();
    float composite = std::numeric_limits<float>::quiet_NaN();
    float oitAccumulate = std::numeric_limits<float>::quiet_NaN();
    float oitComposite = std::numeric_limits<float>::quiet_NaN();
    float total = std::numeric_limits<float>::quiet_NaN();
    bool valid = false;
};
static_assert(sizeof(MeshStageTimings) == 44, "MeshStageTimings is 10 floats plus a bool");

// What a scene file holds, judged without loading it: splats, triangle meshes, or
// both. Filled by probeSceneContents() and GltfReader::probeContents().
struct SceneContents
{
    bool splats = false;
    bool meshes = false;
};

} // namespace sabercat
