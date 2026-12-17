// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Host mirror of shaders/mesh_shadow_common.slangh and the shadow kernels of the two-layer path
// (plan 3.3, 8.9 P7): the geometry records, the parameter blocks, the push constants and the instance
// masks. Field order, sizes and offsets are identical to the Slang structs, and the static_asserts
// below pin them. Internal, not ABI. The binding tables are in the shader headers.

#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sabercat::mesh_shadow
{

// Receiver layers, the push constant `layer` of every kernel here.
constexpr uint32_t kLayerA = 0; // G-buffer receiver
constexpr uint32_t kLayerB = 1; // dO of opaqueDC with the normal of layer B0

// Instance masks of the scene acceleration structure (plan 3.3). The Gaussian BLAS is 0x01, the
// opaque triangle BLAS 0x02 and the non-opaque (MASK and BLEND) triangle BLAS 0x04.
constexpr uint32_t kInstanceMaskGaussian = 0x01u;
constexpr uint32_t kInstanceMaskOpaque = 0x02u;
constexpr uint32_t kInstanceMaskNonOpaque = 0x04u;

// Query masks of shadow_rt_mesh: query 1 traces the opaque triangles, query 2 the Gaussians and the
// non-opaque triangles.
constexpr uint32_t kQueryMaskOpaque = kInstanceMaskOpaque;
constexpr uint32_t kQueryMaskTransmittance = kInstanceMaskGaussian | kInstanceMaskNonOpaque;

// Geometry record of one non-opaque triangle geometry, 16 B. The ray query gives the record as
// geometry[instanceCustomIndex + geometryIndex] (shaders/mesh_shadow_common.slangh).
struct MeshShadowGeometryGpu
{
    uint32_t instance;   // 0: MeshInstanceGpu index of the owning instance (host bookkeeping, not read)
    uint32_t firstIndex; // 4: first entry of the primitive in the global index buffer
    uint32_t baseVertex; // 8: added to each index before it addresses MeshVertexGpu[]
    uint32_t materialId; // 12: index into MeshMaterialGpu[]
};
static_assert(sizeof(MeshShadowGeometryGpu) == 16);
static_assert(offsetof(MeshShadowGeometryGpu, firstIndex) == 4);
static_assert(offsetof(MeshShadowGeometryGpu, baseVertex) == 8);
static_assert(offsetof(MeshShadowGeometryGpu, materialId) == 12);
static_assert(std::is_trivially_copyable_v<MeshShadowGeometryGpu>);

// Push constant of shadow_rt_mesh, shadow_pcss_mesh and shadow_upsample_mesh's layer field.
struct MeshShadowLayerPush
{
    uint32_t layer; // 0: kLayerA or kLayerB
};
static_assert(sizeof(MeshShadowLayerPush) == 4);
static_assert(std::is_trivially_copyable_v<MeshShadowLayerPush>);

// shadow_rt_mesh parameters, a storage buffer with one element. The fields of shadow_rt.slang's
// RayShadowParams, with `layer` renamed lightLayer, and meshShadowBias and three pads appended. 208 B.
struct RayShadowMeshParams
{
    glm::mat4 receiverCameraToWorld; // 0
    glm::vec4 receiverIntrinsics;    // 64: fx, fy, cx, cy
    glm::vec4 lightPositionType;     // 80: xyz position; w = type (0 directional, 1 point, 2 rect)
    glm::vec4 lightDirection;        // 96: xyz direction the light travels (directional)
    glm::vec4 lightAxisX;            // 112: xyz axisX * halfWidth (rect)
    glm::vec4 lightAxisY;            // 128: xyz axisY * halfHeight (rect)
    uint32_t width;                  // 144
    uint32_t height;                 // 148
    uint32_t lightLayer;             // 152: [light][pixel] index of the light
    uint32_t samplesPerAxis;         // 156
    float lightSize;                 // 160
    float normalOffset;              // 164
    float rayLength;                 // 168
    uint32_t firstSample;            // 172
    uint32_t sampleCount;            // 176
    float minAlpha;                  // 180
    float minTransmittance;          // 184
    uint32_t downsample;             // 188
    float meshShadowBias;            // 192: layer B normal offset, max(meshShadowBias * dO, normalOffset)
    uint32_t pad0;                   // 196: zero
    uint32_t pad1;                   // 200: zero
    uint32_t pad2;                   // 204: zero
};
static_assert(sizeof(RayShadowMeshParams) == 208);
static_assert(offsetof(RayShadowMeshParams, receiverIntrinsics) == 64);
static_assert(offsetof(RayShadowMeshParams, lightPositionType) == 80);
static_assert(offsetof(RayShadowMeshParams, lightAxisY) == 128);
static_assert(offsetof(RayShadowMeshParams, width) == 144);
static_assert(offsetof(RayShadowMeshParams, lightLayer) == 152);
static_assert(offsetof(RayShadowMeshParams, firstSample) == 172);
static_assert(offsetof(RayShadowMeshParams, minAlpha) == 180);
static_assert(offsetof(RayShadowMeshParams, downsample) == 188);
static_assert(offsetof(RayShadowMeshParams, meshShadowBias) == 192);
static_assert(std::is_trivially_copyable_v<RayShadowMeshParams>);

// shadow_pcss_mesh parameters, a storage buffer with one element. shadow_pcss.slang's ShadowParams with
// `layer` renamed lightLayer, and meshShadowBias and three pads appended. 224 B.
struct MeshShadowPcssParams
{
    glm::mat4 receiverCameraToWorld; // 0
    glm::mat4 lightWorldToCamera;    // 64
    glm::vec4 receiverIntrinsics;    // 128: fx, fy, cx, cy
    glm::vec4 lightIntrinsics;       // 144: fx, fy, cx, cy
    uint32_t width;                  // 160
    uint32_t height;                 // 164
    uint32_t mapWidth;               // 168
    uint32_t mapHeight;              // 172
    uint32_t lightLayer;             // 176
    uint32_t blockerSamplesPerAxis;  // 180
    uint32_t filterSamplesPerAxis;   // 184
    uint32_t directional;            // 188
    float lightSize;                 // 192
    float depthBias;                 // 196
    float normalOffset;              // 200
    float maxFilterTexels;           // 204
    float meshShadowBias;            // 208
    uint32_t pad0;                   // 212: zero
    uint32_t pad1;                   // 216: zero
    uint32_t pad2;                   // 220: zero
};
static_assert(sizeof(MeshShadowPcssParams) == 224);
static_assert(offsetof(MeshShadowPcssParams, lightWorldToCamera) == 64);
static_assert(offsetof(MeshShadowPcssParams, lightIntrinsics) == 144);
static_assert(offsetof(MeshShadowPcssParams, lightLayer) == 176);
static_assert(offsetof(MeshShadowPcssParams, maxFilterTexels) == 204);
static_assert(offsetof(MeshShadowPcssParams, meshShadowBias) == 208);
static_assert(std::is_trivially_copyable_v<MeshShadowPcssParams>);

// shadow_map_mesh push constant, 16 B. The merged map has mapWidth x mapHeight texels.
struct MeshShadowMapPush
{
    uint32_t width;      // 0
    uint32_t height;     // 4
    float nearDepth;     // 8: the light camera's MeshFrameParams::nearDepth
    uint32_t pad0;       // 12: zero
};
static_assert(sizeof(MeshShadowMapPush) == 16);
static_assert(offsetof(MeshShadowMapPush, nearDepth) == 8);
static_assert(std::is_trivially_copyable_v<MeshShadowMapPush>);

// shadow_upsample_mesh push constant, 20 B. The fields of shadow_upsample.slang's UpsampleParams, with
// layer appended (the receiver planes that the edge-aware blend reads).
struct MeshUpsamplePush
{
    uint32_t width;      // 0
    uint32_t height;     // 4
    uint32_t lightLayer; // 8
    uint32_t downsample; // 12
    uint32_t layer;      // 16: kLayerA or kLayerB
};
static_assert(sizeof(MeshUpsamplePush) == 20);
static_assert(offsetof(MeshUpsamplePush, layer) == 16);
static_assert(std::is_trivially_copyable_v<MeshUpsamplePush>);

// visibility_splat_mesh reads the SplatLight and SplatParams records of visibility_splat.slang, unchanged,
// and mesh_common.slangh's MeshLayerParams (16 B) for the front rule.

} // namespace sabercat::mesh_shadow
