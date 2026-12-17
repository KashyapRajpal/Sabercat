// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Host mirror of shaders/mesh_lit_common.slangh: the records and the descriptor binding numbers of
// the lit (two-layer) triangle passes, plan 3.3. The binding tables are in the Slang header. Field
// order, sizes and offsets are identical, and the static_asserts below pin them. Internal, not ABI.

#pragma once

#include "mesh_gpu_layout.h"

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sabercat::mesh_lit
{

// Lit payload binding, set 0. Shared by mesh_transparent_lit (write) and gbuffer_rasterize_mesh (read).
constexpr uint32_t kMeshLitExtraBinding = 14; // storage buffer, MeshLitExtraGpu[]

// mesh_opaque_lit and mesh_transparent_lit set 0 frame data. The frame uniform is MeshLitFrameParams.
constexpr uint32_t kMeshLitFrameBinding = 0;

// mesh_resolve_lit bindings (set 0).
constexpr uint32_t kResolveLitDepthBinding = 0;   // sampled image, 1x D32 depth
constexpr uint32_t kResolveLitT1Binding = 1;      // sampled image, RGBA16F T1
constexpr uint32_t kResolveLitT2Binding = 2;      // sampled image, RGBA16F T2
constexpr uint32_t kResolveLitT3Binding = 3;      // sampled image, RGBA16F T3
constexpr uint32_t kResolveLitOpaqueBinding = 4;  // storage image, RG32F opaqueDC
constexpr uint32_t kResolveLitLayerB0Binding = 5; // storage image, RGBA32F layer B0
constexpr uint32_t kResolveLitLayerB1Binding = 6; // storage image, RGBA32F layer B1
constexpr uint32_t kResolveLitLayerB2Binding = 7; // storage image, RGBA32F layer B2

// gbuffer_rasterize_mesh bindings (set 0). 0-2 are the tile_rasterize numbers, 9-12 those of tile_rasterize_mesh.
constexpr uint32_t kGbufferMeshProjectedBinding = 0;        // storage buffer, ProjectedGaussian[]
constexpr uint32_t kGbufferMeshSortedValuesBinding = 1;     // storage buffer, uint
constexpr uint32_t kGbufferMeshTileRangesBinding = 2;       // storage buffer, uint2
constexpr uint32_t kGbufferMeshSurfelsBinding = 3;          // storage buffer, Surfel[]
constexpr uint32_t kGbufferMeshPlane1Binding = 4;           // storage buffer, layer A plane 1
constexpr uint32_t kGbufferMeshPlane2Binding = 5;           // storage buffer, layer A plane 2
constexpr uint32_t kGbufferMeshPlane3Binding = 6;           // storage buffer, layer A plane 3
constexpr uint32_t kGbufferMeshPlane4Binding = 7;           // storage buffer, layer A plane 4 (emission)
constexpr uint32_t kGbufferMeshLayerBinding = 9;            // uniform buffer, MeshLayerParams
constexpr uint32_t kGbufferMeshOpaqueBinding = 10;          // storage image, RG32F opaqueDC
constexpr uint32_t kGbufferMeshFragmentBinding = 11;        // storage buffer, MeshFragmentGpu[]
constexpr uint32_t kGbufferMeshTransmittanceBinding = 12;   // storage image, R32F Tf

// deferred_lighting_mesh bindings (set 0). No push constant.
constexpr uint32_t kDeferredMeshPlane1Binding = 0;
constexpr uint32_t kDeferredMeshPlane2Binding = 1;
constexpr uint32_t kDeferredMeshPlane3Binding = 2;
constexpr uint32_t kDeferredMeshPlane4Binding = 3;
constexpr uint32_t kDeferredMeshLayerB0Binding = 4;         // storage image, RGBA32F
constexpr uint32_t kDeferredMeshLayerB1Binding = 5;         // storage image, RGBA32F
constexpr uint32_t kDeferredMeshLayerB2Binding = 6;         // storage image, RGBA32F
constexpr uint32_t kDeferredMeshOpaqueBinding = 7;          // storage image, RG32F opaqueDC
constexpr uint32_t kDeferredMeshTransmittanceBinding = 8;   // storage image, R32F Tf
constexpr uint32_t kDeferredMeshLightsBinding = 9;          // storage buffer, GpuLight[]
constexpr uint32_t kDeferredMeshParamsBinding = 10;         // storage buffer, LightingParams[1]
constexpr uint32_t kDeferredMeshVisibilityABinding = 11;    // storage buffer, float [light][pixel]
constexpr uint32_t kDeferredMeshVisibilityBBinding = 12;    // storage buffer, float [light][pixel]
constexpr uint32_t kDeferredMeshLitBufferBinding = 13;      // storage buffer, float4 row-major
constexpr uint32_t kDeferredMeshLitImageBinding = 14;       // storage image, RGBA32F

// Frame data of the lit opaque and transparent passes, the uniform buffer at binding 0. 112 B.
// The mesh_opaque frame data, then the world camera position for the double-sided flip.
struct MeshLitFrameParams
{
    mesh_gpu::MeshFrameParams frame; // 0, 96 B
    glm::vec4 cameraPosition;        // 96: xyz world camera position, w zero
};
static_assert(sizeof(MeshLitFrameParams) == 112);
static_assert(offsetof(MeshLitFrameParams, cameraPosition) == 96);
static_assert(std::is_trivially_copyable_v<MeshLitFrameParams>);

// Lit payload of one transparent fragment, 20 B, at the same index as MeshFragmentGpu.
struct MeshLitExtraGpu
{
    uint32_t normalOct;  // 0: octahedral unit normal, snorm16 x (low) and y (high)
    uint32_t baseRG;     // 4: packHalf2x16(base.r, base.g), linear
    uint32_t baseBRough; // 8: packHalf2x16(base.b, roughness)
    uint32_t metalEmisR; // 12: packHalf2x16(metallic, emissive.r)
    uint32_t emisGB;     // 16: packHalf2x16(emissive.g, emissive.b)
};
static_assert(sizeof(MeshLitExtraGpu) == 20);
static_assert(offsetof(MeshLitExtraGpu, baseBRough) == 8);
static_assert(offsetof(MeshLitExtraGpu, metalEmisR) == 12);
static_assert(offsetof(MeshLitExtraGpu, emisGB) == 16);
static_assert(std::is_trivially_copyable_v<MeshLitExtraGpu>);

// Layer A: four float4 planes per pixel (storage buffers). Layer B: three RGBA32F images per pixel.
// Both are defined in shaders/mesh_lit_common.slangh.

// Visibility layers, one per light: [light][pixel] floats for each of visibilityA and visibilityB.
// Mirrors SABERCAT_MAX_LIGHTS in shaders/config.slangh, and the host allocates kMeshLitMaxLights layers.
constexpr uint32_t kMeshLitMaxLights = 8;

} // namespace sabercat::mesh_lit
