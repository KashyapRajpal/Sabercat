// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Host mirror of shaders/mesh_oit_common.slangh: the records, counter words, descriptor binding
// numbers and clear values of the weighted blended OIT passes (plan 3.11). Field order, sizes and
// offsets are identical to the Slang structs, and the static_asserts below pin them. The records
// are internal, not ABI. The mesh_gpu_layout.h records that the OIT passes share (MeshFrameParams,
// MeshInstanceGpu, MeshMaterialGpu, MeshVertexGpu, MeshDrawPush, MeshLayerParams, MeshCompositePush)
// are used unchanged.

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sabercat::mesh_gpu
{

// Descriptor set numbers, as mesh_gpu_layout.h.
constexpr uint32_t kMeshOitFrameSet = 0;
constexpr uint32_t kMeshOitMaterialSet = 1;

// mesh_transparent_oit (set 0).
constexpr uint32_t kMeshOitParamsBinding = 4;               // uniform buffer, MeshOitParams
constexpr uint32_t kMeshOitTransparentZNearBinding = 5;     // storage image R32_UINT, zNear
constexpr uint32_t kMeshOitTransparentCounterBinding = 6;   // storage buffer RW, counter block

// tile_rasterize_mesh_oit (set 0). Bindings 0-2 are the tile_rasterize numbers.
constexpr uint32_t kMeshOitRasterFrontBinding = 3;    // storage image RGBA32F, out0 (C_f, T_f)
constexpr uint32_t kMeshOitRasterMiddleBinding = 4;   // storage image RGBA32F, out1 (M, T_m)
constexpr uint32_t kMeshOitRasterBehindBinding = 5;   // storage image R32F, out2 (1 - cov) T_b
constexpr uint32_t kMeshOitRasterBatchesBinding = 6;  // storage buffer RW, batchesFetched
constexpr uint32_t kMeshOitRasterZNearBinding = 7;    // storage image R32_UINT, zNear
constexpr uint32_t kMeshOitRasterLayerBinding = 8;    // uniform buffer, MeshLayerParams
constexpr uint32_t kMeshOitRasterOpaqueBinding = 9;   // storage image RG32F, MeshOpaqueDC

// mesh_composite_oit (set 0).
constexpr uint32_t kMeshOitCompositeAccumBinding = 0;      // sampled image RGBA16F, resolved accum
constexpr uint32_t kMeshOitCompositeRevealageBinding = 1;  // sampled image R16F, resolved revealage
constexpr uint32_t kMeshOitCompositeFrontBinding = 2;      // sampled image RGBA32F, out0
constexpr uint32_t kMeshOitCompositeMiddleBinding = 3;     // sampled image RGBA32F, out1
constexpr uint32_t kMeshOitCompositeBehindBinding = 4;     // sampled image R32F, out2
constexpr uint32_t kMeshOitCompositeColorBinding = 5;      // sampled image RGBA16F, T0
constexpr uint32_t kMeshOitCompositeOutputBinding = 6;     // storage buffer, float4 output
constexpr uint32_t kMeshOitCompositeImageBinding = 7;      // storage image RGBA32F, outputImage
constexpr uint32_t kMeshOitCompositeCounterBinding = 8;    // storage buffer RW, counter block

// MeshOitParams (binding 4 of mesh_transparent_oit), a uniform buffer. 16 B.
struct MeshOitParams
{
    float zLo;        // 0: max(nearDepth, smallest visible BLEND AABB camera depth)
    float invRange;   // 4: 1 / (zHi - zLo), after the zHi <= zLo * (1 + 1e-3) adjustment
    float nearDepth;  // 8: MeshRenderSettings::nearDepth
    uint32_t reserved; // 12: zero
};
static_assert(sizeof(MeshOitParams) == 16);
static_assert(offsetof(MeshOitParams, invRange) == 4);
static_assert(offsetof(MeshOitParams, nearDepth) == 8);
static_assert(offsetof(MeshOitParams, reserved) == 12);
static_assert(std::is_trivially_copyable_v<MeshOitParams>);

// The OIT counter block: eight uint32 words, 32 B, zeroed before each frame and read back after it.
constexpr uint32_t kMeshOitCounterRejectedFragments = 0; // mesh_transparent_oit: NaN or inf fragments
constexpr uint32_t kMeshOitCounterOverflowPixels = 1;    // mesh_composite_oit: accum overflowed fp16
constexpr uint32_t kMeshOitCounterWords = 8;
static_assert(kMeshOitCounterWords * sizeof(uint32_t) == 32);

// Clear values (plan 3.11.2). accum clears to (0, 0, 0, 0), revealage to 1 and zNear to asuint(+inf).
constexpr float kMeshOitRevealageClear = 1.0f;
constexpr uint32_t kMeshOitZNearClearBits = 0x7F800000u;
static_assert(std::bit_cast<uint32_t>(std::numeric_limits<float>::infinity()) == kMeshOitZNearClearBits);

} // namespace sabercat::mesh_gpu
