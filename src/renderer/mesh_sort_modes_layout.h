// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Host mirror of shaders/mesh_sort_modes_common.slangh: the descriptor binding numbers and
// the shared-memory footprint of the window and stochastic kernels with a triangle layer.
// The record types are those of mesh_gpu_layout.h (MeshLayerParams, MeshFragmentGpu), which
// static_assert their own sizes. These numbers are internal, not ABI.

#pragma once

#include "mesh_gpu_layout.h"

#include <cstdint>

namespace sabercat::mesh_sort_gpu
{

// tile_rasterize_window_mesh_k8/_k16/_k32 (set 0). 0-5 are the tile_rasterize_window numbers.
constexpr uint32_t kWindowMeshLayerBinding = 6;          // uniform buffer, MeshLayerParams
constexpr uint32_t kWindowMeshOpaqueBinding = 7;         // storage image, RG32F MeshOpaqueDC
constexpr uint32_t kWindowMeshTransmittanceBinding = 8;  // storage image, R32F Tf (written)

// tile_rasterize_stochastic_mesh_s4/_s8 (set 0). 0-7 are the tile_rasterize_stochastic numbers.
constexpr uint32_t kStochMeshOpaqueBinding = 8;          // storage image, RG32F MeshOpaqueDC
constexpr uint32_t kStochMeshOpaqueColorBinding = 9;     // sampled image, RGBA16F T0 (mesh_resolve)
constexpr uint32_t kStochMeshTransmittanceBinding = 10;  // storage image, R32F Tf (written as 0)
constexpr uint32_t kStochMeshFragmentBinding = mesh_gpu::kMeshFragmentBinding; // 11, MeshFragmentGpu[]

// Shared memory of the 16x16 tile kernels, in bytes (groupshared, per shaders/
// mesh_sort_modes_common.slangh). Each staged candidate is 80 B: index 4, center 8, conic 12,
// alpha 4, depth 4, and the 12 ray-form floats 48. The vec3 arrays are counted at a 12 B stride, as
// the SPIR-V gives them; a driver that pads them to 16 B gives 21508 B (window) and 22528 B
// (stochastic), still under the limit.
constexpr uint32_t kTileThreads = 256;
constexpr uint32_t kStagedCandidateBytes = 4 + 8 + 12 + 4 + 4 + 48;
constexpr uint32_t kWindowMeshSharedBytes = kTileThreads * kStagedCandidateBytes + 4; // + doneCount
constexpr uint32_t kStochMeshSharedBytes = kTileThreads * (kStagedCandidateBytes + 4); // + batchPixel
constexpr uint32_t kSharedMemoryLimitBytes = 32768; // 32 KB, the limit of plan C21

static_assert(kWindowMeshSharedBytes == 20484);
static_assert(kStochMeshSharedBytes == 21504);
static_assert(kWindowMeshSharedBytes <= kSharedMemoryLimitBytes);
static_assert(kStochMeshSharedBytes <= kSharedMemoryLimitBytes);
static_assert(kWindowMeshLayerBinding == 6 && kWindowMeshOpaqueBinding == 7 &&
              kWindowMeshTransmittanceBinding == 8);
static_assert(kStochMeshOpaqueBinding == 8 && kStochMeshOpaqueColorBinding == 9 &&
              kStochMeshTransmittanceBinding == 10 && kStochMeshFragmentBinding == 11);
static_assert(sizeof(mesh_gpu::MeshLayerParams) == 16);

} // namespace sabercat::mesh_sort_gpu
