// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Host mirror of shaders/mesh_common.slangh: the GPU record layouts, flags and
// descriptor binding numbers of the triangle passes. Field order, sizes and
// offsets are identical to the Slang structs, and the static_asserts below pin
// them. These records are internal, not ABI.

#pragma once

#include <sabercat/mesh.h>

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sabercat::mesh_gpu
{

// Descriptor set numbers.
constexpr uint32_t kMeshFrameSet = 0;
constexpr uint32_t kMeshMaterialSet = 1;

// Raster bindings: set 0 frame data, set 1 the material base color texture.
constexpr uint32_t kMeshFrameBinding = 0;     // uniform buffer, MeshFrameParams
constexpr uint32_t kMeshInstanceBinding = 1;  // storage buffer, MeshInstanceGpu[]
constexpr uint32_t kMeshMaterialBinding = 2;  // storage buffer, MeshMaterialGpu[]
constexpr uint32_t kMeshVertexBinding = 3;    // storage buffer, MeshVertexGpu[]
constexpr uint32_t kMeshBaseColorBinding = 0; // combined image sampler, set 1

// Resolve bindings (set 0).
constexpr uint32_t kMeshResolveDepthBinding = 0;   // sampled image, 1x D32 depth
constexpr uint32_t kMeshResolveColorBinding = 1;   // sampled image, RGBA16F T0
constexpr uint32_t kMeshResolveOpaqueBinding = 2;  // storage image, RG32F MeshOpaqueDC

// Composite bindings (set 0).
constexpr uint32_t kMeshCompositeColorBinding = 0;         // sampled image, RGBA16F T0
constexpr uint32_t kMeshCompositeTransmittanceBinding = 1; // sampled image, R32F Tf
constexpr uint32_t kMeshCompositeOutputBinding = 2;        // storage buffer, float4 output
constexpr uint32_t kMeshCompositeImageBinding = 3;         // storage image, RGBA32F outputImage

// Values of the flags that mesh.h defines. The Slang constants repeat the same
// numbers, so these must stay equal to sabercat::kMeshInstance*.
constexpr uint32_t kMeshInstanceVisibleBit = 1u;
constexpr uint32_t kMeshInstanceFlipWindingBit = 2u;
static_assert(kMeshInstanceVisibleBit == sabercat::kMeshInstanceVisible);
static_assert(kMeshInstanceFlipWindingBit == sabercat::kMeshInstanceFlipWinding);

// MeshMaterialGpu::flagsAndSlot: low 16 bits are flags, high 16 bits the base
// texture index (kMeshMaterialNoTextureSlot when none).
constexpr uint32_t kMeshMaterialAlphaModeMask = 3u;  // bits 0-1, values of AlphaMode
constexpr uint32_t kMeshMaterialDoubleSided = 4u;    // bit 2
constexpr uint32_t kMeshMaterialHasBaseTexture = 8u; // bit 3
constexpr uint32_t kMeshMaterialFlagsMask = 0xFFFFu;
constexpr uint32_t kMeshMaterialTextureSlotShift = 16u;
constexpr uint32_t kMeshMaterialNoTextureSlot = 0xFFFFu;

// MeshDrawPush::flags.
constexpr uint32_t kMeshDrawDoubleSided = 1u;

// One vertex of sabercat::MeshVertex, read from a storage buffer.
struct MeshVertexGpu // 32 B
{
    float px;
    float py;
    float pz;
    float nx;
    float ny;
    float nz;
    float u;
    float v;
};
static_assert(sizeof(MeshVertexGpu) == 32);
static_assert(sizeof(MeshVertexGpu) == sizeof(sabercat::MeshVertex));
static_assert(offsetof(MeshVertexGpu, px) == 0);
static_assert(offsetof(MeshVertexGpu, nx) == 12);
static_assert(offsetof(MeshVertexGpu, u) == 24);
static_assert(std::is_trivially_copyable_v<MeshVertexGpu>);

// A placed instance: objectToWorld, then the cofactor of its upper 3x3 (computed
// on the host in double), then the mesh index and the kMeshInstance* flags.
// cof is row-major: cofRC is row R, column C.
struct MeshInstanceGpu // 112 B
{
    glm::mat4 objectToWorld; // 0
    float cof00;             // 64
    float cof01;
    float cof02;
    float cof10;
    float cof11;
    float cof12;
    float cof20;
    float cof21;
    float cof22;             // 96
    uint32_t mesh;           // 100
    uint32_t flags;          // 104
    uint32_t reserved;       // 108: zero
};
static_assert(sizeof(MeshInstanceGpu) == 112);
static_assert(offsetof(MeshInstanceGpu, objectToWorld) == 0);
static_assert(offsetof(MeshInstanceGpu, cof00) == 64);
static_assert(offsetof(MeshInstanceGpu, cof22) == 96);
static_assert(offsetof(MeshInstanceGpu, mesh) == 100);
static_assert(offsetof(MeshInstanceGpu, flags) == 104);
static_assert(offsetof(MeshInstanceGpu, reserved) == 108);
static_assert(std::is_trivially_copyable_v<MeshInstanceGpu>);

// Frame data of the raster pass, a uniform buffer. worldToCamera includes
// flipUpAxis, and fx, fy, cx, cy follow CameraUniforms.
struct MeshFrameParams // 96 B
{
    glm::mat4 worldToCamera; // 0
    float fx;                // 64
    float fy;                // 68
    float cx;                // 72
    float cy;                // 76
    uint32_t width;          // 80
    uint32_t height;         // 84
    float nearDepth;         // 88: MeshRenderSettings::nearDepth
    uint32_t sampleCount;    // 92: rasterization samples of the pass (mesh_transparent), 0 = 1
};
static_assert(sizeof(MeshFrameParams) == 96);
static_assert(offsetof(MeshFrameParams, worldToCamera) == 0);
static_assert(offsetof(MeshFrameParams, fx) == 64);
static_assert(offsetof(MeshFrameParams, cy) == 76);
static_assert(offsetof(MeshFrameParams, width) == 80);
static_assert(offsetof(MeshFrameParams, height) == 84);
static_assert(offsetof(MeshFrameParams, nearDepth) == 88);
static_assert(offsetof(MeshFrameParams, sampleCount) == 92);
static_assert(std::is_trivially_copyable_v<MeshFrameParams>);

// Minimal PBR material for the GPU. metallicRoughnessHalf2 is
// glm::packHalf2x16(metallic, roughness). The uv transform is the 2x3 affine
// u' = uvA*u + uvB*v + uvTx, v' = uvC*u + uvD*v + uvTy.
struct MeshMaterialGpu // 64 B
{
    glm::vec4 baseColorFactor;   // 0: linear rgb, alpha factor
    float emissiveR;             // 16
    float emissiveG;             // 20
    float emissiveB;             // 24
    float alphaCutoff;           // 28
    uint32_t metallicRoughnessHalf2; // 32
    uint32_t flagsAndSlot;       // 36
    float uvA;                   // 40
    float uvB;                   // 44
    float uvTx;                  // 48
    float uvC;                   // 52
    float uvD;                   // 56
    float uvTy;                  // 60
};
static_assert(sizeof(MeshMaterialGpu) == 64);
static_assert(offsetof(MeshMaterialGpu, baseColorFactor) == 0);
static_assert(offsetof(MeshMaterialGpu, emissiveR) == 16);
static_assert(offsetof(MeshMaterialGpu, alphaCutoff) == 28);
static_assert(offsetof(MeshMaterialGpu, metallicRoughnessHalf2) == 32);
static_assert(offsetof(MeshMaterialGpu, flagsAndSlot) == 36);
static_assert(offsetof(MeshMaterialGpu, uvA) == 40);
static_assert(offsetof(MeshMaterialGpu, uvTy) == 60);
static_assert(std::is_trivially_copyable_v<MeshMaterialGpu>);

// Raster draw push constant, 16 B, visible to vertex and fragment stages.
struct MeshDrawPush
{
    uint32_t instance; // 0
    uint32_t material; // 4
    uint32_t flags;    // 8: kMeshDrawDoubleSided
    uint32_t drawId;   // 12: MeshPrimitive index
};
static_assert(sizeof(MeshDrawPush) == 16);
static_assert(offsetof(MeshDrawPush, drawId) == 12);
static_assert(std::is_trivially_copyable_v<MeshDrawPush>);

// Push constant of the transparent draws (mesh_transparent, mesh_transparent_lit), 24 B. Not
// indexed: the vertex stage reads the index at firstIndex + SV_VertexID, then the vertex at that
// index + baseVertex. See shaders/mesh_common.slangh (MeshTransparentPush).
struct MeshTransparentPush
{
    uint32_t instance;   // 0
    uint32_t material;   // 4
    uint32_t flags;      // 8: kMeshDrawDoubleSided
    uint32_t drawId;     // 12: draw ordinal in the transparent pass
    uint32_t firstIndex; // 16: first index of the primitive in the index buffer
    int32_t baseVertex;  // 20: MeshPrimitive::baseVertex
};
static_assert(sizeof(MeshTransparentPush) == 24);
static_assert(offsetof(MeshTransparentPush, firstIndex) == 16);
static_assert(offsetof(MeshTransparentPush, baseVertex) == 20);
static_assert(std::is_trivially_copyable_v<MeshTransparentPush>);

// mesh_resolve push constant, 16 B.
struct MeshResolvePush
{
    uint32_t width;      // 0
    uint32_t height;     // 4
    uint32_t sampleCount; // 8: 1..8
    float nearDepth;     // 12
};
static_assert(sizeof(MeshResolvePush) == 16);
static_assert(offsetof(MeshResolvePush, nearDepth) == 12);
static_assert(std::is_trivially_copyable_v<MeshResolvePush>);

// mesh_composite push constant, 12 B.
struct MeshCompositePush
{
    uint32_t width;      // 0
    uint32_t height;     // 4
    uint32_t hasSplats;  // 8: 0 means S = 0 and Tf = 1
};
static_assert(sizeof(MeshCompositePush) == 12);
static_assert(offsetof(MeshCompositePush, hasSplats) == 8);
static_assert(std::is_trivially_copyable_v<MeshCompositePush>);

// shading_rate_build bindings (set 0, shaders/shading_rate_build.slang).
constexpr uint32_t kMeshRateTransmittanceBinding = 0; // storage image R32F, Tf
constexpr uint32_t kMeshRateOpaqueBinding = 1;        // storage image RG32F, MeshOpaqueDC
constexpr uint32_t kMeshRateImageBinding = 2;         // storage image R8_UINT, the rate image
constexpr uint32_t kMeshRateCountBinding = 3;         // storage buffer, uint counts[3]
constexpr uint32_t kMeshRatePrepassColorBinding = 4;  // sampled image RGBA, the prepass color (red: MASK fraction)
// The rate counts the host reads back: texels per rate class.
constexpr uint32_t kMeshRateCountOneByOne = 0;
constexpr uint32_t kMeshRateCountTwoByTwo = 1;
constexpr uint32_t kMeshRateCountFourByFour = 2;
constexpr std::size_t kMeshRateCountBytes = 3 * sizeof(uint32_t);

// shading_rate_build_oit bindings (set 0, shaders/shading_rate_build_oit.slang): the WeightedOIT
// segments, the accumulation pair that gates the revealage, the opaque DC, the rate image and counts.
constexpr uint32_t kMeshRateOitFrontBinding = 0;     // storage image RGBA32F, out0 (Tf in .a)
constexpr uint32_t kMeshRateOitMiddleBinding = 1;    // storage image RGBA32F, out1 (Tm in .a)
constexpr uint32_t kMeshRateOitAccumBinding = 2;     // sampled image RGBA16F, accum (acc.a > 1e-6 gate)
constexpr uint32_t kMeshRateOitRevealageBinding = 3; // sampled image R16F, revealage
constexpr uint32_t kMeshRateOitOpaqueBinding = 4;    // storage image RG32F, MeshOpaqueDC
constexpr uint32_t kMeshRateOitImageBinding = 5;     // storage image R8_UINT, the rate image
constexpr uint32_t kMeshRateOitCountBinding = 6;     // storage buffer, uint counts[3]
constexpr uint32_t kMeshRateOitPrepassColorBinding = 7; // sampled image RGBA, the prepass color (red: MASK fraction)

// shading_rate_build push constant, 32 B. Field order and sizes are the shader's ShadingRatePush.
struct MeshShadingRatePush
{
    uint32_t width;            // 0
    uint32_t height;           // 4
    uint32_t texelWidth;       // 8
    uint32_t texelHeight;      // 12
    float tau;                 // 16
    uint32_t supports4x4;      // 20: 0 or 1
    uint32_t useTransmittance; // 24: 0 or 1
    uint32_t useMask;          // 28: 0 or 1; 1 when the scene has a MASK material (the prepass red channel is read)
};
static_assert(sizeof(MeshShadingRatePush) == 32);
static_assert(offsetof(MeshShadingRatePush, tau) == 16);
static_assert(std::is_trivially_copyable_v<MeshShadingRatePush>);

// tile_rasterize_mesh bindings (set 0). Bindings 0-8 are the tile_rasterize numbers.
constexpr uint32_t kMeshRasterLayerBinding = 9;         // uniform buffer, MeshLayerParams
constexpr uint32_t kMeshRasterOpaqueBinding = 10;       // storage image, RG32F MeshOpaqueDC
constexpr uint32_t kMeshRasterTransmittanceBinding = 12; // storage image, R32F Tf

// MeshLayerParams::flags. Bit 0 is kMeshLayerHasFragments; the other bits are reserved, zero.
constexpr uint32_t kMeshLayerReservedFlags = 0u;
constexpr uint32_t kMeshLayerHasFragments = 1u; // the frame runs the transparent pass

// Per-frame parameters of the splat stop, a uniform buffer (binding 9). 16 B.
struct MeshLayerParams
{
    uint32_t flags;               // 0: kMeshLayerHasFragments | kMeshLayerReservedFlags
    float occlusionDepthBias;     // 4
    uint32_t reserved;            // 8: zero, not read (the fragment base is on the GPU)
    uint32_t keysMonotone;        // 12: 1 for Default, 0 for Stable and TileRayDepth
};
static_assert(sizeof(MeshLayerParams) == 16);
static_assert(offsetof(MeshLayerParams, occlusionDepthBias) == 4);
static_assert(offsetof(MeshLayerParams, reserved) == 8);
static_assert(offsetof(MeshLayerParams, keysMonotone) == 12);
static_assert(std::is_trivially_copyable_v<MeshLayerParams>);

// Fragment bindings (set 0), see shaders/mesh_common.slangh for the tables.
constexpr uint32_t kMeshFragmentBinding = 11;        // storage buffer, MeshFragmentGpu[]
constexpr uint32_t kMeshFragmentCounterBinding = 13; // storage buffer, the 32 B counter block
constexpr uint32_t kMeshFragmentTieBinding = 15;     // storage buffer, uint tie word per record
constexpr uint32_t kMeshIndexBinding = 16;           // storage buffer, uint32 index buffer (transparent)

// The tie word (shaders/mesh_common.slangh, meshFragmentTie): tie = ((draw << 20) | primitive) + 1.
// The draw ordinal has 12 bits and the primitive index 20. The host keeps the draw ordinal at
// most 4094 (so the +1 never wraps: at most 4095 transparent primitive draws per pass) and each
// primitive below 2^20 triangles, MeshPass::renderTransparent checks both.
constexpr uint32_t kMeshFragmentTiePrimitiveBits = 20;
constexpr uint32_t kMeshFragmentTiePrimitiveLimit = 1u << kMeshFragmentTiePrimitiveBits;
constexpr uint32_t kMeshFragmentTieMaxDraws = 4095;

// The counter block's word indices (shaders/mesh_common.slangh, kMeshFragmentCounter*).
constexpr uint32_t kMeshFragmentCounterRaw = 0;
constexpr uint32_t kMeshFragmentCounterCapacity = 1;
constexpr uint32_t kMeshFragmentCounterFragmentCount = 2;
constexpr uint32_t kMeshFragmentCounterDroppedCount = 3;
constexpr uint32_t kMeshFragmentCounterGroupsX = 4;
constexpr uint32_t kMeshFragmentCounterGroupsY = 5;
constexpr uint32_t kMeshFragmentCounterGroupsZ = 6;
constexpr uint32_t kMeshFragmentCounterRawReadback = 7;
constexpr std::size_t kMeshFragmentCounterBytes = 32;

// Tile entry value word: bit 31 marks a fragment, the low 31 bits are its index.
constexpr uint32_t kMeshFragmentValueBit = 0x80000000u;
constexpr uint32_t kMeshFragmentIndexMask = 0x7FFFFFFFu;

// Sort mode values that fragment_binning branches on, mirroring sabercat::SortMode.
constexpr uint32_t kMeshSortModeStable = 1u;
constexpr uint32_t kMeshSortModeStochastic = 5u;

// One fragment record, 16 B. depth is the linear camera depth d = -z, pixel = y * width + x,
// colorRG = packHalf2x16(r, g) and colorBA = packHalf2x16(b, a) of the display color, with the
// alpha already multiplied by the coverage.
struct MeshFragmentGpu
{
    float depth;        // 0
    uint32_t pixel;     // 4
    uint32_t colorRG;   // 8
    uint32_t colorBA;   // 12
};
static_assert(sizeof(MeshFragmentGpu) == 16);
static_assert(offsetof(MeshFragmentGpu, pixel) == 4);
static_assert(offsetof(MeshFragmentGpu, colorRG) == 8);
static_assert(offsetof(MeshFragmentGpu, colorBA) == 12);
static_assert(std::is_trivially_copyable_v<MeshFragmentGpu>);

// fragment_binning push constant, 16 B. fragmentBase is read from InstanceDispatch.pad0.
struct MeshFragmentBinningPush
{
    uint32_t sortMode;          // 0
    uint32_t width;             // 4
    uint32_t tilesX;            // 8
    float bucketsPerOctave;     // 12: SortSettings::stableBucketsPerOctave
};
static_assert(sizeof(MeshFragmentBinningPush) == 16);
static_assert(offsetof(MeshFragmentBinningPush, bucketsPerOctave) == 12);
static_assert(std::is_trivially_copyable_v<MeshFragmentBinningPush>);

// fragment_dispatch push constant, 4 B: the instance-sized buffers' capacity.
struct MeshFragmentDispatchPush
{
    uint32_t instanceCapacity;  // 0
};
static_assert(sizeof(MeshFragmentDispatchPush) == 4);
static_assert(std::is_trivially_copyable_v<MeshFragmentDispatchPush>);

} // namespace sabercat::mesh_gpu
