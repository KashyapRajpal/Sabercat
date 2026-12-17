// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Merges the opaque triangles of a light view into the splat shadow map (plan 3.3, 8.9 P7).
//
// Inputs, both in the light camera's pixel grid (mapWidth x mapHeight, the same size as the map):
//   - splatMap: shadow_map.slang's output, float2 per texel (median splat depth d_s, final T_s),
//     linear view depth d = -z of the light camera, 1e30 where no splat crosses T = 0.5.
//   - triangleDepth: the depth image of mesh_depth.vert/frag rendered from the light camera with the
//     opaque and MASK-surviving triangles (BLEND is not drawn). It stores the reversed-Z value
//     z_ndc = nearDepth / d, so d = nearDepth / z_ndc, and z_ndc = 0 where no triangle covers the texel.
//
// Output (mergedMap, float2 per texel, row-major mapWidth, the format shadow_pcss_mesh reads):
//   x = min(d_s, d_t)          with d_t = nearDepth / z_ndc, or 1e30 when no triangle covers the texel
//   y = 0 where a triangle covers the texel (a T = 0 blocker), else T_s
// A triangle drops the light transmittance to zero at its depth, so the combined 0.5 crossing is at
// the smaller of the two crossing depths. The splat result is kept where no triangle covers the texel.
//
// Texel (x, y) of the depth image and of the splat map are the same light-view pixel: the depth
// pass uses the Vulkan pixel centers of mesh_common.slangh's projection (+0.5), so a triangle at
// Sabercat coordinate u lands in texel round(u), as shadow_pcss.slang's round(uv) does.
//
// Descriptor binding table (set 0):
//   0  storage buffer float2     splatMap[]     read
//   1  sampled image R32F        triangleDepth  read with Load (DEPTH_READ_ONLY or GENERAL)
//   2  storage buffer RW float2  mergedMap[]
//   push constant  MeshShadowMapPush, 16 B
//
// When the frame has no splats, the host still runs this kernel on a splat map of (1e30, 1) texels.

#include "config.slangh"

struct MeshShadowMapPush
{
    uint width;      // 0: map width (texels)
    uint height;     // 4: map height (texels)
    float nearDepth; // 8: the light camera's MeshFrameParams::nearDepth
    uint pad0;       // 12
};

[[vk::binding(0, 0)]] StructuredBuffer<float2> splatMap;
[[vk::binding(1, 0)]] Texture2D<float> triangleDepth;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> mergedMap;

[vk::push_constant]
ConstantBuffer<MeshShadowMapPush> mapPush;

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= mapPush.width || id.y >= mapPush.height)
    {
        return;
    }
    const uint index = id.y * mapPush.width + id.x;
    const float2 splat = splatMap[index];

    // Reversed-Z: z_ndc = nearDepth / d, and 0 is the cleared value (no triangle).
    const float zNdc = triangleDepth.Load(int3(int2(id.xy), 0));
    const bool covered = zNdc > 0.0f;
    const float triangleLinear = covered ? mapPush.nearDepth / zNdc : 1e30f;

    float2 merged;
    merged.x = min(splat.x, triangleLinear);
    merged.y = covered ? 0.0f : splat.y;
    mergedMap[index] = merged;
}
