// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Writes the sort keys of the transparent fragments (plan 3.2), one thread per fragment.
//
// Fragment i goes to slot fragmentBase + i, with fragmentBase = InstanceDispatch.pad0 (the
// Gaussian instance count, set by fragment_dispatch). The keys follow tile_binning:
//   tile key   tileY * tilesX + tileX of the fragment's pixel, 16x16 tiles
//   depth key  Default, TileRayDepth, PixelWindow, Hybrid: asuint(depth)
//              Stable: the Stable bucket of depth (sort_stable_key.slangh, no hysteresis)
//              Stochastic: 0, because only the tile word is sorted in that mode
//   tie key    fragTie[i], the fragment's tie word (meshFragmentTie); written for every mode
//   value      kMeshFragmentValueBit | i
// Threads past the fragment count return. The slot is also checked against the live
// instance count, so an overflowed frame (instanceCount 0) writes nothing.
//
// Bindings (set 0): 0 InstanceDispatch (read); 1 keysTile RW; 2 keysDepth RW; 3 values RW;
// 4 keysTie RW; 11 MeshFragmentGpu[] (read); 13 fragment counter block (read); 15 fragTie (read).
// Push constant: MeshFragmentBinningPush (sortMode, width, tilesX, bucketsPerOctave), 16 B.

#include "forward_common.slangh"
#include "mesh_common.slangh"
#include "sort_stable_key.slangh"

[vk::push_constant]
ConstantBuffer<MeshFragmentBinningPush> push;

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<InstanceDispatch> dispatch;

[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> keysTile;

[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> keysDepth;

[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> values;

[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> keysTie;

[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshFragmentGpu> fragments;

[[vk::binding(SABERCAT_MESH_FRAGMENT_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> fragmentCounter;

[[vk::binding(SABERCAT_MESH_FRAGMENT_TIE_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> fragmentTie;

[shader("compute")]
[numthreads(SABERCAT_WORKGROUP_SIZE, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    const uint i = threadId.x;
    if (i >= fragmentCounter[kMeshFragmentCounterFragmentCount])
    {
        return;
    }

    const InstanceDispatch d = dispatch[0];
    const uint slot = d.pad0 + i;
    if (slot >= d.instanceCount)
    {
        return;
    }

    const MeshFragmentGpu f = fragments[i];
    const uint px = f.pixel % push.width;
    const uint py = f.pixel / push.width;
    const uint tileId = (py / SABERCAT_TILE_SIZE) * push.tilesX + px / SABERCAT_TILE_SIZE;

    uint depthKey = asuint(f.depth);
    if (push.sortMode == kMeshSortModeStable)
    {
        depthKey = stableBucketOfDepth(f.depth, push.bucketsPerOctave);
    }
    else if (push.sortMode == kMeshSortModeStochastic)
    {
        depthKey = 0u;
    }

    keysTile[slot] = tileId;
    keysDepth[slot] = depthKey;
    keysTie[slot] = fragmentTie[i];
    values[slot] = kMeshFragmentValueBit | i;
}
