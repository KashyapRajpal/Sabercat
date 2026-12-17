// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Sizes the instance stages for the transparent fragments (plan 3.0 step 4.2). One thread.
//
// Runs after the Gaussian key stages and before fragment_binning. It reads the Gaussian
// instance count (InstanceDispatch.totalInstances, which forward_project sums and
// instance_dispatch leaves in place) and the fragment counter, then:
//   fragmentBase = pad0 = totalInstances                  (Gaussian slots come first)
//   fragmentCount = min(Raw, Capacity)                    (the records that exist)
//   instanceCount = totalInstances + fragmentCount, or 0 when that exceeds instanceCapacity
//   sort and counter dispatch groups are recomputed exactly as instance_dispatch does
//   fragment_binning groups = ceil(fragmentCount / 256), or 0 on overflow
// On overflow the host sees Raw and the capacity, grows the sort buffers, and re-runs the
// instance stages (plan 3.0 overflow paragraph). The record words are in mesh_common.slangh.
//
// Bindings (set 0): 0 InstanceDispatch RW (one element); 13 fragment counter block RW.
// Push constant: MeshFragmentDispatchPush (instanceCapacity, 4 B).

#include "forward_common.slangh"
#include "mesh_common.slangh"

[vk::push_constant]
ConstantBuffer<MeshFragmentDispatchPush> params;

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<InstanceDispatch> dispatch;

[[vk::binding(SABERCAT_MESH_FRAGMENT_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> fragmentCounter;

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    InstanceDispatch d = dispatch[0];

    const uint raw = fragmentCounter[kMeshFragmentCounterRaw];
    const uint fragments = min(raw, fragmentCounter[kMeshFragmentCounterCapacity]);
    const uint gaussianInstances = d.totalInstances;

    // Gaussian instances are < 2^31 (plan A7) and fragments <= 2^31, so the sum cannot wrap.
    const uint total = gaussianInstances + fragments;
    const uint count = total <= params.instanceCapacity ? total : 0;

    const uint sortGroups = (count + SABERCAT_WORKGROUP_SIZE - 1) / SABERCAT_WORKGROUP_SIZE;
    const uint counterCount = SABERCAT_RADIX_BUCKETS * sortGroups;
    // A zero count (overflow or empty frame) gives no fragment groups, so fragment_binning
    // never writes past the sized buffers.
    const uint fragmentGroups = count != 0u
                                    ? (fragments + SABERCAT_WORKGROUP_SIZE - 1) / SABERCAT_WORKGROUP_SIZE
                                    : 0u;

    d.instanceCount = count;
    d.sortGroups = sortGroups;
    d.counterCount = counterCount;
    d.instanceGroupsX = sortGroups;
    d.instanceGroupsY = 1;
    d.instanceGroupsZ = 1;
    d.counterScanGroupsX = (counterCount + SABERCAT_SCAN_BLOCK - 1) / SABERCAT_SCAN_BLOCK;
    d.counterScanGroupsY = 1;
    d.counterScanGroupsZ = 1;
    d.pad0 = gaussianInstances; // fragmentBase
    d.pad1 = 0;
    dispatch[0] = d;

    fragmentCounter[kMeshFragmentCounterFragmentCount] = fragments;
    fragmentCounter[kMeshFragmentCounterDroppedCount] = raw - fragments;
    fragmentCounter[kMeshFragmentCounterGroupsX] = fragmentGroups;
    fragmentCounter[kMeshFragmentCounterGroupsY] = 1u;
    fragmentCounter[kMeshFragmentCounterGroupsZ] = 1u;
    fragmentCounter[kMeshFragmentCounterRawReadback] = raw;
}
