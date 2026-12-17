// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Radix sort, tie passes, step 1 of 3: per-workgroup digit histogram of the tie word.
//
// The tie word (meshFragmentTie, mesh_common.slangh) is the least significant key of a
// transparent-fragment sort. This is radix_sort_histogram for that one word: the same
// digit-major counters, so prefix_sum and the counter buffers are shared with the depth and
// tile passes. It is a new kernel, not an edit of radix_sort_histogram, which stays
// byte-identical to 1.1.0.
//
// Bindings (set 0): 0 keysTie (read); 1 counters (RW); 2 InstanceDispatch (read).
// Push constant: TieSortParams (bitShift, reserved), 8 B.

#include "forward_common.slangh"

struct TieSortParams
{
    uint bitShift; // which 8-bit digit of the tie word this pass sorts on
    uint reserved; // zero
};

[[vk::binding(0, 0)]]
StructuredBuffer<uint> keysTie;

[[vk::binding(1, 0)]]
RWStructuredBuffer<uint> counters;

[[vk::binding(2, 0)]]
StructuredBuffer<InstanceDispatch> dispatch;

[vk::push_constant]
ConstantBuffer<TieSortParams> params;

groupshared uint localHistogram[SABERCAT_RADIX_BUCKETS];

[shader("compute")]
[numthreads(SABERCAT_WORKGROUP_SIZE, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID,
          uint3 groupId : SV_GroupID)
{
    // SABERCAT_WORKGROUP_SIZE == SABERCAT_RADIX_BUCKETS == 256, so one thread clears and
    // later writes exactly one bucket.
    localHistogram[localId.x] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint index = threadId.x;
    if (index < dispatch[0].instanceCount)
    {
        uint unused;
        const uint digit = (keysTie[index] >> params.bitShift) & (SABERCAT_RADIX_BUCKETS - 1);
        InterlockedAdd(localHistogram[digit], 1, unused);
    }
    GroupMemoryBarrierWithGroupSync();

    counters[localId.x * dispatch[0].sortGroups + groupId.x] = localHistogram[localId.x];
}
