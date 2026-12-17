// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Radix sort, tie passes, step 3 of 3: write each element to its sorted position.
//
// This is radix_sort_scatter with the tie word as the digit key and all four streams moved:
// the tie word, the tile and depth words and the value. A later pass sorts on tile or depth
// with the legacy kernels, so the tie word of an element is needed only by the tie passes,
// but every word of the element must follow the permutation, which is why depth and tile move
// too. The destination rule is the legacy one: the scanned offset of (digit, workgroup) plus
// the element's rank among earlier same-digit elements of its chunk, which keeps the pass stable.
// A new kernel, not an edit of radix_sort_scatter (legacy, byte-identical to 1.1.0).
//
// Bindings (set 0): 0 keysTile (src); 1 keysDepth (src); 2 keysTie (src); 3 values (src);
// 4 offsets (src, the scanned counters); 5 keysTile (dst); 6 keysDepth (dst); 7 keysTie (dst);
// 8 values (dst); 9 InstanceDispatch (read).
// Push constant: TieSortParams (bitShift, reserved), 8 B.

#include "forward_common.slangh"

struct TieSortParams
{
    uint bitShift;
    uint reserved;
};

[[vk::binding(0, 0)]]
StructuredBuffer<uint> keysTile;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> keysDepth;

[[vk::binding(2, 0)]]
StructuredBuffer<uint> keysTie;

[[vk::binding(3, 0)]]
StructuredBuffer<uint> values;

[[vk::binding(4, 0)]]
StructuredBuffer<uint> offsets;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> outKeysTile;

[[vk::binding(6, 0)]]
RWStructuredBuffer<uint> outKeysDepth;

[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> outKeysTie;

[[vk::binding(8, 0)]]
RWStructuredBuffer<uint> outValues;

[[vk::binding(9, 0)]]
StructuredBuffer<InstanceDispatch> dispatch;

[vk::push_constant]
ConstantBuffer<TieSortParams> params;

groupshared uint chunkDigits[SABERCAT_WORKGROUP_SIZE];

[shader("compute")]
[numthreads(SABERCAT_WORKGROUP_SIZE, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID, uint3 localId : SV_GroupThreadID,
          uint3 groupId : SV_GroupID)
{
    uint index = threadId.x;
    bool active = index < dispatch[0].instanceCount;

    uint digit = SABERCAT_RADIX_BUCKETS; // sentinel: never matches a real digit
    if (active)
    {
        digit = (keysTie[index] >> params.bitShift) & (SABERCAT_RADIX_BUCKETS - 1);
    }
    chunkDigits[localId.x] = digit;
    GroupMemoryBarrierWithGroupSync();

    if (!active)
    {
        return;
    }

    // Rank among earlier same-digit elements in this chunk: the serial scan of
    // radix_sort_scatter, which is what makes the pass stable.
    uint rank = 0;
    for (uint i = 0; i < localId.x; ++i)
    {
        if (chunkDigits[i] == digit)
        {
            ++rank;
        }
    }

    uint destination = offsets[digit * dispatch[0].sortGroups + groupId.x] + rank;

    outKeysTile[destination] = keysTile[index];
    outKeysDepth[destination] = keysDepth[index];
    outKeysTie[destination] = keysTie[index];
    outValues[destination] = values[index];
}
