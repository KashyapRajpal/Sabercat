// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Owned-device queue choice (src/renderer/queue_selection.h): one queue for
// graphics and compute when a family has both, otherwise one graphics and one
// compute family.
#include "unit_test.h"

#include "queue_selection.h"

#include <stdexcept>
#include <vector>

namespace sabercat::unit
{

namespace
{

VkQueueFamilyProperties family(VkQueueFlags flags, uint32_t queueCount = 1)
{
    VkQueueFamilyProperties result{};
    result.queueFlags = flags;
    result.queueCount = queueCount;
    return result;
}

bool throws(const std::vector<VkQueueFamilyProperties> & families)
{
    try
    {
        (void)planOwnedQueues(families);
        return false;
    }
    catch (const std::runtime_error &)
    {
        return true;
    }
}

const VkQueueFlags kGraphicsCompute = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

} // namespace

void testQueueSelection(Context & ctx)
{
    // One family with both bits: that family, one queue, shared.
    {
        const OwnedQueuePlan plan = planOwnedQueues({family(kGraphicsCompute)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 0);
        UNIT_CHECK(ctx, plan.computeFamily == 0);
        UNIT_CHECK(ctx, plan.sameQueue);
    }

    // E1: a compute-only family first, then graphics+compute: the second wins.
    {
        const OwnedQueuePlan plan =
            planOwnedQueues({family(VK_QUEUE_COMPUTE_BIT), family(kGraphicsCompute)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 1);
        UNIT_CHECK(ctx, plan.sameQueue);
    }

    // A large queueCount does not change the choice: the plan holds no counts.
    {
        const OwnedQueuePlan plan = planOwnedQueues({family(kGraphicsCompute, 16)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 0);
        UNIT_CHECK(ctx, plan.computeFamily == 0);
        UNIT_CHECK(ctx, plan.sameQueue);
    }

    // E2: no family has both: graphics and compute families, not shared.
    {
        const OwnedQueuePlan plan =
            planOwnedQueues({family(VK_QUEUE_GRAPHICS_BIT), family(VK_QUEUE_COMPUTE_BIT)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 0);
        UNIT_CHECK(ctx, plan.computeFamily == 1);
        UNIT_CHECK(ctx, !plan.sameQueue);
    }

    // The first compute family is compute-only, the first graphics family is
    // the later one; no family has both, so the fallback picks each.
    {
        const OwnedQueuePlan plan = planOwnedQueues(
            {family(VK_QUEUE_COMPUTE_BIT), family(VK_QUEUE_GRAPHICS_BIT), family(VK_QUEUE_COMPUTE_BIT)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 0);
        UNIT_CHECK(ctx, !plan.sameQueue);
    }

    // Missing graphics or compute, or no families at all: throws.
    UNIT_CHECK(ctx, throws({family(VK_QUEUE_COMPUTE_BIT)}));
    UNIT_CHECK(ctx, throws({family(VK_QUEUE_GRAPHICS_BIT)}));
    UNIT_CHECK(ctx, throws({}));

    // Transfer-only families are ignored, both alone and beside G and C.
    {
        const OwnedQueuePlan plan =
            planOwnedQueues({family(VK_QUEUE_TRANSFER_BIT), family(kGraphicsCompute)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 1);
        UNIT_CHECK(ctx, plan.sameQueue);
    }
    {
        const OwnedQueuePlan plan = planOwnedQueues(
            {family(VK_QUEUE_TRANSFER_BIT), family(VK_QUEUE_GRAPHICS_BIT), family(VK_QUEUE_COMPUTE_BIT)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 2);
        UNIT_CHECK(ctx, !plan.sameQueue);
    }
    UNIT_CHECK(ctx, throws({family(VK_QUEUE_TRANSFER_BIT)}));

    // A graphics+compute family with queueCount 0 is skipped for a later one.
    {
        const OwnedQueuePlan plan =
            planOwnedQueues({family(kGraphicsCompute, 0), family(kGraphicsCompute)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 1);
        UNIT_CHECK(ctx, plan.sameQueue);
    }
    // With no usable graphics+compute family, the empty graphics/compute
    // families are skipped too: the fallback uses the usable ones.
    {
        const OwnedQueuePlan plan = planOwnedQueues(
            {family(kGraphicsCompute, 0), family(VK_QUEUE_GRAPHICS_BIT), family(VK_QUEUE_COMPUTE_BIT)});
        UNIT_CHECK(ctx, plan.graphicsFamily == 1);
        UNIT_CHECK(ctx, plan.computeFamily == 2);
        UNIT_CHECK(ctx, !plan.sameQueue);
    }
    UNIT_CHECK(ctx, throws({family(kGraphicsCompute, 0)}));
}

} // namespace sabercat::unit
