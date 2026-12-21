// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Queue selection for a device Sabercat creates (src/renderer/device.cpp).
// Internal header, not installed. queryFeatures() and createLogicalDevice()
// both call planOwnedQueues(), so the families they agree on cannot drift.
//
// The rule: an owned device uses ONE queue for presentation and every other
// submission. That queue comes from the first family (with queueCount > 0)
// whose queueFlags have both VK_QUEUE_GRAPHICS_BIT and VK_QUEUE_COMPUTE_BIT.
// If no family has both, the first graphics family and the first compute
// family are used, one queue each: headless work still runs, but the device
// cannot present (sameQueue is false). Families with queueCount 0 are never
// chosen. The plan names families only; it holds no queue counts.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sabercat
{

struct OwnedQueuePlan
{
    uint32_t graphicsFamily = UINT32_MAX;
    uint32_t computeFamily = UINT32_MAX;
    // True when graphicsFamily == computeFamily and that family's first queue
    // serves both roles (the only case where presentation is possible).
    bool sameQueue = false;
};

// Throws std::runtime_error when the GPU lacks a usable graphics family or a
// usable compute family (and so cannot run Sabercat at all).
inline OwnedQueuePlan planOwnedQueues(const std::vector<VkQueueFamilyProperties> & families)
{
    OwnedQueuePlan plan;
    uint32_t firstGraphics = UINT32_MAX;
    uint32_t firstCompute = UINT32_MAX;
    for (uint32_t i = 0; i < families.size(); ++i)
    {
        const VkQueueFamilyProperties & family = families[i];
        if (family.queueCount == 0)
        {
            continue;
        }
        const bool graphics = (family.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        const bool compute = (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        if (graphics && compute)
        {
            plan.graphicsFamily = i;
            plan.computeFamily = i;
            plan.sameQueue = true;
            return plan;
        }
        if (graphics && firstGraphics == UINT32_MAX)
        {
            firstGraphics = i;
        }
        if (compute && firstCompute == UINT32_MAX)
        {
            firstCompute = i;
        }
    }

    if (firstGraphics == UINT32_MAX || firstCompute == UINT32_MAX)
    {
        throw std::runtime_error("GPU lacks required graphics/compute queues");
    }
    plan.graphicsFamily = firstGraphics;
    plan.computeFamily = firstCompute;
    plan.sameQueue = false;
    return plan;
}

} // namespace sabercat
