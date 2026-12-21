// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The shared filter for known harmless Vulkan messages
// (src/renderer/known_vulkan_messages.h): only the exact AMD switchable-graphics
// warning matches, and a null or empty message never does.
#include "unit_test.h"

#include "known_vulkan_messages.h"

namespace sabercat::unit
{

void testKnownVulkanMessages(Context & ctx)
{
    // A null message is never known.
    UNIT_CHECK(ctx, !isKnownHarmlessVulkanMessage(nullptr));

    // The real AMD switchable-graphics warning at Vulkan 1.4: dropped.
    UNIT_CHECK(ctx, isKnownHarmlessVulkanMessage(
        "Loader Message: Path to given layer VK_LAYER_AMD_switchable_graphics_32 "
        "is older than the application specified API version 1.4"));

    // Each half alone is not enough: both must appear.
    UNIT_CHECK(ctx, !isKnownHarmlessVulkanMessage("VK_LAYER_AMD_switchable_graphics"));
    UNIT_CHECK(ctx, !isKnownHarmlessVulkanMessage(
        "is older than the application specified API version 1.4"));

    // An ordinary validation error is not known, so it still counts.
    UNIT_CHECK(ctx, !isKnownHarmlessVulkanMessage(
        "Validation Error: [ VUID-vkCmdDraw-None-02699 ] Object 0: handle = 0x0"));

    // An empty message is not known.
    UNIT_CHECK(ctx, !isKnownHarmlessVulkanMessage(""));
}

} // namespace sabercat::unit
