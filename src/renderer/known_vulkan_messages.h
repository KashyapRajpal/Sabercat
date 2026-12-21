// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Known harmless Vulkan validation messages. Internal header, not installed.
// Every debug-utils callback in the library, the apps and the examples asks
// this filter first, so one message text is dropped everywhere and nothing else is.
#pragma once

#include <string_view>

namespace sabercat
{

// The implicit AMD switchable-graphics layer warns when the app requests Vulkan
// 1.4 (plan E13). The warning is harmless and outside our control, so it is
// dropped. Only the text of that exact warning matches: the layer name AND the
// "older than" phrase, so every other message still counts.
inline bool isKnownHarmlessVulkanMessage(const char * message)
{
    if (message == nullptr)
    {
        return false;
    }
    const std::string_view text(message);
    return text.find("VK_LAYER_AMD_switchable_graphics") != std::string_view::npos &&
           text.find("older than the application specified API version") != std::string_view::npos;
}

} // namespace sabercat
