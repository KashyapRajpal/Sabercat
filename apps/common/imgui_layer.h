// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Dear ImGui bootstrap for the apps: the descriptor pool, the GLFW + Vulkan
// backends, and the draw callback the renderer invokes inside present().
#pragma once

#include "sabercat/renderer.h"

#include <vulkan/vulkan.h>

#include <memory>
#include <type_traits>

// The GLFW window type (declared the same way glfw3.h declares it).
struct GLFWwindow;

namespace sabercat::app
{

// Order of use: init() once the surface is attached; beginFrame() at the top of
// each frame; shutdown() before renderer.shutdown(). shutdown() clears the UI
// callback, so a present() after shutdown() draws no UI. If init() throws, every
// step it completed is undone and the layer stays uninitialized.
struct ImGuiLayer
{
    void init(GLFWwindow * window, Renderer & renderer);
    void beginFrame();
    void shutdown(Renderer & renderer);

private:
    // Destroys the descriptor pool on the device that created it.
    struct PoolDeleter
    {
        VkDevice device; // value-initialized (null) in a default-constructed owner

        void operator()(VkDescriptorPool pool) const noexcept
        {
            if (pool != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorPool(device, pool, nullptr);
            }
        }
    };

    std::unique_ptr<std::remove_pointer_t<VkDescriptorPool>, PoolDeleter> m_pool;
    bool m_initialized = false;
};

} // namespace sabercat::app
