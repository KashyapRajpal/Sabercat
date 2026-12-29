// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// RAII owners for device-level Vulkan handles that the renderer creates and
// destroys itself. Internal header, not installed; header-only.
//
// Scope: the present() bridge (fences and semaphores that order the second queue
// after the present batch), the per-frame contexts, and the swapchain with its
// image views and present semaphores, all in renderer.cpp. Other code keeps its
// raw handles for now.
//
// Command buffers are NOT given a second owner type. Use the existing
// sabercat::CommandBuffer (include/sabercat/command_buffer.h), which frees its
// allocation back to its pool in the destructor. A CommandBuffer must be
// destroyed BEFORE the OwnedCommandPool it was allocated from: declare it after
// the pool in a struct (members are destroyed in reverse order), or reset it
// explicitly before the pool is reset. The one-shot submit-and-wait sites use
// submit_util.h instead. That header frees the buffer on every path except one: a
// failed fence wait that vkQueueWaitIdle cannot drain. The buffer may still be
// pending there, so its handle is deliberately leaked and its pool is retired.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <utility>

#include "sabercat/vk_check.h"

namespace sabercat
{

// Move-only owner of one device-level handle. The handle is destroyed with the
// Destroy function it was created by, on the device that created it. A null
// handle is a no-op for reset() and for the destructor, so an owner can be
// reset after its device is gone, as long as the handle was already released.
template <typename Handle, void (*Destroy)(VkDevice, Handle, const VkAllocationCallbacks *)>
class DeviceOwned
{
  public:
    DeviceOwned() = default;

    // Adopts handle (created on device). Takes no ownership of device.
    DeviceOwned(VkDevice device, Handle handle) noexcept : m_device(device), m_handle(handle) {}

    ~DeviceOwned()
    {
        reset();
    }

    DeviceOwned(const DeviceOwned &) = delete;
    DeviceOwned & operator=(const DeviceOwned &) = delete;

    DeviceOwned(DeviceOwned && other) noexcept
        : m_device(std::exchange(other.m_device, VK_NULL_HANDLE)),
          m_handle(std::exchange(other.m_handle, VK_NULL_HANDLE))
    {
    }

    // Releases the current handle first, then takes the other one.
    DeviceOwned & operator=(DeviceOwned && other) noexcept
    {
        if (this != &other)
        {
            reset();
            m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
            m_handle = std::exchange(other.m_handle, VK_NULL_HANDLE);
        }
        return *this;
    }

    // Destroys the handle, if any, and leaves this owner empty.
    void reset() noexcept
    {
        const VkDevice device = m_device;
        const Handle handle = m_handle;
        m_device = VK_NULL_HANDLE;
        m_handle = VK_NULL_HANDLE;
        if (handle != VK_NULL_HANDLE)
        {
            Destroy(device, handle, nullptr);
        }
    }

    // Gives up ownership without destroying: the handle is leaked on purpose by
    // callers that cannot prove it is safe to destroy.
    Handle release() noexcept
    {
        m_device = VK_NULL_HANDLE;
        return std::exchange(m_handle, VK_NULL_HANDLE);
    }

    Handle get() const noexcept
    {
        return m_handle;
    }

    bool valid() const noexcept
    {
        return m_handle != VK_NULL_HANDLE;
    }

    explicit operator bool() const noexcept
    {
        return valid();
    }

    // Address of the stored handle, for pWaitSemaphores, vkWaitForFences and
    // similar count-plus-array parameters.
    const Handle * ptr() const noexcept
    {
        return &m_handle;
    }

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    Handle m_handle = VK_NULL_HANDLE;
};

using OwnedFence = DeviceOwned<VkFence, &vkDestroyFence>;
using OwnedSemaphore = DeviceOwned<VkSemaphore, &vkDestroySemaphore>;
using OwnedCommandPool = DeviceOwned<VkCommandPool, &vkDestroyCommandPool>;
using OwnedSwapchain = DeviceOwned<VkSwapchainKHR, &vkDestroySwapchainKHR>;
using OwnedImageView = DeviceOwned<VkImageView, &vkDestroyImageView>;
using OwnedDescriptorPool = DeviceOwned<VkDescriptorPool, &vkDestroyDescriptorPool>;

// Throws std::runtime_error (via VK_CHECK) if creation fails. The message is
// "Failed to create " followed by `what`, so `what` names the object for the error.
inline OwnedFence makeFence(VkDevice device, bool signaled, const char * what)
{
    VkFenceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (signaled)
    {
        info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    }
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(device, &info, nullptr, &fence),
             std::string("Failed to create ") + what);
    return OwnedFence(device, fence);
}

// Binary semaphore. Throws std::runtime_error (via VK_CHECK) if creation fails;
// the message is "Failed to create " followed by `what`.
inline OwnedSemaphore makeSemaphore(VkDevice device, const char * what)
{
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(device, &info, nullptr, &semaphore),
             std::string("Failed to create ") + what);
    return OwnedSemaphore(device, semaphore);
}

// Throws std::runtime_error (via VK_CHECK) if creation fails; the message is
// "Failed to create " followed by `what`.
inline OwnedCommandPool makeCommandPool(VkDevice device, uint32_t queueFamily,
                                        VkCommandPoolCreateFlags flags, const char * what)
{
    VkCommandPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    info.flags = flags;
    info.queueFamilyIndex = queueFamily;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device, &info, nullptr, &pool),
             std::string("Failed to create ") + what);
    return OwnedCommandPool(device, pool);
}

} // namespace sabercat
