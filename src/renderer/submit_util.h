// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// One-shot submit-and-wait for the renderer's internal passes. Internal header,
// not installed; header-only.
//
// submitAndWait() allocates one primary command buffer from the given pool,
// records the callable into it (between the queue barriers of
// Device::recordGlobalBarrier when recordBarriers is set), submits it to the
// queue, waits on a fence and frees what it allocated. The fence and the
// command buffer are RAII owners, so a throw from the callable, or a failed
// begin, end, submit or wait, still frees them.
//
// submitRecordedAndWait() does the submit and wait for a sabercat::CommandBuffer
// the caller recorded; the caller's std::unique_ptr owns that command buffer.
//
// The one exception: if vkWaitForFences fails, the command buffer may still be
// pending on the queue, and freeing a pending command buffer is invalid. The
// guard then calls vkQueueWaitIdle on the queue. If that succeeds, nothing is
// pending and the handles are freed normally. If it also fails (the device is
// lost, for example), the guard releases the command buffer and the fence, leaks
// them, and retires the pool: a retired pool is never reset again, because the
// leaked command buffer is still allocated from it. That leak is acceptable only
// because it is reached when the device is already lost and being torn down.
// vkDestroyCommandPool, like vkResetCommandPool, requires that no buffer from the
// pool is pending. A failed vkQueueSubmit means nothing is pending, so the command
// buffer is freed normally.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "sabercat/command_buffer.h"
#include "sabercat/device.h"
#include "sabercat/vk_check.h"
#include "vk_owned.h"

namespace sabercat
{

// Describes one submission. The defaults are the messages Device::immediateSubmit
// uses; sites override the ones they report differently.
struct SubmitOptions
{
    // Pointers and handles first, then flags, then bools, so there is no padding
    // between members.
    VkCommandPool pool = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    const char * resetMessage = "Failed to reset command pool";
    const char * allocateMessage = "Failed to allocate command buffer";
    const char * beginMessage = "Failed to begin command buffer";
    const char * endMessage = "Failed to end command buffer";
    const char * submitMessage = "Failed to submit queue";
    const char * waitMessage = "Failed to wait for fence";
    VkCommandBufferUsageFlags beginFlags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool recordBarriers = true;
    bool resetPool = false;
};

namespace submit_detail
{

// Pools that had a command buffer leaked after a failed wait on a queue that
// could not be drained. A retired pool is never reset again: a skipped reset only
// costs memory, since every submit frees its own command buffer. Handles are
// compared by value, so a handle recycled after its pool is destroyed is treated
// as retired too, which at worst skips a reset.
struct RetiredPools
{
    std::mutex mutex;
    std::vector<VkCommandPool> pools;
};

inline RetiredPools & retiredPools()
{
    static RetiredPools registry;
    return registry;
}

// Owns one primary command buffer allocated from a pool. The destructor frees it
// unless release() was called first.
class ScopedCommandBuffer
{
  public:
    // Throws (via VK_CHECK) if the allocation fails; nothing is held in that case.
    ScopedCommandBuffer(VkDevice device, VkCommandPool pool, const char * allocateMessage)
        : m_device(device), m_pool(pool)
    {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = pool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &m_commandBuffer), allocateMessage);
    }

    ~ScopedCommandBuffer()
    {
        if (m_commandBuffer != VK_NULL_HANDLE)
        {
            vkFreeCommandBuffers(m_device, m_pool, 1, &m_commandBuffer);
        }
    }

    ScopedCommandBuffer(const ScopedCommandBuffer &) = delete;
    ScopedCommandBuffer & operator=(const ScopedCommandBuffer &) = delete;

    VkCommandBuffer get() const noexcept
    {
        return m_commandBuffer;
    }

    // Stops owning the handle, so the destructor leaves it allocated. Used only
    // when the command buffer may still be pending on the queue.
    void release() noexcept
    {
        m_commandBuffer = VK_NULL_HANDLE;
    }

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkCommandPool m_pool = VK_NULL_HANDLE;
    VkCommandBuffer m_commandBuffer = VK_NULL_HANDLE;
};

} // namespace submit_detail

// True if pool was retired by a leak (see the top of this file).
inline bool poolRetired(VkCommandPool pool)
{
    submit_detail::RetiredPools & registry = submit_detail::retiredPools();
    const std::lock_guard<std::mutex> lock(registry.mutex);
    return std::find(registry.pools.begin(), registry.pools.end(), pool) != registry.pools.end();
}

// Retires pool. Called only when a leaked command buffer is still allocated from it.
inline void retirePool(VkCommandPool pool)
{
    submit_detail::RetiredPools & registry = submit_detail::retiredPools();
    const std::lock_guard<std::mutex> lock(registry.mutex);
    if (std::find(registry.pools.begin(), registry.pools.end(), pool) == registry.pools.end())
    {
        registry.pools.push_back(pool);
    }
}

// Resets pool, unless it was retired (see retirePool). Throws (via VK_CHECK) on failure.
inline void resetPoolUnlessRetired(VkDevice device, VkCommandPool pool, const char * message)
{
    if (!poolRetired(pool))
    {
        VK_CHECK(vkResetCommandPool(device, pool, 0), message);
    }
}

// Records `record` into one command buffer and waits for it. `record` is called
// with the VkCommandBuffer between the two barriers when options.recordBarriers
// is set. Throws std::runtime_error (via VK_CHECK) on any failure, after freeing
// everything except the one exception described at the top of this file.
template <typename Record>
void submitAndWait(Device & device, const SubmitOptions & options, Record && record)
{
    VkDevice dev = device.handle();
    if (options.resetPool)
    {
        resetPoolUnlessRetired(dev, options.pool, options.resetMessage);
    }

    submit_detail::ScopedCommandBuffer cmd(dev, options.pool, options.allocateMessage);
    const VkCommandBuffer handle = cmd.get();

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = options.beginFlags;
    VK_CHECK(vkBeginCommandBuffer(handle, &beginInfo), options.beginMessage);
    if (options.recordBarriers)
    {
        // Orders the submission after earlier queue work and makes its results
        // visible to later work on the queue.
        Device::recordGlobalBarrier(handle);
    }
    record(handle);
    if (options.recordBarriers)
    {
        Device::recordGlobalBarrier(handle);
    }
    VK_CHECK(vkEndCommandBuffer(handle), options.endMessage);

    // Created after recording, so a throwing callable never reaches this point.
    // Declared after cmd, so the fence is destroyed before the command buffer.
    OwnedFence fence = makeFence(dev, false, "fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(options.queue, 1, &submitInfo, fence.get()), options.submitMessage);

    const VkResult waited = vkWaitForFences(dev, 1, fence.ptr(), VK_TRUE, UINT64_MAX);
    if (waited != VK_SUCCESS && vkQueueWaitIdle(options.queue) != VK_SUCCESS)
    {
        // The queue cannot be drained, so the command buffer and the fence may still
        // be pending; destroying either would be invalid.
        cmd.release();
        (void)fence.release();
        retirePool(options.pool);
    }
    VK_CHECK(waited, options.waitMessage);
}

// Submits the command buffer that `cmd` owns and waits for it. The caller records
// it through sabercat::CommandBuffer first. Success, a failed submit and a failed
// wait that the queue can drain all leave `cmd` to free the command buffer when
// it goes out of scope. The leak path (see the top of this file) releases `cmd`,
// so its command buffer object is never freed; the retired pool is never reset.
// That is acceptable only because the leak path is reached when the device is
// already lost and being torn down: vkDestroyCommandPool, like vkResetCommandPool,
// requires that no buffer from the pool is pending. The messages are invoked
// only on failure, so building them costs nothing on success.
template <typename SubmitMessage, typename WaitMessage>
void submitRecordedAndWait(Device & device, VkQueue queue, VkCommandPool pool,
                           std::unique_ptr<CommandBuffer> & cmd, SubmitMessage && submitMessage,
                           WaitMessage && waitMessage)
{
    VkDevice dev = device.handle();
    VkCommandBuffer handle = cmd->getHandle();
    OwnedFence fence = makeFence(dev, false, "fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(queue, 1, &submitInfo, fence.get()), submitMessage());
    const VkResult waited = vkWaitForFences(dev, 1, fence.ptr(), VK_TRUE, UINT64_MAX);
    if (waited != VK_SUCCESS && vkQueueWaitIdle(queue) != VK_SUCCESS)
    {
        (void)cmd.release();
        (void)fence.release();
        retirePool(pool);
    }
    VK_CHECK(waited, waitMessage());
}

// The fixed-message form of submitRecordedAndWait.
inline void submitRecordedAndWait(Device & device, VkQueue queue, VkCommandPool pool,
                                  std::unique_ptr<CommandBuffer> & cmd, const char * submitMessage,
                                  const char * waitMessage)
{
    submitRecordedAndWait(
        device, queue, pool, cmd, [submitMessage] { return std::string(submitMessage); },
        [waitMessage] { return std::string(waitMessage); });
}

} // namespace sabercat
