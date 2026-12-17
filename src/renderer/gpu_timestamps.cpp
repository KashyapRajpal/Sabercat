// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "gpu_timestamps.h"

#include <stdexcept>

#include "sabercat/device.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

GpuTimestamps::~GpuTimestamps()
{
    destroy();
}

bool GpuTimestamps::create(Device & device, uint32_t slotCount)
{
    if (m_pool != VK_NULL_HANDLE)
    {
        return true;
    }
    if (slotCount == 0)
    {
        throw std::invalid_argument("GpuTimestamps::create needs at least one slot");
    }

    // Each timestamp carries validBits meaningful bits, read from the submit
    // queue's family. Zero means the queue cannot write timestamps at all.
    VkPhysicalDevice physical = device.physicalDevice();
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    m_validBits = families.at(device.submitQueueFamily()).timestampValidBits;
    if (m_validBits == 0)
    {
        return false;
    }

    VkQueryPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    poolInfo.queryCount = slotCount;
    VK_CHECK(vkCreateQueryPool(device.handle(), &poolInfo, nullptr, &m_pool),
             "Failed to create GPU timestamp query pool");

    m_device = device.handle();
    m_slotCount = slotCount;
    m_nanosPerTick = device.properties().limits.timestampPeriod;
    m_ticks.assign(slotCount, 0);
    return true;
}

void GpuTimestamps::destroy()
{
    if (m_pool != VK_NULL_HANDLE)
    {
        vkDestroyQueryPool(m_device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
    }
    m_device = VK_NULL_HANDLE;
    m_slotCount = 0;
    m_validBits = 0;
    m_ticks.clear();
}

void GpuTimestamps::reset(VkCommandBuffer cmd) const
{
    vkCmdResetQueryPool(cmd, m_pool, 0, m_slotCount);
}

void GpuTimestamps::write(VkCommandBuffer cmd, uint32_t slot) const
{
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_pool, slot);
}

void GpuTimestamps::read()
{
    // The caller has already waited on the submission, so WAIT is only a
    // formality that keeps the call's contract simple.
    VK_CHECK(vkGetQueryPoolResults(m_device,
                                   m_pool,
                                   0,
                                   m_slotCount,
                                   m_slotCount * sizeof(uint64_t),
                                   m_ticks.data(),
                                   sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "Failed to read GPU timestamps");
}

float GpuTimestamps::millisBetween(uint32_t from, uint32_t to) const
{
    const uint64_t mask = m_validBits >= 64 ? ~uint64_t{0} : (uint64_t{1} << m_validBits) - 1;
    const uint64_t delta = (m_ticks[to] - m_ticks[from]) & mask;
    return static_cast<float>(static_cast<double>(delta) * m_nanosPerTick / 1.0e6);
}

} // namespace sabercat
