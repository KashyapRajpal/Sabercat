// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace sabercat
{

class Device;

// An internal timestamp query pool. A renderer component stamps named slots
// with write() in the order its work is recorded, then converts pairs of slots
// into milliseconds after the submission has finished. The slot count is set at
// create(), so a component with more stages (the mesh passes) just asks for more
// slots. Nothing here knows which stage a slot means.
class GpuTimestamps
{
  public:
    GpuTimestamps() = default;
    ~GpuTimestamps();

    // Non-copyable: it owns a query pool.
    GpuTimestamps(const GpuTimestamps &) = delete;
    GpuTimestamps & operator=(const GpuTimestamps &) = delete;

    // Creates a pool of `slotCount` slots on the device's submit queue family.
    // Returns false, and creates nothing, when that family cannot write
    // timestamps (its timestampValidBits is zero). A pool that already exists is
    // kept, and create() returns true. Throws std::invalid_argument for zero slots.
    bool create(Device & device, uint32_t slotCount);

    // Destroys the pool if there is one. Safe to call more than once.
    void destroy();

    // True when a pool exists, so write() and read() are meaningful.
    bool valid() const
    {
        return m_pool != VK_NULL_HANDLE;
    }
    uint32_t slotCount() const
    {
        return m_slotCount;
    }

    // Records a reset of every slot. Record it before the first write() of a
    // submission, so a slot holds only that submission's value.
    void reset(VkCommandBuffer cmd) const;

    // Records a stamp in `slot` at BOTTOM_OF_PIPE, so the stamp is written after
    // everything recorded before it has finished. Slots must be below slotCount().
    void write(VkCommandBuffer cmd, uint32_t slot) const;

    // Reads every slot of a submission that has finished. Throws on a Vulkan
    // error. The values are used by millisBetween() until the next read().
    void read();

    // Milliseconds from slot `from` to slot `to` in the last read(). Only the
    // low validBits of each counter are meaningful, so the difference is taken
    // modulo 2^validBits.
    float millisBetween(uint32_t from, uint32_t to) const;

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueryPool m_pool = VK_NULL_HANDLE;
    std::vector<uint64_t> m_ticks; // slotCount values, sized once in create()
    double m_nanosPerTick = 0.0;
    uint32_t m_slotCount = 0;
    uint32_t m_validBits = 0; // of the submit queue family; 0 means no pool
};

} // namespace sabercat
