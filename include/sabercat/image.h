// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <vma/vk_mem_alloc.h>

#include <cstdint>
#include <vector>

namespace sabercat
{

class Device;

// Everything Image(Device &, const ImageDesc &) needs. All fields are 4-byte
// (enums or uint32), so the struct has no padding. The defaults give the legacy
// offscreen target. Set width, height, format and, for depth, aspect and usage.
struct ImageDesc
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1; // 1..floor(log2(max(width, height))) + 1; 1 when samples > 1
    uint32_t arrayLayers = 1;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    // VK_IMAGE_ASPECT_COLOR_BIT or VK_IMAGE_ASPECT_DEPTH_BIT. Depth needs a depth format.
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VmaMemoryUsage memoryUsage = VMA_MEMORY_USAGE_AUTO;
};
static_assert(sizeof(ImageDesc) == 36, "ImageDesc must stay padding-free");

// A VMA-backed 2D image. The forward rasterizer's offscreen output target
// is its first consumer -- one workgroup-per-tile writes
// into it as a storage image, and Renderer::present() copies it into the
// acquired swapchain image.
class Image
{
  public:
    // Default usage covers the offscreen rasterizer target: written as a
    // storage image, read back via a copy for verification/present.
    Image(Device & device, uint32_t width, uint32_t height,
          VkFormat format = VK_FORMAT_R8G8B8A8_UNORM,
          VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    // Full form: mips, layers, samples, depth aspect and memory usage. Its
    // transitionLayout() uses the full stage and access table. Throws
    // std::invalid_argument for a description that cannot be created.
    Image(Device & device, const ImageDesc & desc);
    ~Image();

    // Non-copyable: it owns a unique VMA allocation.
    Image(const Image &) = delete;
    Image & operator=(const Image &) = delete;

    uint32_t getWidth() const
    {
        return m_width;
    }
    uint32_t getHeight() const
    {
        return m_height;
    }
    VkFormat getFormat() const
    {
        return m_format;
    }
    uint32_t getMipLevels() const
    {
        return m_mipLevels;
    }
    uint32_t getArrayLayers() const
    {
        return m_arrayLayers;
    }
    VkSampleCountFlagBits getSamples() const
    {
        return m_samples;
    }
    VkImageAspectFlags getAspect() const
    {
        return m_aspect;
    }

    // Get Vulkan handles. getImageView() covers every mip and layer.
    VkImage getHandle() const
    {
        return m_image;
    }
    VkImageView getImageView() const
    {
        return m_imageView;
    }
    // A view of one mip level, over every array layer. Views for each mip are
    // created with an Image(Device &, const ImageDesc &) that has more than one
    // mip. Throws std::out_of_range for a mip past getMipLevels().
    VkImageView getMipView(uint32_t mip) const;

    // Transition image layout. For an Image made with the legacy constructor
    // this is unchanged: the ALL_COMMANDS_BIT stage mask, access masks inferred
    // from the layout pair (UNDEFINED/GENERAL/TRANSFER_SRC/TRANSFER_DST, and
    // anything else as memory read and write). For an Image made from an
    // ImageDesc, each layout maps to a stage and access pair: color and depth
    // attachments, depth read-only, shader read, storage (GENERAL), transfer
    // source and destination, the fragment-shading-rate attachment and present.
    // The barrier covers every mip and layer and the image's aspect.
    void transitionLayout(VkCommandBuffer cmd, VkImageLayout oldLayout,
                          VkImageLayout newLayout) const;

  private:
    void releaseVulkanObjects();

    Device * m_device = nullptr;
    uint32_t m_width;
    uint32_t m_height;
    VkFormat m_format;
    uint32_t m_mipLevels = 1;
    uint32_t m_arrayLayers = 1;
    VkSampleCountFlagBits m_samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageAspectFlags m_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImage m_image = VK_NULL_HANDLE;
    VkImageView m_imageView = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    std::vector<VkImageView> m_mipViews; // one per mip; empty when mipLevels == 1
    bool m_fullTransitions = false;      // made from an ImageDesc
};

} // namespace sabercat
