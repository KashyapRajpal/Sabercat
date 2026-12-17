// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/image.h"

#include <stdexcept>
#include <string>

#include "sabercat/device.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

// Access mask inferred from a layout -- covers the transitions this engine
// actually issues (UNDEFINED, GENERAL for compute R/W, TRANSFER_SRC/DST).
// Not a general-purpose table; add a case rather than guessing if a new
// layout shows up.
VkAccessFlags accessMaskFor(VkImageLayout layout)
{
    switch (layout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return 0;
    case VK_IMAGE_LAYOUT_GENERAL:
        return VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return VK_ACCESS_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_TRANSFER_WRITE_BIT;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return 0;
    default:
        return VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    }
}

// One side of a layout transition: the stages that produce or consume the layout
// and the accesses they perform. Used as the source for the old layout and as the
// destination for the new one.
struct LayoutSync
{
    VkPipelineStageFlags stages;
    VkAccessFlags access;
};

// The full table for ImageDesc images. A layout not listed falls back to the
// blunt all-commands, all-memory pair, which is correct but slower.
LayoutSync syncFor(VkImageLayout layout)
{
    constexpr VkPipelineStageFlags kShaderStages =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr VkPipelineStageFlags kDepthTestStages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    switch (layout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return {VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0};
    case VK_IMAGE_LAYOUT_GENERAL:
        return {kShaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT};
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        // A depth resolve (MSAA MAX into this image) writes at the color output stage with
        // color attachment write access, so the layout covers that write too.
        return {kDepthTestStages | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        return {kDepthTestStages | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return {kShaderStages, VK_ACCESS_SHADER_READ_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    case VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR:
        return {VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
                VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR};
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return {VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0};
    default:
        return {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    }
}

bool formatHasDepth(VkFormat format)
{
    switch (format)
    {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

void validateImageDesc(const ImageDesc & desc)
{
    if (desc.width == 0 || desc.height == 0)
    {
        throw std::invalid_argument("ImageDesc: width and height must both be nonzero");
    }
    if (desc.arrayLayers == 0)
    {
        throw std::invalid_argument("ImageDesc: arrayLayers must be at least 1");
    }
    if (desc.mipLevels == 0)
    {
        throw std::invalid_argument("ImageDesc: mipLevels must be at least 1");
    }
    uint32_t maxMips = 1;
    for (uint32_t extent = desc.width > desc.height ? desc.width : desc.height; extent > 1;
         extent >>= 1)
    {
        ++maxMips;
    }
    if (desc.mipLevels > maxMips)
    {
        throw std::invalid_argument("ImageDesc: mipLevels " + std::to_string(desc.mipLevels)
                                    + " exceeds the " + std::to_string(maxMips)
                                    + " the extent allows");
    }

    const uint32_t samples = static_cast<uint32_t>(desc.samples);
    if (samples == 0 || (samples & (samples - 1)) != 0 || samples > 64)
    {
        throw std::invalid_argument("ImageDesc: samples must be 1, 2, 4, 8, 16, 32 or 64");
    }
    if (samples != 1 && desc.mipLevels != 1)
    {
        throw std::invalid_argument("ImageDesc: a multisampled image has one mip level");
    }

    if (desc.aspect != VK_IMAGE_ASPECT_COLOR_BIT && desc.aspect != VK_IMAGE_ASPECT_DEPTH_BIT)
    {
        throw std::invalid_argument("ImageDesc: aspect must be color or depth");
    }
    const bool depthFormat = formatHasDepth(desc.format);
    if (desc.aspect == VK_IMAGE_ASPECT_DEPTH_BIT && !depthFormat)
    {
        throw std::invalid_argument("ImageDesc: a depth aspect needs a depth format");
    }
    if (desc.aspect == VK_IMAGE_ASPECT_COLOR_BIT && depthFormat)
    {
        throw std::invalid_argument("ImageDesc: a color aspect cannot use a depth format");
    }
    if (desc.usage == 0)
    {
        throw std::invalid_argument("ImageDesc: usage must name at least one use");
    }
}

// A view over `mipCount` mips from `baseMip`, all layers. The view type follows
// the layer count, so an array image gets a 2D-array view.
VkImageView createImageView(VkDevice device, VkImage image, VkFormat format,
                            VkImageAspectFlags aspect, uint32_t baseMip, uint32_t mipCount,
                            uint32_t layerCount)
{
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = layerCount > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspect;
    viewInfo.subresourceRange.baseMipLevel = baseMip;
    viewInfo.subresourceRange.levelCount = mipCount;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = layerCount;

    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &view), "Failed to create image view");
    return view;
}

} // namespace

Image::Image(Device & device, uint32_t width, uint32_t height, VkFormat format,
             VkImageUsageFlags usage)
    : m_device(&device), m_width(width), m_height(height), m_format(format)
{
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {width, height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = format;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = usage;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    VK_CHECK(vmaCreateImage(
                 m_device->allocator(), &imageInfo, &allocInfo, &m_image, &m_allocation, nullptr),
             "Failed to create image");

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = m_image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VK_CHECK(vkCreateImageView(m_device->handle(), &viewInfo, nullptr, &m_imageView),
             "Failed to create image view");
}

Image::Image(Device & device, const ImageDesc & desc)
    : m_device(&device), m_width(desc.width), m_height(desc.height), m_format(desc.format),
      m_mipLevels(desc.mipLevels), m_arrayLayers(desc.arrayLayers), m_samples(desc.samples),
      m_aspect(desc.aspect), m_fullTransitions(true)
{
    validateImageDesc(desc);

    // A throwing constructor never runs the destructor, so anything created
    // before the throw is released here.
    try
    {
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent = {desc.width, desc.height, 1};
        imageInfo.mipLevels = desc.mipLevels;
        imageInfo.arrayLayers = desc.arrayLayers;
        imageInfo.format = desc.format;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageInfo.usage = desc.usage;
        imageInfo.samples = desc.samples;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = desc.memoryUsage;

        VK_CHECK(
            vmaCreateImage(
                m_device->allocator(), &imageInfo, &allocInfo, &m_image, &m_allocation, nullptr),
            "Failed to create image");

        m_imageView = createImageView(m_device->handle(),
                                      m_image,
                                      desc.format,
                                      desc.aspect,
                                      0,
                                      desc.mipLevels,
                                      desc.arrayLayers);
        if (desc.mipLevels > 1)
        {
            m_mipViews.reserve(desc.mipLevels);
            for (uint32_t mip = 0; mip < desc.mipLevels; ++mip)
            {
                m_mipViews.push_back(createImageView(m_device->handle(),
                                                     m_image,
                                                     desc.format,
                                                     desc.aspect,
                                                     mip,
                                                     1,
                                                     desc.arrayLayers));
            }
        }
    }
    catch (...)
    {
        releaseVulkanObjects();
        throw;
    }
}

Image::~Image()
{
    releaseVulkanObjects();
}

void Image::releaseVulkanObjects()
{
    for (VkImageView view : m_mipViews)
    {
        vkDestroyImageView(m_device->handle(), view, nullptr);
    }
    m_mipViews.clear();
    if (m_imageView != VK_NULL_HANDLE)
    {
        vkDestroyImageView(m_device->handle(), m_imageView, nullptr);
        m_imageView = VK_NULL_HANDLE;
    }
    if (m_image != VK_NULL_HANDLE)
    {
        vmaDestroyImage(m_device->allocator(), m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
    }
}

VkImageView Image::getMipView(uint32_t mip) const
{
    if (mip >= m_mipLevels)
    {
        throw std::out_of_range("Image::getMipView: mip " + std::to_string(mip) + " of "
                                + std::to_string(m_mipLevels));
    }
    if (m_mipViews.empty())
    {
        return m_imageView; // a single mip: the full view is that mip
    }
    return m_mipViews[mip];
}

void Image::transitionLayout(VkCommandBuffer cmd, VkImageLayout oldLayout,
                             VkImageLayout newLayout) const
{
    if (m_fullTransitions)
    {
        const LayoutSync from = syncFor(oldLayout);
        const LayoutSync to = syncFor(newLayout);
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = oldLayout;
        barrier.newLayout = newLayout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_image;
        barrier.subresourceRange.aspectMask = m_aspect;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = m_mipLevels;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = m_arrayLayers;
        barrier.srcAccessMask = from.access;
        barrier.dstAccessMask = to.access;
        vkCmdPipelineBarrier(cmd, from.stages, to.stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        return;
    }

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = accessMaskFor(oldLayout);
    barrier.dstAccessMask = accessMaskFor(newLayout);
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,
                         0,
                         nullptr,
                         0,
                         nullptr,
                         1,
                         &barrier);
}

} // namespace sabercat
