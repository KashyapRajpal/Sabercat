// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "texture.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>

#include "sabercat/device.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

uint32_t fullMipChain(uint32_t width, uint32_t height)
{
    uint32_t mips = 1;
    for (uint32_t extent = std::max(width, height); extent > 1; extent >>= 1)
    {
        ++mips;
    }
    return mips;
}

ImageDesc describeTexture(uint32_t width, uint32_t height, bool generateMips)
{
    ImageDesc desc;
    desc.width = width;
    desc.height = height;
    desc.mipLevels = generateMips ? fullMipChain(width, height) : 1;
    desc.format = Texture::kFormat;
    desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                 | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return desc;
}

// Throws unless the device can blit R8G8B8A8_SRGB with a linear filter, the
// operation GPU mip generation needs.
void requireLinearBlit(Device & device)
{
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(device.physicalDevice(), Texture::kFormat, &props);
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
                                          | VK_FORMAT_FEATURE_BLIT_SRC_BIT
                                          | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((props.optimalTilingFeatures & required) != required)
    {
        throw std::runtime_error("Texture: R8G8B8A8_SRGB has no linear blit support on this "
                                 "device, so the mip chain cannot be generated");
    }
}

// A host-visible staging buffer that lives for one upload.
class StagingBuffer
{
  public:
    StagingBuffer(VmaAllocator allocator, VkDeviceSize size) : m_allocator(allocator)
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                          | VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo mapped{};
        VK_CHECK(vmaCreateBuffer(allocator, &info, &allocInfo, &m_buffer, &m_allocation, &mapped),
                 "Failed to create texture staging buffer");
        m_mapped = mapped.pMappedData;
    }
    ~StagingBuffer()
    {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
    }
    StagingBuffer(const StagingBuffer &) = delete;
    StagingBuffer & operator=(const StagingBuffer &) = delete;

    VkBuffer handle() const
    {
        return m_buffer;
    }
    void * mapped() const
    {
        return m_mapped;
    }

  private:
    VmaAllocator m_allocator;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    void * m_mapped = nullptr;
};

// One image barrier over `levelCount` mips from `baseMip`, color aspect, one layer.
void recordMipBarrier(VkCommandBuffer cmd, VkImage image, uint32_t baseMip, uint32_t levelCount,
                      VkImageLayout oldLayout, VkImageLayout newLayout, VkAccessFlags srcAccess,
                      VkAccessFlags dstAccess, VkPipelineStageFlags srcStage,
                      VkPipelineStageFlags dstStage)
{
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = baseMip;
    barrier.subresourceRange.levelCount = levelCount;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// Fills mips 1..mipLevels-1 by blitting each level from the one above it. Every
// level is in TRANSFER_DST_OPTIMAL when this starts (the upload's transition covers
// the whole chain). Each source level moves to TRANSFER_SRC before its blit. When
// the loop ends, every level is in SHADER_READ_ONLY_OPTIMAL.
void recordMipChain(VkCommandBuffer cmd, VkImage image, uint32_t width, uint32_t height,
                    uint32_t mipLevels)
{
    for (uint32_t level = 1; level < mipLevels; ++level)
    {
        const uint32_t source = level - 1;
        recordMipBarrier(cmd,
                         image,
                         source,
                         1,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, source, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(std::max(1u, width >> source)),
                              static_cast<int32_t>(std::max(1u, height >> source)),
                              1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(std::max(1u, width >> level)),
                              static_cast<int32_t>(std::max(1u, height >> level)),
                              1};
        vkCmdBlitImage(cmd,
                       image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1,
                       &blit,
                       VK_FILTER_LINEAR);
    }

    constexpr VkPipelineStageFlags kReadStages =
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (mipLevels > 1)
    {
        recordMipBarrier(cmd,
                         image,
                         0,
                         mipLevels - 1,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_READ_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         kReadStages);
    }
    recordMipBarrier(cmd,
                     image,
                     mipLevels - 1,
                     1,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                     kReadStages);
}

} // namespace

Texture::Texture(Device & device, uint32_t width, uint32_t height, std::span<const uint8_t> rgba,
                 bool generateMips)
    : m_width(width), m_height(height), m_mipLevels(generateMips ? fullMipChain(width, height) : 1),
      m_image(device, describeTexture(width, height, generateMips))
{
    const size_t expected = static_cast<size_t>(width) * height * 4;
    if (rgba.size() != expected)
    {
        throw std::invalid_argument("Texture: expected " + std::to_string(expected)
                                    + " RGBA bytes, got " + std::to_string(rgba.size()));
    }
    if (m_mipLevels > 1)
    {
        requireLinearBlit(device);
    }

    StagingBuffer staging(device.allocator(), rgba.size_bytes());
    std::memcpy(staging.mapped(), rgba.data(), rgba.size_bytes());

    const VkImage image = m_image.getHandle();
    device.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            m_image.transitionLayout(
                cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyBufferToImage(
                cmd, staging.handle(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            recordMipChain(cmd, image, width, height, m_mipLevels);
        });
}

bool operator<(const SamplerKey & a, const SamplerKey & b)
{
    return std::tie(a.wrapS, a.wrapT, a.magFilter, a.minFilter, a.mipmapMode, a.anisotropic)
           < std::tie(b.wrapS, b.wrapT, b.magFilter, b.minFilter, b.mipmapMode, b.anisotropic);
}

SamplerCache::SamplerCache(Device & device, bool samplerAnisotropyEnabled)
    : m_device(device.handle()),
      m_maxAnisotropy(std::min(8.0f, device.properties().limits.maxSamplerAnisotropy)),
      m_anisotropyEnabled(samplerAnisotropyEnabled)
{
}

SamplerCache::~SamplerCache()
{
    for (const auto & entry : m_samplers)
    {
        vkDestroySampler(m_device, entry.second, nullptr);
    }
}

VkSampler SamplerCache::get(SamplerKey key)
{
    // Without the feature, an anisotropic request is the isotropic sampler, so the
    // cache holds one sampler for both and no key fails.
    key.anisotropic = (key.anisotropic != 0 && m_anisotropyEnabled) ? 1u : 0u;

    const auto found = m_samplers.find(key);
    if (found != m_samplers.end())
    {
        return found->second;
    }

    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = key.magFilter;
    info.minFilter = key.minFilter;
    info.mipmapMode = key.mipmapMode;
    info.addressModeU = key.wrapS;
    info.addressModeV = key.wrapT;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.anisotropyEnable = key.anisotropic != 0 ? VK_TRUE : VK_FALSE;
    info.maxAnisotropy = key.anisotropic != 0 ? m_maxAnisotropy : 1.0f;
    info.minLod = 0.0f;
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(m_device, &info, nullptr, &sampler), "Failed to create sampler");
    m_samplers.emplace(key, sampler);
    return sampler;
}

} // namespace sabercat
