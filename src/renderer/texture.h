// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <map>
#include <span>

#include "sabercat/image.h"

namespace sabercat
{

class Device;

// A 2D sampled RGBA8 sRGB texture. The texels are uploaded through a host-visible
// staging buffer, then the full mip chain is generated on the GPU with linear
// vkCmdBlitImage calls. The image ends in SHADER_READ_ONLY_OPTIMAL.
//
// Blit mips need linear-filter blit support for R8G8B8A8_SRGB, which is checked
// when more than one mip is requested. The constructor throws if it is missing.
class Texture
{
  public:
    static constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_SRGB;

    // rgba holds width * height * 4 bytes, row-major, top row first. With
    // generateMips the chain runs down to 1x1, otherwise only level 0 exists.
    Texture(Device & device, uint32_t width, uint32_t height, std::span<const uint8_t> rgba,
            bool generateMips = true);
    ~Texture() = default;

    // Non-copyable: it owns the image.
    Texture(const Texture &) = delete;
    Texture & operator=(const Texture &) = delete;

    uint32_t width() const
    {
        return m_width;
    }
    uint32_t height() const
    {
        return m_height;
    }
    uint32_t mipLevels() const
    {
        return m_mipLevels;
    }
    VkImage handle() const
    {
        return m_image.getHandle();
    }
    // The view over every mip, for sampling.
    VkImageView imageView() const
    {
        return m_image.getImageView();
    }

  private:
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_mipLevels;
    Image m_image;
};

// The sampler state a glTF or OBJ texture asks for. Field order is by size, all
// 4-byte, so the key has no padding and is directly comparable.
struct SamplerKey
{
    VkSamplerAddressMode wrapS = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode wrapT = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkFilter magFilter = VK_FILTER_LINEAR;
    VkFilter minFilter = VK_FILTER_LINEAR;
    VkSamplerMipmapMode mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    uint32_t anisotropic = 0; // 1 asks for 8x anisotropy, used only when the device enabled it
};
static_assert(sizeof(SamplerKey) == 24, "SamplerKey must stay padding-free");

bool operator<(const SamplerKey & a, const SamplerKey & b);

// Creates one VkSampler per distinct SamplerKey, on first use, and owns them. The
// samplers are destroyed with the cache. Anisotropy is 8x (clamped to the device
// limit) only when the caller says the samplerAnisotropy feature is enabled.
// Otherwise an anisotropic key gets an isotropic sampler, so no key can fail.
class SamplerCache
{
  public:
    SamplerCache(Device & device, bool samplerAnisotropyEnabled);
    ~SamplerCache();

    // Non-copyable: it owns the samplers.
    SamplerCache(const SamplerCache &) = delete;
    SamplerCache & operator=(const SamplerCache &) = delete;

    // The sampler for `key`, created the first time it is asked for. The handle
    // stays valid until the cache is destroyed.
    VkSampler get(SamplerKey key);

    // Number of distinct samplers created so far.
    size_t size() const
    {
        return m_samplers.size();
    }

  private:
    VkDevice m_device;
    float m_maxAnisotropy;
    bool m_anisotropyEnabled;
    std::map<SamplerKey, VkSampler> m_samplers;
};

} // namespace sabercat
