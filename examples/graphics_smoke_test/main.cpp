// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Graphics-pipeline smoke test: GraphicsPipelineDesc and dynamic rendering, end to end.
//
//  1. One triangle into a 64x64 RGBA16F target at 1x. Every pixel whose center is
//     more than 1e-3 px from every edge must equal the CPU coverage mask exactly:
//     covered pixels hold the constant color, uncovered pixels hold the clear value.
//  2. The same triangle into a 4x MSAA RGBA16F target with an AVERAGE resolve to a
//     1x target. A pixel whose whole footprint lies inside the triangle must resolve
//     to the input color exactly (assumption A3). A pixel whose footprint lies outside
//     must resolve to the clear value.
//  3. Malformed descriptions are refused before Vulkan sees them.
//
// The corners are the ones in triangle.slang, in window coordinates on the 64x64
// target: (ndc + 1) * 32 for each NDC value there, which is exact.
// Validation messages are logged as "[validation]"; the run must have none.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/buffer.h"
#include "sabercat/device.h"
#include "sabercat/image.h"
#include "sabercat/pipeline.h"
#include "sabercat/shader_compiler.h"
#include "sabercat/vk_check.h"
#include "texture.h"

using namespace sabercat;

namespace
{

constexpr uint32_t kSize = 64;
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr double kBandPx = 1e-3; // pixels; pixel centers this close to an edge are not checked
constexpr float kColor[4] = {0.25f, 0.5f, 0.75f, 1.0f}; // exact in fp16
constexpr float kClear[4] = {0.0f, 0.0f, 0.0f, 0.0f};

struct Vec2
{
    double x;
    double y;
};

// Window coordinates of the triangle corners (see triangle.slang).
constexpr std::array<Vec2, 3> kCorners = {Vec2{7.25, 5.5}, Vec2{58.75, 12.0}, Vec2{21.5, 57.0}};

int g_failures = 0;

bool check(bool ok, const std::string & what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
    {
        ++g_failures;
    }
    return ok;
}

// Signed distance from p to each edge, in pixels. Edge i runs from corner i to
// corner i+1. Positive is inside, for either winding.
std::array<double, 3> signedDistances(Vec2 p)
{
    const Vec2 a0 = kCorners[0];
    const Vec2 a1 = kCorners[1];
    const Vec2 a2 = kCorners[2];
    const double area2 = (a1.x - a0.x) * (a2.y - a0.y) - (a1.y - a0.y) * (a2.x - a0.x);
    const double sign = area2 > 0.0 ? 1.0 : -1.0;
    std::array<double, 3> d{};
    for (size_t i = 0; i < 3; ++i)
    {
        const Vec2 a = kCorners[i];
        const Vec2 b = kCorners[(i + 1) % 3];
        const double cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        const double length = std::hypot(b.x - a.x, b.y - a.y);
        d[i] = sign * cross / length;
    }
    return d;
}

enum class Footprint
{
    Inside,   // every point of the pixel square is inside the triangle, by more than the band
    Outside,  // the whole square is outside one edge, by more than the band
    Boundary, // neither: not checked
};

// The pixel square with corners at integer coordinates (x, y) to (x+1, y+1). The
// triangle is convex, so a square with all four corners inside lies inside.
Footprint classifySquare(uint32_t x, uint32_t y)
{
    std::array<std::array<double, 3>, 4> corners{};
    const double ox[4] = {0.0, 1.0, 0.0, 1.0};
    const double oy[4] = {0.0, 0.0, 1.0, 1.0};
    for (size_t k = 0; k < 4; ++k)
    {
        corners[k] = signedDistances(Vec2{x + ox[k], y + oy[k]});
    }

    bool allInside = true;
    for (size_t k = 0; k < 4; ++k)
    {
        for (size_t e = 0; e < 3; ++e)
        {
            if (!(corners[k][e] > kBandPx))
            {
                allInside = false;
            }
        }
    }
    if (allInside)
    {
        return Footprint::Inside;
    }
    for (size_t e = 0; e < 3; ++e)
    {
        bool allOutside = true;
        for (size_t k = 0; k < 4; ++k)
        {
            if (!(corners[k][e] < -kBandPx))
            {
                allOutside = false;
            }
        }
        if (allOutside)
        {
            return Footprint::Outside;
        }
    }
    return Footprint::Boundary;
}

// IEEE 754 binary16 to binary32, exact for every finite value.
float halfToFloat(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    const uint32_t mantissa = h & 0x3ffu;
    float value;
    if (exponent == 0)
    {
        value = std::ldexp(static_cast<float>(mantissa), -24);
    }
    else if (exponent == 31)
    {
        value = mantissa != 0 ? NAN : INFINITY;
    }
    else
    {
        value = std::ldexp(static_cast<float>(mantissa | 0x400u), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -value : value;
}

bool sameColor(const float * pixel, const float * expected)
{
    return pixel[0] == expected[0] && pixel[1] == expected[1] && pixel[2] == expected[2]
           && pixel[3] == expected[3];
}

GraphicsPipelineDesc makeDesc(const Device & device, const std::vector<uint32_t> & vs,
                              const std::vector<uint32_t> & fs, VkSampleCountFlagBits samples)
{
    GraphicsPipelineDesc desc;
    desc.vertexSpirv = vs;
    desc.fragmentSpirv = fs;
    desc.vertexEntry = "vsMain";
    desc.fragmentEntry = "fsMain";
    desc.colorFormats[0] = kFormat;
    desc.colorAttachmentCount = 1;
    desc.samples = samples;
    desc.supportedSampleCounts = device.properties().limits.framebufferColorSampleCounts;
    return desc;
}

// Draws the triangle into a target with `samples` samples and returns the 1x result
// as floats, row 0 first, four channels per pixel.
std::vector<float> renderTriangle(Device & device, const std::vector<uint32_t> & vs,
                                  const std::vector<uint32_t> & fs, VkSampleCountFlagBits samples,
                                  VkPipelineLayout layout)
{
    const bool multisampled = samples != VK_SAMPLE_COUNT_1_BIT;

    ImageDesc colorDesc;
    colorDesc.width = kSize;
    colorDesc.height = kSize;
    colorDesc.format = kFormat;
    colorDesc.samples = samples;
    colorDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!multisampled)
    {
        colorDesc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    Image colorImage(device, colorDesc);

    std::unique_ptr<Image> resolveImage;
    if (multisampled)
    {
        ImageDesc resolveDesc;
        resolveDesc.width = kSize;
        resolveDesc.height = kSize;
        resolveDesc.format = kFormat;
        resolveDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        resolveImage = std::make_unique<Image>(device, resolveDesc);
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(kSize) * kSize * 4 * sizeof(uint16_t);
    Buffer readback(
        device, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

    Pipeline pipeline;
    pipeline.createGraphicsPipeline(device.handle(), makeDesc(device, vs, fs, samples), layout);

    device.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            colorImage.transitionLayout(
                cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            if (multisampled)
            {
                resolveImage->transitionLayout(
                    cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            }

            VkClearValue clear{};
            clear.color.float32[0] = 0.0f;
            clear.color.float32[1] = 0.0f;
            clear.color.float32[2] = 0.0f;
            clear.color.float32[3] = 0.0f;

            VkRenderingAttachmentInfo attachment{};
            attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            attachment.imageView = colorImage.getImageView();
            attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachment.storeOp =
                multisampled ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
            attachment.clearValue = clear;
            if (multisampled)
            {
                attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                attachment.resolveImageView = resolveImage->getImageView();
                attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = {{0, 0}, {kSize, kSize}};
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &attachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.getHandle());

            VkViewport viewport{
                0.0f, 0.0f, static_cast<float>(kSize), static_cast<float>(kSize), 0.0f, 1.0f};
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            VkRect2D scissor{{0, 0}, {kSize, kSize}};
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);

            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            // The resolved image in the MSAA case, otherwise the color image.
            const Image & source = multisampled ? *resolveImage : colorImage;
            source.transitionLayout(cmd,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {kSize, kSize, 1};
            vkCmdCopyImageToBuffer(cmd,
                                   source.getHandle(),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback.handle(),
                                   1,
                                   &region);
        });

    std::vector<uint16_t> halves(static_cast<size_t>(kSize) * kSize * 4);
    readback.download(halves.data(), bytes);
    pipeline.destroy(device.handle());

    std::vector<float> pixels(halves.size());
    for (size_t i = 0; i < halves.size(); ++i)
    {
        pixels[i] = halfToFloat(halves[i]);
    }
    return pixels;
}

// 1x: every pixel center that is not within the band of an edge must match the mask.
void checkCoverage(const std::vector<float> & pixels)
{
    int mismatches = 0;
    int covered = 0;
    int uncovered = 0;
    int ties = 0;
    for (uint32_t y = 0; y < kSize; ++y)
    {
        for (uint32_t x = 0; x < kSize; ++x)
        {
            const std::array<double, 3> d = signedDistances(Vec2{x + 0.5, y + 0.5});
            double nearest = INFINITY;
            for (double v : d)
            {
                nearest = std::min(nearest, std::fabs(v));
            }
            if (nearest < kBandPx)
            {
                ++ties;
                continue;
            }
            const bool inside = d[0] > 0.0 && d[1] > 0.0 && d[2] > 0.0;
            if (inside)
            {
                ++covered;
            }
            else
            {
                ++uncovered;
            }
            const float * got = &pixels[(static_cast<size_t>(y) * kSize + x) * 4];
            if (!sameColor(got, inside ? kColor : kClear))
            {
                if (mismatches < 5)
                {
                    std::printf("  mismatch at (%u, %u): got %g %g %g %g\n",
                                x,
                                y,
                                got[0],
                                got[1],
                                got[2],
                                got[3]);
                }
                ++mismatches;
            }
        }
    }
    std::printf(
        "  1x: %d covered, %d uncovered, %d pixels within the band\n", covered, uncovered, ties);
    check(mismatches == 0, "1x coverage matches the CPU mask at every pixel outside the band");
    check(covered > 0 && uncovered > 0, "the triangle covers some pixels and misses others");
}

// 4x MSAA with AVERAGE resolve: an interior pixel is the input color exactly, and an
// exterior pixel is the clear value.
void checkResolved(const std::vector<float> & pixels)
{
    int mismatches = 0;
    int inside = 0;
    int outside = 0;
    int boundary = 0;
    for (uint32_t y = 0; y < kSize; ++y)
    {
        for (uint32_t x = 0; x < kSize; ++x)
        {
            const Footprint footprint = classifySquare(x, y);
            if (footprint == Footprint::Boundary)
            {
                ++boundary;
                continue;
            }
            const bool expectInside = footprint == Footprint::Inside;
            if (expectInside)
            {
                ++inside;
            }
            else
            {
                ++outside;
            }
            const float * got = &pixels[(static_cast<size_t>(y) * kSize + x) * 4];
            if (!sameColor(got, expectInside ? kColor : kClear))
            {
                if (mismatches < 5)
                {
                    std::printf("  resolve mismatch at (%u, %u): got %g %g %g %g\n",
                                x,
                                y,
                                got[0],
                                got[1],
                                got[2],
                                got[3]);
                }
                ++mismatches;
            }
        }
    }
    std::printf("  4x resolve: %d interior, %d exterior, %d boundary pixels not checked\n",
                inside,
                outside,
                boundary);
    check(mismatches == 0,
          "4x AVERAGE resolve returns the input color exactly for fully covered pixels");
    check(inside > 0 && outside > 0, "the MSAA run has both interior and exterior pixels");
}

// Malformed descriptions must throw before Vulkan is called.
void checkRejections(Device & device, const std::vector<uint32_t> & vs,
                     const std::vector<uint32_t> & fs, VkPipelineLayout layout)
{
    {
        GraphicsPipelineDesc desc = makeDesc(device, vs, fs, VK_SAMPLE_COUNT_1_BIT);
        desc.samples = static_cast<VkSampleCountFlagBits>(3);
        Pipeline pipeline;
        bool threw = false;
        try
        {
            pipeline.createGraphicsPipeline(device.handle(), desc, layout);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        check(threw, "a sample count of 3 throws std::invalid_argument");
    }
    {
        GraphicsPipelineDesc desc = makeDesc(device, vs, fs, VK_SAMPLE_COUNT_4_BIT);
        desc.supportedSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        Pipeline pipeline;
        bool threw = false;
        try
        {
            pipeline.createGraphicsPipeline(device.handle(), desc, layout);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check(threw, "a sample count the device does not support throws std::runtime_error");
    }
    {
        GraphicsPipelineDesc desc = makeDesc(device, vs, fs, VK_SAMPLE_COUNT_1_BIT);
        desc.vertexSpirv = std::span<const uint32_t>{};
        Pipeline pipeline;
        bool threw = false;
        try
        {
            pipeline.createGraphicsPipeline(device.handle(), desc, layout);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        check(threw, "an empty vertex shader throws std::invalid_argument");
    }
    {
        ImageDesc desc;
        desc.width = kSize;
        desc.height = kSize;
        desc.mipLevels = 8; // a 64x64 image has 7 levels
        bool threw = false;
        try
        {
            Image image(device, desc);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        check(threw, "a mip count past the extent throws std::invalid_argument");
    }
}

// The texture upload with GPU mip generation, read back, and the sampler cache.
// Every texel is the same, so each mip level must equal the texel to within one
// 8-bit step (the sRGB decode and encode around a linear blit may round by one).
void checkTexture(Device & device)
{
    constexpr uint32_t kTexSize = 4;
    std::vector<uint8_t> texels(static_cast<size_t>(kTexSize) * kTexSize * 4);
    for (size_t i = 0; i < texels.size(); i += 4)
    {
        texels[i] = 128;
        texels[i + 1] = 64;
        texels[i + 2] = 200;
        texels[i + 3] = 255;
    }
    Texture texture(device, kTexSize, kTexSize, texels);
    check(texture.mipLevels() == 3, "a 4x4 texture gets a 3-level mip chain");

    // Byte offsets of the 4x4, 2x2 and 1x1 RGBA8 levels in the readback buffer.
    const std::array<VkDeviceSize, 3> offsets = {0, 64, 80};
    const VkDeviceSize totalBytes = 84;
    Buffer readback(
        device, totalBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    device.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            // The texture ends in SHADER_READ_ONLY_OPTIMAL; move it to a copy source.
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = texture.handle();
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, texture.mipLevels(), 0, 1};
            barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                nullptr,
                0,
                nullptr,
                1,
                &barrier);

            for (uint32_t level = 0; level < texture.mipLevels(); ++level)
            {
                const uint32_t extent = std::max(1u, kTexSize >> level);
                VkBufferImageCopy region{};
                region.bufferOffset = offsets[level];
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                region.imageExtent = {extent, extent, 1};
                vkCmdCopyImageToBuffer(cmd,
                                       texture.handle(),
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback.handle(),
                                       1,
                                       &region);
            }
        });

    std::vector<uint8_t> out(totalBytes);
    readback.download(out.data(), totalBytes);
    int worst = 0;
    for (size_t b = 0; b < out.size(); ++b)
    {
        worst =
            std::max(worst, std::abs(static_cast<int>(out[b]) - static_cast<int>(texels[b % 4])));
    }
    std::printf("  texture: worst texel difference from the source color is %d\n", worst);
    check(worst <= 1, "every mip level of a uniform texture matches the source texel within 1");

    // The sampler cache: one sampler per distinct key, and anisotropy only when enabled.
    const bool anisotropy = device.enabledFeatures().samplerAnisotropy;
    SamplerCache cache(device, anisotropy);
    const VkSampler plain = cache.get(SamplerKey{});
    check(cache.get(SamplerKey{}) == plain, "the same sampler key returns the same sampler");
    SamplerKey aniso;
    aniso.anisotropic = 1;
    const VkSampler anisotropic = cache.get(aniso);
    check(anisotropy ? anisotropic != plain : anisotropic == plain,
          "anisotropic sampling differs from plain only when samplerAnisotropy is enabled");
    SamplerKey clamped;
    clamped.wrapS = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    cache.get(clamped);
    check(cache.size() == (anisotropy ? 3u : 2u), "the cache holds one sampler per distinct key");
}

} // namespace

int main()
{
    try
    {
        Device device;
        device.initialize({}, true);
        if (!device.features().meshRendering)
        {
            std::printf("[SKIP] the GPU lacks dynamic rendering or fragmentStoresAndAtomics\n");
            return 0;
        }

        ShaderCompiler loader(device.handle());
        const std::string dir = SHADER_DIR;
        const std::vector<uint32_t> vs = loader.loadSPIRV(dir + "/graphics_smoke.vert.spv");
        const std::vector<uint32_t> fs = loader.loadSPIRV(dir + "/graphics_smoke.frag.spv");

        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(device.handle(), &layoutInfo, nullptr, &layout),
                 "Failed to create the empty pipeline layout");

        checkRejections(device, vs, fs, layout);
        checkCoverage(renderTriangle(device, vs, fs, VK_SAMPLE_COUNT_1_BIT, layout));
        checkResolved(renderTriangle(device, vs, fs, VK_SAMPLE_COUNT_4_BIT, layout));
        checkTexture(device);

        vkDestroyPipelineLayout(device.handle(), layout, nullptr);
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] graphics_smoke_test threw: %s\n", e.what());
        return 1;
    }

    if (g_failures == 0)
    {
        std::printf("graphics_smoke_test: all checks passed\n");
        return 0;
    }
    std::printf("graphics_smoke_test: %d check(s) failed\n", g_failures);
    return 1;
}
