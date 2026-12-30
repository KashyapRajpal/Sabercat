// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "mesh_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "mesh_lit_layout.h"
#include "mesh_oit_layout.h"
#include "mesh_set.h"
#include "sabercat/buffer.h"
#include "sabercat/command_buffer.h"
#include "sabercat/descriptor_set.h"
#include "sabercat/device.h"
#include "sabercat/image.h"
#include "sabercat/material.h"
#include "sabercat/pipeline.h"
#include "sabercat/shader_compiler.h"
#include "sabercat/vk_check.h"
#include "submit_util.h"

namespace sabercat
{

namespace
{

// Plan 3.0 and 3.1.1: the color is RGBA16F, depth is D32 reversed-Z, the opaque layer
// is RG32F, and the transmittance is R32F (plan 3.1.3).
constexpr VkFormat kColorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
constexpr VkFormat kOpaqueFormat = VK_FORMAT_R32G32_SFLOAT;
constexpr VkFormat kTransmittanceFormat = VK_FORMAT_R32_SFLOAT;

// WeightedOIT formats (plan 3.11.2): accum is blendable RGBA16F, revealage R16F (a running
// product needs more than R8), zNear an R32_UINT storage image updated with atomicMin, and the
// three segment images RGBA32F, RGBA32F and R32F.
constexpr VkFormat kOitAccumFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kOitRevealageFormat = VK_FORMAT_R16_SFLOAT;
constexpr VkFormat kOitZNearFormat = VK_FORMAT_R32_UINT;
constexpr VkFormat kOitFrontFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat kOitBehindFormat = VK_FORMAT_R32_SFLOAT;

// Workgroup size of mesh_resolve and mesh_composite (their numthreads).
constexpr uint32_t kTileSize = 8;

constexpr VkDeviceSize kOpaqueBytesPerPixel = 8;  // RG32F
constexpr VkDeviceSize kColorBytesPerPixel = 8;   // RGBA16F
constexpr VkDeviceSize kOutputBytesPerPixel = 16; // float4

// Bytes of the OIT counter block (mesh_oit_common.slangh, eight uints).
constexpr VkDeviceSize kOitCounterBytes = mesh_gpu::kMeshOitCounterWords * sizeof(uint32_t);
constexpr VkDeviceSize kOitParamsBytes = sizeof(mesh_gpu::MeshOitParams);

// Slots of the compute pipelines in MeshPass::m_compute.
constexpr size_t kComputeResolve = 0;
constexpr size_t kComputeComposite = 1;
constexpr size_t kComputeResolveLit = 2;
constexpr size_t kComputeShadingRate = 3;
// The rate counter block: one uint per rate class (mesh_gpu::kMeshRateCount*).
constexpr VkDeviceSize kRateCounterBytes = mesh_gpu::kMeshRateCountBytes;

VkSampleCountFlagBits sampleFlag(uint32_t samples)
{
    switch (samples)
    {
    case 1:
        return VK_SAMPLE_COUNT_1_BIT;
    case 2:
        return VK_SAMPLE_COUNT_2_BIT;
    case 4:
        return VK_SAMPLE_COUNT_4_BIT;
    case 8:
        return VK_SAMPLE_COUNT_8_BIT;
    default:
        throw std::invalid_argument("MeshPass: msaaSamples must be 1, 2, 4 or 8");
    }
}

size_t sampleSlot(uint32_t samples)
{
    switch (samples)
    {
    case 1:
        return 0;
    case 2:
        return 1;
    case 4:
        return 2;
    default:
        return 3;
    }
}

uint32_t dispatchGroups(uint32_t extent)
{
    return (extent + kTileSize - 1) / kTileSize;
}

// One image barrier over every mip and layer of the aspect. The stages and access
// masks are the caller's, so every dependency is spelled out at its call site.
void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                  VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                  VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
{
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// One barrier over a whole buffer range. The stages and access masks are the caller's.
void bufferBarrier(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize size,
                   VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                   VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
{
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

// Writes an image view with an explicit layout. DescriptorSet::bindImage always
// uses GENERAL, which the sampled images here are not in.
void writeImageDescriptor(VkDevice device, VkDescriptorSet set, uint32_t binding,
                          VkDescriptorType type, VkImageView view, VkImageLayout layout)
{
    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = layout;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

VkDescriptorSetLayoutBinding layoutBinding(uint32_t binding, VkDescriptorType type,
                                           VkShaderStageFlags stages)
{
    VkDescriptorSetLayoutBinding result{};
    result.binding = binding;
    result.descriptorType = type;
    result.descriptorCount = 1;
    result.stageFlags = stages;
    return result;
}

// IEEE 754 binary16 to binary32, exact for every value. The verification readback
// needs the exact value, so the fp16 texels are not rounded again.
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

} // namespace

MeshPass::MeshPass(Device & device, MeshSet & meshSet, const std::string & shaderDir)
    : m_device(device), m_meshSet(meshSet), m_shaderDir(shaderDir), m_vk(device.handle())
{
    try
    {
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = device.submitQueueFamily();
        VK_CHECK(vkCreateCommandPool(m_vk, &poolInfo, nullptr, &m_commandPool),
                 "Failed to create MeshPass command pool");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(m_vk, &fenceInfo, nullptr, &m_fence),
                 "Failed to create MeshPass fence");

        // Set 0 is the frame data, set 1 the per-material base color. Both
        // graphics stages read the frame set, so every binding is visible to both.
        const VkShaderStageFlags graphicsStages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        m_layouts = std::make_unique<DescriptorSet>(m_vk);
        // The transparent pass adds the fragment records and the counter block to this
        // set (mesh_common.slangh). The opaque pass does not use them.
        // The WeightedOIT bindings 4-6 (mesh_oit_common.slangh) share set 0: the OIT pass uses
        // this set and the same material set and push constant as the opaque pass. Bindings
        // 4-6 are not written by the sorted passes, which do not statically use them.
        m_frameLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshFrameBinding,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshInstanceBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshMaterialBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshVertexBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshOitParamsBinding,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshOitTransparentZNearBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshOitTransparentCounterBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshFragmentBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshFragmentCounterBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshFragmentTieBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            layoutBinding(mesh_gpu::kMeshIndexBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
            // The lit payload of the fragments (mesh_transparent_lit writes it, the lit layer reads
            // it). Unused by the unlit passes, which do not statically use it.
            layoutBinding(mesh_lit::kMeshLitExtraBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          graphicsStages),
        });
        m_materialLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshBaseColorBinding,
                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                          VK_SHADER_STAGE_FRAGMENT_BIT),
        });
        m_resolveLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshResolveDepthBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshResolveColorBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshResolveOpaqueBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
        });
        m_compositeLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshCompositeColorBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshCompositeTransmittanceBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshCompositeOutputBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshCompositeImageBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
        });
        // mesh_resolve_lit (mesh_lit_common.slangh): depth, T1-T3 sampled; opaqueDC, B0-B2 storage.
        m_litResolveLayout = m_layouts->createLayout({
            layoutBinding(mesh_lit::kResolveLitDepthBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitT1Binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitT2Binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitT3Binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitOpaqueBinding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitLayerB0Binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitLayerB1Binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_lit::kResolveLitLayerB2Binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
        });

        m_frameDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_frameDescriptors->createPool(
            1,
            {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9},
             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}});
        m_frameSet = m_frameDescriptors->allocate(m_frameLayout);

        m_resolveDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_resolveDescriptors->createPool(
            1,
            {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}});
        m_resolveSet = m_resolveDescriptors->allocate(m_resolveLayout);

        m_compositeDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_compositeDescriptors->createPool(
            1,
            {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2},
             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}});
        m_compositeSet = m_compositeDescriptors->allocate(m_compositeLayout);

        m_litResolveDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_litResolveDescriptors->createPool(
            1,
            {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}});
        m_litResolveSet = m_litResolveDescriptors->allocate(m_litResolveLayout);

        // shading_rate_build (mesh_gpu::kMeshRate*): Tf, opaqueDC and the rate image as storage images
        // in GENERAL, and the rate counts. The descriptors are written by each adaptive frame, since
        // the images change with the size.
        m_rateLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshRateTransmittanceBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOpaqueBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateImageBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateCountBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRatePrepassColorBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
        });
        m_rateDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_rateDescriptors->createPool(1,
                                      {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3},
                                       {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                                       {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}});
        m_rateSet = m_rateDescriptors->allocate(m_rateLayout);

        // shading_rate_build_oit (mesh_gpu::kMeshRateOit*): the WeightedOIT segments and the accumulation
        // pair, opaqueDC, the rate image and the counts. Written by each WeightedOIT adaptive frame.
        m_rateOitLayout = m_layouts->createLayout({
            layoutBinding(mesh_gpu::kMeshRateOitFrontBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitMiddleBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitAccumBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitRevealageBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitOpaqueBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitImageBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitCountBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          VK_SHADER_STAGE_COMPUTE_BIT),
            layoutBinding(mesh_gpu::kMeshRateOitPrepassColorBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                          VK_SHADER_STAGE_COMPUTE_BIT),
        });
        m_rateOitDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_rateOitDescriptors->createPool(1,
                                         {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
                                          {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}});
        m_rateOitSet = m_rateOitDescriptors->allocate(m_rateOitLayout);
        if (device.enabledFeatures().fragmentShadingRate)
        {
            m_cmdSetFragmentShadingRate =
                reinterpret_cast<PFN_vkCmdSetFragmentShadingRateKHR>(
                    vkGetDeviceProcAddr(m_vk, "vkCmdSetFragmentShadingRateKHR"));
        }

        // The opaque pipelines are built with this layout, which is not owned by a
        // Pipeline (createGraphicsPipeline takes the layout from the caller).
        const VkDescriptorSetLayout setLayouts[2] = {m_frameLayout, m_materialLayout};
        VkPushConstantRange pushRange{};
        pushRange.stageFlags = graphicsStages;
        pushRange.size = sizeof(mesh_gpu::MeshDrawPush);
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 2;
        layoutInfo.pSetLayouts = setLayouts;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(m_vk, &layoutInfo, nullptr, &m_opaqueLayout),
                 "Failed to create mesh opaque pipeline layout");

        // The transparent pipelines: the same sets, and the 24 B push of the non-indexed draws.
        VkPushConstantRange transparentPushRange{};
        transparentPushRange.stageFlags = graphicsStages;
        transparentPushRange.size = sizeof(mesh_gpu::MeshTransparentPush);
        VkPipelineLayoutCreateInfo transparentLayoutInfo = layoutInfo;
        transparentLayoutInfo.pPushConstantRanges = &transparentPushRange;
        VK_CHECK(vkCreatePipelineLayout(m_vk, &transparentLayoutInfo, nullptr, &m_transparentLayout),
                 "Failed to create mesh transparent pipeline layout");

        // The frame params are rewritten every frame, so they live in host-visible
        // memory that stays mapped. The buffer is the lit frame record (112 B): the unlit
        // kernels read its first 96 B, the lit kernels all of it.
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = sizeof(mesh_lit::MeshLitFrameParams);
        bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                          | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo mapped{};
        VK_CHECK(vmaCreateBuffer(device.allocator(),
                                 &bufferInfo,
                                 &allocInfo,
                                 &m_frameUbo,
                                 &m_frameUboAllocation,
                                 &mapped),
                 "Failed to create mesh frame uniform buffer");
        m_frameUboMapped = mapped.pMappedData;
        m_frameDescriptors->bindBuffer(m_frameSet,
                                       mesh_gpu::kMeshFrameBinding,
                                       m_frameUbo,
                                       0,
                                       sizeof(mesh_lit::MeshLitFrameParams),
                                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    }
    catch (...)
    {
        release();
        throw;
    }
}

MeshPass::~MeshPass()
{
    release();
}

void MeshPass::release()
{
    releaseTargets();
    // The pools go before the device (the destructor order of the members would also do it).
    for (GpuTimestamps & timestamps : m_timestamps)
    {
        timestamps.destroy();
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_opaque)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_transparent)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_litOpaque)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_litTransparent)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_prepass)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_shaded)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_litShaded)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    if (m_rateOit)
    {
        m_rateOit->destroy(m_vk); // also destroys the layout the Pipeline created
        m_rateOit.reset();
    }
    if (m_shadowDepth)
    {
        m_shadowDepth->destroy(m_vk);
        m_shadowDepth.reset();
    }
    m_lightDepth.reset();
    m_lightDepthSize = 0;
    m_fragments.reset();
    m_fragmentTie.reset();
    m_fragmentCounter.reset();
    m_litExtra.reset();
    for (std::unique_ptr<Pipeline> & pipeline : m_oitAccumulate)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk);
            pipeline.reset();
        }
    }
    if (m_oitComposite)
    {
        m_oitComposite->destroy(m_vk); // also destroys the layout the Pipeline created
        m_oitComposite.reset();
    }
    for (std::unique_ptr<Pipeline> & pipeline : m_compute)
    {
        if (pipeline)
        {
            pipeline->destroy(m_vk); // also destroys the layout the Pipeline created
            pipeline.reset();
        }
    }
    if (m_opaqueLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(m_vk, m_opaqueLayout, nullptr);
        m_opaqueLayout = VK_NULL_HANDLE;
    }
    if (m_transparentLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(m_vk, m_transparentLayout, nullptr);
        m_transparentLayout = VK_NULL_HANDLE;
    }
    m_materialSets.clear();
    m_materialDescriptors.reset();
    m_frameDescriptors.reset();
    m_resolveDescriptors.reset();
    m_compositeDescriptors.reset();
    m_litResolveDescriptors.reset();
    m_litResolveLayout = VK_NULL_HANDLE;
    m_litResolveSet = VK_NULL_HANDLE;
    m_oitCompositeDescriptors.reset();
    m_oitCompositeLayout = VK_NULL_HANDLE;
    m_oitCompositeSet = VK_NULL_HANDLE;
    m_layouts.reset();
    if (m_frameUbo != VK_NULL_HANDLE)
    {
        vmaDestroyBuffer(m_device.allocator(), m_frameUbo, m_frameUboAllocation);
        m_frameUbo = VK_NULL_HANDLE;
        m_frameUboAllocation = VK_NULL_HANDLE;
        m_frameUboMapped = nullptr;
    }
    if (m_fence != VK_NULL_HANDLE)
    {
        vkDestroyFence(m_vk, m_fence, nullptr);
        m_fence = VK_NULL_HANDLE;
    }
    if (m_commandPool != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(m_vk, m_commandPool, nullptr);
        m_commandPool = VK_NULL_HANDLE;
    }
}

void MeshPass::releaseLitTargets()
{
    for (std::unique_ptr<Image> & image : m_litMultisampled)
    {
        image.reset();
    }
    for (std::unique_ptr<Image> & image : m_lit)
    {
        image.reset();
    }
    for (std::unique_ptr<Image> & image : m_layerB)
    {
        image.reset();
    }
    m_litTargetsValid = false;
    m_litValid = false;
}

void MeshPass::releaseTargets()
{
    releaseOitTargets();
    releaseLitTargets();
    m_rate.reset();
    m_rateWidth = 0;
    m_rateHeight = 0;
    m_rateTexelWidth = 0;
    m_rateTexelHeight = 0;
    m_adaptive = false;
    m_depthKept = false;
    m_rateValid = false;
    m_litPending = false;
    m_transmittance.reset();
    m_opaqueDC.reset();
    m_depth.reset();
    m_multisampledDepth.reset();
    m_color.reset();
    m_multisampledColor.reset();
    m_hasTargets = false;
    m_width = 0;
    m_height = 0;
    m_samples = 1;
    m_frameValid = false;
}

void MeshPass::releaseOitTargets()
{
    m_oitAccumMultisampled.reset();
    m_oitAccum.reset();
    m_oitRevealageMultisampled.reset();
    m_oitRevealage.reset();
    m_oitZNear.reset();
    m_oitFront.reset();
    m_oitMiddle.reset();
    m_oitBehind.reset();
    m_oitParams.reset();
    m_oitCounter.reset();
    m_oitCounterReadback.reset();
    m_oitTargetsValid = false;
    m_oitAccumulated = false;
    m_oitComposited = false;
    m_oitHasSplats = false;
    m_oitCounts = {};
}

void MeshPass::ensureTargets(uint32_t width, uint32_t height, uint32_t samples)
{
    if (m_hasTargets && width == m_width && height == m_height && samples == m_samples)
    {
        return;
    }
    releaseTargets();
    const VkSampleCountFlagBits sampleBits = sampleFlag(samples);

    // T0. Without MSAA it is the color attachment itself. With MSAA it is the
    // resolve target, so it needs the color usage too.
    ImageDesc color;
    color.width = width;
    color.height = height;
    color.format = kColorFormat;
    color.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                  | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_color = std::make_unique<Image>(m_device, color);

    if (samples > 1)
    {
        ImageDesc multisampled;
        multisampled.width = width;
        multisampled.height = height;
        multisampled.format = kColorFormat;
        multisampled.samples = sampleBits;
        multisampled.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        m_multisampledColor = std::make_unique<Image>(m_device, multisampled);
    }

    // With MSAA the opaque pass draws into the multisampled depth and resolves it with
    // depth MAX into the 1x depth. The resolve kernel reads only the 1x image, so no
    // shader ever sees a multisampled image (see mesh_common.slangh).
    if (samples > 1)
    {
        ImageDesc multisampledDepth;
        multisampledDepth.width = width;
        multisampledDepth.height = height;
        multisampledDepth.format = kDepthFormat;
        multisampledDepth.samples = sampleBits;
        multisampledDepth.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        multisampledDepth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        m_multisampledDepth = std::make_unique<Image>(m_device, multisampledDepth);
    }
    ImageDesc depth;
    depth.width = width;
    depth.height = height;
    depth.format = kDepthFormat;
    depth.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    depth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    m_depth = std::make_unique<Image>(m_device, depth);

    ImageDesc opaque;
    opaque.width = width;
    opaque.height = height;
    opaque.format = kOpaqueFormat;
    opaque.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_opaqueDC = std::make_unique<Image>(m_device, opaque);

    // Tf is written by the splat stop (storage) and read by the composite (sampled).
    // TRANSFER_DST: renderLitLayer() clears it to 1 for the lit layer (a mesh-only frame has no
    // splat stop to write it).
    ImageDesc transmittance;
    transmittance.width = width;
    transmittance.height = height;
    transmittance.format = kTransmittanceFormat;
    transmittance.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                          | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_transmittance = std::make_unique<Image>(m_device, transmittance);

    m_width = width;
    m_height = height;
    m_samples = samples;
    m_hasTargets = true;
}

void MeshPass::ensurePipelines(uint32_t samples)
{
    ShaderCompiler compiler(m_vk);

    std::unique_ptr<Pipeline> & opaque = m_opaque[sampleSlot(samples)];
    if (!opaque)
    {
        const std::vector<uint32_t> vertex =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque.vert.spv");
        const std::vector<uint32_t> fragment =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexSpirv = vertex;
        desc.fragmentSpirv = fragment;
        desc.vertexEntry = "vsMain";
        desc.fragmentEntry = "fsMain";
        desc.colorFormats[0] = kColorFormat;
        desc.colorAttachmentCount = 1; // no blend: the default ColorBlendAttachment
        desc.depthFormat = kDepthFormat;
        desc.depthCompareOp = VK_COMPARE_OP_GREATER; // reversed-Z
        desc.depthTestEnable = 1;
        desc.depthWriteEnable = 1;
        desc.samples = sampleFlag(samples);
        desc.supportedSampleCounts = m_device.properties().limits.framebufferColorSampleCounts
                                     & m_device.properties().limits.framebufferDepthSampleCounts;

        auto pipeline = std::make_unique<Pipeline>();
        pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
        opaque = std::move(pipeline);
    }

    const auto buildCompute = [&](size_t index, const char * name, VkDescriptorSetLayout layout,
                                  uint32_t pushSize)
    {
        if (m_compute[index])
        {
            return;
        }
        const std::vector<uint32_t> spirv =
            compiler.loadSPIRV(m_shaderDir + "/" + name + ".comp.spv");
        const VkShaderModule module = compiler.createShaderModule(spirv);
        auto pipeline = std::make_unique<Pipeline>();
        const VkPipelineLayout pipelineLayout = pipeline->createPipelineLayout(
            m_vk, layout, pushSize, VK_SHADER_STAGE_COMPUTE_BIT);
        pipeline->createComputePipeline(m_vk, module, pipelineLayout);
        compiler.destroyShaderModule(module);
        m_compute[index] = std::move(pipeline);
    };
    constexpr uint32_t kResolvePush = sizeof(mesh_gpu::MeshResolvePush);
    constexpr uint32_t kCompositePush = sizeof(mesh_gpu::MeshCompositePush);
    buildCompute(kComputeResolve, "mesh_resolve", m_resolveLayout, kResolvePush);
    buildCompute(kComputeComposite, "mesh_composite", m_compositeLayout, kCompositePush);
}

void MeshPass::ensureTransparentPipeline(uint32_t samples)
{
    std::unique_ptr<Pipeline> & transparent = m_transparent[sampleSlot(samples)];
    if (transparent)
    {
        return;
    }
    ShaderCompiler compiler(m_vk);
    const std::vector<uint32_t> vertex =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent.vert.spv");
    const std::vector<uint32_t> fragment =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent.frag.spv");

    GraphicsPipelineDesc desc;
    desc.vertexSpirv = vertex;
    desc.fragmentSpirv = fragment;
    desc.vertexEntry = "vsMain";
    desc.fragmentEntry = "fsMain";
    // No color attachment: the pass only appends records. Its depth is the opaque
    // pass's, loaded, so the test is GREATER and nothing is written back.
    desc.colorAttachmentCount = 0;
    desc.depthFormat = kDepthFormat;
    desc.depthCompareOp = VK_COMPARE_OP_GREATER;
    desc.depthTestEnable = 1;
    desc.depthWriteEnable = 0;
    desc.samples = sampleFlag(samples);
    desc.supportedSampleCounts = m_device.properties().limits.framebufferDepthSampleCounts;

    auto pipeline = std::make_unique<Pipeline>();
    pipeline->createGraphicsPipeline(m_vk, desc, m_transparentLayout);
    transparent = std::move(pipeline);
}

void MeshPass::ensureLitTargets()
{
    if (m_litTargetsValid)
    {
        return;
    }
    // Called after ensureTargets(), so m_width, m_height and m_samples are the current targets.
    for (uint32_t plane = 0; plane < 3; ++plane)
    {
        ImageDesc lit;
        lit.width = m_width;
        lit.height = m_height;
        lit.format = kColorFormat;
        lit.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        m_lit[plane] = std::make_unique<Image>(m_device, lit);
        if (m_samples > 1)
        {
            ImageDesc multisampled = lit;
            multisampled.samples = sampleFlag(m_samples);
            multisampled.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            m_litMultisampled[plane] = std::make_unique<Image>(m_device, multisampled);
        }
    }
    for (uint32_t plane = 0; plane < 3; ++plane)
    {
        // The layer B planes are written by mesh_resolve_lit and read by deferred_lighting_mesh.
        ImageDesc layer;
        layer.width = m_width;
        layer.height = m_height;
        layer.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        layer.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        m_layerB[plane] = std::make_unique<Image>(m_device, layer);
    }
    m_litTargetsValid = true;
}

void MeshPass::ensureLitPipelines(uint32_t samples)
{
    ShaderCompiler compiler(m_vk);

    std::unique_ptr<Pipeline> & opaque = m_litOpaque[sampleSlot(samples)];
    if (!opaque)
    {
        const std::vector<uint32_t> vertex =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque_lit.vert.spv");
        const std::vector<uint32_t> fragment =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque_lit.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexSpirv = vertex;
        desc.fragmentSpirv = fragment;
        desc.vertexEntry = "vsMain";
        desc.fragmentEntry = "fsMain";
        // T1, T2, T3 in this order (mesh_opaque_lit.slang). No blend: the default attachment state.
        desc.colorFormats[0] = kColorFormat;
        desc.colorFormats[1] = kColorFormat;
        desc.colorFormats[2] = kColorFormat;
        desc.colorAttachmentCount = 3;
        desc.depthFormat = kDepthFormat;
        desc.depthCompareOp = VK_COMPARE_OP_GREATER; // reversed-Z, as the unlit opaque pass
        desc.depthTestEnable = 1;
        desc.depthWriteEnable = 1;
        desc.samples = sampleFlag(samples);
        desc.supportedSampleCounts = m_device.properties().limits.framebufferColorSampleCounts
                                     & m_device.properties().limits.framebufferDepthSampleCounts;

        auto pipeline = std::make_unique<Pipeline>();
        pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
        opaque = std::move(pipeline);
    }

    if (!m_compute[kComputeResolveLit])
    {
        const std::vector<uint32_t> spirv =
            compiler.loadSPIRV(m_shaderDir + "/mesh_resolve_lit.comp.spv");
        const VkShaderModule module = compiler.createShaderModule(spirv);
        auto pipeline = std::make_unique<Pipeline>();
        const VkPipelineLayout pipelineLayout = pipeline->createPipelineLayout(
            m_vk, m_litResolveLayout, sizeof(mesh_gpu::MeshResolvePush), VK_SHADER_STAGE_COMPUTE_BIT);
        pipeline->createComputePipeline(m_vk, module, pipelineLayout);
        compiler.destroyShaderModule(module);
        m_compute[kComputeResolveLit] = std::move(pipeline);
    }
}

void MeshPass::ensureLitTransparentPipeline(uint32_t samples)
{
    std::unique_ptr<Pipeline> & transparent = m_litTransparent[sampleSlot(samples)];
    if (transparent)
    {
        return;
    }
    ShaderCompiler compiler(m_vk);
    const std::vector<uint32_t> vertex =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent_lit.vert.spv");
    const std::vector<uint32_t> fragment =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent_lit.frag.spv");

    GraphicsPipelineDesc desc;
    desc.vertexSpirv = vertex;
    desc.fragmentSpirv = fragment;
    desc.vertexEntry = "vsMain";
    desc.fragmentEntry = "fsMain";
    // As mesh_transparent: no color attachment, the opaque depth loaded and not written.
    desc.colorAttachmentCount = 0;
    desc.depthFormat = kDepthFormat;
    desc.depthCompareOp = VK_COMPARE_OP_GREATER;
    desc.depthTestEnable = 1;
    desc.depthWriteEnable = 0;
    desc.samples = sampleFlag(samples);
    desc.supportedSampleCounts = m_device.properties().limits.framebufferDepthSampleCounts;

    auto pipeline = std::make_unique<Pipeline>();
    pipeline->createGraphicsPipeline(m_vk, desc, m_transparentLayout);
    transparent = std::move(pipeline);
}

void MeshPass::uploadFrame(const mesh_gpu::MeshFrameParams & frame, const glm::vec3 & cameraPosition)
{
    mesh_lit::MeshLitFrameParams uploaded{};
    uploaded.frame = frame;
    uploaded.cameraPosition = glm::vec4(cameraPosition, 0.0f);
    std::memcpy(m_frameUboMapped, &uploaded, sizeof(uploaded));
    vmaFlushAllocation(m_device.allocator(), m_frameUboAllocation, 0, sizeof(uploaded));
}

void MeshPass::ensureFragmentBuffers(uint32_t capacity, bool lit)
{
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(capacity) * sizeof(mesh_gpu::MeshFragmentGpu);
    const VkDeviceSize maxRange = m_device.properties().limits.maxStorageBufferRange;
    if (bytes > maxRange)
    {
        throw std::runtime_error("MeshPass: " + std::to_string(capacity)
                                 + " transparent fragments need " + std::to_string(bytes)
                                 + " bytes, above the device's maxStorageBufferRange ("
                                 + std::to_string(maxRange)
                                 + "); lower MeshRenderSettings::maxTransparentFragments");
    }
    // The records are rewritten by every transparent pass, so a grown buffer does not keep
    // the old contents.
    if (!m_fragments || m_fragments->size() < bytes)
    {
        m_fragments.reset();
        m_fragments = std::make_unique<Buffer>(m_device, bytes);
    }
    // The tie words: one uint per record at the same index, grown with the records.
    const VkDeviceSize tieBytes = static_cast<VkDeviceSize>(capacity) * sizeof(uint32_t);
    if (!m_fragmentTie || m_fragmentTie->size() < tieBytes)
    {
        m_fragmentTie.reset();
        m_fragmentTie = std::make_unique<Buffer>(m_device, tieBytes);
    }
    if (lit)
    {
        // The lit payload has the same index as the records, so it has the same capacity.
        const VkDeviceSize litBytes =
            static_cast<VkDeviceSize>(capacity) * sizeof(mesh_lit::MeshLitExtraGpu);
        if (litBytes > maxRange)
        {
            throw std::runtime_error("MeshPass: " + std::to_string(capacity)
                                     + " lit transparent fragments need " + std::to_string(litBytes)
                                     + " bytes, above the device's maxStorageBufferRange ("
                                     + std::to_string(maxRange)
                                     + "); lower MeshRenderSettings::maxTransparentFragments");
        }
        if (!m_litExtra || m_litExtra->size() < litBytes)
        {
            m_litExtra.reset();
            m_litExtra = std::make_unique<Buffer>(m_device, litBytes);
        }
    }
    if (!m_fragmentCounter)
    {
        // INDIRECT: fragment_binning is dispatched from the groups word of this block.
        m_fragmentCounter = std::make_unique<Buffer>(
            m_device, static_cast<VkDeviceSize>(mesh_gpu::kMeshFragmentCounterBytes),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
}

void MeshPass::bindFrameBuffers()
{
    // The per-frame descriptors name the MeshSet's current buffers, which move when
    // the mesh set grows. Every submission is waited on, so no in-flight frame uses
    // them while they are rewritten.
    const BufferView instances = m_meshSet.instanceView();
    const BufferView materialRecords = m_meshSet.materialView();
    const BufferView vertices = m_meshSet.vertexView();
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshInstanceBinding,
                                   instances.buffer,
                                   instances.offset,
                                   instances.size,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshMaterialBinding,
                                   materialRecords.buffer,
                                   materialRecords.offset,
                                   materialRecords.size,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshVertexBinding,
                                   vertices.buffer,
                                   vertices.offset,
                                   vertices.size,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    // The transparent vertex stages fetch their indices from here (non-indexed draws).
    const BufferView indices = m_meshSet.indexView();
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshIndexBinding,
                                   indices.buffer,
                                   indices.offset,
                                   indices.size,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
}

BufferView MeshPass::fragmentView() const
{
    if (!m_fragments)
    {
        throw std::runtime_error("MeshPass::fragmentView: no transparent pass has run");
    }
    BufferView view;
    view.buffer = m_fragments->handle();
    view.offset = 0;
    view.size = m_fragments->size();
    view.stride = sizeof(mesh_gpu::MeshFragmentGpu);
    return view;
}

BufferView MeshPass::fragmentTieView() const
{
    if (!m_fragmentTie)
    {
        throw std::runtime_error("MeshPass::fragmentTieView: no transparent pass has run");
    }
    BufferView view;
    view.buffer = m_fragmentTie->handle();
    view.offset = 0;
    view.size = m_fragmentTie->size();
    view.stride = sizeof(uint32_t);
    return view;
}

BufferView MeshPass::fragmentCounterView() const
{
    if (!m_fragmentCounter)
    {
        throw std::runtime_error("MeshPass::fragmentCounterView: no transparent pass has run");
    }
    BufferView view;
    view.buffer = m_fragmentCounter->handle();
    view.offset = 0;
    view.size = m_fragmentCounter->size();
    view.stride = sizeof(uint32_t);
    return view;
}

void MeshPass::ensureMaterialSets()
{
    // Materials change only with the mesh scene, and every such change bumps the
    // generation. The sets are rebuilt then, and not per frame.
    const uint64_t generation = m_meshSet.meshGeneration();
    if (m_materialSetsValid && generation == m_materialGeneration)
    {
        return;
    }
    // The old pool and its sets go away together. Every submission is waited on, so
    // nothing still reads them.
    m_materialSets.clear();
    m_materialDescriptors.reset();
    m_materialSetsValid = false;

    const uint32_t count = m_meshSet.materialCount();
    if (count > 0)
    {
        m_materialDescriptors = std::make_unique<DescriptorSet>(m_vk);
        m_materialDescriptors->createPool(count,
                                          {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count}});
        m_materialSets.reserve(count);
        for (uint32_t material = 0; material < count; ++material)
        {
            const VkDescriptorSet set = m_materialDescriptors->allocate(m_materialLayout);
            VkDescriptorImageInfo info{};
            info.sampler = m_meshSet.sampler(m_meshSet.materialSamplerKey(material));
            info.imageView = m_meshSet.materialTextureView(material);
            info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = mesh_gpu::kMeshBaseColorBinding;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &info;
            vkUpdateDescriptorSets(m_vk, 1, &write, 0, nullptr);
            m_materialSets.push_back(set);
        }
    }
    m_materialGeneration = generation;
    m_materialSetsValid = true;
}

// Records `record` into a one-shot command buffer from m_commandPool, submits it and
// waits on m_fence. If the wait fails and vkQueueWaitIdle cannot drain the queue, the
// command buffer may still be pending: it is leaked (not freed), m_commandPool is
// retired so it is never reset again, and the wait failure is thrown. The member fence
// is not released on that path; it stays owned by the pass and is destroyed at teardown.
void MeshPass::submitAndWait(const std::function<void(VkCommandBuffer)> & record, const char * what)
{
    resetPoolUnlessRetired(m_vk, m_commandPool, "Failed to reset MeshPass command pool");

    // Owned by pointer so the leak path can release it without running its destructor.
    std::unique_ptr<CommandBuffer> cmd = std::make_unique<CommandBuffer>(m_vk, m_commandPool);
    cmd->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    Device::recordGlobalBarrier(cmd->getHandle()); // queue contract, see Device
    record(cmd->getHandle());
    Device::recordGlobalBarrier(cmd->getHandle());
    cmd->end();

    VkCommandBuffer handle = cmd->getHandle();
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkResetFences(m_vk, 1, &m_fence), "Failed to reset MeshPass fence");
    VK_CHECK(vkQueueSubmit(m_device.submitQueue(), 1, &submitInfo, m_fence),
             std::string("Failed to submit ") + what);
    const VkResult waited = vkWaitForFences(m_vk, 1, &m_fence, VK_TRUE, UINT64_MAX);
    if (waited != VK_SUCCESS && vkQueueWaitIdle(m_device.submitQueue()) != VK_SUCCESS)
    {
        // The queue cannot be drained, so the command buffer may still be pending; freeing
        // it would be invalid. Leak it and retire the pool it was allocated from.
        (void)cmd.release();
        retirePool(m_commandPool);
    }
    VK_CHECK(waited, std::string("Failed to wait for ") + what);
}

namespace
{
// The stamps of each timed submission kind, in MeshPass::TimedPass order. The opaque submission
// stamps its start, the end of its draw and the end of its resolve; the others stamp start and end.
// One entry per TimedPass, in its order. The lit color pass has two stamps like the others.
constexpr std::array<uint32_t, 8> kTimingSlots{3, 2, 2, 2, 2, 2, 2, 2};
} // namespace

void MeshPass::setStageTimingEnabled(bool enabled)
{
    m_timingEnabled = enabled;
    for (size_t i = 0; i < m_timestamps.size(); ++i)
    {
        if (enabled)
        {
            // Unsupported queues leave the pool absent, and the timings stay invalid.
            m_timestamps[i].create(m_device, kTimingSlots[i]);
        }
        else
        {
            m_timestamps[i].destroy();
        }
    }
    resetStageTimings();
}

bool MeshPass::timingActive(TimedPass pass) const
{
    return m_timingEnabled && m_timestamps[static_cast<size_t>(pass)].valid();
}

void MeshPass::beginTiming(VkCommandBuffer cmd, TimedPass pass) const
{
    if (timingActive(pass))
    {
        const GpuTimestamps & timestamps = m_timestamps[static_cast<size_t>(pass)];
        timestamps.reset(cmd);
        timestamps.write(cmd, 0);
    }
}

void MeshPass::stampTiming(VkCommandBuffer cmd, TimedPass pass, uint32_t slot) const
{
    if (timingActive(pass))
    {
        m_timestamps[static_cast<size_t>(pass)].write(cmd, slot);
    }
}

void MeshPass::resetStageTimings()
{
    m_timings = MeshStageTimings{};
    m_timingInvalidated = false;
}

void MeshPass::invalidateStageTimings()
{
    m_timingInvalidated = true;
    m_timings.valid = false;
}

void MeshPass::collectTiming(TimedPass pass, std::initializer_list<TimingSpan> spans)
{
    if (!timingActive(pass))
    {
        return;
    }
    GpuTimestamps & timestamps = m_timestamps[static_cast<size_t>(pass)];
    timestamps.read(); // the submission has been waited on
    for (const TimingSpan & span : spans)
    {
        const float value = timestamps.millisBetween(span.from, span.to);
        float & field = m_timings.*(span.field);
        field = span.accumulate ? field + value : value;
    }
    m_timings.valid = !m_timingInvalidated;
    updateTotalTiming();
}

void MeshPass::updateTotalTiming()
{
    // In Off the color pass repeats the opaque draw, so it is not added to the total again.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float stages[] = {
        m_timings.opaque,
        m_timings.resolve,
        m_timings.transparent,
        m_timings.fragmentBinning,
        m_timings.rateImage,
        m_adaptive ? m_timings.colorPass : nan,
        m_timings.composite,
        m_timings.oitAccumulate,
        m_timings.oitComposite,
    };
    float total = 0.0f;
    bool any = false;
    for (const float stage : stages)
    {
        if (!std::isnan(stage))
        {
            total += stage;
            any = true;
        }
    }
    m_timings.total = any ? total : nan;
}

void MeshPass::renderLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                           std::span<const MeshMaterialHost> materials,
                           std::span<const uint32_t> instanceFlags, MeshFrameStats & stats)
{
    renderOpaqueLayer(frame, samples, materials, instanceFlags, stats, false, false,
                      glm::vec3(0.0f));
}

void MeshPass::renderPrepass(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                             std::span<const MeshMaterialHost> materials,
                             std::span<const uint32_t> instanceFlags, MeshFrameStats & stats, bool lit,
                             const glm::vec3 & cameraPosition)
{
    renderOpaqueLayer(frame, samples, materials, instanceFlags, stats, true, lit, cameraPosition);
}

void MeshPass::renderOpaqueLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                                 std::span<const MeshMaterialHost> materials,
                                 std::span<const uint32_t> instanceFlags, MeshFrameStats & stats,
                                 bool prepass, bool lit, const glm::vec3 & cameraPosition)
{
    const uint32_t width = frame.width;
    const uint32_t height = frame.height;
    if (width == 0 || height == 0)
    {
        return;
    }
    sampleFlag(samples); // throws for a count other than 1, 2, 4 or 8
    // The MSAA depth comes from the MAX resolve of the opaque pass (nearest covered
    // sample). Without MAX as a depth resolve mode there is no exact way to get dO.
    if (samples > 1 && !m_device.features().depthResolveMax)
    {
        throw std::runtime_error("MeshPass::renderLayer: msaaSamples > 1 needs depth MAX resolve "
                                 "(VK_RESOLVE_MODE_MAX_BIT for depth), which this device "
                                 "does not report");
    }
    if (materials.size() != m_meshSet.materialCount())
    {
        throw std::invalid_argument("MeshPass::renderLayer: the material mirror has "
                                    + std::to_string(materials.size()) + " entries, the mesh set "
                                    + std::to_string(m_meshSet.materialCount()));
    }
    if (instanceFlags.size() != m_meshSet.instanceCount())
    {
        throw std::invalid_argument("MeshPass::renderLayer: the instance flag mirror has "
                                    + std::to_string(instanceFlags.size())
                                    + " entries, the mesh set "
                                    + std::to_string(m_meshSet.instanceCount()));
    }
    m_frameValid = false; // until this frame completes
    m_litValid = false;   // the lit layer of the previous frame is not this frame's
    m_hasTransparent = false;
    m_oitAccumulated = false;
    m_oitComposited = false;
    ensureTargets(width, height, samples); // may release the targets, which clears the flags below
    ensurePipelines(samples);
    if (prepass)
    {
        ensureAdaptivePipelines(samples);
    }
    // An adaptive frame keeps its depth and multisampled color for the shaded pass (renderPrepass).
    m_adaptive = prepass;
    m_depthKept = prepass;
    m_rateValid = false;
    // Set after ensureTargets(), which may release the targets (and with them this flag).
    m_maskMaterials = prepass && std::any_of(materials.begin(), materials.end(), [](const MeshMaterialHost & m)
                                             { return m.alphaMode == static_cast<uint32_t>(AlphaMode::Mask); });
    m_litPending = prepass && lit;
    if (m_litPending)
    {
        m_litCameraPosition = cameraPosition;
    }
    ensureMaterialSets();
    // The pass sample count goes up with the frame: the transparent pass reads it for the
    // coverage-to-alpha of its fragments (0 counts as 1).
    mesh_gpu::MeshFrameParams uploaded = frame;
    uploaded.sampleCount = samples;
    m_frame = uploaded;
    uploadFrame(uploaded, cameraPosition);
    m_hasTransparent = meshHasVisibleBlend(m_meshSet, materials);

    bindFrameBuffers();

    writeImageDescriptor(m_vk,
                         m_resolveSet,
                         mesh_gpu::kMeshResolveDepthBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_depth->getImageView(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writeImageDescriptor(m_vk,
                         m_resolveSet,
                         mesh_gpu::kMeshResolveColorBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_color->getImageView(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writeImageDescriptor(m_vk,
                         m_resolveSet,
                         mesh_gpu::kMeshResolveOpaqueBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         m_opaqueDC->getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);
    const bool multisampled = samples > 1;
    const size_t opaqueSlot = sampleSlot(samples);
    uint32_t draws = 0;
    const VkRect2D renderArea{{0, 0}, {width, height}};

    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::Opaque);
            // Every attachment and the layer the resolve writes is rebuilt from scratch,
            // so UNDEFINED discards the previous frame.
            if (multisampled)
            {
                imageBarrier(cmd,
                             m_multisampledColor->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                imageBarrier(cmd,
                             m_multisampledDepth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            }
            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            imageBarrier(cmd,
                         m_depth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                             | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                             | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            imageBarrier(cmd,
                         m_opaqueDC->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT);
            // Tf is written by the splat stop next, in GENERAL. The composite moves it to
            // SHADER_READ_ONLY afterwards.
            imageBarrier(cmd,
                         m_transmittance->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);

            // Plan 3.0 step 1: the opaque pass. Clear is 0 for both: the color clear is
            // premultiplied zero, the depth clear is reversed-Z "uncovered".
            VkRenderingAttachmentInfo colorAttachment{};
            colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colorAttachment.clearValue.color.float32[0] = 0.0f;
            colorAttachment.clearValue.color.float32[1] = 0.0f;
            colorAttachment.clearValue.color.float32[2] = 0.0f;
            colorAttachment.clearValue.color.float32[3] = 0.0f;
            if (multisampled)
            {
                colorAttachment.imageView = m_multisampledColor->getImageView();
                // The shaded pass loads the multisampled color of the prepass.
                colorAttachment.storeOp = prepass ? VK_ATTACHMENT_STORE_OP_STORE
                                                  : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                colorAttachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                colorAttachment.resolveImageView = m_color->getImageView();
                colorAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            else
            {
                colorAttachment.imageView = m_color->getImageView();
                colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            // The 1x depth is stored: the resolve kernel reads it. With MSAA the
            // samples are MAX-resolved into it (nearest covered sample, reversed-Z), and
            // the multisampled depth itself is not kept.
            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            if (multisampled)
            {
                depthAttachment.imageView = m_multisampledDepth->getImageView();
                // The transparent pass loads the multisampled depth, so it is kept when
                // there is a BLEND primitive to draw, and always in a prepass (the shaded pass loads it).
                depthAttachment.storeOp = (m_hasTransparent || prepass)
                                              ? VK_ATTACHMENT_STORE_OP_STORE
                                              : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depthAttachment.resolveMode = VK_RESOLVE_MODE_MAX_BIT;
                depthAttachment.resolveImageView = m_depth->getImageView();
                depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            }
            else
            {
                depthAttachment.imageView = m_depth->getImageView();
                depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            depthAttachment.clearValue.depthStencil.depth = 0.0f;
            depthAttachment.clearValue.depthStencil.stencil = 0;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &colorAttachment;
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd,
                              VK_PIPELINE_BIND_POINT_GRAPHICS,
                              prepass ? m_prepass[opaqueSlot]->getHandle()
                                      : m_opaque[opaqueSlot]->getHandle());

            // Plan 3.1.1: the viewport has a positive height. The projection in the
            // vertex stage already maps Y down, so no flip is needed here.
            VkViewport viewport{};
            viewport.width = static_cast<float>(width);
            viewport.height = static_cast<float>(height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);

            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_opaqueLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);

            draws = recordDraws(cmd, false, materials, instanceFlags);
            vkCmdEndRendering(cmd);
            stampTiming(cmd, TimedPass::Opaque, 1);

            // Graphics writes to the depth and the resolved color, read by the compute
            // passes that follow.
            imageBarrier(cmd,
                         m_depth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                             | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);

            // Plan 3.0 step 2: resolve the depth into dO and coverage.
            const Pipeline & resolve = *m_compute[kComputeResolve];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve.getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    resolve.getLayout(),
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_resolveSet,
                                    0,
                                    nullptr);
            const mesh_gpu::MeshResolvePush resolvePush{width, height, samples, frame.nearDepth};
            vkCmdPushConstants(cmd,
                               resolve.getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(resolvePush),
                               &resolvePush);
            vkCmdDispatch(cmd, dispatchGroups(width), dispatchGroups(height), 1);
            stampTiming(cmd, TimedPass::Opaque, 2);

            // A lit adaptive frame clears Tf to 1 here, as renderLitLayer() does after the opaque pass of an
            // Off frame, so the splat stop writes Tf the same way in both. Tf is not read by the prepass.
            if (lit)
            {
                VkClearColorValue one{};
                one.float32[0] = 1.0f;
                const VkImageSubresourceRange transmittanceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imageBarrier(cmd,
                             m_transmittance->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdClearColorImage(cmd, m_transmittance->getHandle(), VK_IMAGE_LAYOUT_GENERAL, &one, 1,
                                     &transmittanceRange);
                imageBarrier(cmd,
                             m_transmittance->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        },
        "mesh layer");

    collectTiming(TimedPass::Opaque,
                  {{0, 1, &MeshStageTimings::opaque}, {1, 2, &MeshStageTimings::resolve}});
    // The Off frame's color pass is this opaque draw (plan 3.6): the same interval, so G2 compares it
    // with the shaded pass. total does not count it in Off (updateTotalTiming).
    if (!prepass)
    {
        m_timings.colorPass = m_timings.opaque;
    }

    m_frameValid = true;
    stats.visibleInstances = m_meshSet.visibleCount();
    stats.opaqueDraws = draws;
    stats.msaaSamples = samples;
}

void MeshPass::ensureRateCaps()
{
    if (m_rateCapsKnown)
    {
        return;
    }
    const VkPhysicalDevice physical = m_device.physicalDevice();
    const auto getRates = reinterpret_cast<PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR>(
        vkGetInstanceProcAddr(m_device.instance(), "vkGetPhysicalDeviceFragmentShadingRatesKHR"));
    if (getRates == nullptr)
    {
        m_rateCapsKnown = true; // no rate list: no 2x2 and no 4x4, adaptive is unsupported
        return;
    }
    uint32_t count = 0;
    getRates(physical, &count, nullptr);
    std::vector<VkPhysicalDeviceFragmentShadingRateKHR> rates(count);
    for (VkPhysicalDeviceFragmentShadingRateKHR & rate : rates)
    {
        rate.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR;
        rate.pNext = nullptr;
    }
    getRates(physical, &count, rates.data());
    for (uint32_t i = 0; i < count && i < rates.size(); ++i)
    {
        const VkPhysicalDeviceFragmentShadingRateKHR & rate = rates[i];
        if (rate.fragmentSize.width == 2 && rate.fragmentSize.height == 2)
        {
            m_rate2x2Samples |= rate.sampleCounts;
        }
        else if (rate.fragmentSize.width == 4 && rate.fragmentSize.height == 4)
        {
            m_rate4x4Samples |= rate.sampleCounts;
        }
    }

    VkPhysicalDeviceFragmentShadingRatePropertiesKHR shadingProperties{};
    shadingProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &shadingProperties;
    vkGetPhysicalDeviceProperties2(physical, &properties);
    m_maxRateRasterSamples = static_cast<uint32_t>(shadingProperties.maxFragmentShadingRateRasterizationSamples);
    m_rateCapsKnown = true;
}

bool MeshPass::adaptiveSupported(uint32_t samples)
{
    if (!m_device.enabledFeatures().fragmentShadingRate || m_device.features().shadingRateTexelWidth == 0
        || m_device.features().shadingRateTexelHeight == 0)
    {
        return false;
    }
    ensureRateCaps();
    const VkSampleCountFlagBits bits = sampleFlag(samples);
    return samples <= m_maxRateRasterSamples && (m_rate2x2Samples & bits) != 0;
}

void MeshPass::ensureAdaptivePipelines(uint32_t samples)
{
    const size_t slot = sampleSlot(samples);
    ShaderCompiler compiler(m_vk);
    const VkSampleCountFlags supported = m_device.properties().limits.framebufferColorSampleCounts
                                         & m_device.properties().limits.framebufferDepthSampleCounts;

    if (!m_prepass[slot])
    {
        const std::vector<uint32_t> vertex =
            compiler.loadSPIRV(m_shaderDir + "/mesh_prepass.vert.spv");
        const std::vector<uint32_t> fragment =
            compiler.loadSPIRV(m_shaderDir + "/mesh_prepass.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexSpirv = vertex;
        desc.fragmentSpirv = fragment;
        desc.vertexEntry = "vsMain";
        desc.fragmentEntry = "fsMain";
        desc.colorFormats[0] = kColorFormat;
        desc.colorAttachmentCount = 1; // coverage only, no blend
        desc.depthFormat = kDepthFormat;
        desc.depthCompareOp = VK_COMPARE_OP_GREATER; // reversed-Z, as mesh_opaque
        desc.depthTestEnable = 1;
        desc.depthWriteEnable = 1;
        desc.samples = sampleFlag(samples);
        desc.supportedSampleCounts = supported;

        auto pipeline = std::make_unique<Pipeline>();
        pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
        m_prepass[slot] = std::move(pipeline);
    }

    if (!m_shaded[slot])
    {
        const std::vector<uint32_t> vertex =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque.vert.spv");
        const std::vector<uint32_t> fragment =
            compiler.loadSPIRV(m_shaderDir + "/mesh_opaque.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexSpirv = vertex;
        desc.fragmentSpirv = fragment;
        desc.vertexEntry = "vsMain";
        desc.fragmentEntry = "fsMain";
        desc.colorFormats[0] = kColorFormat;
        desc.colorAttachmentCount = 1;
        desc.depthFormat = kDepthFormat;
        // The prepass depth is the one to match: EQUAL, no write, so only the nearest fragment of
        // each sample is shaded, and at the rate of the shading-rate image.
        desc.depthCompareOp = VK_COMPARE_OP_EQUAL;
        desc.depthTestEnable = 1;
        desc.depthWriteEnable = 0;
        desc.samples = sampleFlag(samples);
        desc.supportedSampleCounts = supported;
        desc.fragmentShadingRate = 1;

        auto pipeline = std::make_unique<Pipeline>();
        pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
        m_shaded[slot] = std::move(pipeline);
    }

    if (!m_compute[kComputeShadingRate])
    {
        const std::vector<uint32_t> spirv =
            compiler.loadSPIRV(m_shaderDir + "/shading_rate_build.comp.spv");
        const VkShaderModule module = compiler.createShaderModule(spirv);
        auto pipeline = std::make_unique<Pipeline>();
        const VkPipelineLayout pipelineLayout = pipeline->createPipelineLayout(
            m_vk, m_rateLayout, sizeof(mesh_gpu::MeshShadingRatePush), VK_SHADER_STAGE_COMPUTE_BIT);
        pipeline->createComputePipeline(m_vk, module, pipelineLayout);
        compiler.destroyShaderModule(module);
        m_compute[kComputeShadingRate] = std::move(pipeline);
    }

    if (!m_rateOit)
    {
        const std::vector<uint32_t> spirv =
            compiler.loadSPIRV(m_shaderDir + "/shading_rate_build_oit.comp.spv");
        const VkShaderModule module = compiler.createShaderModule(spirv);
        auto pipeline = std::make_unique<Pipeline>();
        const VkPipelineLayout pipelineLayout = pipeline->createPipelineLayout(
            m_vk, m_rateOitLayout, sizeof(mesh_gpu::MeshShadingRatePush), VK_SHADER_STAGE_COMPUTE_BIT);
        pipeline->createComputePipeline(m_vk, module, pipelineLayout);
        compiler.destroyShaderModule(module);
        m_rateOit = std::move(pipeline);
    }
}

void MeshPass::ensureAdaptiveLitPipeline(uint32_t samples)
{
    const size_t slot = sampleSlot(samples);
    if (m_litShaded[slot])
    {
        return;
    }
    ShaderCompiler compiler(m_vk);
    const VkSampleCountFlags supported = m_device.properties().limits.framebufferColorSampleCounts
                                         & m_device.properties().limits.framebufferDepthSampleCounts;
    // The lit opaque vertex and fragment stages (T1 to T3), as the lit opaque pass, with the shaded
    // pass's depth state (EQUAL, no write) and the rate attachment, as renderShadedColor() uses.
    const std::vector<uint32_t> vertex = compiler.loadSPIRV(m_shaderDir + "/mesh_opaque_lit.vert.spv");
    const std::vector<uint32_t> fragment = compiler.loadSPIRV(m_shaderDir + "/mesh_opaque_lit.frag.spv");

    GraphicsPipelineDesc desc;
    desc.vertexSpirv = vertex;
    desc.fragmentSpirv = fragment;
    desc.vertexEntry = "vsMain";
    desc.fragmentEntry = "fsMain";
    desc.colorFormats[0] = kColorFormat;
    desc.colorFormats[1] = kColorFormat;
    desc.colorFormats[2] = kColorFormat;
    desc.colorAttachmentCount = 3;
    desc.depthFormat = kDepthFormat;
    desc.depthCompareOp = VK_COMPARE_OP_EQUAL; // the prepass depth, as the unlit shaded pass
    desc.depthTestEnable = 1;
    desc.depthWriteEnable = 0;
    desc.samples = sampleFlag(samples);
    desc.supportedSampleCounts = supported;
    desc.fragmentShadingRate = 1;

    auto pipeline = std::make_unique<Pipeline>();
    pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
    m_litShaded[slot] = std::move(pipeline);
}

void MeshPass::ensureRateTargets(uint32_t width, uint32_t height, uint32_t texelWidth,
                                 uint32_t texelHeight)
{
    const uint32_t rateWidth = (width + texelWidth - 1) / texelWidth;
    const uint32_t rateHeight = (height + texelHeight - 1) / texelHeight;
    if (m_rate && rateWidth == m_rateWidth && rateHeight == m_rateHeight
        && texelWidth == m_rateTexelWidth && texelHeight == m_rateTexelHeight)
    {
        return;
    }
    m_rate.reset();
    ImageDesc rate;
    rate.width = rateWidth;
    rate.height = rateHeight;
    rate.format = VK_FORMAT_R8_UINT;
    rate.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    m_rate = std::make_unique<Image>(m_device, rate);
    m_rateWidth = rateWidth;
    m_rateHeight = rateHeight;
    m_rateTexelWidth = texelWidth;
    m_rateTexelHeight = texelHeight;
}

void MeshPass::renderShadingRate(const MeshRenderSettings & settings, bool hasSplats, bool oit,
                                 MeshFrameStats & stats)
{
    if (!m_adaptive || !m_frameValid)
    {
        throw std::runtime_error("MeshPass::renderShadingRate: renderPrepass() has not completed on "
                                 "the current targets");
    }
    if (oit && !m_oitAccumulated)
    {
        throw std::runtime_error("MeshPass::renderShadingRate: a WeightedOIT frame needs "
                                 "renderTransparentOit() on the current targets");
    }
    if (!adaptiveSupported(m_samples))
    {
        throw std::runtime_error("MeshPass::renderShadingRate: the device does not support the "
                                 "shading-rate attachment at this sample count");
    }
    const uint32_t texelWidth = m_device.features().shadingRateTexelWidth;
    const uint32_t texelHeight = m_device.features().shadingRateTexelHeight;
    ensureRateTargets(m_width, m_height, texelWidth, texelHeight);
    if (!m_rateCounter)
    {
        m_rateCounter = std::make_unique<Buffer>(m_device, kRateCounterBytes,
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                                     | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                                     | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }

    VkDescriptorSet rateSet = m_rateSet;
    const Pipeline * build = m_compute[kComputeShadingRate].get();
    if (oit)
    {
        // The segments (out0, out1) are GENERAL, as the splat stop left them; the accumulation pair is
        // SHADER_READ_ONLY, as renderTransparentOit() left them.
        rateSet = m_rateOitSet;
        build = m_rateOit.get();
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitFrontBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, oitFrontView(), VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitMiddleBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, oitMiddleView(), VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitAccumBinding,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitAccum->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitRevealageBinding,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitRevealage->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitOpaqueBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, m_opaqueDC->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitImageBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, m_rate->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk, rateSet, mesh_gpu::kMeshRateOitPrepassColorBinding,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_color->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        m_rateOitDescriptors->bindBuffer(rateSet, mesh_gpu::kMeshRateOitCountBinding,
                                         m_rateCounter->handle(), 0, kRateCounterBytes,
                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    }
    else
    {
        writeImageDescriptor(m_vk,
                             m_rateSet,
                             mesh_gpu::kMeshRateTransmittanceBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             m_transmittance->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk,
                             m_rateSet,
                             mesh_gpu::kMeshRateOpaqueBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             m_opaqueDC->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
        writeImageDescriptor(m_vk,
                             m_rateSet,
                             mesh_gpu::kMeshRateImageBinding,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             m_rate->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
        // The prepass color is still in SHADER_READ_ONLY here: the shaded pass writes it after this build.
        writeImageDescriptor(m_vk,
                             m_rateSet,
                             mesh_gpu::kMeshRatePrepassColorBinding,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             m_color->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        m_rateDescriptors->bindBuffer(m_rateSet,
                                      mesh_gpu::kMeshRateCountBinding,
                                      m_rateCounter->handle(),
                                      0,
                                      kRateCounterBytes,
                                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    }

    mesh_gpu::MeshShadingRatePush push{};
    push.width = m_width;
    push.height = m_height;
    push.texelWidth = texelWidth;
    push.texelHeight = texelHeight;
    push.tau = settings.shadingRateThreshold;
    // The 4x4 rate is used only where the device reports it for this sample count.
    push.supports4x4 = (m_rate4x4Samples & sampleFlag(m_samples)) != 0 ? 1u : 0u;
    // Without a splat stop Tf (and Tm) are 1, so the weight is the opaque coverage alone.
    push.useTransmittance = hasSplats ? 1u : 0u;
    push.useMask = m_maskMaterials ? 1u : 0u;
    const uint32_t texelsX = m_rateWidth;
    const uint32_t texelsY = m_rateHeight;

    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::Rate);
            vkCmdFillBuffer(cmd, m_rateCounter->handle(), 0, kRateCounterBytes, 0);
            bufferBarrier(cmd,
                          m_rateCounter->handle(),
                          kRateCounterBytes,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            imageBarrier(cmd,
                         m_rate->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, build->getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    build->getLayout(),
                                    0,
                                    1,
                                    &rateSet,
                                    0,
                                    nullptr);
            vkCmdPushConstants(cmd,
                               build->getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(push),
                               &push);
            vkCmdDispatch(cmd, dispatchGroups(texelsX), dispatchGroups(texelsY), 1);

            // The rate image is read by the shaded pass as the shading-rate attachment.
            imageBarrier(cmd,
                         m_rate->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
                         VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR);
            stampTiming(cmd, TimedPass::Rate, 1);
        },
        "shading rate build");
    collectTiming(TimedPass::Rate, {{0, 1, &MeshStageTimings::rateImage}});

    std::array<uint32_t, 3> counts{};
    m_rateCounter->download(counts.data(), kRateCounterBytes);
    stats.shadingRateActive = 1;
    stats.coarseTexels2x2 = counts[mesh_gpu::kMeshRateCountTwoByTwo];
    stats.coarseTexels4x4 = counts[mesh_gpu::kMeshRateCountFourByFour];
    m_rateValid = true;
}

void MeshPass::renderShadedColor(std::span<const MeshMaterialHost> materials,
                                 std::span<const uint32_t> instanceFlags, bool keepDepth)
{
    if (!m_adaptive || !m_rateValid)
    {
        throw std::runtime_error("MeshPass::renderShadedColor: renderShadingRate() has not completed "
                                 "on the current targets");
    }
    if (!m_cmdSetFragmentShadingRate)
    {
        throw std::runtime_error("MeshPass::renderShadedColor: vkCmdSetFragmentShadingRateKHR is not "
                                 "loaded");
    }
    const uint32_t samples = m_samples;
    const bool multisampled = samples > 1;
    const size_t slot = sampleSlot(samples);
    const VkRect2D renderArea{{0, 0}, {m_width, m_height}};
    const VkExtent2D texel{m_rateTexelWidth, m_rateTexelHeight};
    const VkPipeline shaded = m_shaded[slot]->getHandle();
    // The shaded pipeline is built on m_opaqueLayout (the Pipeline does not own it).
    const VkPipelineLayout layout = m_opaqueLayout;

    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::Color);
            // T0 was resolved by the prepass (read by mesh_resolve): it is written again here.
            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (!multisampled)
            {
                // The 1x depth was sampled by the resolve and returned to SHADER_READ_ONLY by the
                // prepass (or the transparent pass), so it goes back to an attachment for LOAD.
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }

            // The color is loaded: the prepass left the covered samples at coverage alpha, and the
            // EQUAL test below rewrites exactly the samples whose depth the prepass kept.
            VkRenderingAttachmentInfo colorAttachment{};
            colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (multisampled)
            {
                colorAttachment.imageView = m_multisampledColor->getImageView();
                colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                colorAttachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                colorAttachment.resolveImageView = m_color->getImageView();
                colorAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            else
            {
                colorAttachment.imageView = m_color->getImageView();
                colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depthAttachment.storeOp = keepDepth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            if (multisampled)
            {
                depthAttachment.imageView = m_multisampledDepth->getImageView();
            }
            else
            {
                depthAttachment.imageView = m_depth->getImageView();
                depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            VkRenderingFragmentShadingRateAttachmentInfoKHR shadingRate{};
            shadingRate.sType = VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR;
            shadingRate.imageView = m_rate->getImageView();
            shadingRate.imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
            shadingRate.shadingRateAttachmentTexelSize = texel;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.pNext = &shadingRate;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &colorAttachment;
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shaded);

            VkViewport viewport{};
            viewport.width = static_cast<float>(m_width);
            viewport.height = static_cast<float>(m_height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);

            // The pipeline's FRAGMENT_SHADING_RATE_KHR is dynamic. The rate comes from the attachment
            // (REPLACE), and the pipeline's own rate is 1x1 (KEEP).
            const VkExtent2D fragmentSize{1, 1};
            const VkFragmentShadingRateCombinerOpKHR combiners[2] = {
                VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
                VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR};
            m_cmdSetFragmentShadingRate(cmd, &fragmentSize, combiners);

            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    layout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            recordDraws(cmd, false, materials, instanceFlags);
            vkCmdEndRendering(cmd);

            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            if (!multisampled)
            {
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            stampTiming(cmd, TimedPass::Color, 1);
        },
        "shaded color pass");
    collectTiming(TimedPass::Color, {{0, 1, &MeshStageTimings::colorPass}});
}

void MeshPass::renderShadedLit(std::span<const MeshMaterialHost> materials,
                               std::span<const uint32_t> instanceFlags)
{
    if (!m_adaptive || !m_rateValid || !m_litPending)
    {
        throw std::runtime_error("MeshPass::renderShadedLit: renderPrepass(lit) and renderShadingRate() "
                                 "have not completed on the current targets");
    }
    if (!m_cmdSetFragmentShadingRate)
    {
        throw std::runtime_error("MeshPass::renderShadedLit: vkCmdSetFragmentShadingRateKHR is not loaded");
    }
    ensureLitTargets();
    // The lit resolve (renderLitResolve) is the lit pipeline set's compute stage, which an Off lit frame
    // creates too: an adaptive lit frame may be the first lit frame of the renderer.
    ensureLitPipelines(m_samples);
    ensureAdaptiveLitPipeline(m_samples);
    uploadFrame(m_frame, m_litCameraPosition);
    bindFrameBuffers();

    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const bool multisampled = m_samples > 1;
    const size_t slot = sampleSlot(m_samples);
    const VkRect2D renderArea{{0, 0}, {width, height}};
    const VkExtent2D texel{m_rateTexelWidth, m_rateTexelHeight};
    const VkPipeline shaded = m_litShaded[slot]->getHandle();

    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::LitColor);
            if (!multisampled)
            {
                // The 1x depth was sampled by the rate build and the unlit shaded pass, which left it in
                // SHADER_READ_ONLY: it goes back to an attachment for LOAD.
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                if (multisampled)
                {
                    imageBarrier(cmd,
                                 m_litMultisampled[plane]->getHandle(),
                                 VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 0,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                }
                imageBarrier(cmd,
                             m_lit[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }

            // T1 to T3 are cleared, as the lit opaque pass clears them: a pixel no opaque fragment covers
            // keeps the premultiplied zero.
            std::array<VkRenderingAttachmentInfo, 3> colorAttachments{};
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                VkRenderingAttachmentInfo & attachment = colorAttachments[plane];
                attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                if (multisampled)
                {
                    attachment.imageView = m_litMultisampled[plane]->getImageView();
                    attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                    attachment.resolveImageView = m_lit[plane]->getImageView();
                    attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
                else
                {
                    attachment.imageView = m_lit[plane]->getImageView();
                    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                }
            }

            // The prepass depth, loaded and not written: EQUAL in the pipeline.
            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            if (multisampled)
            {
                depthAttachment.imageView = m_multisampledDepth->getImageView();
            }
            else
            {
                depthAttachment.imageView = m_depth->getImageView();
                depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            VkRenderingFragmentShadingRateAttachmentInfoKHR shadingRate{};
            shadingRate.sType = VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR;
            shadingRate.imageView = m_rate->getImageView();
            shadingRate.imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
            shadingRate.shadingRateAttachmentTexelSize = texel;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.pNext = &shadingRate;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size());
            rendering.pColorAttachments = colorAttachments.data();
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shaded);

            VkViewport viewport{};
            viewport.width = static_cast<float>(width);
            viewport.height = static_cast<float>(height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);

            // As the unlit shaded pass: the rate comes from the attachment, the pipeline's own rate is 1x1.
            const VkExtent2D fragmentSize{1, 1};
            const VkFragmentShadingRateCombinerOpKHR combiners[2] = {
                VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
                VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR};
            m_cmdSetFragmentShadingRate(cmd, &fragmentSize, combiners);

            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_opaqueLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            recordDraws(cmd, false, materials, instanceFlags);
            vkCmdEndRendering(cmd);

            // The 1x T1-T3 and the depth are read by the lit resolve that follows.
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                imageBarrier(cmd,
                             m_lit[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            if (!multisampled)
            {
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            stampTiming(cmd, TimedPass::LitColor, 1);
        },
        "adaptive lit shaded pass");
    // The lit color pass adds to colorPass: the unlit shaded pass of this frame wrote it (plan 3.6).
    collectTiming(TimedPass::LitColor, {{0, 1, &MeshStageTimings::colorPass, true}});
}

void MeshPass::renderLitResolve()
{
    if (!m_adaptive || !m_litPending || !m_rateValid)
    {
        throw std::runtime_error("MeshPass::renderLitResolve: renderShadedLit() has not completed on the "
                                 "current targets");
    }
    writeImageDescriptor(m_vk,
                         m_litResolveSet,
                         mesh_lit::kResolveLitDepthBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_depth->getImageView(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (uint32_t plane = 0; plane < 3; ++plane)
    {
        writeImageDescriptor(m_vk,
                             m_litResolveSet,
                             mesh_lit::kResolveLitT1Binding + plane,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             m_lit[plane]->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeImageDescriptor(m_vk,
                             m_litResolveSet,
                             mesh_lit::kResolveLitLayerB0Binding + plane,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             m_layerB[plane]->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
    }
    writeImageDescriptor(m_vk,
                         m_litResolveSet,
                         mesh_lit::kResolveLitOpaqueBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         m_opaqueDC->getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);

    const uint32_t width = m_width;
    const uint32_t height = m_height;
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                imageBarrier(cmd,
                             m_layerB[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT);
            }
            // Plan 3.3: opaqueDC (the values the prepass resolve wrote) and B0-B2, as renderLitLayer does.
            const Pipeline & resolve = *m_compute[kComputeResolveLit];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve.getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    resolve.getLayout(),
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_litResolveSet,
                                    0,
                                    nullptr);
            const mesh_gpu::MeshResolvePush resolvePush{width, height, m_samples, m_frame.nearDepth};
            vkCmdPushConstants(cmd,
                               resolve.getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(resolvePush),
                               &resolvePush);
            vkCmdDispatch(cmd, dispatchGroups(width), dispatchGroups(height), 1);
        },
        "adaptive lit resolve");

    m_litPending = false;
    m_litValid = true;
}

void MeshPass::renderLitLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                              std::span<const MeshMaterialHost> materials,
                              std::span<const uint32_t> instanceFlags, const glm::vec3 & cameraPosition)
{
    if (!m_frameValid || frame.width != m_width || frame.height != m_height || samples != m_samples)
    {
        throw std::runtime_error("MeshPass::renderLitLayer: renderLayer() has not completed on the "
                                 "current targets");
    }
    if (materials.size() != m_meshSet.materialCount()
        || instanceFlags.size() != m_meshSet.instanceCount())
    {
        throw std::invalid_argument("MeshPass::renderLitLayer: the material or instance flag mirror "
                                    "does not match the mesh set");
    }
    ensureLitTargets();
    ensureLitPipelines(m_samples);
    m_litCameraPosition = cameraPosition;
    uploadFrame(m_frame, cameraPosition);
    bindFrameBuffers();

    writeImageDescriptor(m_vk,
                         m_litResolveSet,
                         mesh_lit::kResolveLitDepthBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_depth->getImageView(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (uint32_t plane = 0; plane < 3; ++plane)
    {
        writeImageDescriptor(m_vk,
                             m_litResolveSet,
                             mesh_lit::kResolveLitT1Binding + plane,
                             VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             m_lit[plane]->getImageView(),
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeImageDescriptor(m_vk,
                             m_litResolveSet,
                             mesh_lit::kResolveLitLayerB0Binding + plane,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             m_layerB[plane]->getImageView(),
                             VK_IMAGE_LAYOUT_GENERAL);
    }
    writeImageDescriptor(m_vk,
                         m_litResolveSet,
                         mesh_lit::kResolveLitOpaqueBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         m_opaqueDC->getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);

    const bool multisampled = m_samples > 1;
    const size_t opaqueSlot = sampleSlot(m_samples);
    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const VkRect2D renderArea{{0, 0}, {width, height}};

    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::LitColor);
            // The lit attachments and the B planes are rebuilt from scratch.
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                if (multisampled)
                {
                    imageBarrier(cmd,
                                 m_litMultisampled[plane]->getHandle(),
                                 VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 0,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                }
                imageBarrier(cmd,
                             m_lit[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                imageBarrier(cmd,
                             m_layerB[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT);
            }
            // Tf is 1 (fully transparent splat layer) until the splat stop writes it. A mesh-only
            // frame has no splat stop, and deferred_lighting_mesh reads Tf for layer B.
            VkClearColorValue one{};
            one.float32[0] = 1.0f;
            const VkImageSubresourceRange transmittanceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, m_transmittance->getHandle(), VK_IMAGE_LAYOUT_GENERAL, &one, 1,
                                 &transmittanceRange);
            imageBarrier(cmd,
                         m_transmittance->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            // The depth is cleared, and under MSAA MAX-resolved into the 1x image, so its
            // previous contents (the unlit pass's, read by its resolve) are not needed.
            if (multisampled)
            {
                imageBarrier(cmd,
                             m_multisampledDepth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            }
            imageBarrier(cmd,
                         m_depth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                             | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                             | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

            // Plan 3.3: T1-T3, each cleared to zero (the premultiplied zero, as the unlit pass).
            std::array<VkRenderingAttachmentInfo, 3> colorAttachments{};
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                VkRenderingAttachmentInfo & attachment = colorAttachments[plane];
                attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                if (multisampled)
                {
                    attachment.imageView = m_litMultisampled[plane]->getImageView();
                    attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                    attachment.resolveImageView = m_lit[plane]->getImageView();
                    attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
                else
                {
                    attachment.imageView = m_lit[plane]->getImageView();
                    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                }
            }

            // The depth as renderLayer's: MAX-resolved under MSAA, the multisampled samples kept
            // for the lit transparent pass when a BLEND primitive exists.
            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            if (multisampled)
            {
                depthAttachment.imageView = m_multisampledDepth->getImageView();
                depthAttachment.storeOp = m_hasTransparent ? VK_ATTACHMENT_STORE_OP_STORE
                                                           : VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depthAttachment.resolveMode = VK_RESOLVE_MODE_MAX_BIT;
                depthAttachment.resolveImageView = m_depth->getImageView();
                depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            }
            else
            {
                depthAttachment.imageView = m_depth->getImageView();
                depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            depthAttachment.clearValue.depthStencil.depth = 0.0f;
            depthAttachment.clearValue.depthStencil.stencil = 0;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size());
            rendering.pColorAttachments = colorAttachments.data();
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd,
                              VK_PIPELINE_BIND_POINT_GRAPHICS,
                              m_litOpaque[opaqueSlot]->getHandle());
            VkViewport viewport{};
            viewport.width = static_cast<float>(width);
            viewport.height = static_cast<float>(height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_opaqueLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            recordDraws(cmd, false, materials, instanceFlags);
            vkCmdEndRendering(cmd);

            // The 1x T1-T3 and the depth are read by the lit resolve that follows.
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                imageBarrier(cmd,
                             m_lit[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            imageBarrier(cmd,
                         m_depth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                             | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);

            stampTiming(cmd, TimedPass::LitColor, 1);

            // Plan 3.3: opaqueDC (the same values renderLayer's resolve wrote) and B0-B2.
            const Pipeline & resolve = *m_compute[kComputeResolveLit];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve.getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    resolve.getLayout(),
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_litResolveSet,
                                    0,
                                    nullptr);
            const mesh_gpu::MeshResolvePush resolvePush{width, height, m_samples, frame.nearDepth};
            vkCmdPushConstants(cmd,
                               resolve.getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(resolvePush),
                               &resolvePush);
            vkCmdDispatch(cmd, dispatchGroups(width), dispatchGroups(height), 1);
        },
        "mesh lit layer");
    // The Off frame's lit color pass adds to colorPass, the unlit opaque draw (plan 3.6).
    collectTiming(TimedPass::LitColor, {{0, 1, &MeshStageTimings::colorPass, true}});

    m_litValid = true;
}

void MeshPass::ensureShadowDepth(uint32_t size)
{
    if (!m_lightDepth || m_lightDepthSize != size)
    {
        m_lightDepth.reset();
        ImageDesc depth;
        depth.width = size;
        depth.height = size;
        depth.format = kDepthFormat;
        depth.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        depth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        m_lightDepth = std::make_unique<Image>(m_device, depth);
        m_lightDepthSize = size;
    }
    if (!m_shadowDepth)
    {
        ShaderCompiler compiler(m_vk);
        const std::vector<uint32_t> vertex = compiler.loadSPIRV(m_shaderDir + "/mesh_depth.vert.spv");
        const std::vector<uint32_t> fragment =
            compiler.loadSPIRV(m_shaderDir + "/mesh_depth.frag.spv");

        // Depth only: no color attachment. The layout is the opaque pass's, which mesh_depth
        // declares the same way (frame, material set and draw push constant).
        GraphicsPipelineDesc desc;
        desc.vertexSpirv = vertex;
        desc.fragmentSpirv = fragment;
        desc.vertexEntry = "vsMain";
        desc.fragmentEntry = "fsMain";
        desc.colorAttachmentCount = 0;
        desc.depthFormat = kDepthFormat;
        desc.depthCompareOp = VK_COMPARE_OP_GREATER; // reversed-Z
        desc.depthTestEnable = 1;
        desc.depthWriteEnable = 1;
        desc.samples = VK_SAMPLE_COUNT_1_BIT;
        desc.supportedSampleCounts = m_device.properties().limits.framebufferDepthSampleCounts;

        auto pipeline = std::make_unique<Pipeline>();
        pipeline->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
        m_shadowDepth = std::move(pipeline);
    }
}

void MeshPass::renderShadowDepth(const mesh_gpu::MeshFrameParams & lightFrame,
                                 std::span<const MeshMaterialHost> materials,
                                 std::span<const uint32_t> instanceFlags)
{
    const uint32_t size = lightFrame.width;
    VK_VALIDATE(size > 0 && lightFrame.height == size,
                "MeshPass::renderShadowDepth: the light map must be square and not empty");
    if (materials.size() != m_meshSet.materialCount())
    {
        throw std::invalid_argument("MeshPass::renderShadowDepth: the material mirror has "
                                    + std::to_string(materials.size()) + " entries, the mesh set "
                                    + std::to_string(m_meshSet.materialCount()));
    }
    if (instanceFlags.size() != m_meshSet.instanceCount())
    {
        throw std::invalid_argument("MeshPass::renderShadowDepth: the instance flag mirror has "
                                    + std::to_string(instanceFlags.size())
                                    + " entries, the mesh set "
                                    + std::to_string(m_meshSet.instanceCount()));
    }
    ensureMaterialSets();
    ensureShadowDepth(size);

    mesh_gpu::MeshFrameParams frame = lightFrame;
    frame.sampleCount = 1;
    uploadFrame(frame, glm::vec3(0.0f));
    bindFrameBuffers();

    const VkRect2D renderArea{{0, 0}, {size, size}};
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            imageBarrier(cmd,
                         m_lightDepth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                             | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                             | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageView = m_lightDepth->getImageView();
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depthAttachment.clearValue.depthStencil.depth = 0.0f; // reversed-Z: uncovered
            depthAttachment.clearValue.depthStencil.stencil = 0;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 0;
            rendering.pDepthAttachment = &depthAttachment;
            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowDepth->getHandle());

            VkViewport viewport{};
            viewport.width = static_cast<float>(size);
            viewport.height = static_cast<float>(size);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_opaqueLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            recordDraws(cmd, false, materials, instanceFlags, true);
            vkCmdEndRendering(cmd);

            imageBarrier(cmd,
                         m_lightDepth->getHandle(),
                         VK_IMAGE_ASPECT_DEPTH_BIT,
                         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
        },
        "light shadow depth");
}

VkImageView MeshPass::lightDepthView() const
{
    return m_lightDepth ? m_lightDepth->getImageView() : VK_NULL_HANDLE;
}

VkImageView MeshPass::layerBView(uint32_t plane) const
{
    if (!m_litValid || plane >= 3)
    {
        throw std::runtime_error("MeshPass::layerBView: renderLitLayer() has not completed on the "
                                 "current targets");
    }
    return m_layerB[plane]->getImageView();
}

BufferView MeshPass::litExtraView() const
{
    if (!m_litExtra)
    {
        throw std::runtime_error("MeshPass::litExtraView: no lit transparent pass has run");
    }
    BufferView view;
    view.buffer = m_litExtra->handle();
    view.offset = 0;
    view.size = m_litExtra->size();
    view.stride = sizeof(mesh_lit::MeshLitExtraGpu);
    return view;
}

// The tie word (mesh_common.slangh) holds a 12-bit draw ordinal and a 20-bit primitive index.
// Checked before the pass records anything, so an over-limit scene fails with no GPU work.
void checkTransparentTieLimits(const MeshSet & meshSet, std::span<const MeshMaterialHost> materials)
{
    uint32_t draws = 0;
    const uint32_t instances = meshSet.instanceCount();
    for (uint32_t instance = 0; instance < instances; ++instance)
    {
        if (!meshSet.instanceVisible(instance))
        {
            continue;
        }
        for (const MeshPrimitive & primitive : meshSet.instancePrimitives(instance))
        {
            if (primitive.indexCount == 0
                || materials[primitive.material].alphaMode
                       != static_cast<uint32_t>(AlphaMode::Blend))
            {
                continue;
            }
            if (++draws > mesh_gpu::kMeshFragmentTieMaxDraws)
            {
                throw std::runtime_error(
                    "MeshPass: the scene has more than "
                    + std::to_string(mesh_gpu::kMeshFragmentTieMaxDraws)
                    + " transparent (BLEND) primitive draws; the fragment sort tie word holds a "
                      "12-bit draw ordinal");
            }
            if (primitive.indexCount / 3 > mesh_gpu::kMeshFragmentTiePrimitiveLimit)
            {
                throw std::runtime_error(
                    "MeshPass: a transparent (BLEND) primitive has more than "
                    + std::to_string(mesh_gpu::kMeshFragmentTiePrimitiveLimit)
                    + " triangles; the fragment sort tie word holds a 20-bit primitive index");
            }
        }
    }
}

bool meshHasVisibleBlend(const MeshSet & meshSet, std::span<const MeshMaterialHost> materials)
{
    const uint32_t instances = meshSet.instanceCount();
    for (uint32_t instance = 0; instance < instances; ++instance)
    {
        if (!meshSet.instanceVisible(instance))
        {
            continue;
        }
        for (const MeshPrimitive & primitive : meshSet.instancePrimitives(instance))
        {
            if (primitive.indexCount != 0 && primitive.material < materials.size()
                && materials[primitive.material].alphaMode
                       == static_cast<uint32_t>(AlphaMode::Blend))
            {
                return true;
            }
        }
    }
    return false;
}

uint32_t MeshPass::recordDraws(VkCommandBuffer cmd, bool transparent,
                               std::span<const MeshMaterialHost> materials,
                               std::span<const uint32_t> instanceFlags, bool allFaces,
                               bool fetchIndices)
{
    const BufferView indices = m_meshSet.indexView();
    // The pipeline layout the draws use: the transparent one for the fetched (non-indexed) draws.
    const VkPipelineLayout layout = fetchIndices ? m_transparentLayout : m_opaqueLayout;
    const uint32_t instanceCount = m_meshSet.instanceCount();
    uint32_t draws = 0;
    bool indexBound = false;
    VkDescriptorSet boundMaterial = VK_NULL_HANDLE;
    for (uint32_t instance = 0; instance < instanceCount; ++instance)
    {
        if (!m_meshSet.instanceVisible(instance))
        {
            continue;
        }
        const bool flip = (instanceFlags[instance] & mesh_gpu::kMeshInstanceFlipWindingBit) != 0;
        for (const MeshPrimitive & primitive : m_meshSet.instancePrimitives(instance))
        {
            const MeshMaterialHost & material = materials[primitive.material];
            // The opaque pass draws the opaque and MASK primitives, the transparent pass the
            // BLEND ones (plan 3.0 steps 1 and 3). A primitive belongs to exactly one.
            const bool blend = material.alphaMode == static_cast<uint32_t>(AlphaMode::Blend);
            if (blend != transparent || primitive.indexCount == 0)
            {
                continue;
            }
            if (!fetchIndices && !indexBound)
            {
                vkCmdBindIndexBuffer(cmd, indices.buffer, indices.offset, VK_INDEX_TYPE_UINT32);
                indexBound = true;
            }
            const VkDescriptorSet materialSet = m_materialSets[primitive.material];
            if (materialSet != boundMaterial)
            {
                vkCmdBindDescriptorSets(cmd,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        layout,
                                        mesh_gpu::kMeshMaterialSet,
                                        1,
                                        &materialSet,
                                        0,
                                        nullptr);
                boundMaterial = materialSet;
            }

            const bool doubleSided = material.doubleSided != 0;
            vkCmdSetCullMode(cmd,
                             doubleSided || allFaces ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
            // glTF front faces are CCW seen from outside. This projection keeps
            // camera +Y at the top of the image, so the counter-clockwise test
            // matches that orientation (verified by the CCW cube probe; a
            // GL-style projection that flips Y would need the opposite). A
            // mirroring instance (det < 0) reverses the winding.
            vkCmdSetFrontFace(cmd,
                              flip ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);

            // drawId is the draw ordinal in this pass (counted from 0 per call). The transparent
            // pass folds it into the fragment tie word (mesh_common.slangh); the opaque pass ignores it.
            const VkShaderStageFlags pushStages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            if (fetchIndices)
            {
                // Non-indexed: the vertex stage fetches the index at firstIndex + corner, then the
                // vertex at index + baseVertex. The three corners of a triangle are consecutive.
                mesh_gpu::MeshTransparentPush push{};
                push.instance = instance;
                push.material = primitive.material;
                push.flags = doubleSided ? mesh_gpu::kMeshDrawDoubleSided : 0u;
                push.drawId = draws;
                push.firstIndex = primitive.firstIndex;
                push.baseVertex = static_cast<int32_t>(primitive.baseVertex);
                vkCmdPushConstants(cmd, layout, pushStages, 0, sizeof(push), &push);
                vkCmdDraw(cmd, primitive.indexCount, 1, 0, 0);
            }
            else
            {
                mesh_gpu::MeshDrawPush push{};
                push.instance = instance;
                push.material = primitive.material;
                push.flags = doubleSided ? mesh_gpu::kMeshDrawDoubleSided : 0u;
                push.drawId = draws;
                vkCmdPushConstants(cmd, layout, pushStages, 0, sizeof(push), &push);
                // vertexOffset is baseVertex: the indices are local to their primitive.
                vkCmdDrawIndexed(cmd,
                                 primitive.indexCount,
                                 1,
                                 primitive.firstIndex,
                                 static_cast<int32_t>(primitive.baseVertex),
                                 0);
            }
            ++draws;
        }
    }
    return draws;
}

void MeshPass::renderTransparent(const MeshRenderSettings & settings,
                                 std::span<const MeshMaterialHost> materials,
                                 std::span<const uint32_t> instanceFlags, bool lit,
                                 MeshFrameStats & stats)
{
    if (!m_frameValid || !m_hasTransparent)
    {
        throw std::runtime_error("MeshPass::renderTransparent: renderLayer() with a visible BLEND "
                                 "primitive has not completed on the current targets");
    }
    // An adaptive lit frame runs this pass before its lit shading (renderShadedLit), which needs no
    // output of it: the records carry the lit payload only.
    if (lit && !m_litValid && !m_litPending)
    {
        throw std::runtime_error("MeshPass::renderTransparent: the lit pass needs renderLitLayer() "
                                 "or renderPrepass(lit) on the current targets");
    }
    checkTransparentTieLimits(m_meshSet, materials);
    // The pass stores at most this many records. Its counter is written with the same number,
    // so mesh_transparent never stores past the buffer.
    const uint32_t capacity =
        std::min(m_transparentFragmentCapacity, settings.maxTransparentFragments);
    if (lit)
    {
        ensureLitTransparentPipeline(m_samples);
        // The lit pass reads the camera position for the double-sided flip, so the frame record
        // carries it as renderLitLayer() wrote it.
        uploadFrame(m_frame, m_litCameraPosition);
    }
    else
    {
        ensureTransparentPipeline(m_samples);
    }
    ensureFragmentBuffers(capacity, lit);
    bindFrameBuffers();
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshFragmentBinding,
                                   m_fragments->handle(),
                                   0,
                                   static_cast<VkDeviceSize>(capacity)
                                       * sizeof(mesh_gpu::MeshFragmentGpu),
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshFragmentCounterBinding,
                                   m_fragmentCounter->handle(),
                                   0,
                                   mesh_gpu::kMeshFragmentCounterBytes,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshFragmentTieBinding,
                                   m_fragmentTie->handle(),
                                   0,
                                   static_cast<VkDeviceSize>(capacity) * sizeof(uint32_t),
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    if (lit)
    {
        m_frameDescriptors->bindBuffer(m_frameSet,
                                       mesh_lit::kMeshLitExtraBinding,
                                       m_litExtra->handle(),
                                       0,
                                       static_cast<VkDeviceSize>(capacity)
                                           * sizeof(mesh_lit::MeshLitExtraGpu),
                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    }

    // Raw (0) starts at zero, the capacity (1) is the bound the shader stores against, and the
    // rest is written by fragment_dispatch later in the chain.
    const std::array<uint32_t, 8> counterWords{0u, capacity, 0u, 0u, 0u, 0u, 0u, 0u};
    static_assert(sizeof(counterWords) == mesh_gpu::kMeshFragmentCounterBytes,
                  "the counter block is eight words");

    const bool multisampled = m_samples > 1;
    const size_t slot = sampleSlot(m_samples);
    const VkPipeline transparentPipeline =
        lit ? m_litTransparent[slot]->getHandle() : m_transparent[slot]->getHandle();
    const VkDeviceSize counterBytes = mesh_gpu::kMeshFragmentCounterBytes;
    // The depth the pass loads: the multisampled one under MSAA (the opaque pass kept it),
    // the 1x one otherwise.
    const Image & depth = multisampled ? *m_multisampledDepth : *m_depth;
    const VkRect2D renderArea{{0, 0}, {m_width, m_height}};
    uint32_t draws = 0;
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::Transparent);
            vkCmdUpdateBuffer(cmd, m_fragmentCounter->handle(), 0, sizeof(counterWords),
                              counterWords.data());
            bufferBarrier(cmd,
                          m_fragmentCounter->handle(),
                          counterBytes,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (!multisampled)
            {
                // The 1x depth was sampled by the resolve, so it goes back to an attachment.
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }

            // Plan 3.0 step 3: no color attachment, the depth loaded and not written.
            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageView = depth.getImageView();
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            // An adaptive frame's shaded pass loads this depth, so the transparent pass keeps it.
            depthAttachment.storeOp = m_depthKept ? VK_ATTACHMENT_STORE_OP_STORE
                                                  : VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 0;
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, transparentPipeline);
            VkViewport viewport{};
            viewport.width = static_cast<float>(m_width);
            viewport.height = static_cast<float>(m_height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_transparentLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            draws = recordDraws(cmd, true, materials, instanceFlags, false, true);
            vkCmdEndRendering(cmd);

            // The records and the counter are read by compute kernels next.
            // The counter's groups word is read as indirect arguments by the chain, which
            // is a later submission. The barrier here covers the compute reads of the same
            // submission, so only the shader access is named.
            bufferBarrier(cmd,
                          m_fragmentCounter->handle(),
                          counterBytes,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            bufferBarrier(cmd,
                          m_fragments->handle(),
                          static_cast<VkDeviceSize>(capacity) * sizeof(mesh_gpu::MeshFragmentGpu),
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT);
            if (!multisampled)
            {
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            stampTiming(cmd, TimedPass::Transparent, 1);
        },
        "mesh transparent pass");
    collectTiming(TimedPass::Transparent, {{0, 1, &MeshStageTimings::transparent}});

    stats.transparentDraws = draws;
    stats.fragmentCapacity = capacity;
}

bool MeshPass::growTransparentCapacity(uint32_t rawCount, uint32_t maxCapacity)
{
    const uint32_t effective = std::min(m_transparentFragmentCapacity, maxCapacity);
    if (rawCount <= effective || effective >= maxCapacity)
    {
        return false;
    }
    // Plan 3.0 overflow rule: at least double, and room for the count with a quarter to spare,
    // never above the cap.
    const uint64_t doubled = 2ull * m_transparentFragmentCapacity;
    const uint64_t withHeadroom = static_cast<uint64_t>(rawCount) + rawCount / 4;
    const uint64_t grown = std::min<uint64_t>(std::max(doubled, withHeadroom), maxCapacity);
    m_transparentFragmentCapacity = static_cast<uint32_t>(grown);
    return true;
}

void MeshPass::setTransparentFragmentCapacityForTest(uint32_t capacity)
{
    if (capacity == 0)
    {
        throw std::invalid_argument("MeshPass: the test fragment capacity must be at least 1");
    }
    m_transparentFragmentCapacity = capacity;
}

void MeshPass::readFragments(uint32_t count, std::vector<MeshFragmentReadback> & out)
{
    out.clear();
    if (count == 0)
    {
        return;
    }
    if (!m_fragments || !m_frameValid)
    {
        throw std::runtime_error("MeshPass::readFragments: no transparent pass has completed");
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(mesh_gpu::MeshFragmentGpu);
    if (bytes > m_fragments->size())
    {
        throw std::invalid_argument("MeshPass::readFragments: " + std::to_string(count)
                                    + " records are more than the fragment buffer holds");
    }
    Buffer staging(m_device, bytes);
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            bufferBarrier(cmd,
                          m_fragments->handle(),
                          bytes,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                              | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{};
            region.size = bytes;
            vkCmdCopyBuffer(cmd, m_fragments->handle(), staging.handle(), 1, &region);
        },
        "transparent fragment readback");

    std::vector<mesh_gpu::MeshFragmentGpu> records(count);
    staging.download(records.data(), static_cast<size_t>(bytes));
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const mesh_gpu::MeshFragmentGpu & record = records[i];
        MeshFragmentReadback & result = out[i];
        result.x = record.pixel % m_width;
        result.y = record.pixel / m_width;
        result.depth = record.depth;
        result.rgba[0] = halfToFloat(static_cast<uint16_t>(record.colorRG & 0xFFFFu));
        result.rgba[1] = halfToFloat(static_cast<uint16_t>(record.colorRG >> 16));
        result.rgba[2] = halfToFloat(static_cast<uint16_t>(record.colorBA & 0xFFFFu));
        result.rgba[3] = halfToFloat(static_cast<uint16_t>(record.colorBA >> 16));
        result.index = i;
    }
}

void MeshPass::composite(uint32_t width, uint32_t height, bool hasSplats,

                         const Image & outputImage, VkBuffer output, VkDeviceSize outputBytes)
{
    if (!m_hasTargets || !m_frameValid || width != m_width || height != m_height)
    {
        throw std::runtime_error("MeshPass::composite: renderLayer() has not completed on "
                                 "targets of this size");
    }
    const VkDeviceSize outputNeeded =
        static_cast<VkDeviceSize>(width) * height * kOutputBytesPerPixel;
    if (outputBytes < outputNeeded)
    {
        throw std::invalid_argument("MeshPass::composite: the output buffer holds "
                                    + std::to_string(outputBytes) + " bytes, the frame needs "
                                    + std::to_string(outputNeeded));
    }

    writeImageDescriptor(m_vk,
                         m_compositeSet,
                         mesh_gpu::kMeshCompositeColorBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_color->getImageView(),
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    // A lit frame keeps Tf in GENERAL: the lit splat walk (gbuffer_rasterize_mesh) and the
    // lighting kernel write and read it as storage after this composite.
    const VkImageLayout transmittanceLayout =
        m_litValid ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    writeImageDescriptor(m_vk,
                         m_compositeSet,
                         mesh_gpu::kMeshCompositeTransmittanceBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                         m_transmittance->getImageView(),
                         transmittanceLayout);
    writeImageDescriptor(m_vk,
                         m_compositeSet,
                         mesh_gpu::kMeshCompositeImageBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         outputImage.getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);
    m_compositeDescriptors->bindBuffer(m_compositeSet,
                                       mesh_gpu::kMeshCompositeOutputBinding,
                                       output,
                                       0,
                                       outputNeeded,
                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    const VkImage image = outputImage.getHandle();
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::Composite);
            // Tf: written by the splat stop in GENERAL (or by renderLayer's barrier, when
            // there are no splats), read here.
            imageBarrier(cmd,
                         m_transmittance->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         transmittanceLayout,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            // S, written by the splat stop in GENERAL. Without splats the image is
            // discarded, since the composite writes all of it.
            imageBarrier(cmd,
                         image,
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         hasSplats ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            // Plan 3.0 step 5: out = S + Tf * T0. It writes the forward output image that
            // present() and the debug views read, and the output buffer readImage() downloads.
            const Pipeline & composite = *m_compute[kComputeComposite];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composite.getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    composite.getLayout(),
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_compositeSet,
                                    0,
                                    nullptr);
            const mesh_gpu::MeshCompositePush compositePush{width, height, hasSplats ? 1u : 0u};
            vkCmdPushConstants(cmd,
                               composite.getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(compositePush),
                               &compositePush);
            vkCmdDispatch(cmd, dispatchGroups(width), dispatchGroups(height), 1);
            stampTiming(cmd, TimedPass::Composite, 1);
        },
        "mesh composite");
    collectTiming(TimedPass::Composite, {{0, 1, &MeshStageTimings::composite}});
}

VkImageView MeshPass::opaqueView() const
{
    if (!m_hasTargets || !m_frameValid)
    {
        throw std::runtime_error("MeshPass::opaqueView: renderLayer() has not completed");
    }
    return m_opaqueDC->getImageView();
}

VkImageView MeshPass::transmittanceView() const
{
    if (!m_hasTargets || !m_frameValid)
    {
        throw std::runtime_error("MeshPass::transmittanceView: renderLayer() has not completed");
    }
    return m_transmittance->getImageView();
}

VkImageView MeshPass::colorView() const
{
    if (!m_hasTargets || !m_frameValid)
    {
        throw std::runtime_error("MeshPass::colorView: renderLayer() has not completed");
    }
    return m_color->getImageView();
}

void MeshPass::readLitLayer(LitMeshLayerReadback & out)
{
    if (!m_frameValid || !m_litValid)
    {
        throw std::runtime_error("MeshPass::readLitLayer: no completed lit mesh frame");
    }
    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const VkDeviceSize pixels = static_cast<VkDeviceSize>(width) * height;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buffer planeBuffers[3] = {Buffer(m_device, pixels * 16, usage), Buffer(m_device, pixels * 16, usage),
                              Buffer(m_device, pixels * 16, usage)};
    Buffer transmittanceBuffer(m_device, pixels * 4, usage);

    // The lit frame leaves B0..B2 and Tf in GENERAL. The readback moves them to TRANSFER_SRC and
    // back, so a second readback still works.
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                imageBarrier(cmd,
                             m_layerB[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT);
            }
            imageBarrier(cmd,
                         m_transmittance->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                vkCmdCopyImageToBuffer(cmd,
                                       m_layerB[plane]->getHandle(),
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       planeBuffers[plane].handle(),
                                       1,
                                       &region);
            }
            vkCmdCopyImageToBuffer(cmd,
                                   m_transmittance->getHandle(),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   transmittanceBuffer.handle(),
                                   1,
                                   &region);
            for (uint32_t plane = 0; plane < 3; ++plane)
            {
                imageBarrier(cmd,
                             m_layerB[plane]->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            imageBarrier(cmd,
                         m_transmittance->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        },
        "lit layer readback");

    const size_t count = static_cast<size_t>(pixels);
    std::vector<glm::vec4> * planes[3] = {&out.layerB0, &out.layerB1, &out.layerB2};
    for (uint32_t plane = 0; plane < 3; ++plane)
    {
        planes[plane]->resize(count);
        planeBuffers[plane].download(planes[plane]->data(), count * sizeof(glm::vec4));
    }
    out.transmittance.resize(count);
    transmittanceBuffer.download(out.transmittance.data(), count * sizeof(float));
    out.width = width;
    out.height = height;
}

void MeshPass::readLayer(MeshLayerReadback & out)
{
    if (!m_frameValid)
    {
        throw std::runtime_error("MeshPass::readLayer: no completed mesh frame");
    }
    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const VkDeviceSize pixels = static_cast<VkDeviceSize>(width) * height;

    Buffer opaqueBuffer(m_device,
                        pixels * kOpaqueBytesPerPixel,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buffer colorBuffer(m_device,
                       pixels * kColorBytesPerPixel,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // The frame leaves T0 in SHADER_READ_ONLY and the opaque layer in GENERAL. The
    // readback moves them to TRANSFER_SRC and back, so a second readback still works.
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            imageBarrier(cmd,
                         m_opaqueDC->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyImageToBuffer(cmd,
                                   m_color->getHandle(),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   colorBuffer.handle(),
                                   1,
                                   &region);
            vkCmdCopyImageToBuffer(cmd,
                                   m_opaqueDC->getHandle(),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   opaqueBuffer.handle(),
                                   1,
                                   &region);

            imageBarrier(cmd,
                         m_color->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            imageBarrier(cmd,
                         m_opaqueDC->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        },
        "mesh layer readback");

    std::vector<float> opaque(static_cast<size_t>(pixels) * 2);
    opaqueBuffer.download(opaque.data(), opaque.size() * sizeof(float));
    std::vector<uint16_t> halves(static_cast<size_t>(pixels) * 4);
    colorBuffer.download(halves.data(), halves.size() * sizeof(uint16_t));

    out.width = width;
    out.height = height;
    out.depth.resize(static_cast<size_t>(pixels));
    out.coverage.resize(static_cast<size_t>(pixels));
    out.color.resize(static_cast<size_t>(pixels) * 4);
    for (size_t i = 0; i < static_cast<size_t>(pixels); ++i)
    {
        out.depth[i] = opaque[2 * i];
        out.coverage[i] = opaque[2 * i + 1];
    }
    for (size_t i = 0; i < out.color.size(); ++i)
    {
        out.color[i] = halfToFloat(halves[i]);
    }
}

namespace
{

// Plan 3.11.2, host step. The linear camera depth range (d = -z) of the visible geometry, from
// the eight corners of its world box (C7 in cpu_oit_reference.h). zLo is nearDepth when a corner
// is at or in front of the near plane, or behind the camera, since clipped triangles start there.
// Otherwise zLo is the nearest corner. zHi is the farthest corner in front of the camera. A
// degenerate range is widened as the plan says. The box is MeshSet::bounds(), the union of every
// visible instance, which contains the BLEND instances. Per-instance boxes would tighten the range.
mesh_gpu::MeshOitParams oitDepthRange(const glm::mat4 & worldToCamera, const SceneBounds & bounds,
                                      float nearDepth)
{
    float nearest = std::numeric_limits<float>::infinity();
    float farthest = -std::numeric_limits<float>::infinity();
    bool anyAtOrInFrontOfNear = false;
    bool anyInFront = false;
    if (bounds.valid)
    {
        for (uint32_t corner = 0; corner < 8; ++corner)
        {
            const glm::vec3 point((corner & 1u) != 0 ? bounds.max.x : bounds.min.x,
                                  (corner & 2u) != 0 ? bounds.max.y : bounds.min.y,
                                  (corner & 4u) != 0 ? bounds.max.z : bounds.min.z);
            const float depth = -(worldToCamera * glm::vec4(point, 1.0f)).z;
            nearest = std::min(nearest, depth);
            if (depth > 0.0f)
            {
                farthest = std::max(farthest, depth);
                anyInFront = true;
            }
            if (depth <= nearDepth)
            {
                anyAtOrInFrontOfNear = true;
            }
        }
    }
    const bool startsAtNear = anyAtOrInFrontOfNear || !anyInFront;
    const float zLo = startsAtNear ? nearDepth : nearest;
    float zHi = anyInFront ? farthest : zLo;
    if (zHi <= zLo * (1.0f + 1e-3f))
    {
        zHi = zLo * (1.0f + 1e-3f) + 1e-6f;
    }
    mesh_gpu::MeshOitParams params{};
    params.zLo = zLo;
    params.invRange = 1.0f / (zHi - zLo);
    params.nearDepth = nearDepth;
    params.reserved = 0;
    return params;
}

// The range of one 1x image, for vkCmdClearColorImage.
constexpr VkImageSubresourceRange kColorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

} // namespace

void MeshPass::ensureOitTargets()
{
    if (m_oitTargetsValid)
    {
        return;
    }
    // Sized by the pass, so it follows ensureTargets(): a size or sample change released the
    // previous set already.
    releaseOitTargets();
    const bool multisampled = m_samples > 1;
    const VkSampleCountFlagBits sampleBits = sampleFlag(m_samples);
    const auto makeImage = [this](VkFormat format, VkSampleCountFlagBits samples,
                                  VkImageUsageFlags usage)
    {
        ImageDesc desc;
        desc.width = m_width;
        desc.height = m_height;
        desc.format = format;
        desc.samples = samples;
        desc.usage = usage;
        return std::make_unique<Image>(m_device, desc);
    };

    // The 1x rendering targets are also the AVERAGE resolve targets under MSAA, and the composite
    // samples them. The multisampled pair exists only under MSAA.
    // Every 1x image is also read back by readOitLayer(), so it carries the transfer source usage.
    constexpr VkImageUsageFlags kOitReadUsage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_oitAccum = makeImage(kOitAccumFormat, VK_SAMPLE_COUNT_1_BIT,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | kOitReadUsage);
    m_oitRevealage = makeImage(kOitRevealageFormat, VK_SAMPLE_COUNT_1_BIT,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | kOitReadUsage);
    if (multisampled)
    {
        m_oitAccumMultisampled =
            makeImage(kOitAccumFormat, sampleBits, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        m_oitRevealageMultisampled =
            makeImage(kOitRevealageFormat, sampleBits, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    }
    // zNear is cleared by vkCmdClearColorImage, so it needs the transfer usage.
    m_oitZNear = makeImage(kOitZNearFormat, VK_SAMPLE_COUNT_1_BIT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                               | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    m_oitFront = makeImage(kOitFrontFormat, VK_SAMPLE_COUNT_1_BIT,
                           VK_IMAGE_USAGE_STORAGE_BIT | kOitReadUsage);
    m_oitMiddle = makeImage(kOitFrontFormat, VK_SAMPLE_COUNT_1_BIT,
                            VK_IMAGE_USAGE_STORAGE_BIT | kOitReadUsage);
    m_oitBehind = makeImage(kOitBehindFormat, VK_SAMPLE_COUNT_1_BIT,
                            VK_IMAGE_USAGE_STORAGE_BIT | kOitReadUsage);

    m_oitParams = std::make_unique<Buffer>(m_device, kOitParamsBytes,
                                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                                               | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    m_oitCounter = std::make_unique<Buffer>(m_device, kOitCounterBytes,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                                | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    // Buffer::download() copies through a staging buffer, so the source needs the transfer usage.
    m_oitCounterReadback = std::make_unique<Buffer>(m_device, kOitCounterBytes,
                                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    m_oitTargetsValid = true;
}

void MeshPass::ensureOitAccumulatePipeline(uint32_t samples)
{
    std::unique_ptr<Pipeline> & pipeline = m_oitAccumulate[sampleSlot(samples)];
    if (pipeline)
    {
        return;
    }
    // Renderer falls back to SortedLists without independentBlend, so this is the backstop: the
    // two blend states below must never reach a device that cannot use them.
    if (!m_device.enabledFeatures().independentBlend)
    {
        throw std::runtime_error("MeshPass: the WeightedOIT pass needs independentBlend, which the "
                                 "device did not enable");
    }
    ShaderCompiler compiler(m_vk);
    const std::vector<uint32_t> vertex =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent_oit.vert.spv");
    const std::vector<uint32_t> fragment =
        compiler.loadSPIRV(m_shaderDir + "/mesh_transparent_oit.frag.spv");

    GraphicsPipelineDesc desc;
    desc.vertexSpirv = vertex;
    desc.fragmentSpirv = fragment;
    desc.vertexEntry = "vsMain";
    desc.fragmentEntry = "fsMain";
    desc.colorFormats[0] = kOitAccumFormat;
    desc.colorFormats[1] = kOitRevealageFormat;
    desc.colorAttachmentCount = 2;
    // Accum adds (c w, w) (plan 3.11.2: ONE, ONE).
    desc.blend[0].blendEnable = 1;
    desc.blend[0].srcColorFactor = VK_BLEND_FACTOR_ONE;
    desc.blend[0].dstColorFactor = VK_BLEND_FACTOR_ONE;
    desc.blend[0].srcAlphaFactor = VK_BLEND_FACTOR_ONE;
    desc.blend[0].dstAlphaFactor = VK_BLEND_FACTOR_ONE;
    // Revealage multiplies the destination by 1 - a (plan 3.11.2: ZERO, ONE_MINUS_SRC_COLOR). The
    // format has one channel, so the alpha factors are the identity.
    desc.blend[1].blendEnable = 1;
    desc.blend[1].srcColorFactor = VK_BLEND_FACTOR_ZERO;
    desc.blend[1].dstColorFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    desc.blend[1].srcAlphaFactor = VK_BLEND_FACTOR_ZERO;
    desc.blend[1].dstAlphaFactor = VK_BLEND_FACTOR_ONE;
    desc.depthFormat = kDepthFormat;
    desc.depthCompareOp = VK_COMPARE_OP_GREATER; // reversed-Z, as the sorted pass
    desc.depthTestEnable = 1;
    desc.depthWriteEnable = 0;
    desc.samples = sampleFlag(samples);
    desc.supportedSampleCounts = m_device.properties().limits.framebufferColorSampleCounts
                                 & m_device.properties().limits.framebufferDepthSampleCounts;

    auto built = std::make_unique<Pipeline>();
    built->createGraphicsPipeline(m_vk, desc, m_opaqueLayout);
    pipeline = std::move(built);
}

void MeshPass::ensureOitComposite()
{
    if (m_oitComposite)
    {
        return;
    }
    if (!m_oitCompositeDescriptors)
    {
        m_oitCompositeDescriptors = std::make_unique<DescriptorSet>(m_vk);
        const VkShaderStageFlags stage = VK_SHADER_STAGE_COMPUTE_BIT;
        m_oitCompositeLayout = m_oitCompositeDescriptors->createLayout({
            layoutBinding(mesh_gpu::kMeshOitCompositeAccumBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeRevealageBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeFrontBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeMiddleBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeBehindBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeColorBinding,
                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeOutputBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeImageBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, stage),
            layoutBinding(mesh_gpu::kMeshOitCompositeCounterBinding,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage),
        });
        m_oitCompositeDescriptors->createPool(
            1,
            {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 6},
             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}});
        m_oitCompositeSet = m_oitCompositeDescriptors->allocate(m_oitCompositeLayout);
    }
    ShaderCompiler compiler(m_vk);
    const std::vector<uint32_t> spirv =
        compiler.loadSPIRV(m_shaderDir + "/mesh_composite_oit.comp.spv");
    const VkShaderModule module = compiler.createShaderModule(spirv);
    auto built = std::make_unique<Pipeline>();
    const VkPipelineLayout layout = built->createPipelineLayout(
        m_vk, m_oitCompositeLayout, sizeof(mesh_gpu::MeshCompositePush),
        VK_SHADER_STAGE_COMPUTE_BIT);
    built->createComputePipeline(m_vk, module, layout);
    compiler.destroyShaderModule(module);
    m_oitComposite = std::move(built);
}

void MeshPass::renderTransparentOit(std::span<const MeshMaterialHost> materials,
                                    std::span<const uint32_t> instanceFlags, MeshFrameStats & stats)
{
    if (!m_frameValid || !m_hasTransparent)
    {
        throw std::runtime_error("MeshPass::renderTransparentOit: renderLayer() with a visible "
                                 "BLEND primitive has not completed on the current targets");
    }
    ensureOitTargets();
    ensureOitAccumulatePipeline(m_samples);
    bindFrameBuffers();

    // Bindings 4-6 of the frame set (mesh_oit_common.slangh): the parameters, zNear, the counters.
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshOitParamsBinding,
                                   m_oitParams->handle(),
                                   0,
                                   kOitParamsBytes,
                                   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writeImageDescriptor(m_vk,
                         m_frameSet,
                         mesh_gpu::kMeshOitTransparentZNearBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         m_oitZNear->getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);
    m_frameDescriptors->bindBuffer(m_frameSet,
                                   mesh_gpu::kMeshOitTransparentCounterBinding,
                                   m_oitCounter->handle(),
                                   0,
                                   kOitCounterBytes,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    const mesh_gpu::MeshOitParams params =
        oitDepthRange(m_frame.worldToCamera, m_meshSet.bounds(), m_frame.nearDepth);
    m_oitZLo = params.zLo;
    m_oitInvRange = params.invRange;

    VkClearColorValue zeroClear{};
    VkClearColorValue revealageClear{};
    revealageClear.float32[0] = mesh_gpu::kMeshOitRevealageClear;
    VkClearColorValue zNearClear{};
    zNearClear.uint32[0] = mesh_gpu::kMeshOitZNearClearBits;

    const bool multisampled = m_samples > 1;
    const size_t slot = sampleSlot(m_samples);
    const VkRect2D renderArea{{0, 0}, {m_width, m_height}};
    uint32_t draws = 0;
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::OitAccumulate);
            // The parameters and the counter block are rewritten every frame.
            vkCmdUpdateBuffer(cmd, m_oitParams->handle(), 0, kOitParamsBytes, &params);
            vkCmdFillBuffer(cmd, m_oitCounter->handle(), 0, kOitCounterBytes, 0);
            bufferBarrier(cmd,
                          m_oitParams->handle(),
                          kOitParamsBytes,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                              | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_UNIFORM_READ_BIT);
            bufferBarrier(cmd,
                          m_oitCounter->handle(),
                          kOitCounterBytes,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            // zNear starts at +inf in every pixel, then the fragment shader's atomicMin.
            imageBarrier(cmd,
                         m_oitZNear->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd,
                                 m_oitZNear->getHandle(),
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 &zNearClear,
                                 1,
                                 &kColorRange);
            imageBarrier(cmd,
                         m_oitZNear->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            // The segment images are written by tile_rasterize_mesh_oit in GENERAL, after this
            // submission. Their previous contents are discarded.
            for (Image * segment : {m_oitFront.get(), m_oitMiddle.get(), m_oitBehind.get()})
            {
                imageBarrier(cmd,
                             segment->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }

            // Accum and revealage: the multisampled pair (MSAA) and the 1x targets, which are
            // the AVERAGE resolve targets under MSAA.
            if (multisampled)
            {
                imageBarrier(cmd,
                             m_oitAccumMultisampled->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                imageBarrier(cmd,
                             m_oitRevealageMultisampled->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             0,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }
            imageBarrier(cmd,
                         m_oitAccum->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            imageBarrier(cmd,
                         m_oitRevealage->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (!multisampled)
            {
                // The 1x depth was sampled by the resolve, so it goes back to an attachment.
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }

            // Plan 3.11.2: accum clears to (0, 0, 0, 0), revealage to 1. Under MSAA the AVERAGE
            // resolve gives the coverage weighting of plan 3.11.5.
            VkRenderingAttachmentInfo colorAttachments[2]{};
            VkRenderingAttachmentInfo & accumAttachment = colorAttachments[0];
            accumAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            accumAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            accumAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            accumAttachment.clearValue.color = zeroClear;
            VkRenderingAttachmentInfo & revealageAttachment = colorAttachments[1];
            revealageAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            revealageAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            revealageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            revealageAttachment.clearValue.color = revealageClear;
            if (multisampled)
            {
                accumAttachment.imageView = m_oitAccumMultisampled->getImageView();
                accumAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                accumAttachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                accumAttachment.resolveImageView = m_oitAccum->getImageView();
                accumAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

                revealageAttachment.imageView = m_oitRevealageMultisampled->getImageView();
                revealageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                revealageAttachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                revealageAttachment.resolveImageView = m_oitRevealage->getImageView();
                revealageAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            else
            {
                accumAttachment.imageView = m_oitAccum->getImageView();
                accumAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                revealageAttachment.imageView = m_oitRevealage->getImageView();
                revealageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            // The opaque depth, loaded and not written (plan 3.11.2: GREATER, no write).
            const Image & depth = multisampled ? *m_multisampledDepth : *m_depth;
            VkRenderingAttachmentInfo depthAttachment{};
            depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depthAttachment.imageView = depth.getImageView();
            depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            // An adaptive frame's shaded pass tests EQUAL against this depth, so it is kept.
            depthAttachment.storeOp = m_adaptive ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = renderArea;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 2;
            rendering.pColorAttachments = colorAttachments;
            rendering.pDepthAttachment = &depthAttachment;

            vkCmdBeginRendering(cmd, &rendering);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              m_oitAccumulate[slot]->getHandle());
            VkViewport viewport{};
            viewport.width = static_cast<float>(m_width);
            viewport.height = static_cast<float>(m_height);
            viewport.maxDepth = 1.0f;
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &renderArea);
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_opaqueLayout,
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_frameSet,
                                    0,
                                    nullptr);
            draws = recordDraws(cmd, true, materials, instanceFlags);
            vkCmdEndRendering(cmd);

            // The composite reads accum and revealage in SHADER_READ_ONLY.
            imageBarrier(cmd,
                         m_oitAccum->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            imageBarrier(cmd,
                         m_oitRevealage->getHandle(),
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            if (!multisampled)
            {
                imageBarrier(cmd,
                             m_depth->getHandle(),
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                 | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                 | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            stampTiming(cmd, TimedPass::OitAccumulate, 1);
        },
        "WeightedOIT accumulation pass");
    collectTiming(TimedPass::OitAccumulate, {{0, 1, &MeshStageTimings::oitAccumulate}});

    m_oitAccumulated = true;
    m_oitComposited = false;
    stats.transparentDraws = draws;
}

VkImageView MeshPass::oitFrontView() const
{
    if (!m_oitAccumulated)
    {
        throw std::runtime_error("MeshPass::oitFrontView: renderTransparentOit() has not "
                                 "completed");
    }
    return m_oitFront->getImageView();
}

VkImageView MeshPass::oitMiddleView() const
{
    if (!m_oitAccumulated)
    {
        throw std::runtime_error("MeshPass::oitMiddleView: renderTransparentOit() has not "
                                 "completed");
    }
    return m_oitMiddle->getImageView();
}

VkImageView MeshPass::oitBehindView() const
{
    if (!m_oitAccumulated)
    {
        throw std::runtime_error("MeshPass::oitBehindView: renderTransparentOit() has not "
                                 "completed");
    }
    return m_oitBehind->getImageView();
}

VkImageView MeshPass::oitZNearView() const
{
    if (!m_oitAccumulated)
    {
        throw std::runtime_error("MeshPass::oitZNearView: renderTransparentOit() has not "
                                 "completed");
    }
    return m_oitZNear->getImageView();
}

void MeshPass::compositeOit(uint32_t width, uint32_t height, bool hasSplats,
                            const Image & outputImage, VkBuffer output, VkDeviceSize outputBytes,
                            MeshFrameStats & stats)
{
    if (!m_hasTargets || !m_frameValid || !m_oitAccumulated || width != m_width
        || height != m_height)
    {
        throw std::runtime_error("MeshPass::compositeOit: renderTransparentOit() has not completed "
                                 "on targets of this size");
    }
    const VkDeviceSize outputNeeded =
        static_cast<VkDeviceSize>(width) * height * kOutputBytesPerPixel;
    if (outputBytes < outputNeeded)
    {
        throw std::invalid_argument("MeshPass::compositeOit: the output buffer holds "
                                    + std::to_string(outputBytes) + " bytes, the frame needs "
                                    + std::to_string(outputNeeded));
    }
    ensureOitComposite();

    const VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeAccumBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitAccum->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeRevealageBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitRevealage->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeFrontBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitFront->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeMiddleBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitMiddle->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeBehindBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_oitBehind->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeColorBinding,
                         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_color->getImageView(), read);
    writeImageDescriptor(m_vk, m_oitCompositeSet, mesh_gpu::kMeshOitCompositeImageBinding,
                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, outputImage.getImageView(),
                         VK_IMAGE_LAYOUT_GENERAL);
    m_oitCompositeDescriptors->bindBuffer(m_oitCompositeSet,
                                          mesh_gpu::kMeshOitCompositeOutputBinding, output, 0,
                                          outputNeeded, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_oitCompositeDescriptors->bindBuffer(m_oitCompositeSet,
                                          mesh_gpu::kMeshOitCompositeCounterBinding,
                                          m_oitCounter->handle(), 0, kOitCounterBytes,
                                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    const VkImage image = outputImage.getHandle();
    const mesh_gpu::MeshCompositePush push{width, height, hasSplats ? 1u : 0u};
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            beginTiming(cmd, TimedPass::OitComposite);
            // The segment images are GENERAL from the accumulation pass. The splat stop wrote
            // them when there are splats. Without splats the shader does not read them.
            for (Image * segment : {m_oitFront.get(), m_oitMiddle.get(), m_oitBehind.get()})
            {
                imageBarrier(cmd,
                             segment->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_GENERAL,
                             read,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
            }
            // S, written by the splat stop in GENERAL. Without splats the image is discarded.
            imageBarrier(cmd,
                         image,
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         hasSplats ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         0,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

            const Pipeline & composite = *m_oitComposite;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composite.getHandle());
            vkCmdBindDescriptorSets(cmd,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    composite.getLayout(),
                                    mesh_gpu::kMeshFrameSet,
                                    1,
                                    &m_oitCompositeSet,
                                    0,
                                    nullptr);
            vkCmdPushConstants(cmd,
                               composite.getLayout(),
                               VK_SHADER_STAGE_COMPUTE_BIT,
                               0,
                               sizeof(push),
                               &push);
            vkCmdDispatch(cmd, dispatchGroups(width), dispatchGroups(height), 1);

            // The counter block is read back after the composite, so it holds both the
            // fragment and the overflow counts of this frame.
            bufferBarrier(cmd,
                          m_oitCounter->handle(),
                          kOitCounterBytes,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{};
            region.size = kOitCounterBytes;
            vkCmdCopyBuffer(cmd, m_oitCounter->handle(), m_oitCounterReadback->handle(), 1,
                            &region);
            stampTiming(cmd, TimedPass::OitComposite, 1);
        },
        "WeightedOIT composite");
    collectTiming(TimedPass::OitComposite, {{0, 1, &MeshStageTimings::oitComposite}});

    std::array<uint32_t, mesh_gpu::kMeshOitCounterWords> words{};
    m_oitCounterReadback->download(words.data(), kOitCounterBytes);
    m_oitCounts[0] = words[mesh_gpu::kMeshOitCounterRejectedFragments];
    m_oitCounts[1] = words[mesh_gpu::kMeshOitCounterOverflowPixels];
    stats.oitRejectedFragments = m_oitCounts[0];
    stats.oitOverflowPixels = m_oitCounts[1];
    m_oitHasSplats = hasSplats;
    m_oitComposited = true;
}

void MeshPass::readOitLayer(OitLayerReadback & out)
{
    if (!m_oitComposited)
    {
        throw std::runtime_error("MeshPass::readOitLayer: no completed WeightedOIT frame on the "
                                 "current targets");
    }
    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const size_t count = static_cast<size_t>(width) * height;
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buffer accumBuffer(m_device, count * 8, usage);    // RGBA16F
    Buffer revealageBuffer(m_device, count * 2, usage); // R16F
    Buffer zNearBuffer(m_device, count * 4, usage);    // R32_UINT
    Buffer frontBuffer(m_device, count * 16, usage);   // RGBA32F
    Buffer middleBuffer(m_device, count * 16, usage);  // RGBA32F
    Buffer behindBuffer(m_device, count * 4, usage);   // R32F

    // The composite leaves the segment images in SHADER_READ_ONLY, and the accumulation leaves
    // the 1x accum and revealage in SHADER_READ_ONLY. zNear stays GENERAL.
    struct Source
    {
        Image * image;
        VkImageLayout layout;
        VkBuffer destination;
    };
    const std::array<Source, 6> sources{{
        {m_oitAccum.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, accumBuffer.handle()},
        {m_oitRevealage.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, revealageBuffer.handle()},
        {m_oitZNear.get(), VK_IMAGE_LAYOUT_GENERAL, zNearBuffer.handle()},
        {m_oitFront.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, frontBuffer.handle()},
        {m_oitMiddle.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, middleBuffer.handle()},
        {m_oitBehind.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, behindBuffer.handle()},
    }};
    submitAndWait(
        [&](VkCommandBuffer cmd)
        {
            for (const Source & source : sources)
            {
                imageBarrier(cmd,
                             source.image->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             source.layout,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferImageCopy region{};
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {width, height, 1};
                vkCmdCopyImageToBuffer(cmd,
                                       source.image->getHandle(),
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       source.destination,
                                       1,
                                       &region);
                imageBarrier(cmd,
                             source.image->getHandle(),
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             source.layout,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        },
        "WeightedOIT layer readback");

    std::vector<uint16_t> halves(count * 4);
    accumBuffer.download(halves.data(), count * 4 * sizeof(uint16_t));
    out.accum.resize(count * 4);
    for (size_t i = 0; i < out.accum.size(); ++i)
    {
        out.accum[i] = halfToFloat(halves[i]);
    }
    halves.resize(count);
    revealageBuffer.download(halves.data(), count * sizeof(uint16_t));
    out.revealage.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        out.revealage[i] = halfToFloat(halves[i]);
    }
    // zNear holds float bits (asuint of a positive float, or +inf). The copy keeps the bits.
    std::vector<uint32_t> bits(count);
    zNearBuffer.download(bits.data(), count * sizeof(uint32_t));
    out.zNear.resize(count);
    std::memcpy(out.zNear.data(), bits.data(), count * sizeof(float));
    out.zLo = m_oitZLo;
    out.invRange = m_oitInvRange;

    // Without splats the segment images are not written. The values reported are the ones the
    // composite assumes then: no splat contribution (front and middle transmittance 1), and no
    // behind layer (behind 1).
    out.front.assign(count * 4, 0.0f);
    out.middle.assign(count * 4, 0.0f);
    out.behind.assign(count, 1.0f);
    for (size_t i = 0; i < count; ++i)
    {
        out.front[4 * i + 3] = 1.0f;
        out.middle[4 * i + 3] = 1.0f;
    }
    if (m_oitHasSplats)
    {
        frontBuffer.download(out.front.data(), count * 4 * sizeof(float));
        middleBuffer.download(out.middle.data(), count * 4 * sizeof(float));
        behindBuffer.download(out.behind.data(), count * sizeof(float));
    }
    out.width = width;
    out.height = height;
    out.oitRejectedFragments = m_oitCounts[0];
    out.oitOverflowPixels = m_oitCounts[1];
}

} // namespace sabercat

