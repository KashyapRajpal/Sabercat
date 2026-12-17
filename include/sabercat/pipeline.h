// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <span>
#include <vector>

namespace sabercat
{

// The blend state of one color attachment. Blending is off unless blendEnable is
// set. The defaults are the identity blend (ONE, ZERO) with every channel written,
// so an attachment with no blend description renders as it would with no blending.
struct ColorBlendAttachment
{
    VkBlendFactor srcColorFactor = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstColorFactor = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor srcAlphaFactor = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstAlphaFactor = VK_BLEND_FACTOR_ZERO;
    VkBlendOp colorOp = VK_BLEND_OP_ADD;
    VkBlendOp alphaOp = VK_BLEND_OP_ADD;
    VkColorComponentFlags writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                                      | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    uint32_t blendEnable = 0; // 0 or 1; uint32 keeps the struct padding-free
};
static_assert(sizeof(ColorBlendAttachment) == 32, "ColorBlendAttachment must stay padding-free");

// Everything needed to build a graphics pipeline for dynamic rendering (no
// VkRenderPass). The shaders are SPIR-V the caller owns for the duration of the
// call. The pipeline reads vertices itself (SV_VertexID plus storage buffers), so
// it has no vertex input state. Triangle lists only.
//
// The pipeline sets VIEWPORT, SCISSOR, CULL_MODE and FRONT_FACE as dynamic state,
// so the caller sets them on every draw. With fragmentShadingRate it also takes
// FRAGMENT_SHADING_RATE_KHR, and the pipeline carries the attachment flag.
struct GraphicsPipelineDesc
{
    static constexpr uint32_t kMaxColorAttachments = 4;

    std::span<const uint32_t> vertexSpirv;   // SPIR-V of the vertex stage
    std::span<const uint32_t> fragmentSpirv; // SPIR-V of the fragment stage
    const char * vertexEntry = "main";       // entry-point names inside the SPIR-V
    const char * fragmentEntry = "main";
    VkFormat colorFormats[kMaxColorAttachments] =
        {}; // only the first colorAttachmentCount are used
    ColorBlendAttachment blend[kMaxColorAttachments] = {};
    VkFormat depthFormat = VK_FORMAT_UNDEFINED; // UNDEFINED = no depth attachment
    VkCompareOp depthCompareOp = VK_COMPARE_OP_LESS;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    // The sample counts the device reports for these attachments
    // (framebufferColorSampleCounts & framebufferDepthSampleCounts). Zero skips
    // the device check. A count outside this mask throws std::runtime_error
    // before Vulkan sees the pipeline.
    VkSampleCountFlags supportedSampleCounts = 0;
    uint32_t colorAttachmentCount = 0;
    uint32_t depthTestEnable = 0;     // 0 or 1
    uint32_t depthWriteEnable = 0;    // 0 or 1
    uint32_t fragmentShadingRate = 0; // 0 or 1: FRAGMENT_SHADING_RATE_KHR dynamic state
};
// Two spans, two entry names, the colour formats, the four blend states and the
// 4-byte scalar fields. Written out so a field added without updating the size
// fails to build.
static_assert(sizeof(GraphicsPipelineDesc)
                  == 2 * sizeof(std::span<const uint32_t>) + 2 * sizeof(const char *) + 176,
              "GraphicsPipelineDesc must stay padding-free");

class Pipeline
{
  public:
    Pipeline();
    ~Pipeline();

    // Build a pipeline layout from a single descriptor set layout, plus an
    // optional push-constant range (pushConstantSize = 0 means none). Every
    // A kernel's per-dispatch parameters (camera, sort params, ...) go
    // in as push constants rather than a uniform-buffer Buffer -- avoids a
    // synchronous staging-buffer upload per dispatch. Owned by this
    // Pipeline (destroyed alongside it in destroy()).
    VkPipelineLayout createPipelineLayout(
        VkDevice device, VkDescriptorSetLayout setLayout, uint32_t pushConstantSize = 0,
        VkShaderStageFlags pushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT);

    // Create compute pipeline from shader module
    void createComputePipeline(VkDevice device, VkShaderModule shader, VkPipelineLayout layout);

    // Creates a graphics pipeline from `desc` with dynamic rendering. `layout` is
    // not owned: the caller destroys it, as with createComputePipeline. The
    // description is validated first (std::invalid_argument for a malformed one,
    // std::runtime_error for a sample count the device does not support), and
    // a pipeline that already exists throws std::logic_error.
    void createGraphicsPipeline(VkDevice device, const GraphicsPipelineDesc & desc,
                                VkPipelineLayout layout);

    // Deprecated: the VkRenderPass form. It was never implemented, and it does
    // nothing. New code uses the GraphicsPipelineDesc overload above, which
    // renders with dynamic rendering and needs no render pass.
    void createGraphicsPipeline(VkDevice device, const std::vector<VkShaderModule> & shaders,
                                VkPipelineLayout layout, VkRenderPass renderPass);

    // Get Vulkan handle
    VkPipeline getHandle() const
    {
        return m_pipeline;
    }
    VkPipelineLayout getLayout() const
    {
        return m_pipelineLayout;
    }

    // Destroy pipeline + pipeline layout.
    void destroy(VkDevice device);

  private:
    VkDevice m_device;
    VkPipeline m_pipeline;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
};

} // namespace sabercat
