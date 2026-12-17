// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/pipeline.h"

#include <stdexcept>
#include <string>

#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

constexpr uint32_t kSpirvMagic = 0x07230203u;

bool isDepthFormat(VkFormat format)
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

bool isSampleCount(VkSampleCountFlagBits samples)
{
    switch (samples)
    {
    case VK_SAMPLE_COUNT_1_BIT:
    case VK_SAMPLE_COUNT_2_BIT:
    case VK_SAMPLE_COUNT_4_BIT:
    case VK_SAMPLE_COUNT_8_BIT:
    case VK_SAMPLE_COUNT_16_BIT:
    case VK_SAMPLE_COUNT_32_BIT:
    case VK_SAMPLE_COUNT_64_BIT:
        return true;
    default:
        return false;
    }
}

void validateSpirv(std::span<const uint32_t> code, const char * stage)
{
    if (code.empty())
    {
        throw std::invalid_argument(std::string("GraphicsPipelineDesc: the ") + stage
                                    + " SPIR-V is empty");
    }
    if (code[0] != kSpirvMagic)
    {
        throw std::invalid_argument(std::string("GraphicsPipelineDesc: the ") + stage
                                    + " SPIR-V has a bad magic word");
    }
}

// Checks everything Vulkan would otherwise report as an opaque failure. The
// device-dependent part (sample counts) is checked against supportedSampleCounts.
void validateGraphicsPipelineDesc(const GraphicsPipelineDesc & desc)
{
    validateSpirv(desc.vertexSpirv, "vertex");
    validateSpirv(desc.fragmentSpirv, "fragment");
    if (desc.vertexEntry == nullptr || desc.fragmentEntry == nullptr)
    {
        throw std::invalid_argument("GraphicsPipelineDesc: entry-point names must not be null");
    }

    if (desc.colorAttachmentCount > GraphicsPipelineDesc::kMaxColorAttachments)
    {
        throw std::invalid_argument("GraphicsPipelineDesc: colorAttachmentCount "
                                    + std::to_string(desc.colorAttachmentCount)
                                    + " exceeds the limit of 4");
    }
    if (desc.colorAttachmentCount == 0 && desc.depthFormat == VK_FORMAT_UNDEFINED)
    {
        throw std::invalid_argument(
            "GraphicsPipelineDesc: the pipeline needs at least one color or depth attachment");
    }
    for (uint32_t i = 0; i < desc.colorAttachmentCount; ++i)
    {
        const std::string index = std::to_string(i);
        if (desc.colorFormats[i] == VK_FORMAT_UNDEFINED)
        {
            throw std::invalid_argument("GraphicsPipelineDesc: color attachment " + index
                                        + " has no format");
        }
        if (isDepthFormat(desc.colorFormats[i]))
        {
            throw std::invalid_argument("GraphicsPipelineDesc: color attachment " + index
                                        + " uses a depth format");
        }
    }

    if (desc.depthFormat != VK_FORMAT_UNDEFINED && !isDepthFormat(desc.depthFormat))
    {
        throw std::invalid_argument("GraphicsPipelineDesc: depthFormat is not a depth format");
    }
    const bool depthState = desc.depthTestEnable != 0 || desc.depthWriteEnable != 0;
    if (depthState && desc.depthFormat == VK_FORMAT_UNDEFINED)
    {
        throw std::invalid_argument(
            "GraphicsPipelineDesc: depth test or write needs a depth format");
    }
    if (static_cast<int>(desc.depthCompareOp) < 0
        || static_cast<int>(desc.depthCompareOp) > static_cast<int>(VK_COMPARE_OP_ALWAYS))
    {
        throw std::invalid_argument("GraphicsPipelineDesc: depthCompareOp is not a VkCompareOp");
    }

    if (!isSampleCount(desc.samples))
    {
        throw std::invalid_argument(
            "GraphicsPipelineDesc: samples must be 1, 2, 4, 8, 16, 32 or 64");
    }
    if (desc.supportedSampleCounts != 0
        && (desc.supportedSampleCounts & static_cast<VkSampleCountFlags>(desc.samples)) == 0)
    {
        throw std::runtime_error("GraphicsPipelineDesc: "
                                 + std::to_string(static_cast<uint32_t>(desc.samples))
                                 + " samples is not supported by the device for these attachments");
    }

    const uint32_t flags[] = {
        desc.depthTestEnable, desc.depthWriteEnable, desc.fragmentShadingRate};
    for (uint32_t flag : flags)
    {
        if (flag > 1)
        {
            throw std::invalid_argument("GraphicsPipelineDesc: boolean fields must be 0 or 1");
        }
    }
    for (uint32_t i = 0; i < desc.colorAttachmentCount; ++i)
    {
        if (desc.blend[i].blendEnable > 1)
        {
            throw std::invalid_argument("GraphicsPipelineDesc: blendEnable must be 0 or 1");
        }
    }
}

// A VkShaderModule that lives for one pipeline creation. Vulkan copies the code
// into the pipeline, so the module is destroyed when this goes out of scope, on
// the failure path too.
class ScopedShaderModule
{
  public:
    ScopedShaderModule(VkDevice device, std::span<const uint32_t> code) : m_device(device)
    {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size_bytes();
        info.pCode = code.data();
        VK_CHECK(vkCreateShaderModule(device, &info, nullptr, &m_module),
                 "Failed to create graphics shader module");
    }
    ~ScopedShaderModule()
    {
        vkDestroyShaderModule(m_device, m_module, nullptr);
    }
    ScopedShaderModule(const ScopedShaderModule &) = delete;
    ScopedShaderModule & operator=(const ScopedShaderModule &) = delete;

    VkShaderModule get() const
    {
        return m_module;
    }

  private:
    VkDevice m_device;
    VkShaderModule m_module = VK_NULL_HANDLE;
};

} // namespace

Pipeline::Pipeline() : m_device(VK_NULL_HANDLE), m_pipeline(VK_NULL_HANDLE)
{
}

Pipeline::~Pipeline()
{
    // Cleanup is done via destroy() method
}

VkPipelineLayout Pipeline::createPipelineLayout(VkDevice device, VkDescriptorSetLayout setLayout,
                                                uint32_t pushConstantSize,
                                                VkShaderStageFlags pushConstantStages)
{
    VkPushConstantRange range{};
    range.stageFlags = pushConstantStages;
    range.offset = 0;
    range.size = pushConstantSize;

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout;
    if (pushConstantSize > 0)
    {
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
    }

    VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout),
             "Failed to create pipeline layout");
    return m_pipelineLayout;
}

void Pipeline::createComputePipeline(VkDevice device, VkShaderModule shader,
                                     VkPipelineLayout layout)
{
    m_device = device;

    VkPipelineShaderStageCreateInfo shaderStageInfo{};
    shaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shaderStageInfo.module = shader;
    shaderStageInfo.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.layout = layout;
    pipelineInfo.stage = shaderStageInfo;

    VK_CHECK(
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline),
        "Failed to create compute pipeline");
}

void Pipeline::createGraphicsPipeline(VkDevice device, const GraphicsPipelineDesc & desc,
                                      VkPipelineLayout layout)
{
    validateGraphicsPipelineDesc(desc);
    if (m_pipeline != VK_NULL_HANDLE)
    {
        throw std::logic_error("Pipeline already holds a pipeline; call destroy() first");
    }

    const ScopedShaderModule vertexModule(device, desc.vertexSpirv);
    const ScopedShaderModule fragmentModule(device, desc.fragmentSpirv);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertexModule.get();
    stages[0].pName = desc.vertexEntry;
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragmentModule.get();
    stages[1].pName = desc.fragmentEntry;

    // Vertex pulling: an empty vertex input state, with no bindings or attributes.
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    // Viewport and scissor are dynamic, so these counts are all the pipeline needs.
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterization{};
    rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;                // dynamic
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; // dynamic
    rasterization.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = desc.samples;
    multisample.minSampleShading = 1.0f;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = desc.depthTestEnable != 0 ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = desc.depthWriteEnable != 0 ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp = desc.depthCompareOp;

    VkPipelineColorBlendAttachmentState attachments[GraphicsPipelineDesc::kMaxColorAttachments]{};
    for (uint32_t i = 0; i < desc.colorAttachmentCount; ++i)
    {
        const ColorBlendAttachment & blend = desc.blend[i];
        attachments[i].blendEnable = blend.blendEnable != 0 ? VK_TRUE : VK_FALSE;
        attachments[i].srcColorBlendFactor = blend.srcColorFactor;
        attachments[i].dstColorBlendFactor = blend.dstColorFactor;
        attachments[i].colorBlendOp = blend.colorOp;
        attachments[i].srcAlphaBlendFactor = blend.srcAlphaFactor;
        attachments[i].dstAlphaBlendFactor = blend.dstAlphaFactor;
        attachments[i].alphaBlendOp = blend.alphaOp;
        attachments[i].colorWriteMask = blend.writeMask;
    }
    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.attachmentCount = desc.colorAttachmentCount;
    colorBlend.pAttachments = attachments;

    VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                      VK_DYNAMIC_STATE_SCISSOR,
                                      VK_DYNAMIC_STATE_CULL_MODE,
                                      VK_DYNAMIC_STATE_FRONT_FACE,
                                      VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = desc.fragmentShadingRate != 0 ? 5u : 4u;
    dynamic.pDynamicStates = dynamicStates;

    // The shading-rate state is dynamic, so this 1x1 KEEP struct only has to be
    // valid, not meaningful. It is chained only when the rate is in use.
    VkPipelineFragmentShadingRateStateCreateInfoKHR shadingRate{};
    shadingRate.sType = VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR;
    shadingRate.fragmentSize = {1, 1};
    shadingRate.combinerOps[0] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    shadingRate.combinerOps[1] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;

    // Dynamic rendering: the attachment formats are the whole render-pass contract.
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = desc.colorAttachmentCount;
    rendering.pColorAttachmentFormats = desc.colorFormats;
    rendering.depthAttachmentFormat = desc.depthFormat;
    rendering.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
    if (desc.fragmentShadingRate != 0)
    {
        rendering.pNext = &shadingRate;
    }

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    // A pipeline used with a shading-rate attachment must say so when it is created.
    info.flags = desc.fragmentShadingRate != 0
                     ? static_cast<VkPipelineCreateFlags>(
                           VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
                     : 0u;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &inputAssembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &rasterization;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthStencil;
    info.pColorBlendState = &colorBlend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    info.renderPass = VK_NULL_HANDLE;
    info.subpass = 0;
    info.basePipelineHandle = VK_NULL_HANDLE;
    info.basePipelineIndex = -1;

    m_device = device;
    VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &m_pipeline),
             "Failed to create graphics pipeline");
}

// Deprecated: see the header. Kept only so existing callers still link.
void Pipeline::createGraphicsPipeline(VkDevice device, const std::vector<VkShaderModule> & shaders,
                                      VkPipelineLayout layout, VkRenderPass renderPass)
{
    m_device = device;

    // TODO: Create graphics pipeline
    // This would involve:
    // - Creating shader stage info for each shader
    // - Setting up vertex input state
    // - Setting up input assembly state
    // - Setting up viewport and scissor state
    // - Setting up rasterizer state
    // - Setting up multisampling state
    // - Setting up color blend state
    // - Creating the full graphics pipeline
}

void Pipeline::destroy(VkDevice device)
{
    if (m_pipeline != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
    }
    if (m_pipelineLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }
}

} // namespace sabercat
