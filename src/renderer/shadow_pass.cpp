// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/shadow_pass.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "mesh_layer_inputs.h"
#include "mesh_pass.h"
#include "mesh_set.h"
#include "mesh_shadow_layout.h"
#include "scene_acceleration_structure.h"
#include "sabercat/buffer.h"
#include "sabercat/command_buffer.h"
#include "sabercat/device.h"
#include "sabercat/forward_pass.h"
#include "sabercat/gaussian_acceleration_structure.h"
#include "sabercat/relight_pass.h"
#include "sabercat/render_config.h"
#include "sabercat/shader_compiler.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

// Host mirror of shadow_pcss.slang's ShadowParams (std430, 208 B).
struct ShadowParams
{
    glm::mat4 receiverCameraToWorld;
    glm::mat4 lightWorldToCamera;
    glm::vec4 receiverIntrinsics;
    glm::vec4 lightIntrinsics;
    uint32_t width;
    uint32_t height;
    uint32_t mapWidth;
    uint32_t mapHeight;
    uint32_t layer;
    uint32_t blockerSamplesPerAxis;
    uint32_t filterSamplesPerAxis;
    uint32_t directional;
    float lightSize;
    float depthBias;
    float normalOffset;
    float maxFilterTexels;
};
static_assert(sizeof(ShadowParams) == 208, "ShadowParams must match shadow_pcss.slang");

// Host mirror of shadow_rt.slang's RayShadowParams (std430, 192 B).
struct RayShadowParams
{
    glm::mat4 receiverCameraToWorld;
    glm::vec4 receiverIntrinsics;
    glm::vec4 lightPositionType;
    glm::vec4 lightDirection;
    glm::vec4 lightAxisX;
    glm::vec4 lightAxisY;
    uint32_t width;
    uint32_t height;
    uint32_t layer;
    uint32_t samplesPerAxis;
    float lightSize;
    float normalOffset;
    float rayLength;
    uint32_t firstSample;
    uint32_t sampleCount;
    float minAlpha;
    float minTransmittance;
    uint32_t downsample;
};

// shadow_upsample.slang's push constants.
struct UpsampleParams
{
    uint32_t width;
    uint32_t height;
    uint32_t layer;
    uint32_t downsample;
};
static_assert(sizeof(RayShadowParams) == 192, "RayShadowParams must match shadow_rt.slang");

VkDescriptorSetLayoutBinding storageBufferBinding(uint32_t index)
{
    VkDescriptorSetLayoutBinding b{};
    b.binding = index;
    b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return b;
}

void bindWhole(DescriptorSet & set, VkDescriptorSet target, uint32_t index, const Buffer & buffer)
{
    set.bindBuffer(target, index, buffer.handle(), 0, buffer.size(),
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
}

} // namespace

ShadowPass::ShadowPass(Device & device, const std::string & shaderDir)
    : m_device(device), m_shaderDir(shaderDir), m_mapDescriptors(device.handle()),
      m_pcssDescriptors(device.handle()), m_rayDescriptors(device.handle()),
      m_upsampleDescriptors(device.handle())
{
    // A throw below (a missing shader file is the common one) skips the
    // destructor, so the raw handles created so far are released here.
    try
    {
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = device.submitQueueFamily();
        VK_CHECK(vkCreateCommandPool(device.handle(), &poolInfo, nullptr, &m_commandPool),
                 "Failed to create ShadowPass command pool");
        m_params = std::make_unique<Buffer>(m_device, sizeof(ShadowParams));
        createPipelines(shaderDir);
    }
    catch (...)
    {
        release();
        throw;
    }
}

ShadowPass::~ShadowPass()
{
    release();
}

void ShadowPass::release()
{
    VkDevice dev = m_device.handle();
    m_mapPipeline.destroy(dev);
    m_pcssPipeline.destroy(dev);
    m_rayPipeline.destroy(dev);
    m_upsamplePipeline.destroy(dev);
    m_meshRayPipeline.destroy(dev);
    m_meshRayTexPipeline.destroy(dev);
    if (m_meshRayTexPipelineLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(dev, m_meshRayTexPipelineLayout, nullptr);
        m_meshRayTexPipelineLayout = VK_NULL_HANDLE;
    }
    m_meshUpsamplePipeline.destroy(dev);
    m_mergePipeline.destroy(dev);
    m_meshPcssPipeline.destroy(dev);
    m_meshBakedPipeline.destroy(dev);
    if (m_commandPool != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(dev, m_commandPool, nullptr);
    }
}

void ShadowPass::createPipelines(const std::string & shaderDir)
{
    VkDevice dev = m_device.handle();
    ShaderCompiler compiler(dev);
    const auto build = [&](DescriptorSet & descriptors, VkDescriptorSetLayout & layout,
                           VkDescriptorSet & set, Pipeline & pipeline, const char * kernel,
                           uint32_t buffers, uint32_t pushSize)
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < buffers; ++i)
        {
            bindings.push_back(storageBufferBinding(i));
        }
        layout = descriptors.createLayout(bindings);
        descriptors.createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffers}});
        set = descriptors.allocate(layout);
        auto spirv = compiler.loadSPIRV(shaderDir + "/" + kernel + ".comp.spv");
        VkShaderModule module = compiler.createShaderModule(spirv);
        VkPipelineLayout pipelineLayout =
            pipeline.createPipelineLayout(dev, layout, pushSize, VK_SHADER_STAGE_COMPUTE_BIT);
        pipeline.createComputePipeline(dev, module, pipelineLayout);
        compiler.destroyShaderModule(module);
    };
    // shadow_map: projected, sortedValues, tileRanges, shadowMap(RW); camera pushed.
    build(m_mapDescriptors, m_mapLayout, m_mapSet, m_mapPipeline, "shadow_map", 4,
          sizeof(CameraUniforms));
    // shadow_pcss: gNormalDepth, gMetalAmbientCoverage, shadowMap, params, visibility(RW).
    build(m_pcssDescriptors, m_pcssLayout, m_pcssSet, m_pcssPipeline, "shadow_pcss", 5, 0);
}

void ShadowPass::runRayTraced(const RelightPass & relight, const CameraUniforms & receiverCamera,
                              const CanonicalGaussianBufferViews & scene,
                              const GaussianAccelerationStructure & accelerationStructure,
                              const Light & light, uint32_t layer, const ShadowSettings & settings,
                              float focusRadius, uint32_t firstSample, uint32_t sampleCount)
{
    VK_VALIDATE(m_device.features().rayQuery,
                "ShadowPass::runRayTraced: ray-traced shadows need ray query "
                "(DeviceFeatures::rayQuery); this device has none enabled -- use ShadowMode::PCSS");
    VK_VALIDATE(layer < kMaxLights, "ShadowPass::runRayTraced: layer beyond kMaxLights");
    VK_VALIDATE(focusRadius > 0.0f, "ShadowPass::runRayTraced: focus radius must be > 0");
    VkDevice dev = m_device.handle();

    if (!m_rayParams)
    {
        m_rayParams = std::make_unique<Buffer>(m_device, sizeof(RayShadowParams));

        ShaderCompiler compiler(dev);
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < 11; ++i)
        {
            VkDescriptorSetLayoutBinding b = storageBufferBinding(i);
            if (i == 0)
            {
                b.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            }
            bindings.push_back(b);
        }
        m_rayLayout = m_rayDescriptors.createLayout(bindings);
        m_rayDescriptors.createPool(1, {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10}});
        m_raySet = m_rayDescriptors.allocate(m_rayLayout);
        auto spirv = compiler.loadSPIRV(m_shaderDir + "/shadow_rt.comp.spv");
        VkShaderModule module = compiler.createShaderModule(spirv);
        VkPipelineLayout layout =
            m_rayPipeline.createPipelineLayout(dev, m_rayLayout, 0, VK_SHADER_STAGE_COMPUTE_BIT);
        m_rayPipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);

        // shadow_upsample: gNormalDepth, gMetalAmbientCoverage, lowRes, visibility(RW).
        std::vector<VkDescriptorSetLayoutBinding> upBindings;
        for (uint32_t i = 0; i < 4; ++i)
        {
            upBindings.push_back(storageBufferBinding(i));
        }
        m_upsampleLayout = m_upsampleDescriptors.createLayout(upBindings);
        m_upsampleDescriptors.createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}});
        m_upsampleSet = m_upsampleDescriptors.allocate(m_upsampleLayout);
        auto upSpirv = compiler.loadSPIRV(m_shaderDir + "/shadow_upsample.comp.spv");
        VkShaderModule upModule = compiler.createShaderModule(upSpirv);
        VkPipelineLayout upLayout = m_upsamplePipeline.createPipelineLayout(
            dev, m_upsampleLayout, sizeof(UpsampleParams), VK_SHADER_STAGE_COMPUTE_BIT);
        m_upsamplePipeline.createComputePipeline(dev, upModule, upLayout);
        compiler.destroyShaderModule(upModule);
    }
    // Sized for full resolution, which also covers any downsampled grid.
    const VkDeviceSize layerBytes =
        static_cast<VkDeviceSize>(kMaxLights) * relight.width() * relight.height() * sizeof(float);
    if (!m_rayAccum || m_rayAccum->size() != layerBytes)
    {
        VK_VALIDATE(firstSample == 0, "ShadowPass::runRayTraced: the image size changed mid-accumulation");
        m_rayAccum = std::make_unique<Buffer>(m_device, layerBytes);
        m_rayLowRes = std::make_unique<Buffer>(m_device, layerBytes);
    }

    RayShadowParams params{};
    params.receiverCameraToWorld = glm::inverse(receiverCamera.worldToCamera);
    params.receiverIntrinsics =
        glm::vec4(receiverCamera.fx, receiverCamera.fy, receiverCamera.cx, receiverCamera.cy);
    params.lightPositionType = glm::vec4(light.position, static_cast<float>(static_cast<uint32_t>(light.type)));
    params.lightDirection = glm::vec4(light.direction, 0.0f);
    params.lightAxisX = glm::vec4(glm::normalize(light.axisX) * light.halfWidth, 0.0f);
    params.lightAxisY = glm::vec4(glm::normalize(light.axisY) * light.halfHeight, 0.0f);
    params.width = relight.width();
    params.height = relight.height();
    params.layer = layer;
    params.samplesPerAxis = std::max(settings.raySamplesPerAxis, 1u);
    params.lightSize = light.type == LightType::Directional ? std::tan(settings.sunAngularRadius)
                                                            : settings.pointLightRadius * focusRadius;
    params.normalOffset = settings.normalOffset * focusRadius;
    params.rayLength = 8.0f * focusRadius;
    const uint32_t gridSamples = params.samplesPerAxis * params.samplesPerAxis;
    VK_VALIDATE(firstSample <= gridSamples, "ShadowPass::runRayTraced: firstSample beyond the emitter grid");
    params.firstSample = firstSample;
    params.sampleCount = std::min(sampleCount, gridSamples - firstSample);
    VK_VALIDATE(params.firstSample + params.sampleCount > 0,
                "ShadowPass::runRayTraced: nothing traced or accumulated yet");
    VK_VALIDATE(settings.rayMinAlpha >= 1.0f / 255.0f && settings.rayMinAlpha < 1.0f
                    && settings.rayMinTransmittance >= 0.0f && settings.rayMinTransmittance < 1.0f
                    && settings.rayDownsample >= 1 && settings.rayDownsample <= 8,
                "ShadowPass::runRayTraced: rayMinAlpha must be in [1/255, 1), rayMinTransmittance in "
                "[0, 1), rayDownsample in [1, 8]");
    VK_VALIDATE(settings.rayMinAlpha == accelerationStructure.minAlpha(),
                "ShadowPass::runRayTraced: the acceleration structure was built for another rayMinAlpha");
    params.minAlpha = settings.rayMinAlpha;
    params.minTransmittance = settings.rayMinTransmittance;
    params.downsample = settings.rayDownsample;
    const uint32_t lowWidth = (params.width + params.downsample - 1) / params.downsample;
    const uint32_t lowHeight = (params.height + params.downsample - 1) / params.downsample;

    m_rayDescriptors.bindAccelerationStructure(m_raySet, 0, accelerationStructure.tlas());
    const auto bindView = [&](uint32_t index, const BufferView & v)
    {
        m_rayDescriptors.bindBuffer(m_raySet, index, v.buffer, v.offset, v.size,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    };
    bindView(1, scene.means);
    bindView(2, scene.scales);
    bindView(3, scene.rotations);
    bindView(4, scene.opacity);
    bindWhole(m_rayDescriptors, m_raySet, 5, relight.gNormalDepth());
    bindWhole(m_rayDescriptors, m_raySet, 6, relight.gMetalAmbientCoverage());
    bindWhole(m_rayDescriptors, m_raySet, 7, *m_rayParams);
    bindWhole(m_rayDescriptors, m_raySet, 8, relight.visibility());
    bindWhole(m_rayDescriptors, m_raySet, 9, *m_rayAccum);
    bindWhole(m_rayDescriptors, m_raySet, 10, *m_rayLowRes);
    if (params.downsample > 1)
    {
        bindWhole(m_upsampleDescriptors, m_upsampleSet, 0, relight.gNormalDepth());
        bindWhole(m_upsampleDescriptors, m_upsampleSet, 1, relight.gMetalAmbientCoverage());
        bindWhole(m_upsampleDescriptors, m_upsampleSet, 2, *m_rayLowRes);
        bindWhole(m_upsampleDescriptors, m_upsampleSet, 3, relight.visibility());
    }

    VK_CHECK(vkResetCommandPool(dev, m_commandPool, 0), "Failed to reset ShadowPass command pool");
    CommandBuffer cmd(dev, m_commandPool);
    cmd.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    VkCommandBuffer handle = cmd.getHandle();
    Device::recordGlobalBarrier(handle); // see Device: queue contract
    vkCmdUpdateBuffer(handle, m_rayParams->handle(), 0, sizeof(params), &params);
    Device::recordGlobalBarrier(handle); // params -> kernel
    cmd.dispatchCompute(m_rayPipeline.getHandle(), m_rayPipeline.getLayout(), m_raySet,
                        dispatchGroups(lowWidth, kTileSize), dispatchGroups(lowHeight, kTileSize), 1);
    if (params.downsample > 1)
    {
        Device::recordGlobalBarrier(handle); // low-res receivers -> upsample
        const UpsampleParams up{params.width, params.height, layer, params.downsample};
        cmd.pushConstants(m_upsamplePipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT, sizeof(up), &up);
        cmd.dispatchCompute(m_upsamplePipeline.getHandle(), m_upsamplePipeline.getLayout(), m_upsampleSet,
                            dispatchGroups(params.width, kTileSize), dispatchGroups(params.height, kTileSize), 1);
    }
    Device::recordGlobalBarrier(handle); // see Device: queue contract
    cmd.end();

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fenceInfo, nullptr, &fence), "Failed to create fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(m_device.submitQueue(), 1, &submitInfo, fence),
             "Failed to submit ShadowPass ray tracing");
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX),
             "Failed to wait for ShadowPass ray tracing");
    vkDestroyFence(dev, fence, nullptr);
}

CameraUniforms ShadowPass::lightCameraFor(const Light & light, uint32_t resolution,
                                          const glm::vec3 & focusCenter, float focusRadius,
                                          uint32_t gaussianCount, bool antialiased)
{
    // Local lights look from the emitter at the focus; a directional light
    // from a point well outside the focus sphere, against its travel. A
    // perspective camera either way -- the rasterizer is perspective-only,
    // and at 3 radii a directional light's frustum is close to parallel.
    glm::vec3 eye;
    if (light.type == LightType::Directional)
    {
        eye = focusCenter - glm::normalize(light.direction) * (3.0f * focusRadius);
    }
    else
    {
        eye = light.position;
    }
    glm::vec3 forward = focusCenter - eye;
    float distance = glm::length(forward);
    if (distance < 1e-6f)
    {
        forward = glm::vec3(0.0f, -1.0f, 0.0f);
        distance = 1e-6f;
    }
    forward /= distance;
    const glm::vec3 up = std::fabs(forward.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f)
                                                      : glm::vec3(1.0f, 0.0f, 0.0f);
    // The half-angle that just contains the focus sphere (60 deg when the
    // light is inside it -- such a light cannot see its whole scene anyway).
    const float halfAngle = distance > focusRadius * 1.0001f
                                ? std::asin(std::min(focusRadius / distance, 0.999f)) * 1.05f
                                : 1.0471976f;

    CameraUniforms c{};
    c.worldToCamera = glm::lookAt(eye, focusCenter, up);
    c.fx = c.fy = 0.5f * static_cast<float>(resolution) / std::tan(std::min(halfAngle, 1.3f));
    c.cx = c.cy = 0.5f * static_cast<float>(resolution - 1);
    c.imageWidth = c.imageHeight = resolution;
    c.tilesX = c.tilesY = dispatchGroups(resolution, kTileSize);
    c.gaussianCount = gaussianCount;
    c.shDegree = 0; // color is irrelevant; depth and opacity are not
    c.renderFlags = antialiased ? kRenderFlagAntialiased : 0u;
    c.cameraPositionWorld = glm::vec4(eye, 0.0f);
    return c;
}

void ShadowPass::runPCSS(const RelightPass & relight, const CameraUniforms & receiverCamera,
                         const CanonicalGaussianBufferViews & scene, bool antialiased,
                         const Light & light, uint32_t layer, const ShadowSettings & settings,
                         const glm::vec3 & focusCenter, float focusRadius)
{
    VK_VALIDATE(layer < kMaxLights, "ShadowPass::runPCSS: layer beyond kMaxLights");
    VK_VALIDATE(focusRadius > 0.0f, "ShadowPass::runPCSS: focus radius must be > 0");
    const uint32_t res = std::max(settings.mapResolution, kTileSize);

    // 1. The light's view of the splats.
    if (!m_lightForward)
    {
        m_lightForward = std::make_unique<ForwardPass>(m_device, res, res, m_shaderDir);
    }
    else if (res != m_mapResolution)
    {
        m_lightForward->resize(res, res);
    }
    if (res != m_mapResolution || !m_shadowMap)
    {
        m_shadowMap = std::make_unique<Buffer>(
            m_device, static_cast<VkDeviceSize>(res) * res * 2 * sizeof(float));
        m_mapResolution = res;
    }
    m_lightCamera = lightCameraFor(light, res, focusCenter, focusRadius, scene.gaussianCount,
                                   antialiased);
    m_lightForward->run(scene, m_lightCamera, ForwardStage::Rasterize, ForwardMode::Viewer);

    // 2 + 3. Shadow map, then PCSS into the visibility layer.
    ShadowParams params{};
    params.receiverCameraToWorld = glm::inverse(receiverCamera.worldToCamera);
    params.lightWorldToCamera = m_lightCamera.worldToCamera;
    params.receiverIntrinsics =
        glm::vec4(receiverCamera.fx, receiverCamera.fy, receiverCamera.cx, receiverCamera.cy);
    params.lightIntrinsics =
        glm::vec4(m_lightCamera.fx, m_lightCamera.fy, m_lightCamera.cx, m_lightCamera.cy);
    params.width = relight.width();
    params.height = relight.height();
    params.mapWidth = params.mapHeight = res;
    params.layer = layer;
    params.blockerSamplesPerAxis = settings.blockerSamplesPerAxis;
    params.filterSamplesPerAxis = settings.filterSamplesPerAxis;
    params.directional = light.type == LightType::Directional ? 1u : 0u;
    switch (light.type)
    {
    case LightType::Directional:
        params.lightSize = std::tan(settings.sunAngularRadius);
        break;
    case LightType::Point:
        params.lightSize = settings.pointLightRadius * focusRadius;
        break;
    case LightType::Rect:
        params.lightSize = std::max(light.halfWidth, light.halfHeight);
        break;
    }
    params.depthBias = settings.depthBias * focusRadius;
    params.normalOffset = settings.normalOffset * focusRadius;
    params.maxFilterTexels = settings.maxFilterTexels;

    bindWhole(m_mapDescriptors, m_mapSet, 0, m_lightForward->projected());
    bindWhole(m_mapDescriptors, m_mapSet, 1, m_lightForward->sortedValues());
    bindWhole(m_mapDescriptors, m_mapSet, 2, m_lightForward->tileRanges());
    bindWhole(m_mapDescriptors, m_mapSet, 3, *m_shadowMap);
    bindWhole(m_pcssDescriptors, m_pcssSet, 0, relight.gNormalDepth());
    bindWhole(m_pcssDescriptors, m_pcssSet, 1, relight.gMetalAmbientCoverage());
    bindWhole(m_pcssDescriptors, m_pcssSet, 2, *m_shadowMap);
    bindWhole(m_pcssDescriptors, m_pcssSet, 3, *m_params);
    bindWhole(m_pcssDescriptors, m_pcssSet, 4, relight.visibility());

    VkDevice dev = m_device.handle();
    VK_CHECK(vkResetCommandPool(dev, m_commandPool, 0), "Failed to reset ShadowPass command pool");
    CommandBuffer cmd(dev, m_commandPool);
    cmd.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    VkCommandBuffer handle = cmd.getHandle();
    Device::recordGlobalBarrier(handle); // see Device: queue contract

    vkCmdUpdateBuffer(handle, m_params->handle(), 0, sizeof(params), &params);
    cmd.pushConstants(m_mapPipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT,
                      sizeof(CameraUniforms), &m_lightCamera);
    cmd.dispatchCompute(m_mapPipeline.getHandle(), m_mapPipeline.getLayout(), m_mapSet,
                        m_lightCamera.tilesX, m_lightCamera.tilesY, 1);
    Device::recordGlobalBarrier(handle); // shadow map + params -> PCSS
    cmd.dispatchCompute(m_pcssPipeline.getHandle(), m_pcssPipeline.getLayout(), m_pcssSet,
                        dispatchGroups(params.width, kTileSize),
                        dispatchGroups(params.height, kTileSize), 1);

    Device::recordGlobalBarrier(handle); // see Device: queue contract
    cmd.end();

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fenceInfo, nullptr, &fence), "Failed to create fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(m_device.submitQueue(), 1, &submitInfo, fence),
             "Failed to submit ShadowPass");
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "Failed to wait for ShadowPass");
    vkDestroyFence(dev, fence, nullptr);
}

namespace
{

// Records `record` into one command buffer of `pool` and waits for it, bracketed by the queue
// barriers (see Device). Every ShadowPass submission is this shape.
void submitRecorded(Device & device, VkCommandPool pool,
                    const std::function<void(VkCommandBuffer)> & record, const char * what)
{
    VkDevice dev = device.handle();
    VK_CHECK(vkResetCommandPool(dev, pool, 0), "Failed to reset ShadowPass command pool");
    CommandBuffer cmd(dev, pool);
    cmd.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    VkCommandBuffer handle = cmd.getHandle();
    Device::recordGlobalBarrier(handle); // see Device: queue contract
    record(handle);
    Device::recordGlobalBarrier(handle);
    cmd.end();

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fenceInfo, nullptr, &fence), "Failed to create fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(device.submitQueue(), 1, &submitInfo, fence),
             std::string("Failed to submit ") + what);
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX),
             std::string("Failed to wait for ") + what);
    vkDestroyFence(dev, fence, nullptr);
}

VkDescriptorSetLayoutBinding computeBinding(uint32_t index, VkDescriptorType type)
{
    VkDescriptorSetLayoutBinding b{};
    b.binding = index;
    b.descriptorType = type;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return b;
}

// A sampled image in SHADER_READ_ONLY_OPTIMAL (DescriptorSet::bindImage always writes GENERAL).
void writeSampledImage(VkDevice device, VkDescriptorSet set, uint32_t binding, VkImageView view)
{
    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

// A Gaussian stream, or a stand-in when the frame has no splats (mesh-only frames).
BufferView streamOrStandIn(const BufferView & view, const Buffer & standIn, uint32_t stride)
{
    if (view.buffer != VK_NULL_HANDLE)
    {
        return view;
    }
    return BufferView{standIn.handle(), 0, standIn.size(), stride};
}

// shadow_splat's TraceLight packing (light_visibility.slangh): positionType, direction, axisX, axisY,
// sizeLength. The baked splat reads the first four; the others follow ShadowPass::runRayTraced.
struct SplatLightGpu
{
    glm::vec4 positionType;
    glm::vec4 direction;
    glm::vec4 axisX;
    glm::vec4 axisY;
    glm::vec4 sizeLength;
};
static_assert(sizeof(SplatLightGpu) == 80, "SplatLightGpu must match visibility_splat_mesh.slang");

// visibility_splat_mesh's SplatParams (16 B).
struct SplatParamsGpu
{
    uint32_t lightMask;
    uint32_t lightCount;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(SplatParamsGpu) == 16, "SplatParamsGpu must match visibility_splat_mesh.slang");

} // namespace

void ShadowPass::ensureMeshKernels()
{
    if (m_meshKernelsBuilt)
    {
        return;
    }
    VkDevice dev = m_device.handle();
    ShaderCompiler compiler(dev);
    const auto loadModule = [&](const char * name)
    {
        const std::vector<uint32_t> spirv = compiler.loadSPIRV(m_shaderDir + "/" + name + ".comp.spv");
        return compiler.createShaderModule(spirv);
    };

    m_dummy = std::make_unique<Buffer>(m_device, 256);

    // shadow_rt_mesh: 17 bindings of set 0 (mesh_shadow_common.slangh, shadow_rt_mesh.slang).
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(computeBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR));
        for (uint32_t i = 1; i <= 6; ++i)
        {
            bindings.push_back(computeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        }
        bindings.push_back(computeBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings.push_back(computeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        for (uint32_t i = 9; i <= 16; ++i)
        {
            bindings.push_back(computeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        }
        m_meshRayDescriptors = std::make_unique<DescriptorSet>(dev);
        m_meshRayLayout = m_meshRayDescriptors->createLayout(bindings);
        m_meshRayDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14},
                                             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}});
        m_meshRaySet = m_meshRayDescriptors->allocate(m_meshRayLayout);
        const VkShaderModule module = loadModule("shadow_rt_mesh");
        const VkPipelineLayout layout = m_meshRayPipeline.createPipelineLayout(
            dev, m_meshRayLayout, sizeof(mesh_shadow::MeshShadowLayerPush), VK_SHADER_STAGE_COMPUTE_BIT);
        m_meshRayPipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);
    }

    // shadow_upsample_mesh: gNormalDepth, gMetalAmbientCoverage, lowRes, visibility (RW), opaqueDC, B0.
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < 4; ++i)
        {
            bindings.push_back(computeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        }
        bindings.push_back(computeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings.push_back(computeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        m_meshUpsampleDescriptors = std::make_unique<DescriptorSet>(dev);
        m_meshUpsampleLayout = m_meshUpsampleDescriptors->createLayout(bindings);
        m_meshUpsampleDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
                                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}});
        m_meshUpsampleSet = m_meshUpsampleDescriptors->allocate(m_meshUpsampleLayout);
        const VkShaderModule module = loadModule("shadow_upsample_mesh");
        const VkPipelineLayout layout = m_meshUpsamplePipeline.createPipelineLayout(
            dev, m_meshUpsampleLayout, sizeof(mesh_shadow::MeshUpsamplePush), VK_SHADER_STAGE_COMPUTE_BIT);
        m_meshUpsamplePipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);
    }

    // shadow_map_mesh: splatMap (read), triangleDepth (sampled), mergedMap (RW).
    {
        m_mergeDescriptors = std::make_unique<DescriptorSet>(dev);
        m_mergeLayout = m_mergeDescriptors->createLayout({computeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                                                          computeBinding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
                                                          computeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
        m_mergeDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                           {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}});
        m_mergeSet = m_mergeDescriptors->allocate(m_mergeLayout);
        const VkShaderModule module = loadModule("shadow_map_mesh");
        const VkPipelineLayout layout = m_mergePipeline.createPipelineLayout(
            dev, m_mergeLayout, sizeof(mesh_shadow::MeshShadowMapPush), VK_SHADER_STAGE_COMPUTE_BIT);
        m_mergePipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);
    }

    // shadow_pcss_mesh: gNormalDepth, gMetalAmbientCoverage, merged map, params, visibility (RW),
    // opaqueDC, B0.
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < 5; ++i)
        {
            bindings.push_back(computeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        }
        bindings.push_back(computeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings.push_back(computeBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        m_meshPcssDescriptors = std::make_unique<DescriptorSet>(dev);
        m_meshPcssLayout = m_meshPcssDescriptors->createLayout(bindings);
        m_meshPcssDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}});
        m_meshPcssSet = m_meshPcssDescriptors->allocate(m_meshPcssLayout);
        const VkShaderModule module = loadModule("shadow_pcss_mesh");
        const VkPipelineLayout layout = m_meshPcssPipeline.createPipelineLayout(
            dev, m_meshPcssLayout, sizeof(mesh_shadow::MeshShadowLayerPush), VK_SHADER_STAGE_COMPUTE_BIT);
        m_meshPcssPipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);
    }

    // visibility_splat_mesh: the splat walk of visibility_splat, with opaqueDC and the MeshLayerParams
    // uniform (binding 9) added. Push: the receiver camera, as visibility_splat.
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < 8; ++i)
        {
            bindings.push_back(computeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        }
        bindings.push_back(computeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings.push_back(computeBinding(9, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
        m_meshBakedDescriptors = std::make_unique<DescriptorSet>(dev);
        m_meshBakedLayout = m_meshBakedDescriptors->createLayout(bindings);
        m_meshBakedDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                               {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}});
        m_meshBakedSet = m_meshBakedDescriptors->allocate(m_meshBakedLayout);
        const VkShaderModule module = loadModule("visibility_splat_mesh");
        const VkPipelineLayout layout = m_meshBakedPipeline.createPipelineLayout(
            dev, m_meshBakedLayout, sizeof(CameraUniforms), VK_SHADER_STAGE_COMPUTE_BIT);
        m_meshBakedPipeline.createComputePipeline(dev, module, layout);
        compiler.destroyShaderModule(module);
    }

    m_meshRayParams = std::make_unique<Buffer>(m_device, sizeof(mesh_shadow::RayShadowMeshParams));
    m_meshPcssParams = std::make_unique<Buffer>(m_device, sizeof(mesh_shadow::MeshShadowPcssParams));
    m_meshLayerParams = std::make_unique<Buffer>(m_device, sizeof(mesh_gpu::MeshLayerParams),
                                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                                                     | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    m_meshSplatParams = std::make_unique<Buffer>(m_device, sizeof(SplatParamsGpu));
    m_meshLights = std::make_unique<Buffer>(m_device, kMaxLights * sizeof(SplatLightGpu));
    m_meshKernelsBuilt = true;
}

void ShadowPass::ensureMeshTextures(MeshSet & meshSet)
{
    VkDevice dev = m_device.handle();
    const uint32_t count = meshSet.textureCount();
    const uint64_t generation = meshSet.geometryGeneration();
    if (m_meshRayTexHasPipeline && m_meshTexSet != VK_NULL_HANDLE && count == m_meshTexCount
        && generation == m_meshTexGeneration)
    {
        return;
    }
    // The textured pipeline and its set go together: the layout names the array size.
    m_meshRayTexPipeline.destroy(dev);
    if (m_meshRayTexPipelineLayout != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(dev, m_meshRayTexPipelineLayout, nullptr);
        m_meshRayTexPipelineLayout = VK_NULL_HANDLE;
    }
    m_meshRayTexHasPipeline = false;
    m_meshTexSet = VK_NULL_HANDLE;
    m_meshTexDescriptors.reset();

    // Set 1: one combined image sampler binding of `count` elements (the base textures, by slot).
    m_meshTexDescriptors = std::make_unique<DescriptorSet>(dev);
    VkDescriptorSetLayoutBinding arrayBinding = computeBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    arrayBinding.descriptorCount = count;
    m_meshTexLayout = m_meshTexDescriptors->createLayout({arrayBinding});
    m_meshTexDescriptors->createPool(1, {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count}});
    m_meshTexSet = m_meshTexDescriptors->allocate(m_meshTexLayout);

    std::vector<VkDescriptorImageInfo> infos(count);
    for (uint32_t slot = 0; slot < count; ++slot)
    {
        infos[slot].sampler = meshSet.textureSampler(slot);
        infos[slot].imageView = meshSet.textureView(slot);
        infos[slot].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = m_meshTexSet;
    write.dstBinding = 0;
    write.descriptorCount = count;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = infos.data();
    vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);

    // shadow_rt_mesh_tex: set 0 and set 1 (the array), the push constant of the layer. Its own
    // layout, since Pipeline::createPipelineLayout takes one set layout.
    const VkDescriptorSetLayout setLayouts[2] = {m_meshRayLayout, m_meshTexLayout};
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size = sizeof(mesh_shadow::MeshShadowLayerPush);
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 2;
    layoutInfo.pSetLayouts = setLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &range;
    VK_CHECK(vkCreatePipelineLayout(dev, &layoutInfo, nullptr, &m_meshRayTexPipelineLayout),
             "Failed to create the textured shadow_rt_mesh pipeline layout");

    ShaderCompiler compiler(dev);
    const std::vector<uint32_t> spirv = compiler.loadSPIRV(m_shaderDir + "/shadow_rt_mesh_tex.comp.spv");
    const VkShaderModule module = compiler.createShaderModule(spirv);
    m_meshRayTexPipeline.createComputePipeline(dev, module, m_meshRayTexPipelineLayout);
    compiler.destroyShaderModule(module);

    m_meshTexCount = count;
    m_meshTexGeneration = generation;
    m_meshRayTexHasPipeline = true;
}

void ShadowPass::ensureMeshAccumulators(const RelightPass & relight, uint32_t firstSample)
{
    // Sized for full resolution, which covers any downsampled grid, as runRayTraced.
    const VkDeviceSize layerBytes =
        static_cast<VkDeviceSize>(kMaxLights) * relight.width() * relight.height() * sizeof(float);
    for (uint32_t layer = 0; layer < 2; ++layer)
    {
        if (!m_meshAccum[layer] || m_meshAccum[layer]->size() != layerBytes)
        {
            VK_VALIDATE(firstSample == 0, "ShadowPass::runRayTracedMesh: the image size changed mid-accumulation");
            m_meshAccum[layer] = std::make_unique<Buffer>(m_device, layerBytes);
        }
    }
    if (!m_meshLowRes || m_meshLowRes->size() != layerBytes)
    {
        m_meshLowRes = std::make_unique<Buffer>(m_device, layerBytes);
    }
}

void ShadowPass::ensureLightMaps(uint32_t resolution)
{
    const VkDeviceSize mapBytes = static_cast<VkDeviceSize>(resolution) * resolution * 2 * sizeof(float);
    if (resolution != m_mapResolution || !m_shadowMap)
    {
        m_shadowMap = std::make_unique<Buffer>(m_device, mapBytes);
        m_mapResolution = resolution;
    }
    if (!m_mergedMap || m_mergedMap->size() != mapBytes)
    {
        m_mergedMap = std::make_unique<Buffer>(m_device, mapBytes);
    }
    if (!m_emptySplatMap || m_emptySplatResolution != resolution)
    {
        // A splat map with no splat crossing T = 0.5: (1e30, 1) per texel, as shadow_map writes.
        std::vector<float> texels(static_cast<size_t>(resolution) * resolution * 2);
        for (size_t i = 0; i < texels.size(); i += 2)
        {
            texels[i] = 1e30f;
            texels[i + 1] = 1.0f;
        }
        m_emptySplatMap = std::make_unique<Buffer>(m_device, mapBytes);
        m_emptySplatMap->upload(texels.data(), static_cast<size_t>(mapBytes));
        m_emptySplatResolution = resolution;
    }
}

bool ShadowPass::runRayTracedMesh(const RelightPass & relight, const CameraUniforms & receiverCamera,
                                  const CanonicalGaussianBufferViews & scene, const MeshShadowFrame & mesh,
                                  const Light & light, uint32_t lightLayer, uint32_t receiverLayer,
                                  const ShadowSettings & settings, float focusRadius, uint32_t firstSample,
                                  uint32_t sampleCount)
{
    VK_VALIDATE(m_device.features().rayQuery,
                "ShadowPass::runRayTracedMesh: ray-traced shadows need ray query "
                "(DeviceFeatures::rayQuery); this device has none enabled -- use ShadowMode::PCSS");
    VK_VALIDATE(lightLayer < kMaxLights, "ShadowPass::runRayTracedMesh: layer beyond kMaxLights");
    VK_VALIDATE(receiverLayer < 2, "ShadowPass::runRayTracedMesh: the receiver layer is 0 (A) or 1 (B)");
    VK_VALIDATE(focusRadius > 0.0f, "ShadowPass::runRayTracedMesh: focus radius must be > 0");
    VK_VALIDATE(mesh.meshSet != nullptr && mesh.layer != nullptr,
                "ShadowPass::runRayTracedMesh: the triangle layer is missing");
    VK_VALIDATE(receiverLayer == 0 || relight.hasLayerBVisibility(),
                "ShadowPass::runRayTracedMesh: layer B's visibility is missing (setLayerBVisibility)");
    if (mesh.scene == nullptr || !mesh.scene->hasTlas())
    {
        return false; // nothing to trace: the visibility stays one
    }
    VkDevice dev = m_device.handle();
    ensureMeshKernels();
    const bool textured = m_device.features().sampledImageNonUniformIndexing
                          && mesh.meshSet->textureCount() > 0;
    if (textured)
    {
        ensureMeshTextures(*mesh.meshSet);
    }
    ensureMeshAccumulators(relight, firstSample);

    mesh_shadow::RayShadowMeshParams params{};
    params.receiverCameraToWorld = glm::inverse(receiverCamera.worldToCamera);
    params.receiverIntrinsics =
        glm::vec4(receiverCamera.fx, receiverCamera.fy, receiverCamera.cx, receiverCamera.cy);
    params.lightPositionType =
        glm::vec4(light.position, static_cast<float>(static_cast<uint32_t>(light.type)));
    params.lightDirection = glm::vec4(light.direction, 0.0f);
    params.lightAxisX = glm::vec4(glm::normalize(light.axisX) * light.halfWidth, 0.0f);
    params.lightAxisY = glm::vec4(glm::normalize(light.axisY) * light.halfHeight, 0.0f);
    params.width = relight.width();
    params.height = relight.height();
    params.lightLayer = lightLayer;
    params.samplesPerAxis = std::max(settings.raySamplesPerAxis, 1u);
    params.lightSize = light.type == LightType::Directional ? std::tan(settings.sunAngularRadius)
                                                            : settings.pointLightRadius * focusRadius;
    params.normalOffset = settings.normalOffset * focusRadius;
    params.rayLength = 8.0f * focusRadius;
    const uint32_t gridSamples = params.samplesPerAxis * params.samplesPerAxis;
    VK_VALIDATE(firstSample <= gridSamples,
                "ShadowPass::runRayTracedMesh: firstSample beyond the emitter grid");
    params.firstSample = firstSample;
    params.sampleCount = std::min(sampleCount, gridSamples - firstSample);
    VK_VALIDATE(params.firstSample + params.sampleCount > 0,
                "ShadowPass::runRayTracedMesh: nothing traced or accumulated yet");
    VK_VALIDATE(settings.rayMinAlpha >= 1.0f / 255.0f && settings.rayMinAlpha < 1.0f
                    && settings.rayMinTransmittance >= 0.0f && settings.rayMinTransmittance < 1.0f
                    && settings.rayDownsample >= 1 && settings.rayDownsample <= 8,
                "ShadowPass::runRayTracedMesh: rayMinAlpha must be in [1/255, 1), rayMinTransmittance in "
                "[0, 1), rayDownsample in [1, 8]");
    params.minAlpha = settings.rayMinAlpha;
    params.minTransmittance = settings.rayMinTransmittance;
    params.downsample = settings.rayDownsample;
    params.meshShadowBias = mesh.meshShadowBias;
    const uint32_t lowWidth = (params.width + params.downsample - 1) / params.downsample;
    const uint32_t lowHeight = (params.height + params.downsample - 1) / params.downsample;

    // Set 0. The buffers are bound per call: the MeshSet and the scene TLAS can move between frames.
    const MeshSet & meshSet = *mesh.meshSet;
    m_meshRayDescriptors->bindAccelerationStructure(m_meshRaySet, 0, mesh.scene->tlas());
    const BufferView means = streamOrStandIn(scene.means, *m_dummy, kMeansStride);
    const BufferView scales = streamOrStandIn(scene.scales, *m_dummy, kScalesStride);
    const BufferView rotations = streamOrStandIn(scene.rotations, *m_dummy, kRotationsStride);
    const BufferView opacity = streamOrStandIn(scene.opacity, *m_dummy, kOpacityStride);
    const auto bindView = [&](uint32_t index, const BufferView & v)
    {
        m_meshRayDescriptors->bindBuffer(m_meshRaySet, index, v.buffer, v.offset, v.size,
                                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    };
    bindView(1, means);
    bindView(2, scales);
    bindView(3, rotations);
    bindView(4, opacity);
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 5, relight.gNormalDepth());
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 6, relight.gMetalAmbientCoverage());
    m_meshRayDescriptors->bindImage(m_meshRaySet, 7, mesh.layer->opaque(), VK_NULL_HANDLE,
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    m_meshRayDescriptors->bindImage(m_meshRaySet, 8, mesh.layer->layerB0(), VK_NULL_HANDLE,
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 9, *m_meshRayParams);
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 10,
              receiverLayer == 0 ? relight.visibility() : relight.layerBVisibility());
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 11, *m_meshAccum[receiverLayer]);
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 12, *m_meshLowRes);
    bindWhole(*m_meshRayDescriptors, m_meshRaySet, 13, mesh.scene->records());
    const BufferView indices = meshSet.indexView();
    const BufferView vertices = meshSet.vertexView();
    const BufferView materials = meshSet.materialView();
    bindView(14, indices);
    bindView(15, vertices);
    bindView(16, materials);
    if (params.downsample > 1)
    {
        bindWhole(*m_meshUpsampleDescriptors, m_meshUpsampleSet, 0, relight.gNormalDepth());
        bindWhole(*m_meshUpsampleDescriptors, m_meshUpsampleSet, 1, relight.gMetalAmbientCoverage());
        bindWhole(*m_meshUpsampleDescriptors, m_meshUpsampleSet, 2, *m_meshLowRes);
        bindWhole(*m_meshUpsampleDescriptors, m_meshUpsampleSet, 3,
                  receiverLayer == 0 ? relight.visibility() : relight.layerBVisibility());
        m_meshUpsampleDescriptors->bindImage(m_meshUpsampleSet, 4, mesh.layer->opaque(), VK_NULL_HANDLE,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        m_meshUpsampleDescriptors->bindImage(m_meshUpsampleSet, 5, mesh.layer->layerB0(), VK_NULL_HANDLE,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    }

    const VkPipeline pipeline = textured ? m_meshRayTexPipeline.getHandle() : m_meshRayPipeline.getHandle();
    const VkPipelineLayout layout =
        textured ? m_meshRayTexPipelineLayout : m_meshRayPipeline.getLayout();
    VkDescriptorSet sets[2] = {m_meshRaySet, m_meshTexSet};
    const uint32_t setCount = textured ? 2u : 1u;
    const mesh_shadow::MeshShadowLayerPush push{receiverLayer};
    const mesh_shadow::MeshUpsamplePush up{params.width, params.height, lightLayer, params.downsample,
                                           receiverLayer};
    const VkPipeline upPipeline = m_meshUpsamplePipeline.getHandle();
    const VkPipelineLayout upLayout = m_meshUpsamplePipeline.getLayout();
    VkDescriptorSet upSet = m_meshUpsampleSet;

    submitRecorded(
        m_device,
        m_commandPool,
        [&](VkCommandBuffer cmd)
        {
            vkCmdUpdateBuffer(cmd, m_meshRayParams->handle(), 0, sizeof(params), &params);
            Device::recordGlobalBarrier(cmd); // params -> kernel
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, setCount, sets, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, dispatchGroups(lowWidth, kTileSize), dispatchGroups(lowHeight, kTileSize), 1);
            if (params.downsample > 1)
            {
                Device::recordGlobalBarrier(cmd); // low-res receivers -> upsample
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upPipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upLayout, 0, 1, &upSet, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, upLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(up), &up);
                vkCmdDispatch(cmd, dispatchGroups(params.width, kTileSize),
                              dispatchGroups(params.height, kTileSize), 1);
            }
        },
        "ShadowPass ray tracing (triangles)");
    return textured;
}

void ShadowPass::runPCSSMesh(const RelightPass & relight, const CameraUniforms & receiverCamera,
                             const CanonicalGaussianBufferViews & scene, bool antialiased, const Light & light,
                             uint32_t lightLayer, const ShadowSettings & settings,
                             const glm::vec3 & focusCenter, float focusRadius, const MeshShadowFrame & mesh)
{
    VK_VALIDATE(lightLayer < kMaxLights, "ShadowPass::runPCSSMesh: layer beyond kMaxLights");
    VK_VALIDATE(focusRadius > 0.0f, "ShadowPass::runPCSSMesh: focus radius must be > 0");
    VK_VALIDATE(mesh.meshSet != nullptr && mesh.meshPass != nullptr && mesh.layer != nullptr,
                "ShadowPass::runPCSSMesh: the triangle layer is missing");
    VK_VALIDATE(relight.hasLayerBVisibility(),
                "ShadowPass::runPCSSMesh: layer B's visibility is missing (setLayerBVisibility)");
    ensureMeshKernels();
    VkDevice dev = m_device.handle();
    const uint32_t res = std::max(settings.mapResolution, kTileSize);
    const bool splats = scene.gaussianCount > 0;

    // The light camera and the splat map, as runPCSS. Without splats the map is empty.
    if (!m_lightForward)
    {
        if (splats)
        {
            m_lightForward = std::make_unique<ForwardPass>(m_device, res, res, m_shaderDir);
        }
    }
    else if (res != m_mapResolution)
    {
        m_lightForward->resize(res, res);
    }
    ensureLightMaps(res);
    m_lightCamera = lightCameraFor(light, res, focusCenter, focusRadius, scene.gaussianCount, antialiased);

    if (splats)
    {
        m_lightForward->run(scene, m_lightCamera, ForwardStage::Rasterize, ForwardMode::Viewer);
        bindWhole(m_mapDescriptors, m_mapSet, 0, m_lightForward->projected());
        bindWhole(m_mapDescriptors, m_mapSet, 1, m_lightForward->sortedValues());
        bindWhole(m_mapDescriptors, m_mapSet, 2, m_lightForward->tileRanges());
        bindWhole(m_mapDescriptors, m_mapSet, 3, *m_shadowMap);
        submitRecorded(
            m_device,
            m_commandPool,
            [&](VkCommandBuffer cmd)
            {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_mapPipeline.getHandle());
                VkDescriptorSet set = m_mapSet;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_mapPipeline.getLayout(), 0, 1,
                                        &set, 0, nullptr);
                vkCmdPushConstants(cmd, m_mapPipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(CameraUniforms), &m_lightCamera);
                vkCmdDispatch(cmd, m_lightCamera.tilesX, m_lightCamera.tilesY, 1);
            },
            "ShadowPass splat map");
    }
    else
    {
        submitRecorded(
            m_device,
            m_commandPool,
            [&](VkCommandBuffer cmd)
            {
                const VkBufferCopy region{0, 0, m_shadowMap->size()};
                vkCmdCopyBuffer(cmd, m_emptySplatMap->handle(), m_shadowMap->handle(), 1, &region);
            },
            "ShadowPass empty splat map");
    }

    // The opaque and MASK triangles, from the light (the private light-view depth; BLEND never casts).
    mesh_gpu::MeshFrameParams lightFrame{};
    lightFrame.worldToCamera = m_lightCamera.worldToCamera;
    lightFrame.fx = m_lightCamera.fx;
    lightFrame.fy = m_lightCamera.fy;
    lightFrame.cx = m_lightCamera.cx;
    lightFrame.cy = m_lightCamera.cy;
    lightFrame.width = res;
    lightFrame.height = res;
    lightFrame.nearDepth = mesh.nearDepth;
    mesh.meshPass->renderShadowDepth(
        lightFrame, std::span<const MeshMaterialHost>(mesh.materials, mesh.materialCount),
        std::span<const uint32_t>(mesh.instanceFlags, mesh.instanceCount));

    // shadow_map_mesh: min depth of the splats and the triangles, T = 0 where a triangle covers.
    m_mergeDescriptors->bindBuffer(m_mergeSet, 0, m_shadowMap->handle(), 0, m_shadowMap->size(),
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    writeSampledImage(dev, m_mergeSet, 1, mesh.meshPass->lightDepthView());
    bindWhole(*m_mergeDescriptors, m_mergeSet, 2, *m_mergedMap);
    const mesh_shadow::MeshShadowMapPush mapPush{res, res, mesh.nearDepth, 0u};
    submitRecorded(
        m_device,
        m_commandPool,
        [&](VkCommandBuffer cmd)
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_mergePipeline.getHandle());
            VkDescriptorSet set = m_mergeSet;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_mergePipeline.getLayout(), 0, 1, &set,
                                    0, nullptr);
            vkCmdPushConstants(cmd, m_mergePipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(mapPush), &mapPush);
            vkCmdDispatch(cmd, dispatchGroups(res, kTileSize), dispatchGroups(res, kTileSize), 1);
        },
        "ShadowPass map merge");

    // shadow_pcss_mesh for both receiver layers. Each has its own params (the layer field) and its
    // own visibility buffer, so each is its own submission.
    mesh_shadow::MeshShadowPcssParams params{};
    params.receiverCameraToWorld = glm::inverse(receiverCamera.worldToCamera);
    params.lightWorldToCamera = m_lightCamera.worldToCamera;
    params.receiverIntrinsics =
        glm::vec4(receiverCamera.fx, receiverCamera.fy, receiverCamera.cx, receiverCamera.cy);
    params.lightIntrinsics =
        glm::vec4(m_lightCamera.fx, m_lightCamera.fy, m_lightCamera.cx, m_lightCamera.cy);
    params.width = relight.width();
    params.height = relight.height();
    params.mapWidth = params.mapHeight = res;
    params.lightLayer = lightLayer;
    params.blockerSamplesPerAxis = settings.blockerSamplesPerAxis;
    params.filterSamplesPerAxis = settings.filterSamplesPerAxis;
    params.directional = light.type == LightType::Directional ? 1u : 0u;
    switch (light.type)
    {
    case LightType::Directional:
        params.lightSize = std::tan(settings.sunAngularRadius);
        break;
    case LightType::Point:
        params.lightSize = settings.pointLightRadius * focusRadius;
        break;
    case LightType::Rect:
        params.lightSize = std::max(light.halfWidth, light.halfHeight);
        break;
    }
    params.depthBias = settings.depthBias * focusRadius;
    params.normalOffset = settings.normalOffset * focusRadius;
    params.maxFilterTexels = settings.maxFilterTexels;
    params.meshShadowBias = mesh.meshShadowBias;

    bindWhole(*m_meshPcssDescriptors, m_meshPcssSet, 0, relight.gNormalDepth());
    bindWhole(*m_meshPcssDescriptors, m_meshPcssSet, 1, relight.gMetalAmbientCoverage());
    bindWhole(*m_meshPcssDescriptors, m_meshPcssSet, 2, *m_mergedMap);
    bindWhole(*m_meshPcssDescriptors, m_meshPcssSet, 3, *m_meshPcssParams);
    m_meshPcssDescriptors->bindImage(m_meshPcssSet, 5, mesh.layer->opaque(), VK_NULL_HANDLE,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    m_meshPcssDescriptors->bindImage(m_meshPcssSet, 6, mesh.layer->layerB0(), VK_NULL_HANDLE,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    for (uint32_t receiver = 0; receiver < 2; ++receiver)
    {
        bindWhole(*m_meshPcssDescriptors, m_meshPcssSet, 4,
                  receiver == 0 ? relight.visibility() : relight.layerBVisibility());
        const mesh_shadow::MeshShadowLayerPush push{receiver};
        submitRecorded(
            m_device,
            m_commandPool,
            [&](VkCommandBuffer cmd)
            {
                vkCmdUpdateBuffer(cmd, m_meshPcssParams->handle(), 0, sizeof(params), &params);
                Device::recordGlobalBarrier(cmd); // params -> kernel
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_meshPcssPipeline.getHandle());
                VkDescriptorSet set = m_meshPcssSet;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_meshPcssPipeline.getLayout(), 0,
                                        1, &set, 0, nullptr);
                vkCmdPushConstants(cmd, m_meshPcssPipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(push), &push);
                vkCmdDispatch(cmd, dispatchGroups(params.width, kTileSize),
                              dispatchGroups(params.height, kTileSize), 1);
            },
            "ShadowPass PCSS (triangles)");
    }
}

void ShadowPass::runBakedMesh(const ForwardPass & forward, const CameraUniforms & camera, RelightPass & relight,
                              const CanonicalGaussianBufferViews & scene, const BufferView & visibilitySH,
                              const std::vector<Light> & lights, const MeshShadowFrame & mesh)
{
    VK_VALIDATE(visibilitySH.valid(),
                "ShadowPass::runBakedMesh: the scene has no visibility stream -- bake one "
                "(Renderer::bakeVisibility) or load/borrow one");
    VK_VALIDATE(lights.size() <= kMaxLights, "ShadowPass::runBakedMesh: too many lights");
    VK_VALIDATE(mesh.layer != nullptr, "ShadowPass::runBakedMesh: the triangle layer is missing");
    ensureMeshKernels();

    SplatLightGpu lightsGpu[kMaxLights]{};
    SplatParamsGpu splatParams{};
    splatParams.lightCount = static_cast<uint32_t>(lights.size());
    for (uint32_t i = 0; i < lights.size(); ++i)
    {
        const Light & light = lights[i];
        // Position, direction and the emitter size: only the first four are read for the baked splat.
        lightsGpu[i].positionType = glm::vec4(light.position, static_cast<float>(static_cast<uint32_t>(light.type)));
        lightsGpu[i].direction = glm::vec4(light.direction, 0.0f);
        lightsGpu[i].axisX = glm::vec4(glm::normalize(light.axisX) * light.halfWidth, 0.0f);
        lightsGpu[i].axisY = glm::vec4(glm::normalize(light.axisY) * light.halfHeight, 0.0f);
        lightsGpu[i].sizeLength = glm::vec4(0.0f, 0.0f, 0.0f, 0.0f);
        splatParams.lightMask |= light.castsShadows != 0 ? (1u << i) : 0u;
    }
    // The front rule's bias and the sort-mode keys of the triangle layer (MeshLayerParams).
    mesh_gpu::MeshLayerParams layerParams{};
    layerParams.flags = mesh.layer->hasFragments() ? mesh_gpu::kMeshLayerHasFragments : 0u;
    layerParams.occlusionDepthBias = mesh.occlusionDepthBias;
    layerParams.reserved = 0u;
    layerParams.keysMonotone = mesh.layer->keysMonotone() ? 1u : 0u;

    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 0, forward.projected());
    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 1, forward.sortedValues());
    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 2, forward.tileRanges());
    const BufferView means = streamOrStandIn(scene.means, *m_dummy, kMeansStride);
    m_meshBakedDescriptors->bindBuffer(m_meshBakedSet, 3, means.buffer, means.offset, means.size,
                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    m_meshBakedDescriptors->bindBuffer(m_meshBakedSet, 4, visibilitySH.buffer, visibilitySH.offset,
                                       visibilitySH.size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 5, *m_meshLights);
    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 6, *m_meshSplatParams);
    bindWhole(*m_meshBakedDescriptors, m_meshBakedSet, 7, relight.visibility());
    m_meshBakedDescriptors->bindImage(m_meshBakedSet, 8, mesh.layer->opaque(), VK_NULL_HANDLE,
                                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    // MeshLayerParams is a uniform block (visibility_splat_mesh's ConstantBuffer), not a storage buffer.
    m_meshBakedDescriptors->bindBuffer(m_meshBakedSet, 9, m_meshLayerParams->handle(), 0,
                                       m_meshLayerParams->size(), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);

    submitRecorded(
        m_device,
        m_commandPool,
        [&](VkCommandBuffer cmd)
        {
            vkCmdUpdateBuffer(cmd, m_meshLights->handle(), 0, sizeof(lightsGpu), lightsGpu);
            vkCmdUpdateBuffer(cmd, m_meshSplatParams->handle(), 0, sizeof(splatParams), &splatParams);
            vkCmdUpdateBuffer(cmd, m_meshLayerParams->handle(), 0, sizeof(layerParams), &layerParams);
            Device::recordGlobalBarrier(cmd); // params -> kernel
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_meshBakedPipeline.getHandle());
            VkDescriptorSet set = m_meshBakedSet;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_meshBakedPipeline.getLayout(), 0, 1,
                                    &set, 0, nullptr);
            vkCmdPushConstants(cmd, m_meshBakedPipeline.getLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(CameraUniforms), &camera);
            vkCmdDispatch(cmd, camera.tilesX, camera.tilesY, 1);
        },
        "ShadowPass baked visibility (triangles)");

    // Layer B: triangles receive a constant one under BakedSH (plan 3.3).
    relight.clearVisibilityB();
}

} // namespace sabercat
