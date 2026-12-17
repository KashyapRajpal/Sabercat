// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sabercat/buffer_view.h"
#include "sabercat/descriptor_set.h"
#include "sabercat/lighting.h"
#include "sabercat/pipeline.h"

namespace sabercat
{

class Device;
class Buffer;
class Image;
class ForwardPass;
struct CameraUniforms;
class MeshLayerInputs; // the triangle layer of a lit mesh frame (internal, src/renderer)

// Relighting over a completed forward run.
//
//   runGBuffer  -- relight_prepare (per-Gaussian Surfels: relightable streams
//                  or derived defaults) then gbuffer_rasterize over
//                  ForwardPass's tile-sorted lists (no second sort).
//   [a shadow source fills visibility() -- or it stays all ones]
//   runLighting -- deferred_lighting: G-buffer + lights + environment ->
//                  lit buffer and image.
//
// Each run is one synchronous submission on Device::submitQueue(), bracketed
// by Device::recordGlobalBarrier (see docs/library.md, synchronization), so
// every buffer below may be read on that queue as soon as the call returns.
// All per-pixel buffers are row-major width*height (visibility: one such
// layer per light, kMaxLights layers).
class RelightPass
{
  public:
    RelightPass(Device & device, uint32_t width, uint32_t height, const std::string & shaderDir);
    ~RelightPass();

    RelightPass(const RelightPass &) = delete;
    RelightPass & operator=(const RelightPass &) = delete;

    // Reallocates every per-pixel buffer and the lit image.
    void resize(uint32_t width, uint32_t height);

    // Splats the G-buffer of `forward`'s last completed run (either mode).
    // `relight` streams are each optional (invalid => derived default).
    void runGBuffer(const ForwardPass & forward, const RelightBufferViews & relight);

    // Shades the G-buffer. `resetVisibility` fills every visibility layer
    // with 1 first (no shadows); pass false when a shadow source wrote it.
    void runLighting(const ForwardPass & forward, const std::vector<Light> & lights,
                     const EnvironmentLight & environment, const LightingSettings & settings,
                     bool resetVisibility);

    // Fills every visibility layer with 1 (no shadows). A shadow source that
    // writes only the layers of shadow-casting lights calls this first, so
    // the other layers never hold a previous frame's values.
    void clearVisibility();

    // Lit frames with a triangle layer (plan 3.3). runGBufferMesh replaces runGBuffer: the splat
    // walk with the triangle layer (gbuffer_rasterize_mesh), which also writes the fourth emission
    // plane. With `forward` null the frame had no splat chain (a mesh-only frame without
    // transparent fragments): the layer A planes are cleared, and the layer is the triangle layer
    // alone. runLightingMesh replaces runLighting: the two-layer composite (deferred_lighting_mesh).
    // `camera` is the frame's camera, the one the splat walk and the lighting use. Both take the
    // MeshLayerInputs of the frame (plan 3.3, 3.11.4).
    void runGBufferMesh(const ForwardPass * forward, const RelightBufferViews & relight,
                        const MeshLayerInputs & layer);
    void runLightingMesh(const CameraUniforms & camera, const std::vector<Light> & lights,
                         const EnvironmentLight & environment, const LightingSettings & settings,
                         bool resetVisibility, const MeshLayerInputs & layer);
    // Allocates (needed) or frees layer B's visibility (kMaxLights x width x height floats), used
    // when meshes and a shadow mode are both active (plan 3.3). Without it the layer B visibility
    // is the layer A buffer, which is 1 under ShadowMode::None.
    void setLayerBVisibility(bool needed);
    // Layer B's visibility, valid only when setLayerBVisibility(true) was called since the last resize.
    bool hasLayerBVisibility() const
    {
        return m_visibilityB != nullptr;
    }
    const Buffer & layerBVisibility() const
    {
        return *m_visibilityB;
    }
    // Layer B's visibility is written by its own shadow source, so the lighting pass does not copy
    // layer A into it. These are the explicit forms: copyVisibilityToB() mirrors layer A (External,
    // which shares one buffer for both layers); clearVisibilityB() sets it to one (BakedSH, where
    // triangles receive a constant 1). saveVisibilityB()/restoreVisibilityB() hold it across the
    // frame cache, beside the layer A save. All are no-ops without layer B.
    void copyVisibilityToB();
    void clearVisibilityB();
    void saveVisibilityB();
    void restoreVisibilityB();

    // For present(): GENERAL -> TRANSFER_SRC_OPTIMAL on the lit image.
    void prepareLitForRead(VkCommandBuffer cmd);

    const Buffer & surfels() const
    {
        return *m_surfels;
    }
    const Buffer & gNormalDepth() const
    {
        return *m_gNormalDepth;
    }
    const Buffer & gBaseRoughness() const
    {
        return *m_gBaseRoughness;
    }
    const Buffer & gMetalAmbientCoverage() const
    {
        return *m_gMetalAmbientCoverage;
    }
    // Layer A's fourth plane (lit mesh frames; zeroed by every lit frame). Verification reads it.
    const Buffer & gEmission() const
    {
        return *m_gEmission;
    }
    // kMaxLights layers of width*height floats: the light visibility the
    // lighting pass multiplies direct lights by.
    const Buffer & visibility() const
    {
        return *m_visibility;
    }
    const Buffer & litBuffer() const
    {
        return *m_litBuffer;
    }
    const Image & litImage() const
    {
        return *m_litImage;
    }
    uint32_t width() const
    {
        return m_width;
    }
    uint32_t height() const
    {
        return m_height;
    }

  private:
    // The destructor's body, also run by the constructor when it throws
    // part-way (a throwing constructor never reaches the destructor).
    void release();
    void createPipelines(const std::string & shaderDir);
    void allocatePixelBuffers();
    void submitAndWait(VkCommandBuffer cmd, const char * what);
    // The lit kernels are built on the first lit mesh frame, so a shader directory without them
    // still serves every other frame.
    void ensureMeshPipelines();
    // The shared bodies of the legacy and the mesh variants. `layer` null selects the legacy
    // kernel (gbuffer_rasterize, deferred_lighting), non-null the mesh kernel with that layer.
    void dispatchGBuffer(const ForwardPass & forward, const RelightBufferViews & relight,
                         const MeshLayerInputs * layer);
    void dispatchLighting(const CameraUniforms & camera, const std::vector<Light> & lights,
                          const EnvironmentLight & environment, const LightingSettings & settings,
                          bool resetVisibility, const MeshLayerInputs * layer);

    Device & m_device;
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_surfelCapacity = 0; // grow-only, in Gaussians
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    std::string m_shaderDir;       // where the lit mesh kernels are loaded from

    std::unique_ptr<Buffer> m_dummy; // bound for absent optional streams
    std::unique_ptr<Buffer> m_surfels;
    std::unique_ptr<Buffer> m_gNormalDepth;
    std::unique_ptr<Buffer> m_gBaseRoughness;
    std::unique_ptr<Buffer> m_gMetalAmbientCoverage;
    std::unique_ptr<Buffer> m_visibility;
    std::unique_ptr<Buffer> m_litBuffer;
    std::unique_ptr<Buffer> m_lights;
    std::unique_ptr<Buffer> m_params;
    std::unique_ptr<Image> m_litImage;
    // Lit mesh frames: layer A's fourth plane (emission), layer B's visibility (when needed) and
    // the splat walk's MeshLayerParams (16 B).
    std::unique_ptr<Buffer> m_gEmission;
    std::unique_ptr<Buffer> m_visibilityB;
    std::unique_ptr<Buffer> m_visibilityBCache; // saveVisibilityB(), same size as m_visibilityB
    std::unique_ptr<Buffer> m_meshLayerParams;

    DescriptorSet m_prepareDescriptors;
    VkDescriptorSetLayout m_prepareLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_prepareSet = VK_NULL_HANDLE;
    Pipeline m_preparePipeline;

    DescriptorSet m_gbufferDescriptors;
    VkDescriptorSetLayout m_gbufferLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_gbufferSet = VK_NULL_HANDLE;
    Pipeline m_gbufferPipeline;

    DescriptorSet m_lightingDescriptors;
    VkDescriptorSetLayout m_lightingLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_lightingSet = VK_NULL_HANDLE;
    Pipeline m_lightingPipeline;

    bool m_meshPipelinesBuilt = false;
    DescriptorSet m_gbufferMeshDescriptors;
    VkDescriptorSetLayout m_gbufferMeshLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_gbufferMeshSet = VK_NULL_HANDLE;
    Pipeline m_gbufferMeshPipeline;

    DescriptorSet m_lightingMeshDescriptors;
    VkDescriptorSetLayout m_lightingMeshLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_lightingMeshSet = VK_NULL_HANDLE;
    Pipeline m_lightingMeshPipeline;
};

} // namespace sabercat
