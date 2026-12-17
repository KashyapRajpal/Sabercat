// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <string>

#include "sabercat/buffer_view.h"
#include "sabercat/camera.h"
#include "sabercat/descriptor_set.h"
#include "sabercat/lighting.h"
#include "sabercat/pipeline.h"

namespace sabercat
{

class Device;
class Buffer;
class ForwardPass;
class RelightPass;
class GaussianAccelerationStructure;
// Internal (src/renderer): the triangle path's types, named only by pointer here.
class MeshSet;
class MeshPass;
class MeshLayerInputs;
class SceneAccelerationStructure;
struct MeshMaterialHost;

// The triangle layer of a lit frame, as the mesh shadow passes read it (plan 3.3, 8.9 P7). Non-owning:
// the caller keeps every pointee valid, and the MeshSet synced, for the duration of the call.
struct MeshShadowFrame
{
    MeshSet * meshSet = nullptr;
    MeshPass * meshPass = nullptr;                      // PCSS: the light-view depth of the triangles
    const MeshLayerInputs * layer = nullptr;            // opaqueDC and layer B0 of this frame
    const SceneAccelerationStructure * scene = nullptr; // RayTraced: the scene TLAS (null traces nothing)
    const MeshMaterialHost * materials = nullptr;       // one per material
    const uint32_t * instanceFlags = nullptr;           // one per instance (kMeshInstance* bits)
    uint32_t materialCount = 0;
    uint32_t instanceCount = 0;
    float nearDepth = 0.01f;         // MeshRenderSettings::nearDepth (the light depth's reversed-Z near)
    float meshShadowBias = 1e-4f;    // MeshRenderSettings::meshShadowBias (layer B normal offset)
    float occlusionDepthBias = 0.0f; // MeshRenderSettings::occlusionDepthBias (BakedSH front rule)
};

// Per-light visibility for the lighting pass.
//
// runPCSS renders the splats from a light camera with a private ForwardPass
// (Viewer mode, LOD off), reduces that view to a median-transmittance-depth
// shadow map (shadow_map.slang), then filters it with percentage-closer soft
// shadows (shadow_pcss.slang) into one layer of RelightPass::visibility().
// Each call is synchronous on Device::submitQueue() with the usual
// bracketing barriers (see docs/library.md, synchronization).
class ShadowPass
{
  public:
    ShadowPass(Device & device, const std::string & shaderDir);
    ~ShadowPass();

    ShadowPass(const ShadowPass &) = delete;
    ShadowPass & operator=(const ShadowPass &) = delete;

    // Fills visibility layer `layer` for `light`, for the receivers in
    // `relight`'s G-buffer (seen through `receiverCamera`). The light camera
    // frames the sphere (focusCenter, focusRadius). `antialiased` must match
    // the scene's flag so the shadow map splats what the image splats.
    void runPCSS(const RelightPass & relight, const CameraUniforms & receiverCamera,
                 const CanonicalGaussianBufferViews & scene, bool antialiased, const Light & light,
                 uint32_t layer, const ShadowSettings & settings, const glm::vec3 & focusCenter,
                 float focusRadius);

    // Ray-traced shadows (ground truth): V = mean transmittance of the
    // `settings.raySamplesPerAxis`^2 stratified rays from each receiver to
    // the emitter, traced through the Gaussians of `accelerationStructure`
    // (built over `scene` by the caller). Needs `Device::features().rayQuery`.
    // Fills visibility layer `layer`.
    //
    // Progressive: traces grid samples [firstSample, firstSample +
    // sampleCount), adding to this layer's running sum (firstSample 0
    // restarts it), and writes the mean so far. The caller keeps the G-buffer
    // and inputs fixed between the calls of one accumulation; at n*n samples
    // the layer equals a single full call bit for bit. sampleCount 0 only
    // re-resolves the sum (no rays). The defaults trace the whole grid.
    void runRayTraced(const RelightPass & relight, const CameraUniforms & receiverCamera,
                      const CanonicalGaussianBufferViews & scene,
                      const GaussianAccelerationStructure & accelerationStructure, const Light & light,
                      uint32_t layer, const ShadowSettings & settings, float focusRadius,
                      uint32_t firstSample = 0, uint32_t sampleCount = UINT32_MAX);

    // Lit frames with a triangle layer (plan 3.3, 8.9 P7). Each mesh method replaces the splat-only one for
    // its mode and writes the visibility of the triangle layer's receivers as the splat-only one does.
    //
    // runRayTracedMesh traces `light` for the receivers of `receiverLayer` (0 = A, the G-buffer; 1 = B,
    // dO with the normal of layer B0) through mesh.scene (shadow_rt_mesh, or shadow_rt_mesh_tex when the
    // device allows non-uniform sampled-image indexing and the scene has base textures). Its visibility is
    // relight's layer A or layer B buffer, with the progressive contract of runRayTraced. Returns true when
    // the textured variant ran. Does nothing (returns false) when mesh.scene has no TLAS.
    bool runRayTracedMesh(const RelightPass & relight, const CameraUniforms & receiverCamera,
                          const CanonicalGaussianBufferViews & scene, const MeshShadowFrame & mesh,
                          const Light & light, uint32_t lightLayer, uint32_t receiverLayer,
                          const ShadowSettings & settings, float focusRadius, uint32_t firstSample = 0,
                          uint32_t sampleCount = UINT32_MAX);

    // runPCSSMesh fills both receiver layers of `lightLayer`. The light's splat map is built as runPCSS
    // builds it (an empty map without splats), then the opaque and MASK triangles are drawn from the light
    // (mesh.meshPass->renderShadowDepth) and merged into it (shadow_map_mesh, min depth, T = 0 at a
    // triangle). shadow_pcss_mesh then filters the merged map for layer A and layer B. BLEND triangles do
    // not cast (plan 3.3). Needs layer B's visibility (relight.hasLayerBVisibility()).
    void runPCSSMesh(const RelightPass & relight, const CameraUniforms & receiverCamera,
                     const CanonicalGaussianBufferViews & scene, bool antialiased, const Light & light,
                     uint32_t lightLayer, const ShadowSettings & settings, const glm::vec3 & focusCenter,
                     float focusRadius, const MeshShadowFrame & mesh);

    // runBakedMesh is BakedSH with triangles: visibility_splat_mesh fills layer A's shadow-casting lights
    // from the baked stream, as VisibilityPass::splatBaked does for the splat-only frame, with the triangle
    // layer's opaque planes for the front rule. Layer B is set to one for every light (plan 3.3: triangles receive
    // a constant one, and the bake itself is Gaussian-only, so baked values are unchanged).
    void runBakedMesh(const ForwardPass & forward, const CameraUniforms & camera, RelightPass & relight,
                      const CanonicalGaussianBufferViews & scene, const BufferView & visibilitySH,
                      const std::vector<Light> & lights, const MeshShadowFrame & mesh);

    // The last light camera and shadow map (mapResolution^2 float2:
    // median depth, final transmittance) -- verification and debug views.
    const CameraUniforms & lightCamera() const
    {
        return m_lightCamera;
    }
    const Buffer & shadowMap() const
    {
        return *m_shadowMap;
    }

    // The perspective camera PCSS renders `light` from (exposed for tests).
    static CameraUniforms lightCameraFor(const Light & light, uint32_t resolution,
                                         const glm::vec3 & focusCenter, float focusRadius,
                                         uint32_t gaussianCount, bool antialiased);

  private:
    // The destructor's body, also run by the constructor when it throws
    // part-way (a throwing constructor never reaches the destructor).
    void release();
    void createPipelines(const std::string & shaderDir);

    Device & m_device;
    std::string m_shaderDir;
    uint32_t m_mapResolution = 0;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    CameraUniforms m_lightCamera{};

    std::unique_ptr<ForwardPass> m_lightForward; // built/resized on demand
    std::unique_ptr<Buffer> m_shadowMap;
    std::unique_ptr<Buffer> m_params;

    DescriptorSet m_mapDescriptors;
    VkDescriptorSetLayout m_mapLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_mapSet = VK_NULL_HANDLE;
    Pipeline m_mapPipeline;

    DescriptorSet m_pcssDescriptors;
    VkDescriptorSetLayout m_pcssLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_pcssSet = VK_NULL_HANDLE;
    Pipeline m_pcssPipeline;

    // Ray-traced path, built on first use.
    std::unique_ptr<Buffer> m_rayParams;
    std::unique_ptr<Buffer> m_rayAccum;  // kMaxLights layers of running sums
    std::unique_ptr<Buffer> m_rayLowRes; // rayDownsample > 1: the traced receivers' results
    DescriptorSet m_upsampleDescriptors;
    VkDescriptorSetLayout m_upsampleLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_upsampleSet = VK_NULL_HANDLE;
    Pipeline m_upsamplePipeline;
    DescriptorSet m_rayDescriptors;
    VkDescriptorSetLayout m_rayLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_raySet = VK_NULL_HANDLE;
    Pipeline m_rayPipeline;

    // Triangle layer kernels (plan 3.3), built on the first mesh frame of each kind. Untextured
    // and textured shadow_rt_mesh differ in their pipeline layout (set 1 is the texture array).
    void ensureMeshKernels();
    void ensureMeshTextures(MeshSet & meshSet);
    void ensureMeshAccumulators(const RelightPass & relight, uint32_t firstSample);
    void ensureLightMaps(uint32_t resolution);
    std::unique_ptr<Buffer> m_dummy;            // stands in for absent Gaussian streams
    std::unique_ptr<Buffer> m_meshRayParams;    // mesh_shadow::RayShadowMeshParams[1]
    std::unique_ptr<Buffer> m_meshAccum[2];     // progressive sums per receiver layer
    std::unique_ptr<Buffer> m_meshLowRes;       // downsampled receivers (both layers, in turn)
    std::unique_ptr<Buffer> m_meshPcssParams;   // mesh_shadow::MeshShadowPcssParams[1]
    std::unique_ptr<Buffer> m_mergedMap;        // shadow_map_mesh output (float2 per texel)
    std::unique_ptr<Buffer> m_emptySplatMap;   // (1e30, 1) per texel, for frames without splats
    uint32_t m_emptySplatResolution = 0;
    std::unique_ptr<Buffer> m_meshLayerParams;  // MeshLayerParams (uniform, 16 B)
    std::unique_ptr<Buffer> m_meshSplatParams;  // visibility_splat_mesh's SplatParams
    std::unique_ptr<Buffer> m_meshLights;       // visibility_splat_mesh's SplatLight[]

    // Set 0 of shadow_rt_mesh (17 bindings), shared by both variants.
    std::unique_ptr<DescriptorSet> m_meshRayDescriptors;
    VkDescriptorSetLayout m_meshRayLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_meshRaySet = VK_NULL_HANDLE;
    Pipeline m_meshRayPipeline; // untextured: set 0 only, its layout owned by the Pipeline
    // Set 1 of shadow_rt_mesh_tex: a binding of one combined image sampler per base texture. Its
    // size is part of the layout, so it is rebuilt with the texture count and the pipeline with it.
    std::unique_ptr<DescriptorSet> m_meshTexDescriptors;
    VkDescriptorSetLayout m_meshTexLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_meshTexSet = VK_NULL_HANDLE;
    uint32_t m_meshTexCount = 0;
    uint64_t m_meshTexGeneration = UINT64_MAX;
    Pipeline m_meshRayTexPipeline;
    VkPipelineLayout m_meshRayTexPipelineLayout = VK_NULL_HANDLE;
    bool m_meshRayTexHasPipeline = false;

    std::unique_ptr<DescriptorSet> m_meshUpsampleDescriptors;
    VkDescriptorSetLayout m_meshUpsampleLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_meshUpsampleSet = VK_NULL_HANDLE;
    Pipeline m_meshUpsamplePipeline;

    std::unique_ptr<DescriptorSet> m_mergeDescriptors;
    VkDescriptorSetLayout m_mergeLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_mergeSet = VK_NULL_HANDLE;
    Pipeline m_mergePipeline;

    std::unique_ptr<DescriptorSet> m_meshPcssDescriptors;
    VkDescriptorSetLayout m_meshPcssLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_meshPcssSet = VK_NULL_HANDLE;
    Pipeline m_meshPcssPipeline;

    std::unique_ptr<DescriptorSet> m_meshBakedDescriptors;
    VkDescriptorSetLayout m_meshBakedLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_meshBakedSet = VK_NULL_HANDLE;
    Pipeline m_meshBakedPipeline;
    bool m_meshKernelsBuilt = false;
};

} // namespace sabercat
