// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <vma/vk_mem_alloc.h>

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu_timestamps.h"
#include "mesh_gpu_layout.h"
#include "sabercat/buffer_view.h"
#include "sabercat/mesh.h"
#include "sabercat/renderer.h"

namespace sabercat
{

class Buffer;
class Device;
class DescriptorSet;
class Image;
class MeshSet;
class Pipeline;

// The host copy of one material's flags. The Renderer keeps these beside the
// MeshSet (the MeshSet keeps only GPU records) and appends one per material in the
// same order, so index i is the MeshSet's material i.
struct MeshMaterialHost // 8 B
{
    uint32_t alphaMode = 0;   // sabercat::AlphaMode
    uint32_t doubleSided = 0; // 0 or 1
};
static_assert(sizeof(MeshMaterialHost) == 8, "MeshMaterialHost must stay padding-free");

// True when a visible instance has a BLEND primitive with indices. Such a frame runs the
// transparent pass (plan 3.0 step 3).
bool meshHasVisibleBlend(const MeshSet & meshSet, std::span<const MeshMaterialHost> materials);

// The triangle passes of a mesh frame. renderLayer() is the opaque pass and the
// resolve (plan 3.0 steps 1-2): it leaves the opaque layer (dO and cov, and T0)
// and the splat transmittance target Tf ready for the splat stop. renderTransparent()
// (step 3) runs after it when a visible BLEND primitive exists, and appends the
// transparent fragments of those primitives to the fragment buffer. composite() is
// the final step (step 5), run after the splat stop, or alone for a frame without
// splats. Opaque and MASK primitives are drawn with the hardware depth test. BLEND
// primitives are drawn only by renderTransparent().
//
// Each call is its own submission on Device::submitQueue(), waited on before it
// returns. (Plan 3.0 has one submission per frame; P4 splits it because the splat
// chain is a separate ForwardPass submission, and the layer must be complete first.)
// The attachments follow the size and the sample count, and are freed by
// releaseTargets(). Not thread-safe, as the Renderer that owns it.
class MeshPass
{
  public:
    MeshPass(Device & device, MeshSet & meshSet, const std::string & shaderDir);
    ~MeshPass();

    MeshPass(const MeshPass &) = delete;
    MeshPass & operator=(const MeshPass &) = delete;

    // Renders the opaque layer of the visible meshes and resolves it. `frame`
    // carries the world-to-camera transform and the intrinsics; its width and
    // height give the image size. The MeshSet must be synced. `materials` and
    // `instanceFlags` are the host mirrors (MeshMaterialHost, and the
    // kMeshInstance* bits per instance). Fills the visibleInstances, opaqueDraws and
    // msaaSamples fields of `stats`. It also decides hasTransparent() for this frame.
    void renderLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                     std::span<const MeshMaterialHost> materials,
                     std::span<const uint32_t> instanceFlags, MeshFrameStats & stats);

    // True when the last renderLayer() saw a visible BLEND primitive, so that
    // renderTransparent() must run before the splat stop reads the fragments.
    bool hasTransparent() const
    {
        return m_hasTransparent;
    }

    // Adaptive (variable rate shading) frames, plan 6 and 8.10 P8. renderPrepass() replaces renderLayer()
    // for such a frame: the depth and coverage prepass of the opaque and MASK triangles (the color output
    // is coverage only, mesh_prepass.slang), then mesh_resolve, so opaqueDC is ready for the splat chain.
    // The depth of the prepass is kept for the transparent pass and the shaded passes. The composite
    // needs the shaded passes, which the caller runs after the splat chain (and after the WeightedOIT
    // accumulation): renderShadingRate() builds the rate image from Tf and opaqueDC (or, for a WeightedOIT
    // frame, from the OIT segments and revealage), then renderShadedColor() writes the opaque color (T0)
    // at that rate: depth EQUAL against the prepass, no depth write, the fragment shading rate attachment.
    // Each is its own submission. Requires adaptiveSupported() for the samples.
    //
    // With `lit` the frame is lit (plan 3.3): renderPrepass() also clears Tf to 1 (as renderLitLayer does
    // in an Off frame, so the splat stop writes it as it does there) and sets the camera position of the
    // double-sided flip. The lit transparent pass may then run before the shaded passes. After the splat
    // chain, renderShadedLit() writes T1 to T3 at the rate image, and renderLitResolve() writes opaqueDC
    // and the layer B planes; the lit layer is valid after that. The lit shaded pass reads the prepass
    // depth too, so the MSAA depth is kept by renderShadedColor(keepDepth).
    void renderPrepass(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                       std::span<const MeshMaterialHost> materials,
                       std::span<const uint32_t> instanceFlags, MeshFrameStats & stats, bool lit,
                       const glm::vec3 & cameraPosition);
    // The device can run a frame with the rate image at this sample count: the fragmentShadingRate bit
    // is enabled, the device reports the 2x2 rate at this count, and the count is within
    // maxFragmentShadingRateRasterizationSamples. The first call queries the device.
    bool adaptiveSupported(uint32_t samples);
    // The shading-rate image (plan 6 step 5). Fills shadingRateActive, coarseTexels2x2 and
    // coarseTexels4x4 of `stats`. hasSplats is the composite's hasSplats: the splat stop has written Tf
    // (and, for a WeightedOIT frame, the OIT segments), else T = 1. `oit` selects the WeightedOIT weight
    // (shading_rate_build_oit): w = Tf R Tm cov, with the segments from the last renderTransparentOit().
    // A texel where the prepass kept a MASK fragment is 1x1 whatever its weight: the MASK discard is then
    // decided at each pixel, as in the prepass, and never at a coarse fragment's position.
    void renderShadingRate(const MeshRenderSettings & settings, bool hasSplats, bool oit,
                           MeshFrameStats & stats);
    // The shaded pass (plan 6 step 6): the opaque and MASK triangles of the prepass again, EQUAL
    // against its depth, at the rate image. Requires renderShadingRate() on the current targets.
    // Leaves T0 (the resolved color) in SHADER_READ_ONLY_OPTIMAL for the composite. keepDepth stores
    // the multisampled depth for renderShadedLit() (the 1x depth is always kept).
    void renderShadedColor(std::span<const MeshMaterialHost> materials,
                           std::span<const uint32_t> instanceFlags, bool keepDepth);
    // The lit shaded pass of an adaptive lit frame: T1 to T3 (as renderLitLayer draws them), EQUAL against
    // the prepass depth, at the rate image, AVERAGE-resolved under MSAA. Requires renderShadedColor(keepDepth
    // true) on the current targets.
    void renderShadedLit(std::span<const MeshMaterialHost> materials,
                         std::span<const uint32_t> instanceFlags);
    // The lit resolve of an adaptive lit frame: opaqueDC (the same values the prepass resolve wrote) and the
    // layer B planes, from the shaded T1 to T3 (renderLitLayer's resolve). Sets the lit layer valid. Requires
    // renderShadedLit() on the current targets. The composite and the lit shadows read it after this.
    void renderLitResolve();

    // The lit opaque layer (plan 3.0 step 1 lit branch, plan 3.3). Runs after renderLayer() on the
    // current targets: draws the opaque and MASK primitives into T1 (normal, roughness), T2 (base,
    // metallic) and T3 (emission, coverage), AVERAGE-resolved under MSAA, then mesh_resolve_lit
    // writes opaqueDC and the layer B planes. It needs renderLayer() on the same frame first, which
    // still produces T0 for the unlit image. The cost is one extra opaque draw and resolve per lit
    // frame with visible meshes (documented; the lit pass could write T0 later). cameraPosition is
    // the world camera position of the double-sided normal flip.
    void renderLitLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                        std::span<const MeshMaterialHost> materials,
                        std::span<const uint32_t> instanceFlags, const glm::vec3 & cameraPosition);
    // The layer B plane `plane` (0, 1 or 2: B0, B1, B2, RGBA32F storage, GENERAL) and the lit payload
    // of the last lit transparent pass. Valid after renderLitLayer() on the current targets.
    VkImageView layerBView(uint32_t plane) const;
    BufferView litExtraView() const;

    // The transparent pass (plan 3.0 step 3, 3.2): draws every visible BLEND primitive
    // with the depth test GREATER against the opaque depth, and appends one record per
    // surviving fragment. Requires renderLayer() on the current targets, with
    // hasTransparent(). The counter block is cleared, and its capacity word is set to
    // min(transparentFragmentCapacity(), settings.maxTransparentFragments), before the pass.
    // With `lit` the pass is mesh_transparent_lit: the same records, and the lit payload at the
    // same index (requires renderLitLayer() on the current targets). Fills transparentDraws and
    // fragmentCapacity of `stats`.
    void renderTransparent(const MeshRenderSettings & settings,
                           std::span<const MeshMaterialHost> materials,
                           std::span<const uint32_t> instanceFlags, bool lit, MeshFrameStats & stats);

    // Buffers the splat chain binds for the fragments of the last renderTransparent():
    // the MeshFragmentGpu records (16 B each) and the 32 B counter block (INDIRECT usable).
    BufferView fragmentView() const;
    BufferView fragmentTieView() const;
    BufferView fragmentCounterView() const;

    // The record capacity the next transparent pass may store, before the per-frame clamp
    // to MeshRenderSettings::maxTransparentFragments.
    uint32_t transparentFragmentCapacity() const
    {
        return m_transparentFragmentCapacity;
    }
    // After a transparent pass that produced `rawCount` fragments, grows the capacity when
    // some were dropped and the cap allows more: to max(2 x capacity, rawCount + rawCount/4),
    // clamped to `maxCapacity`. Returns true when it grew, and the caller then runs the
    // transparent pass and the splat chain again.
    bool growTransparentCapacity(uint32_t rawCount, uint32_t maxCapacity);
    // Test hook (see Renderer::setTransparentFragmentCapacityForTest). Must be at least 1.
    void setTransparentFragmentCapacityForTest(uint32_t capacity);
    // Reads back the first `count` records of the last transparent pass, in buffer order,
    // as MeshFragmentReadback. count is the number the pass stored (min(raw, capacity)).
    void readFragments(uint32_t count, std::vector<MeshFragmentReadback> & out);

    // WeightedOIT (plan 3.11). renderTransparentOit() runs after renderLayer() on the current
    // targets, in place of renderTransparent(). It clears the accumulation targets, the zNear
    // image and the counter block, computes the host depth range of the visible BLEND geometry
    // (plan 3.11.2), and draws every visible BLEND primitive into accum and revealage (MSAA
    // resolved by AVERAGE, plan 3.11.5). Fills transparentDraws of `stats`. It stores no
    // fragments, so no fragment buffer is used. Requires hasTransparent().
    void renderTransparentOit(std::span<const MeshMaterialHost> materials,
                              std::span<const uint32_t> instanceFlags, MeshFrameStats & stats);
    // The WeightedOIT segment images that tile_rasterize_mesh_oit writes (out0, out1, out2) and
    // the zNear image it reads. Valid after renderTransparentOit() on the current targets. They
    // are GENERAL until compositeOit() moves the segment images to SHADER_READ_ONLY.
    VkImageView oitFrontView() const;
    VkImageView oitMiddleView() const;
    VkImageView oitBehindView() const;
    VkImageView oitZNearView() const;
    // Composites a WeightedOIT frame (plan 3.11.2 composite, 3.11.4): the splat result S (read
    // from `outputImage` when hasSplats) plus the resolved accum and revealage. Writes
    // `outputImage` and `output` as composite() does. It reads the counter block back and fills
    // oitRejectedFragments and oitOverflowPixels of `stats`. Requires renderTransparentOit()
    // on the current targets. With hasSplats false the segment images are not read.
    void compositeOit(uint32_t width, uint32_t height, bool hasSplats, const Image & outputImage,
                      VkBuffer output, VkDeviceSize outputBytes, MeshFrameStats & stats);
    // Copies the last completed WeightedOIT frame's layer back to the host (see
    // Renderer::readOitLayer). Throws std::runtime_error when no compositeOit() completed on the
    // current targets.
    void readOitLayer(OitLayerReadback & out);

    // Composites the opaque layer behind the splat result (plan 3.1.3):
    // out = S + Tf * T0. With hasSplats the splat result S is read from
    // `outputImage`, which the splat stop wrote; without it S = 0 and Tf is not read.
    // The result is written to `outputImage` and to `output` (width*height float4,
    // row-major, the readImage buffer). Throws std::runtime_error when renderLayer()
    // has not completed on the current targets.
    void composite(uint32_t width, uint32_t height, bool hasSplats, const Image & outputImage,
                   VkBuffer output, VkDeviceSize outputBytes);

    // The opaque layer's views for the splat stop. opaqueView() is MeshOpaqueDC
    // (RG32F) and transmittanceView() is Tf (R32F), both in GENERAL layout while
    // the splat stop uses them. Valid after a renderLayer() on the current targets.
    VkImageView opaqueView() const;
    VkImageView transmittanceView() const;
    // T0, the resolved opaque color, SHADER_READ_ONLY_OPTIMAL after renderLayer(). The stochastic
    // splat stop samples it (plan 3.1.2). Valid after a renderLayer() on the current targets.
    VkImageView colorView() const;

    // Copies the last completed render()'s opaque layer back to the host:
    // depth = dO (+inf where uncovered), coverage, and the resolved T0 color as
    // fp32. Throws std::runtime_error when no render() completed since the last
    // releaseTargets().
    void readLayer(MeshLayerReadback & out);
    // Copies the lit triangle layer back (B0..B2 and Tf) of the last lit mesh frame. Throws
    // std::runtime_error when renderLitLayer() has not completed on the current targets.
    void readLitLayer(LitMeshLayerReadback & out);

    // The shadow depth of a light view (plan 3.3, 8.9 P7), the input of shadow_map_mesh. Draws the
    // opaque and MASK triangles of the visible instances from `lightFrame` (worldToCamera is the light
    // view, fx..cy its intrinsics, width = height = the map size, nearDepth the frame's) into a D32
    // reversed-Z depth image (GREATER, cleared to 0) that lightDepthView() returns, in
    // SHADER_READ_ONLY_OPTIMAL. Every face casts (no culling). BLEND triangles do not (plan 3.3).
    // Its own submission, waited. The frame uniform is rewritten, so the next renderLayer() is
    // unaffected (it uploads its own).
    void renderShadowDepth(const mesh_gpu::MeshFrameParams & lightFrame,
                           std::span<const MeshMaterialHost> materials,
                           std::span<const uint32_t> instanceFlags);
    VkImageView lightDepthView() const;

    // Stage timing (plan 3.6). Off by default, and nothing is created or stamped while off. Turning it on
    // creates one query pool per timed submission kind (where the submit queue can write timestamps);
    // turning it off destroys them. Each timed submission is waited on like every other one, and its
    // stamps are read back after that wait. A timed frame's record is filled by its submissions; the
    // Renderer calls resetStageTimings() at the start of every forward() and invalidateStageTimings() after
    // a regrow re-run.
    void setStageTimingEnabled(bool enabled);
    bool stageTimingEnabled() const
    {
        return m_timingEnabled;
    }
    const MeshStageTimings & lastStageTimings() const
    {
        return m_timings;
    }
    void resetStageTimings();
    void invalidateStageTimings();

    // Frees the attachments. The next render() allocates them again.
    void releaseTargets();

  private:
    // The timed submissions. Each kind owns a query pool sized for its own stamps, so a submission
    // resets and reads back only the slots it writes. The order matches the array in mesh_pass.cpp.
    enum class TimedPass : uint32_t
    {
        Opaque,
        Transparent,
        Rate,
        Color,
        Composite,
        OitAccumulate,
        OitComposite,
        LitColor,
        Count
    };
    // Maps a pair of stamps of one timed submission onto a field of MeshStageTimings. With
    // `accumulate` the interval is added to the field instead of replacing it (the lit color pass adds
    // to colorPass, which the unlit color pass of the same frame wrote).
    struct TimingSpan
    {
        uint32_t from;
        uint32_t to;
        float MeshStageTimings::*field;
        bool accumulate = false;
    };
    bool timingActive(TimedPass pass) const;
    // beginTiming() resets the pass's pool and stamps slot 0; stampTiming() stamps another slot. Both are
    // no-ops when timingActive() is false.
    void beginTiming(VkCommandBuffer cmd, TimedPass pass) const;
    void stampTiming(VkCommandBuffer cmd, TimedPass pass, uint32_t slot) const;
    // Reads back a finished timed submission, fills the fields named by `spans`, and recomputes total.
    void collectTiming(TimedPass pass, std::initializer_list<TimingSpan> spans);
    void updateTotalTiming();

    // Destroys every Vulkan object this pass owns. Shared by the destructor and by
    // a constructor that throws part-way.
    void release();
    void ensureTargets(uint32_t width, uint32_t height, uint32_t samples);
    void ensureMaterialSets();
    void ensurePipelines(uint32_t samples);
    void ensureTransparentPipeline(uint32_t samples);
    // Lit resources (plan 3.3): the T1-T3 attachments and the B planes, the lit pipelines and the
    // lit resolve. ensureLitTargets() runs after ensureTargets() and is freed by releaseTargets().
    void ensureLitTargets();
    void releaseLitTargets();
    void ensureLitPipelines(uint32_t samples);
    void ensureLitTransparentPipeline(uint32_t samples);
    // Writes the frame uniform (MeshLitFrameParams, 112 B) for the passes that follow.
    void uploadFrame(const mesh_gpu::MeshFrameParams & frame, const glm::vec3 & cameraPosition);
    void ensureFragmentBuffers(uint32_t capacity, bool lit);
    // WeightedOIT resources. ensureOitTargets() runs after ensureTargets() and creates the
    // OIT images for the current size and sample count; releaseOitTargets() frees them.
    void ensureOitTargets();
    void releaseOitTargets();
    void ensureOitAccumulatePipeline(uint32_t samples);
    void ensureOitComposite();
    void bindFrameBuffers();
    // Records the draws of one pass: the opaque and MASK primitives (transparent false),
    // or the BLEND primitives (transparent true). Returns the number of draws.
    // allFaces draws every face (the shadow depth pass): no culling.
    uint32_t recordDraws(VkCommandBuffer cmd, bool transparent,
                         std::span<const MeshMaterialHost> materials,
                         std::span<const uint32_t> instanceFlags, bool allFaces = false,
                         bool fetchIndices = false);
    // The light-view depth target (size x size, D32) and its depth-only pipeline (mesh_depth).
    void ensureShadowDepth(uint32_t size);
    // renderLayer() and renderPrepass(): the opaque pass and its resolve. `prepass` draws the
    // depth and coverage prepass pipeline and keeps the depth and the multisampled color for the
    // shaded pass. `lit` (prepass only) clears Tf and records the camera position for the lit passes.
    void renderOpaqueLayer(const mesh_gpu::MeshFrameParams & frame, uint32_t samples,
                           std::span<const MeshMaterialHost> materials,
                           std::span<const uint32_t> instanceFlags, MeshFrameStats & stats,
                           bool prepass, bool lit, const glm::vec3 & cameraPosition);
    void ensureAdaptivePipelines(uint32_t samples);
    void ensureAdaptiveLitPipeline(uint32_t samples);
    void ensureRateTargets(uint32_t width, uint32_t height, uint32_t texelWidth,
                           uint32_t texelHeight);
    void ensureRateCaps();
    void submitAndWait(const std::function<void(VkCommandBuffer)> & record, const char * what);

    Device & m_device;
    MeshSet & m_meshSet;
    std::string m_shaderDir;
    VkDevice m_vk = VK_NULL_HANDLE;

    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;

    // Frame params: host-visible uniform buffer, rewritten every frame.
    VkBuffer m_frameUbo = VK_NULL_HANDLE;
    VmaAllocation m_frameUboAllocation = VK_NULL_HANDLE;
    void * m_frameUboMapped = nullptr;

    // Layouts. m_layouts owns every set layout, the pools live in the sets below.
    std::unique_ptr<DescriptorSet> m_layouts;
    VkDescriptorSetLayout m_frameLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_materialLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_resolveLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_compositeLayout = VK_NULL_HANDLE;
    // Shared by the opaque and the transparent pass. Not owned by a Pipeline.
    VkPipelineLayout m_opaqueLayout = VK_NULL_HANDLE;
    // The transparent (SortedLists) pipelines: the same sets, with the 24 B MeshTransparentPush.
    VkPipelineLayout m_transparentLayout = VK_NULL_HANDLE;

    std::unique_ptr<DescriptorSet> m_frameDescriptors;
    VkDescriptorSet m_frameSet = VK_NULL_HANDLE;
    std::unique_ptr<DescriptorSet> m_resolveDescriptors;
    VkDescriptorSet m_resolveSet = VK_NULL_HANDLE;
    std::unique_ptr<DescriptorSet> m_compositeDescriptors;
    VkDescriptorSet m_compositeSet = VK_NULL_HANDLE;

    // One set per material, rebuilt when MeshSet::meshGeneration() moves.
    std::unique_ptr<DescriptorSet> m_materialDescriptors;
    std::vector<VkDescriptorSet> m_materialSets;
    uint64_t m_materialGeneration = 0;
    bool m_materialSetsValid = false;

    // Graphics pipelines per sample count, slot log2(samples). The opaque and the
    // transparent pass have their own slots, and so do their lit variants. The compute
    // pipelines are index 0 (the resolve, every sample count), 1 (the composite), 2
    // (the lit resolve, which also writes the layer B planes) and 3 (the shading-rate build).
    std::array<std::unique_ptr<Pipeline>, 4> m_opaque;
    std::array<std::unique_ptr<Pipeline>, 4> m_transparent;
    std::array<std::unique_ptr<Pipeline>, 4> m_litOpaque;
    std::array<std::unique_ptr<Pipeline>, 4> m_litTransparent;
    std::array<std::unique_ptr<Pipeline>, 4> m_compute;

    // The lit resolve's bindings (mesh_lit_common.slangh): four sampled images (depth, T1-T3) and
    // four storage images (opaqueDC and B0-B2).
    std::unique_ptr<DescriptorSet> m_litResolveDescriptors;
    VkDescriptorSetLayout m_litResolveLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_litResolveSet = VK_NULL_HANDLE;

    // The attachments of the current size and sample count.
    bool m_hasTargets = false;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_samples = 1;
    std::unique_ptr<Image> m_multisampledColor; // samples > 1 only, resolved by AVERAGE
    std::unique_ptr<Image> m_color;             // the 1x color, or the resolve target (T0)
    std::unique_ptr<Image> m_multisampledDepth; // samples > 1 only, resolved by MAX
    std::unique_ptr<Image> m_depth;             // 1x D32_SFLOAT, sampled by the resolve
    std::unique_ptr<Image> m_opaqueDC;          // RG32F: dO and coverage, written by the resolve
    std::unique_ptr<Image> m_transmittance;     // R32F Tf, storage (splat stop) and sampled (composite)

    // The lit targets (plan 3.3), of the current size and sample count. T1-T3 are RGBA16F: the
    // multisampled ones exist only under MSAA, and the 1x ones are the AVERAGE resolve targets
    // (sampled by mesh_resolve_lit). B0-B2 are RGBA32F storage planes, 1x. All are created by the
    // first lit frame and freed with releaseTargets().
    std::unique_ptr<Image> m_litMultisampled[3]; // T1-T3, samples > 1 only
    std::unique_ptr<Image> m_lit[3];             // T1-T3, 1x, sampled
    std::unique_ptr<Image> m_layerB[3];          // B0-B2, RGBA32F, storage
    bool m_litTargetsValid = false;
    // renderLitLayer() completed on the current targets, and its world camera position.
    bool m_litValid = false;
    glm::vec3 m_litCameraPosition{0.0f};

    // The transparent fragments. The records are grow-only and sized by the capacity. The
    // counter block is 32 B (the kMeshFragmentCounter* words). Both are rewritten by every
    // transparent pass. m_litExtra is the lit payload, the same capacity and index as the records,
    // allocated only for lit frames.
    std::unique_ptr<Buffer> m_fragments;
    std::unique_ptr<Buffer> m_fragmentTie; // uint per record, the same index (mesh_common.slangh)
    std::unique_ptr<Buffer> m_fragmentCounter;
    std::unique_ptr<Buffer> m_litExtra;
    uint32_t m_transparentFragmentCapacity = 1u << 16;

    // The WeightedOIT targets (plan 3.11.5), of the current size and sample count. The
    // multisampled accum and revealage exist only under MSAA; the 1x ones are the rendering
    // targets for 1x and the AVERAGE resolve targets under MSAA. The segment images and zNear
    // are 1x. All are created on the first OIT frame and freed with releaseTargets().
    std::unique_ptr<Image> m_oitAccumMultisampled;     // RGBA16F, samples > 1 only
    std::unique_ptr<Image> m_oitAccum;                 // RGBA16F, 1x, sampled
    std::unique_ptr<Image> m_oitRevealageMultisampled; // R16F, samples > 1 only
    std::unique_ptr<Image> m_oitRevealage;            // R16F, 1x, sampled
    std::unique_ptr<Image> m_oitZNear;                // R32_UINT storage, cleared each frame
    std::unique_ptr<Image> m_oitFront;                // out0: RGBA32F, storage and sampled
    std::unique_ptr<Image> m_oitMiddle;               // out1: RGBA32F, storage and sampled
    std::unique_ptr<Image> m_oitBehind;               // out2: R32F, storage and sampled
    // MeshOitParams (16 B) and the counter block (32 B), written by the command buffer.
    std::unique_ptr<Buffer> m_oitParams;
    std::unique_ptr<Buffer> m_oitCounter;
    std::unique_ptr<Buffer> m_oitCounterReadback; // host-visible copy of the counter block
    bool m_oitTargetsValid = false;
    // The OIT accumulation pipelines per sample slot, and the composite (compute).
    std::array<std::unique_ptr<Pipeline>, 4> m_oitAccumulate;
    std::unique_ptr<Pipeline> m_oitComposite;
    std::unique_ptr<DescriptorSet> m_oitCompositeDescriptors;
    VkDescriptorSetLayout m_oitCompositeLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_oitCompositeSet = VK_NULL_HANDLE;
    // The frame parameters of the last renderLayer(), for the OIT depth range.
    mesh_gpu::MeshFrameParams m_frame{};

    // The light-view shadow depth (renderShadowDepth): the D32 target of the current size and
    // the depth-only pipeline on m_opaqueLayout.
    std::unique_ptr<Image> m_lightDepth;
    uint32_t m_lightDepthSize = 0;
    std::unique_ptr<Pipeline> m_shadowDepth;
    // renderTransparentOit() completed on the current targets, and the last composite of
    // those targets used the splat layer (the segment images are written only then).
    bool m_oitAccumulated = false;
    bool m_oitComposited = false;
    bool m_oitHasSplats = false;
    // The depth range of the last renderTransparentOit() (plan 3.11.2), for readOitLayer().
    float m_oitZLo = 0.0f;
    float m_oitInvRange = 0.0f;
    // The counter words of the last compositeOit(): rejected fragments, overflow pixels.
    std::array<uint32_t, 2> m_oitCounts{};

    // Adaptive frames (plan 6, 8.10 P8). m_adaptive: renderPrepass() ran on the current targets.
    // m_depthKept: the transparent pass stores the depth (set by renderPrepass, cleared by renderLayer).
    // m_rateValid: renderShadingRate() ran on the current frame.
    bool m_adaptive = false;
    bool m_depthKept = false;
    bool m_rateValid = false;
    // renderPrepass(lit) ran: the lit shading of this frame is still to come (the lit transparent pass
    // may run before it, as it reads the camera position and m_litValid is not yet set).
    bool m_litPending = false;
    // The scene has a MASK material (set by renderPrepass): the rate build reads the prepass red channel only then.
    bool m_maskMaterials = false;
    // The prepass (mesh_prepass) and the shaded pass (mesh_opaque with EQUAL and the rate attachment),
    // per sample slot like m_opaque. m_litShaded is the lit shaded pass (mesh_opaque_lit, same state).
    std::array<std::unique_ptr<Pipeline>, 4> m_prepass;
    std::array<std::unique_ptr<Pipeline>, 4> m_shaded;
    std::array<std::unique_ptr<Pipeline>, 4> m_litShaded;
    // The shading-rate image (R8_UINT, storage and the fragment shading rate attachment) of the
    // current size and texel, and the three rate counts read back per frame.
    std::unique_ptr<Image> m_rate;
    uint32_t m_rateWidth = 0;
    uint32_t m_rateHeight = 0;
    uint32_t m_rateTexelWidth = 0;
    uint32_t m_rateTexelHeight = 0;
    std::unique_ptr<Buffer> m_rateCounter;
    VkDescriptorSetLayout m_rateLayout = VK_NULL_HANDLE;
    std::unique_ptr<DescriptorSet> m_rateDescriptors;
    VkDescriptorSet m_rateSet = VK_NULL_HANDLE;
    // The WeightedOIT variant (shading_rate_build_oit): its own layout, set and pipeline (compute).
    VkDescriptorSetLayout m_rateOitLayout = VK_NULL_HANDLE;
    std::unique_ptr<DescriptorSet> m_rateOitDescriptors;
    VkDescriptorSet m_rateOitSet = VK_NULL_HANDLE;
    std::unique_ptr<Pipeline> m_rateOit;
    // vkCmdSetFragmentShadingRateKHR, loaded when the device enables fragmentShadingRate.
    PFN_vkCmdSetFragmentShadingRateKHR m_cmdSetFragmentShadingRate = nullptr;
    // The device's shading-rate capabilities, queried once: the sample counts that allow the 2x2
    // and the 4x4 rate, and the largest sample count the rate allows (0 until queried).
    bool m_rateCapsKnown = false;
    VkSampleCountFlags m_rate2x2Samples = 0;
    VkSampleCountFlags m_rate4x4Samples = 0;
    uint32_t m_maxRateRasterSamples = 0;

    // Stage timing (plan 3.6): one pool per TimedPass, the switch, and the record of the frame.
    std::array<GpuTimestamps, static_cast<size_t>(TimedPass::Count)> m_timestamps;
    bool m_timingEnabled = false;
    bool m_timingInvalidated = false; // a regrow re-ran this frame: valid stays false
    MeshStageTimings m_timings;

    // True after a render() that completed on the current targets.
    bool m_frameValid = false;
    // The last renderLayer() saw a visible BLEND primitive.
    bool m_hasTransparent = false;
};

} // namespace sabercat
