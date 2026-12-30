// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/renderer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "sabercat/backward_pass.h"
#include "sabercat/borrowed.h"
#include "sabercat/buffer.h"
#include "sabercat/camera.h"
#include "sabercat/command_buffer.h"
#include "sabercat/debug_visualizer.h"
#include "sabercat/device.h"
#include "sabercat/edit_pass.h"
#include "sabercat/forward_pass.h"
#include "sabercat/gaussian_acceleration_structure.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/gltf_reader.h"
#include "sabercat/logger.h"
#include "sabercat/mesh.h"
#include "sabercat/obj_reader.h"
#include "sabercat/relight_pass.h"
#include "sabercat/shadow_pass.h"
#include "sabercat/render_config.h"
#include "sabercat/scene_loader.h"
#include "sabercat/visibility_pass.h"
#include "sabercat/vk_check.h"

#include "highlight_pass.h"
#include "mesh_layer_inputs.h"
#include "mesh_pass.h"
#include "mesh_set.h"
#include "present_blit.h"
#include "scene_acceleration_structure.h"
#include "surface_format.h"
#include "vk_owned.h"

namespace sabercat
{

namespace
{

// Names for the swapchain-format log line; other values print their number.
std::string surfaceFormatName(VkFormat format)
{
    switch (format)
    {
    case VK_FORMAT_B8G8R8A8_UNORM:
        return "B8G8R8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "R8G8B8A8_UNORM";
    case VK_FORMAT_B8G8R8A8_SRGB:
        return "B8G8R8A8_SRGB";
    case VK_FORMAT_R8G8B8A8_SRGB:
        return "R8G8B8A8_SRGB";
    default:
        return "VkFormat " + std::to_string(static_cast<int>(format));
    }
}

std::string colorSpaceName(VkColorSpaceKHR space)
{
    return space == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
               ? "SRGB_NONLINEAR"
               : "VkColorSpaceKHR " + std::to_string(static_cast<int>(space));
}

// A refit keeps the BVH topology of the last build, so trace quality decays with
// each one; past this many refits the next change rebuilds instead.
constexpr uint32_t kMaxRefitsBeforeRebuild = 16;

// Whether a cloud's relight streams are exactly the ones `presence` names.
bool relightPresenceMatches(const GaussianCloud & cloud, const RelightPresence & presence)
{
    const RelightBufferViews & relight = cloud.relightViews();
    return relight.normals.valid() == presence.normals
           && relight.baseColorRoughness.valid() == presence.baseColorRoughness
           && relight.metallic.valid() == presence.metallic
           && relight.visibility.valid() == presence.visibility;
}

// Clears a cloud's host copy. After an in-place merge the host vectors describe the
// old contents, which may still have the merged count, so they must never be read
// as the merged scene. The merged scene has no host copy.
void dropHostCopy(GaussianCloud & cloud)
{
    cloud.positions().clear();
    cloud.scales().clear();
    cloud.rotations().clear();
    cloud.shCoefficients().clear();
    cloud.opacities().clear();
    cloud.times().clear();
    cloud.normals().clear();
    cloud.baseColorRoughness().clear();
    cloud.metallic().clear();
    cloud.visibility().clear();
}

// Equal in every field (memcmp would read SceneBounds' padding).
bool sameBounds(const SceneBounds & a, const SceneBounds & b)
{
    return a.valid == b.valid && a.min == b.min && a.max == b.max
           && a.focusCenter == b.focusCenter && a.focusRadius == b.focusRadius;
}

} // namespace

class Renderer::Impl
{
  public:
    // Declared first, so it is destroyed last: every other member holds Vulkan
    // handles that must be destroyed while the device is still alive.
    Device device;
    std::shared_ptr<GaussianCloud> gaussianCloud;

    // Built lazily in initialize() (only if a shaderDir was given). teardown()
    // resets them while the device is still alive.
    std::unique_ptr<ForwardPass> forwardPass;
    std::unique_ptr<DebugVisualizer> debugVisualizer;
    // Triangle meshes. Created by the first loadMeshes()/addMeshes(), so a
    // splat-only renderer never allocates it. Declared after forwardPass and
    // reset first in teardown(), so its buffers and images go before the
    // forward pass and before Device::shutdown().
    std::unique_ptr<MeshSet> meshSet;
    // The triangle passes, built by the first mesh frame. Declared after meshSet, so
    // it is destroyed first, and teardown() resets it before the mesh set.
    std::unique_ptr<MeshPass> meshPass;
    // The host mirror of what the MeshSet keeps only on the GPU: one entry per
    // material and per instance, appended by addMeshes() in MeshSet order, and the
    // instance winding flags kept current by setMeshInstanceTransform().
    std::vector<MeshMaterialHost> meshMaterials;
    std::vector<uint32_t> meshInstanceFlags;
    // The reader warnings of the last addMeshes() (loadMeshes() goes through it).
    std::vector<std::string> meshLoadWarnings;
    // The last forward() ran the mesh path and completed. meshFrameDifferentiable
    // says whether that frame was a Differentiable one.
    bool meshFrameActive = false;
    bool meshFrameDifferentiable = false;
    // The mesh frame also ran the splat chain (Gaussians or transparent fragments were
    // present). Without it the splat images and depth are not written, so depth-based
    // outputs are unavailable.
    bool meshFrameHasSplats = false;
    // The last mesh frame stored transparent fragments in the tile lists.
    bool meshFrameHasFragments = false;
    // The last mesh frame ran in WeightedOIT mode (plan 3.11.7). Set by forward().
    bool meshFrameOit = false;
    // One warning per settings change, when WeightedOIT is requested but a run uses SortedLists
    // (Differentiable, Stochastic, or no independentBlend). setMeshRenderSettings() clears them.
    bool oitWarnedDifferentiable = false;
    bool oitWarnedStochastic = false;
    bool oitWarnedNoIndependentBlend = false;
    MeshRenderSettings meshSettings;
    MeshFrameStats meshStats;
    // Built on the first lit forward().
    std::unique_ptr<RelightPass> relightPass;
    // Built on the first shadowed forward().
    std::unique_ptr<ShadowPass> shadowPass;
    // The scene TLAS of the lit triangle path (plan 3.3): built on the first ray-traced shadowed
    // mesh frame, with ray query only. Declared after meshSet, so it is destroyed before it.
    std::unique_ptr<SceneAccelerationStructure> sceneAS;
    SceneAccelerationStructure & sceneTriangles()
    {
        if (!sceneAS)
        {
            sceneAS = std::make_unique<SceneAccelerationStructure>(device);
        }
        return *sceneAS;
    }
    // Built on the first bake / teacher call / BakedSH frame.
    std::unique_ptr<VisibilityPass> visibilityPass;
    BufferView externalVisibility; // ShadowMode::External's borrowed source
    CameraUniforms litUniforms{};  // the last lit forward()'s camera (teacher samples)

    // Shared Gaussian acceleration structure (shadows, bake, teacher) and the
    // reuse state. Reuse is only sound while every scene change goes through
    // this Renderer: an owned scene whose parameter views were never handed
    // out (sceneTracked()). Otherwise everything is rebuilt and retraced.
    std::unique_ptr<GaussianAccelerationStructure> accelerationStructure;
    uint64_t accelerationKey = 0;
    bool accelerationValid = false;
    bool viewsExposed = false;       // gaussianViews() was handed out
    uint64_t contentEdits = 0;       // markSceneChanged()
    uint64_t visibilityEdits = 0;    // bakes (the visibility stream BakedSH reads)
    uint64_t forwardSettingsEdits = 0; // LOD and sort order (the rest reaches CameraUniforms)
    LODParams lodParams{};
    // Sort order and stage timing. Both are pushed into forwardPass when it is
    // built (initialize / initializeBorrowed), so they survive a late build.
    SortSettings sortSettings;
    // sceneGeneration the Stable sort's sticky keys were last reset for; a new
    // scene starts them over (see forward()).
    uint64_t stableGeneration = UINT64_MAX;
    // sceneGeneration the Stochastic history was last reset for; a new scene
    // starts it over (see forward()).
    uint64_t stochasticGeneration = UINT64_MAX;
    // The mesh state the Stochastic history was built under (plan 3.3, 3.11.8): the mesh
    // generation and the MeshRenderSettings bytes of the last Stochastic frame, and whether that
    // frame had visible meshes. Only mesh frames read or write them (see forward()).
    uint64_t stochasticMeshGeneration = 0;
    MeshRenderSettings stochasticMeshSettings{};
    bool stochasticHistoryHasMeshes = false;
    bool stageTiming = false;
    // What lastStageTimings() returns before a forward pass exists: all NaN, invalid.
    ForwardStageTimings noTimings;
    // What lastMeshStageTimings() returns before a MeshPass exists.
    MeshStageTimings noMeshTimings;
    uint64_t frameCacheKey = 0;
    bool frameCacheValid = false;
    std::array<uint64_t, kMaxLights> progressiveKey{};
    std::array<uint32_t, kMaxLights> progressiveSamples{};
    ShadowFrameStats shadowStats;
    // Built on the first mergeLayersOnGpu().
    std::unique_ptr<EditPass> editPass;
    // Built on the first setSelectionHighlight(): merges the layers' selection masks
    // into one scene-wide mask on the GPU.
    std::unique_ptr<HighlightPass> highlightPass;
    // The highlight as setSelectionHighlight() stored it; enabled == 0 is none. Any
    // scene change ends it (dropHighlight()).
    HighlightSettings highlight;
    // Gaussians per layer of the last mergeLayersOnGpu(), in layer order: the layers'
    // ranges in the merged scene, which setSelectionHighlight() checks its masks
    // against. Empty unless the scene is that merge; every other scene change clears it.
    std::vector<uint32_t> mergedLayerCounts;
    // Whether the last content change left the acceleration structure's layout
    // alone (the same Gaussian count and parameter streams), so a refit brings it
    // current. Every other change clears it: a rebuild is the only safe answer.
    bool refitEligible = false;
    uint64_t boundsEdits = 0; // setSceneBounds() changes (the shadow focus reads them)

    bool sceneTracked() const
    {
        // A mesh-only scene has no Gaussian parameters that a caller could edit behind the
        // Renderer's back; its triangle edits reach the frame and progressive keys through
        // meshGeneration and visibilityGeneration, so its frames may reuse the caches (plan 3.3).
        if (!gaussianCloud)
        {
            return true;
        }
        return !gaussianCloud->borrowedParameters() && !viewsExposed;
    }
    uint64_t sceneKey() const
    {
        return sceneGeneration * 0x9E3779B97F4A7C15ull ^ contentEdits;
    }

    // Builds the shared acceleration structure unless it is known current.
    GaussianAccelerationStructure & sceneAccelerationStructure(bool tracked, float minAlpha = 1.0f / 255.0f)
    {
        VK_VALIDATE(device.features().rayQuery,
                    "Renderer: tracing rays needs ray query (DeviceFeatures::rayQuery), which this "
                    "device does not have enabled");
        if (!accelerationStructure)
        {
            accelerationStructure = std::make_unique<GaussianAccelerationStructure>(device, shaderDir);
            accelerationValid = false;
        }
        // A merge that kept the Gaussian count and layout only changed parameters:
        // a refit brings the structure current without a rebuild.
        if (tracked && accelerationValid && accelerationKey != sceneKey() && refitEligible
            && accelerationStructure->minAlpha() == minAlpha
            && accelerationStructure->gaussianCount() == gaussianCloud->count()
            && accelerationStructure->refitsSinceBuild() < kMaxRefitsBeforeRebuild)
        {
            accelerationStructure->refit(gaussianCloud->views());
            accelerationKey = sceneKey();
            ++shadowStats.accelerationRefits;
        }
        // The structure is built for one alpha cutoff (shadow approximations vs
        // the exact bake/teacher): a different one is a rebuild.
        else if (!tracked || !accelerationValid || accelerationKey != sceneKey()
                 || accelerationStructure->minAlpha() != minAlpha)
        {
            accelerationStructure->build(gaussianCloud->views(), minAlpha);
            accelerationKey = sceneKey();
            accelerationValid = true;
            ++shadowStats.accelerationBuilds;
        }
        // Also when neither ran: the frame reports the structure's current count.
        shadowStats.accelerationRefitsSinceBuild = accelerationStructure->refitsSinceBuild();
        return *accelerationStructure;
    }
    ShadowSettings shadowSettings;
    std::vector<Light> lights;
    EnvironmentLight environment;
    LightingSettings lightingSettings;
    bool lightingEnabled = false;
    bool hasLitFrame = false;
    // Built on the first backward(), so forward-only use never needs
    // fp32 buffer atomics.
    std::unique_ptr<BackwardPass> backwardPass;
    std::string shaderDir;

    // Bumped whenever the scene's PARAMETERS are replaced (load/setGaussians)
    // or its storage/count changes (reserveGaussians/setGaussianCount). A
    // Differentiable forward records it; backward() refuses a mismatch, so
    // it can never differentiate a render of a scene that's since been
    // swapped out or resized. (Camera/flags need no such check: backward reuses the ones
    // ForwardPass recorded.)
    uint64_t sceneGeneration = 0;
    uint64_t differentiableGeneration = UINT64_MAX;
    // Sum of the storage generations of every cloud since replaced, so
    // Renderer::storageGeneration() never repeats a value across scenes.
    uint64_t storageGenerationBase = 0;

    VisibilityPass & ensureVisibilityPass()
    {
        if (!visibilityPass)
        {
            visibilityPass = std::make_unique<VisibilityPass>(device, shaderDir);
        }
        return *visibilityPass;
    }

    EditPass & ensureEditPass()
    {
        if (!editPass)
        {
            VK_VALIDATE(!shaderDir.empty(),
                        "Renderer::editPass: needs a shader directory "
                        "(initialize() with one)");
            editPass = std::make_unique<EditPass>(device, shaderDir);
        }
        return *editPass;
    }

    // Nothing rendered so far survives a change of the scene: readImage(),
    // imageView(), readLitImage() and the debug views throw until the next forward().
    // The shadow stats are kept, so the last frame's stats stay readable.
    void invalidateFrames()
    {
        differentiableGeneration = UINT64_MAX;
        hasRenderedFrame = false;
        hasLitFrame = false;
        frameCacheValid = false;
        progressiveKey.fill(0);
        progressiveSamples.fill(0);
        meshFrameActive = false;
        meshFrameDifferentiable = false;
    }

    // The triangle path of forward() (see Renderer::forward for the path selection).
    // checkMeshFrame() throws the named gates before any work. renderMeshLayer() runs
    // the opaque pass and its resolve, and returns false when nothing can render (no
    // forward pass, no camera, or an empty image). compositeMeshFrame() finishes the
    // frame once the splat stop (if any) has written S.
    void checkMeshFrame(RenderMode mode, bool blend) const;
    // The transparency mode a visible-mesh frame runs (plan 3.11.7): WeightedOIT only for a
    // Viewer frame with a visible BLEND primitive, and only when the settings ask for it. Others
    // run SortedLists, with one warning per settings change where the request was overridden.
    MeshTransparencyMode resolveTransparencyMode(RenderMode mode, bool blend);
    // `lit` also renders the lit opaque layer (plan 3.3) after the unlit one. `adaptive` renders the
    // opaque layer as the prepass of an adaptive (VRS) frame (plan 6), which shadeAdaptiveMesh() completes.
    bool renderMeshLayer(uint32_t width, uint32_t height, bool lit, bool adaptive);
    // True when an Adaptive frame can run here: the device enabled fragmentShadingRate and reports the
    // rate at the frame's sample count. Creates the MeshPass if needed.
    bool adaptiveMeshAvailable();
    // The rate image and the shaded passes of an adaptive frame (plan 6 steps 5-6). hasSplats is
    // the composite's flag: T = Tf when true, else T = 1 (for WeightedOIT, the segments are read only
    // when true). `lit` adds the lit shaded pass and the lit resolve (plan 3.3), which the lit shadows
    // and lighting read. `oit` selects the WeightedOIT rate weight.
    void shadeAdaptiveMesh(bool hasSplats, bool lit, bool oit);
    void compositeMeshFrame(RenderMode mode, bool hasSplats, uint32_t width, uint32_t height);
    // The layer the splat stop reads, valid until the next renderMeshLayer() or
    // renderTransparent(). withFragments is the transparent pass having run. A WeightedOIT frame
    // (meshFrameOit) gets the OIT layer, which has no fragments.
    MeshLayerInputs meshLayerInputs(RenderMode mode, bool withFragments) const;
    // The same layer with the lit triangle planes set (lit mesh frames only, plan 3.3). Valid
    // after renderMeshLayer(..., lit = true) and the lit transparent pass when withFragments.
    MeshLayerInputs litMeshLayerInputs(RenderMode mode, bool withFragments) const;

    // A scene change ends the selection highlight: the merged mask and the layer
    // ranges describe the scene that just changed. The caller applies the highlight
    // again (its settings and masks are not kept).
    void dropHighlight()
    {
        highlight.enabled = 0;
        mergedLayerCounts.clear();
    }

    // Records a change to the scene's content: everything derived from the old
    // content is stale. `refittable` says the change kept the acceleration
    // structure's layout (see refitEligible).
    void noteSceneEdit(bool refittable)
    {
        ++sceneGeneration;
        ++contentEdits;
        refitEligible = refittable;
        dropHighlight();
    }

    // Installs a freshly uploaded cloud in place of the current one.
    void replaceCloud(std::shared_ptr<GaussianCloud> cloud)
    {
        if (gaussianCloud)
        {
            storageGenerationBase += gaussianCloud->storageGeneration();
        }
        gaussianCloud = std::move(cloud);
        ++sceneGeneration;
        viewsExposed = false; // views of the old cloud say nothing about this one
        refitEligible = false;
        dropHighlight();
    }

    // Whether the last forward() was a completed Differentiable run of the
    // current scene: what backward() differentiates and imageView() exposes.
    // The ForwardPass record catches what the generation cannot -- a
    // swapchain resize since (which also reallocates the image buffer).
    bool hasDifferentiableForward() const
    {
        // A mesh frame writes the output buffer, which is what imageView() exposes. It
        // has no splat run record to check.
        if (meshFrameActive)
        {
            return meshFrameDifferentiable;
        }
        if (!forwardPass || !gaussianCloud || differentiableGeneration != sceneGeneration)
        {
            return false;
        }
        const ForwardRunRecord & last = forwardPass->lastRun();
        return last.valid && last.completed && last.mode == ForwardMode::Differentiable;
    }

    // Whether the last forward() (either mode) completed on the current scene
    // at the current size: what renderDebugView() reads.
    bool hasCompletedForward() const
    {
        // The splat images are the ones a splat run wrote. A mesh frame without Gaussians
        // has none (its debug views are limited in renderDebugView), and a mesh frame with
        // Gaussians has the splat run's images, which the composite then extends. A mesh
        // frame whose chain ran with transparent fragments has the chain's images, and it
        // may have no cloud at all.
        if (meshFrameActive && !meshFrameHasSplats)
        {
            return false;
        }
        const bool chainRan = meshFrameActive && meshFrameHasSplats;
        if (!forwardPass || (!gaussianCloud && !chainRan) || !hasRenderedFrame
            || renderedGeneration != sceneGeneration)
        {
            return false;
        }
        const ForwardRunRecord & last = forwardPass->lastRun();
        return last.valid && last.completed;
    }

    // present(DebugView::Final) leaves the forward color image in
    // TRANSFER_SRC_OPTIMAL; the debug-view paths expect GENERAL (what forward()
    // leaves), so they restore it first.
    void restoreOutputToGeneral(VkCommandBuffer cmd)
    {
        if (outputInTransferSrc)
        {
            forwardPass->outputImage().transitionLayout(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                        VK_IMAGE_LAYOUT_GENERAL);
            outputInTransferSrc = false;
        }
    }

    // Shared precondition + lazy setup for both backward() overloads.
    BackwardPass & prepareBackward()
    {
        // Plan 3.8: forward-only with meshes. A mesh-only frame has no splat run record,
        // so this is checked here as well as through ForwardRunRecord::hasMeshLayer.
        if (meshFrameActive)
        {
            throw std::runtime_error("backward is not supported for frames with meshes in 1.2");
        }
        VK_VALIDATE(forwardPass && gaussianCloud,
                    "Renderer::backward: needs a shader directory and a loaded scene");
        VK_VALIDATE(hasDifferentiableForward(),
                    "Renderer::backward: no Differentiable forward() of the current scene to "
                    "differentiate -- call forward(RenderMode::Differentiable) first");
        if (!backwardPass)
        {
            backwardPass = std::make_unique<BackwardPass>(device, shaderDir);
        }
        gaussianCloud->ensureGradientBuffers();
        return *backwardPass;
    }

    Camera camera;
    DebugView debugView = DebugView::Final;
    bool hasRenderedFrame = false;
    // sceneGeneration at the last COMPLETED forward() of either mode
    // (UINT64_MAX while one runs or none ran). renderDebugView() refuses a
    // scene that has changed since.
    uint64_t renderedGeneration = UINT64_MAX;
    // present(DebugView::Final) leaves the forward color image in
    // TRANSFER_SRC_OPTIMAL; the debug-view paths expect GENERAL (what forward()
    // leaves), so they restore it first. Cleared by forward().
    bool outputInTransferSrc = false;
    bool flipUpAxis = false;
    // Full quality by default -- lowering this is opt-in.
    uint32_t maxSHDegree = kShDegree;

    // App-owned: the app creates this (glfwCreateWindowSurface) and
    // destroys it too, but only once onSurfaceRelease fires -- see teardown().
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    std::function<void()> onSurfaceRelease;

    // Declaration order matters: members are destroyed in reverse order, so the
    // image views go before the swapchain they were created from, and the present
    // semaphores go before both. The swapchain images are owned by the swapchain.
    OwnedSwapchain swapchain;
    std::vector<VkImage> swapchainImages;
    // One view per swapchain image -- needed for vkCmdBeginRendering's color
    // attachment (Dear ImGui's UI pass); the blit/clear path before it only
    // ever needed raw VkImage handles.
    std::vector<OwnedImageView> swapchainImageViews;
    // Presentation can still be waiting on a semaphore after the submitting
    // frame's fence signals. Reuse it only after acquiring the same image,
    // not when a CPU frame slot becomes available again.
    std::vector<OwnedSemaphore> presentReady;
    VkFormat swapchainFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D swapchainExtent{};

    // Optional app-supplied UI draw hook (Dear ImGui) -- see
    // Renderer::setUiRenderCallback.
    std::function<void(VkCommandBuffer)> uiRenderCallback;

    struct FrameContext
    {
        // One command pool per frame-in-flight (design rule 4): never reuse
        // Device::m_transferPool, which serves synchronous one-shot submissions
        // (uploads, downloads, edits, storage growth), not the render recording
        // path. cmd is allocated from pool and freed with it.
        OwnedCommandPool pool;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        OwnedSemaphore imageAvailable;
        OwnedFence inFlight;

        // present() bridge, created only when bridgeEnabled (see
        // createFrameContexts).
        OwnedSemaphore presentDone;
        OwnedFence bridgeFence;

        // Set when the consuming batch could not be submitted, so the
        // semaphore may still have a pending signal; destroyFrameContexts
        // leaks it instead of destroying it.
        bool imageAvailableOrphaned = false;
    };
    FrameContext frames[kMaxFramesInFlight];
    uint32_t currentFrame = 0;
    // True when graphicsQueue() and submitQueue() are different queues, so
    // present() must order submitQueue() work after its present batch.
    bool bridgeEnabled = false;
    // Set when present() fails after a successful acquire (the acquire semaphore may be
    // signaled with no waiter) or after the graphics submit but before the bridge/present
    // completed. The next present() rebuilds the swapchain and frame contexts before
    // touching any fence. Also set while recreateSwapchain() runs, so a failed swapchain
    // recreation is rebuilt by the next present().
    bool framesNeedRebuild = false;
    // Set when the debug visualizer could not follow the last forward resize. It is
    // rebuilt by ensureDebugTargets() before its next use.
    bool debugResizePending = false;

    bool surfaceAttached() const
    {
        return surface != VK_NULL_HANDLE;
    }

    void createSwapchain(uint32_t width, uint32_t height);
    void destroySwapchain();
    void createFrameContexts();
    void destroyFrameContexts();
    void recreateSwapchain(uint32_t width, uint32_t height);
    // Waits for Sabercat's queues, then destroys and recreates the swapchain and the frame
    // contexts. Clears framesNeedRebuild only if nothing throws.
    void rebuildFrames(uint32_t width, uint32_t height);
    // Waits for the queues Sabercat submits to: the graphics queue, then the submit queue
    // when it is a different queue. Results are ignored. This does not wait for queues the
    // host uses elsewhere, and it does not formally cover presentation-engine completion.
    void waitForQueues() noexcept;
    // Resizes the forward pass first; if that throws, nothing has changed and the
    // exception propagates. Then releases the mesh pass targets, then resizes the debug
    // visualizer. A throw there is caught and sets debugResizePending. Returns the size
    // of the forward image after the call, or the requested size when there is no
    // forward pass.
    VkExtent2D resizeTargets(uint32_t width, uint32_t height);
    // Rebuilds the debug visualizer at the forward size when a previous resize left it
    // behind. Waits for the queues first, since a frame in flight may read the display
    // images. A throw propagates and leaves debugResizePending set.
    void ensureDebugTargets();

    // Releases everything the renderer holds, in dependency order: waits for the
    // queues, the passes, the frame contexts and the swapchain, fires
    // onSurfaceRelease once, then shuts the device down. Safe to call more than
    // once, and safe on a device that never initialized or failed partway.
    void teardown() noexcept;

    ~Impl() noexcept;
};

void Renderer::Impl::createSwapchain(uint32_t width, uint32_t height)
{
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device.physicalDevice(), surface, &caps),
             "Failed to query surface capabilities");

    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device.physicalDevice(), surface, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(
        device.physicalDevice(), surface, &formatCount, formats.data());
    VK_VALIDATE(!formats.empty(), "Surface has no supported formats");

    uint32_t presentModeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(
        device.physicalDevice(), surface, &presentModeCount, nullptr);
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(
        device.physicalDevice(), surface, &presentModeCount, presentModes.data());

    // UNORM, not _SRGB: present() blits display-referred color straight in,
    // and an sRGB swapchain would encode it a second time (see surface_format.h).
    const VkSurfaceFormatKHR surfaceFormat = chooseSurfaceFormat(formats);
    if (isSrgbSurfaceFormat(surfaceFormat.format))
    {
        Logger::warning("Swapchain format is sRGB-encoded; display-referred color will be "
                        "encoded twice (no UNORM format offered by this surface)");
    }

    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR; // guaranteed available
    for (const auto & m : presentModes)
    {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR)
        {
            presentMode = m;
            break;
        }
    }

    VkExtent2D extent;
    if (caps.currentExtent.width != UINT32_MAX)
    {
        extent = caps.currentExtent;
    }
    else
    {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    // A minimized Win32 window reports 0x0; no swapchain can be built then.
    // present() skips such frames, so this only fires for an attach at 0x0.
    VK_VALIDATE(extent.width > 0 && extent.height > 0,
                "Renderer::attachSurface: the surface has no size (minimized?) -- attach it once "
                "it has one");

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount)
    {
        imageCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = surfaceFormat.format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;
    // TRANSFER_DST covers both the initial clear (vkCmdClearColorImage)
    // and the forward rasterizer's actual path: ForwardPass renders into its own offscreen
    // storage image (decision: keeps the rasterizer's format/usage
    // independent of whatever the swapchain surface happens to support) and
    // present() blits that in via vkCmdBlitImage, which also only needs
    // TRANSFER_DST on this side. No STORAGE_BIT needed here.
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // Graphics queue family presents too (validated in attachSurface), so a
    // single family owns the image -- no concurrent sharing needed.
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.preTransform = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = VK_NULL_HANDLE;

    VkSwapchainKHR rawSwapchain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(device.handle(), &createInfo, nullptr, &rawSwapchain),
             "Failed to create swapchain");
    // Adopted at once, so the swapchain is destroyed if anything below throws.
    swapchain = OwnedSwapchain(device.handle(), rawSwapchain);

    uint32_t actualImageCount = 0;
    vkGetSwapchainImagesKHR(device.handle(), swapchain.get(), &actualImageCount, nullptr);
    swapchainImages.resize(actualImageCount);
    vkGetSwapchainImagesKHR(device.handle(), swapchain.get(), &actualImageCount,
                            swapchainImages.data());

    presentReady.reserve(swapchainImages.size());
    for (size_t i = 0; i < swapchainImages.size(); ++i)
    {
        presentReady.push_back(makeSemaphore(device.handle(), "per-image presentation semaphore"));
    }

    swapchainFormat = surfaceFormat.format;
    swapchainExtent = extent;
    Logger::info("Swapchain " + std::to_string(extent.width) + "x" + std::to_string(extent.height)
                 + ", format " + surfaceFormatName(surfaceFormat.format) + ", color space "
                 + colorSpaceName(surfaceFormat.colorSpace));

    swapchainImageViews.reserve(swapchainImages.size());
    for (size_t i = 0; i < swapchainImages.size(); ++i)
    {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = swapchainImages[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = swapchainFormat;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.layerCount = 1;
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(device.handle(), &viewInfo, nullptr, &view),
                 "Failed to create swapchain image view");
        swapchainImageViews.emplace_back(device.handle(), view);
    }

    // Keep the offscreen render target's size in lockstep with the actual
    // swapchain extent (which may be clamped by surface capabilities and so
    // differ from the width/height the app asked for).
    resizeTargets(extent.width, extent.height);
}

VkExtent2D Renderer::Impl::resizeTargets(uint32_t width, uint32_t height)
{
    // The forward pass goes first. If it throws, nothing has changed yet and the
    // exception propagates to the caller.
    if (forwardPass)
    {
        forwardPass->resize(width, height);
    }
    if (meshPass)
    {
        meshPass->releaseTargets(); // the next mesh frame allocates at the new size
    }
    if (debugVisualizer)
    {
        // The forward pass has already moved, so a failure here does not undo it. The
        // visualizer is rebuilt by ensureDebugTargets() before its next use.
        try
        {
            debugVisualizer->resize(width, height);
            debugResizePending = false;
        }
        catch (...)
        {
            // Set first, so the rebuild stays scheduled even if the warning throws.
            debugResizePending = true;
            try
            {
                Logger::warning("Renderer::resizeTargets: the debug view could not follow the "
                                "resize and will be rebuilt on its next use");
            }
            catch (...)
            {
            }
        }
    }
    if (forwardPass)
    {
        const Image & image = forwardPass->outputImage();
        return VkExtent2D{image.getWidth(), image.getHeight()};
    }
    return VkExtent2D{width, height};
}

void Renderer::Impl::ensureDebugTargets()
{
    if (!debugResizePending || !debugVisualizer || !forwardPass)
    {
        return;
    }
    // A frame in flight may still read the display images, so wait before replacing them.
    waitForQueues();
    const Image & image = forwardPass->outputImage();
    debugVisualizer->resize(image.getWidth(), image.getHeight());
    debugResizePending = false;
}

// Callers wait for Sabercat's queues first. Destroying the presentReady semaphores and the
// swapchain after that wait does not formally cover the presentation engine's pending wait
// on presentReady. Only VK_EXT_swapchain_maintenance1 present fences would close that gap,
// so this is a documented residual.
void Renderer::Impl::destroySwapchain()
{
    presentReady.clear();
    swapchainImageViews.clear();
    swapchain.reset();
    swapchainImages.clear();
}

void Renderer::Impl::createFrameContexts()
{
    // The bridge exists only when present and the rest of the work are on
    // different queues. A single-queue device creates none of the bridge objects.
    bridgeEnabled = device.graphicsQueue() != device.submitQueue();

    for (auto & frame : frames)
    {
        frame.pool = makeCommandPool(device.handle(),
                                     device.graphicsQueueFamily(),
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                     "per-frame command pool");

        VkCommandBufferAllocateInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdInfo.commandPool = frame.pool.get();
        cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdInfo.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device.handle(), &cmdInfo, &frame.cmd),
                 "Failed to allocate per-frame command buffer");

        frame.imageAvailable = makeSemaphore(device.handle(), "imageAvailable semaphore");
        // Created signaled so the first wait() doesn't block forever.
        frame.inFlight = makeFence(device.handle(), true, "in-flight fence");

        if (bridgeEnabled)
        {
            frame.presentDone = makeSemaphore(device.handle(), "presentDone semaphore");
            // Created signaled for the same reason as inFlight.
            frame.bridgeFence = makeFence(device.handle(), true, "present bridge fence");
        }
    }
}

void Renderer::Impl::destroyFrameContexts()
{
    // Callers wait for Sabercat's queues to go idle first (waitForQueues). A
    // null owner is a no-op, so this is safe to call twice.
    for (auto & frame : frames)
    {
        frame.bridgeFence.reset();
        frame.presentDone.reset();
        frame.inFlight.reset();
        if (frame.imageAvailableOrphaned)
        {
            // The consuming batch never went in, so the semaphore may still be
            // signaled with a pending wait. Leak it rather than destroy it.
            frame.imageAvailable.release();
            frame.imageAvailableOrphaned = false;
        }
        frame.imageAvailable.reset();
        // Destroying the pool frees the command buffer allocated from it too.
        frame.pool.reset();
        frame.cmd = VK_NULL_HANDLE;
    }
    bridgeEnabled = false;
}

void Renderer::Impl::waitForQueues() noexcept
{
    // Waits only on the queues Sabercat submits to. It does not wait for queues the
    // host uses elsewhere, and it does not formally cover presentation-engine completion.
    // Results are ignored: this runs on teardown and rebuild paths that must not throw.
    if (device.graphicsQueue() != VK_NULL_HANDLE)
    {
        (void)vkQueueWaitIdle(device.graphicsQueue());
    }
    const VkQueue submit = device.submitQueue();
    if (submit != VK_NULL_HANDLE && submit != device.graphicsQueue())
    {
        (void)vkQueueWaitIdle(submit);
    }
}

void Renderer::Impl::recreateSwapchain(uint32_t width, uint32_t height)
{
    // Between destroySwapchain() and a successful createSwapchain() the swapchain is null.
    // Mark the frames for rebuild so that a throw in createSwapchain() makes the next
    // present() rebuild instead of acquiring on a null swapchain. A rebuild that was
    // already pending stays pending.
    const bool rebuildPending = framesNeedRebuild;
    framesNeedRebuild = true;
    waitForQueues();
    destroySwapchain();
    createSwapchain(width, height);
    framesNeedRebuild = rebuildPending;
}

void Renderer::Impl::rebuildFrames(uint32_t width, uint32_t height)
{
    // Destroy both before creating either. destroySwapchain and destroyFrameContexts
    // share no objects, createSwapchain does not read frame state, and
    // createFrameContexts does not read swapchain state.
    waitForQueues();
    destroySwapchain();
    destroyFrameContexts();
    createSwapchain(width, height);
    createFrameContexts();
    currentFrame = 0;
    framesNeedRebuild = false;
}

void Renderer::Impl::teardown() noexcept
{
    if (device.handle() != VK_NULL_HANDLE)
    {
        waitForQueues();
    }
    // Every GPU-resource-holding member is reset while the device (and its
    // VmaAllocator, which Buffer and Image destructors call back into) is still
    // alive. Passes that use the resources of other passes are reset first.
    sceneAS.reset();
    meshPass.reset();
    meshSet.reset();
    backwardPass.reset();
    visibilityPass.reset();
    accelerationStructure.reset();
    shadowPass.reset();
    relightPass.reset();
    forwardPass.reset();
    highlightPass.reset();
    editPass.reset();
    debugVisualizer.reset();
    gaussianCloud.reset();
    destroyFrameContexts();
    destroySwapchain();
    framesNeedRebuild = false;
    // Signal the app that it's safe to destroy the surface now: the
    // swapchain built from it is gone, and the instance it was created from
    // (still valid here -- device.shutdown() hasn't run yet) is about to go
    // away too. The app owns the handle; we just own the timing.
    if (surface != VK_NULL_HANDLE)
    {
        surface = VK_NULL_HANDLE;
        std::function<void()> release = std::move(onSurfaceRelease);
        onSurfaceRelease = nullptr;
        // The callback's captures must outlive the renderer. An exception is
        // swallowed because teardown() also runs from the destructor.
        try
        {
            if (release)
            {
                release();
            }
        }
        catch (...)
        {
        }
    }
    // Device::shutdown() tolerates a device that never initialized or failed
    // partway, and a second call, so this is safe on every path.
    try
    {
        device.shutdown();
    }
    catch (...)
    {
    }
}

Renderer::Impl::~Impl() noexcept
{
    // The passes and device go down here if shutdown() was never called. Idempotent.
    teardown();
}

Renderer::Renderer(uint32_t width, uint32_t height, DepthLayout depthLayout)
    : m_width(width), m_height(height), m_depthLayout(depthLayout), m_impl(std::make_unique<Impl>())
{
    Logger::info("Creating Sabercat differentiable renderer (" + std::to_string(width) + "x"
                 + std::to_string(height) + ")");
}

Renderer::~Renderer()
{
    // Tears down while m_impl is still reachable, so an onSurfaceRelease callback
    // that calls back into this renderer (for instance() to destroy its surface)
    // still works. Impl's destructor repeats the teardown as a no-op.
    if (m_impl)
    {
        m_impl->teardown();
    }
}

bool Renderer::initialize(const std::vector<const char *> & instanceExtensions,
                          bool enableValidation, const std::string & shaderDir)
{
    Logger::info("Renderer initialize");
    try
    {
        m_impl->device.initialize(instanceExtensions, enableValidation);
        if (!shaderDir.empty())
        {
            m_impl->shaderDir = shaderDir;
            m_impl->forwardPass = std::make_unique<ForwardPass>(m_impl->device, m_width, m_height,
                                                                shaderDir, m_depthLayout);
            m_impl->forwardPass->setSortSettings(m_impl->sortSettings);
            m_impl->forwardPass->setStageTimingEnabled(m_impl->stageTiming);
            m_impl->debugVisualizer =
                std::make_unique<DebugVisualizer>(m_impl->device, m_width, m_height, shaderDir);
        }
    }
    catch (const std::exception & e)
    {
        Logger::error(std::string("Renderer initialize FAILED: ") + e.what());
        return false;
    }
    return true;
}

void Renderer::initializeBorrowed(const VulkanContext & context,
                                  const EnabledDeviceFeatures & enabled,
                                  const std::string & shaderDir)
{
    Logger::info("Renderer initialize (borrowed device)");
    m_impl->device.adopt(context, enabled); // validates, throws on any problem
    if (!shaderDir.empty())
    {
        m_impl->shaderDir = shaderDir;
        m_impl->forwardPass = std::make_unique<ForwardPass>(m_impl->device, m_width, m_height,
                                                            shaderDir, m_depthLayout);
        m_impl->forwardPass->setSortSettings(m_impl->sortSettings);
        m_impl->forwardPass->setStageTimingEnabled(m_impl->stageTiming);
        m_impl->debugVisualizer =
            std::make_unique<DebugVisualizer>(m_impl->device, m_width, m_height, shaderDir);
    }
}

const VulkanContext & Renderer::vulkanContext() const
{
    return m_impl->device.context();
}

const EnabledDeviceFeatures & Renderer::enabledDeviceFeatures() const
{
    return m_impl->device.enabledFeatures();
}

bool Renderer::ownsDevice() const
{
    return m_impl->device.ownsContext();
}

Device & Renderer::sabercatDevice()
{
    if (!m_impl->device.context().valid())
    {
        throw std::runtime_error("Renderer::sabercatDevice: no device (initialize first)");
    }
    return m_impl->device;
}

void Renderer::shutdown()
{
    Logger::info("Renderer shutdown");
    // The passes are released while the device is alive, because Buffer and Image
    // destructors call into the VmaAllocator that Device::shutdown() frees. The
    // Renderer object outlives shutdown(), so this cannot wait for Impl's destructor.
    m_impl->teardown();
}

VkInstance Renderer::instance() const
{
    return m_impl->device.instance();
}

VkPhysicalDevice Renderer::physicalDevice() const
{
    return m_impl->device.physicalDevice();
}

VkDevice Renderer::device() const
{
    return m_impl->device.handle();
}

VkQueue Renderer::graphicsQueue() const
{
    return m_impl->device.graphicsQueue();
}

uint32_t Renderer::graphicsQueueFamily() const
{
    return m_impl->device.graphicsQueueFamily();
}

VkFormat Renderer::swapchainFormat() const
{
    return m_impl->swapchainFormat;
}

VkQueue Renderer::computeQueue() const
{
    return m_impl->device.submitQueue();
}

uint32_t Renderer::computeQueueFamily() const
{
    return m_impl->device.submitQueueFamily();
}

const DeviceFeatures & Renderer::deviceFeatures() const
{
    return m_impl->device.features();
}

void Renderer::setUiRenderCallback(std::function<void(VkCommandBuffer)> callback)
{
    // The callback draws inside vkCmdBeginRendering.
    VK_VALIDATE(!callback || m_impl->device.features().dynamicRendering,
                "Renderer::setUiRenderCallback: dynamicRendering is not enabled on this device "
                "(model B: declare EnabledDeviceFeatures::dynamicRendering)");
    m_impl->uiRenderCallback = std::move(callback);
}

void Renderer::attachSurface(VkSurfaceKHR surface, uint32_t width, uint32_t height,
                             std::function<void()> onSurfaceRelease)
{
    VK_VALIDATE(m_impl->device.swapchainEnabled(),
                "Renderer::attachSurface: VK_KHR_swapchain is not enabled on this device "
                "(model A: pass the windowing library's instance extensions to initialize(); "
                "model B: enable it and declare EnabledDeviceFeatures::swapchain)");
    VK_VALIDATE(m_impl->device.graphicsQueue() != VK_NULL_HANDLE,
                "Renderer::attachSurface: no graphics queue to present on (a borrowed "
                "compute-only context is headless)");
    // Refused before any state change below: a refusal leaves nothing set, so the
    // caller still owns the surface and onSurfaceRelease is never called.
    if (m_impl->device.graphicsQueueFamily() != m_impl->device.submitQueueFamily())
    {
        throw std::runtime_error(
            "Renderer::attachSurface: presenting needs the graphics queue in the submit queue's "
            "family, but the graphics queue is in family "
            + std::to_string(m_impl->device.graphicsQueueFamily())
            + " and the submit (compute) queue in family "
            + std::to_string(m_impl->device.submitQueueFamily())
            + " (Sabercat's images are exclusive to family "
            + std::to_string(m_impl->device.submitQueueFamily())
            + "); headless rendering still works");
    }
    // The logical device (and its queues) was already created headlessly in
    // initialize(), before this surface existed, so we couldn't select a
    // present-capable queue family up front. Validate the assumption that
    // the graphics family also presents (true for every desktop GPU/driver
    // this renderer targets) instead of picking a separate present queue.
    VK_VALIDATE(m_impl->device.supportsPresent(surface),
                "Graphics queue family does not support presenting to this surface");

    // `surface` is a non-dispatchable handle (an opaque pointer-sized
    // value under the hood) -- copying it is already as cheap as a move,
    // there's no owned resource to steal. onSurfaceRelease is the part
    // actually worth moving: it's a std::function that may own captured
    // state, and moving avoids copying that state (and a possible heap
    // allocation, if the captures don't fit std::function's inline buffer).
    m_impl->surface = surface;
    m_impl->onSurfaceRelease = std::move(onSurfaceRelease);

    const uint32_t previousWidth = m_width;
    const uint32_t previousHeight = m_height;
    bool swapchainBuilt = false;
    try
    {
        m_impl->createSwapchain(width, height);
        // createSwapchain's last statements resize forwardPass, meshPass and
        // debugVisualizer to the swapchain size, and it does not throw after them,
        // so from here on the catch has to roll those passes back.
        swapchainBuilt = true;
        // The swapchain extent is the size of the image: on Win32 it is the
        // window's real size whatever was requested here.
        m_width = m_impl->swapchainExtent.width;
        m_height = m_impl->swapchainExtent.height;
        m_impl->createFrameContexts();
    }
    catch (...)
    {
        // Undo the attach: the caller still owns the surface and onSurfaceRelease is
        // dropped uncalled. Frame contexts may be partly built, so wait before tearing
        // them down. The wait result is ignored because this path must not throw.
        m_impl->waitForQueues();
        m_impl->destroyFrameContexts();
        m_impl->destroySwapchain();
        m_impl->framesNeedRebuild = false;
        m_impl->surface = VK_NULL_HANDLE;
        m_impl->onSurfaceRelease = nullptr;
        if (swapchainBuilt)
        {
            // Roll the passes back to the pre-attach size and drop rendered state,
            // because createSwapchain already resized them to the swapchain. A failure
            // while resizing back is swallowed so the original exception propagates.
            // The reported size is read back from the forward image, so m_width and
            // m_height match the passes even when the rollback did not complete.
            try
            {
                m_impl->resizeTargets(previousWidth, previousHeight);
            }
            catch (...)
            {
                // The forward pass kept its size; the read-back below reports it.
            }
            VkExtent2D actual{previousWidth, previousHeight};
            if (m_impl->forwardPass)
            {
                const Image & image = m_impl->forwardPass->outputImage();
                actual = VkExtent2D{image.getWidth(), image.getHeight()};
            }
            m_impl->meshFrameActive = false;
            m_impl->differentiableGeneration = UINT64_MAX;
            m_impl->hasRenderedFrame = false;
            m_impl->hasLitFrame = false;
            m_width = actual.width;
            m_height = actual.height;
        }
        else
        {
            // createSwapchain threw before its resizes, so the passes were never touched.
            m_width = previousWidth;
            m_height = previousHeight;
        }
        throw;
    }
}

void Renderer::loadScene(const char * path)
{
    Logger::info("Loading Gaussian cloud from: " + std::string(path));
    std::shared_ptr<GaussianCloud> cloud = sabercat::loadScene(m_impl->device, path);
    cloud->uploadToGPU();
    m_impl->replaceCloud(std::move(cloud));
    const SceneBounds & bounds = m_impl->gaussianCloud->bounds();
    Logger::info("Loaded " + std::to_string(m_impl->gaussianCloud->count())
                 + " Gaussians (SH degree "
                 + std::to_string(m_impl->gaussianCloud->shDegree())
                 + (m_impl->gaussianCloud->antialiased() ? ", antialiased" : "")
                 + (bounds.valid ? ", focus radius " + std::to_string(bounds.focusRadius)
                                       + " of " + std::to_string(bounds.radius())
                                 : "")
                 + ")");
}

void Renderer::setCamera(const Camera & camera)
{
    m_impl->camera = camera;
}

void Renderer::setDebugView(DebugView view)
{
    m_impl->debugView = view;
}

void Renderer::setFlipUpAxis(bool flip)
{
    m_impl->flipUpAxis = flip;
}

void Renderer::setLODParams(const LODParams & params)
{
    // LOD changes what the forward pass keeps, so cached visibility depends
    // on it; LODParams is all 4-byte fields (no padding), so compare bytes.
    if (std::memcmp(&params, &m_impl->lodParams, sizeof(LODParams)) != 0)
    {
        m_impl->lodParams = params;
        ++m_impl->forwardSettingsEdits;
    }
    if (m_impl->forwardPass)
    {
        m_impl->forwardPass->setLODParams(params);
    }
}

void Renderer::setSortSettings(const SortSettings & settings)
{
    validateSortSettings(settings);
    // Every field is 4 bytes with no padding, so a byte compare is a field compare.
    if (std::memcmp(&settings, &m_impl->sortSettings, sizeof(SortSettings)) != 0)
    {
        m_impl->sortSettings = settings;
        ++m_impl->forwardSettingsEdits;
    }
    if (m_impl->forwardPass)
    {
        m_impl->forwardPass->setSortSettings(settings);
    }
}

const SortSettings & Renderer::sortSettings() const
{
    return m_impl->sortSettings;
}

void Renderer::setStageTimingEnabled(bool enabled)
{
    m_impl->stageTiming = enabled;
    if (m_impl->forwardPass)
    {
        m_impl->forwardPass->setStageTimingEnabled(enabled);
    }
    if (m_impl->meshPass)
    {
        m_impl->meshPass->setStageTimingEnabled(enabled);
    }
}

const ForwardStageTimings & Renderer::lastStageTimings() const
{
    return m_impl->forwardPass ? m_impl->forwardPass->lastStageTimings() : m_impl->noTimings;
}

const MeshStageTimings & Renderer::lastMeshStageTimings() const
{
    return m_impl->meshPass ? m_impl->meshPass->lastStageTimings() : m_impl->noMeshTimings;
}

void Renderer::setMaxSHDegree(uint32_t degree)
{
    m_impl->maxSHDegree = std::min(degree, kShDegree);
}

void Renderer::setAntialiased(bool antialiased)
{
    if (m_impl->gaussianCloud)
    {
        m_impl->gaussianCloud->setAntialiased(antialiased);
    }
}

bool Renderer::sceneAntialiased() const
{
    return m_impl->gaussianCloud && m_impl->gaussianCloud->antialiased();
}

void Renderer::setGaussians(const GaussianHostInput & input)
{
    VK_VALIDATE(input.count > 0, "Renderer::setGaussians: count must be > 0");
    VK_VALIDATE(input.means && input.scales && input.rotations && input.opacities
                    && input.shCoefficients,
                "Renderer::setGaussians: every array must be non-null");
    VK_VALIDATE(input.shDegree <= kShDegree, "Renderer::setGaussians: shDegree must be <= 3");

    auto cloud = std::make_shared<GaussianCloud>(m_impl->device);
    cloud->initialize(input.count);
    const size_t n = input.count;
    std::memcpy(cloud->positions().data(), input.means, n * 4 * sizeof(float));
    std::memcpy(cloud->scales().data(), input.scales, n * 4 * sizeof(float));
    std::memcpy(cloud->rotations().data(), input.rotations, n * 4 * sizeof(float));
    std::memcpy(cloud->opacities().data(), input.opacities, n * sizeof(float));
    std::memcpy(cloud->shCoefficients().data(), input.shCoefficients,
                n * kShCoefficientsPerGaussian * 4 * sizeof(float));
    cloud->setShDegree(input.shDegree);
    cloud->setAntialiased(input.antialiased);
    // Optional relightable streams.
    const auto copyOptional = [n](auto & dst, const float * src, size_t floatsPerGaussian)
    {
        if (src != nullptr)
        {
            dst.resize(n * floatsPerGaussian / (sizeof(dst[0]) / sizeof(float)));
            std::memcpy(dst.data(), src, n * floatsPerGaussian * sizeof(float));
        }
    };
    copyOptional(cloud->normals(), input.normals, 4);
    copyOptional(cloud->baseColorRoughness(), input.baseColorRoughness, 4);
    copyOptional(cloud->metallic(), input.metallic, 1);
    copyOptional(cloud->visibility(), input.visibility, kVisibilityCoefficients);
    cloud->computeBounds();
    cloud->uploadToGPU(input.capacity);
    m_impl->replaceCloud(std::move(cloud));
}

void Renderer::borrowGaussians(const BorrowedGaussians & scene)
{
    // Validate before touching anything: a rejected scene leaves the
    // current one in place.
    const uint32_t capacity = validateBorrowedGaussians(m_impl->device.physicalDevice(),
                                                        m_impl->device.handle(), scene);
    auto cloud = std::make_shared<GaussianCloud>(m_impl->device);
    cloud->borrow(scene.parameters, scene.gradients, scene.relight, capacity);
    cloud->setAntialiased(scene.antialiased);
    m_impl->replaceCloud(std::move(cloud));
}

bool Renderer::gaussiansBorrowed() const
{
    return m_impl->gaussianCloud && m_impl->gaussianCloud->borrowedParameters();
}

void Renderer::clearScene()
{
    if (!m_impl->gaussianCloud)
    {
        return; // no scene: nothing to clear
    }
    // Nothing rendered from the old scene survives: readImage(), imageView()
    // and readLitImage() throw until the next forward(), and present() clears.
    m_impl->invalidateFrames();
    m_impl->dropHighlight();
    m_impl->shadowStats = ShadowFrameStats{};
    m_impl->litUniforms = CameraUniforms{};
    // Derived from the old scene: the shared acceleration structure, the
    // baked visibility and the teacher samples (held by the visibility pass).
    m_impl->accelerationStructure.reset();
    m_impl->accelerationValid = false;
    m_impl->refitEligible = false;
    m_impl->visibilityPass.reset();
    // Frees the owned GPU buffers. A borrowed scene's buffers are the
    // application's and are left alone. storageGeneration() must still move
    // past every value the old scene reported, hence the +1.
    m_impl->storageGenerationBase += m_impl->gaussianCloud->storageGeneration() + 1;
    m_impl->gaussianCloud.reset();
    m_impl->viewsExposed = false;
    markSceneChanged();
    ++m_impl->sceneGeneration;
}

void Renderer::mergeLayersOnGpu(
    const std::vector<std::pair<const GaussianCloud *, LayerTransform>> & layers)
{
    // Validates every transform, and warns once per relight stream the merge drops.
    const MergedLayout layout = planLayerMerge(layers);
    VK_VALIDATE(layout.count > 0, "Renderer::mergeLayersOnGpu: the layers hold no Gaussians");
    for (const auto & layer : layers)
    {
        VK_VALIDATE(layer.first != m_impl->gaussianCloud.get(),
                    "Renderer::mergeLayersOnGpu: a layer is the renderer's current scene, "
                    "which the merge overwrites");
    }
    EditPass & pass = m_impl->ensureEditPass();

    // The current scene's buffers take the result when they can hold it with the
    // same relight streams. Otherwise the merge goes into a new cloud, installed
    // only once it has succeeded, so a throw leaves the old scene as it was.
    GaussianCloud * current = m_impl->gaussianCloud.get();
    const bool inPlace = current && !current->borrowedParameters()
                         && current->capacity() >= layout.count
                         && relightPresenceMatches(*current, layout.presence);
    std::shared_ptr<GaussianCloud> target;
    bool sameStructure = false;
    if (inPlace)
    {
        target = m_impl->gaussianCloud;
        sameStructure = target->count() == layout.count;
        // The write starts now: nothing derived from the old contents may be
        // reused, even if the merge throws partway through.
        m_impl->noteSceneEdit(false);
        m_impl->invalidateFrames();
        target->setCount(layout.count);
        target->setShDegree(layout.shDegree);
        target->setAntialiased(layout.antialiased);
        target->setBounds(SceneBounds{});
        dropHostCopy(*target);
    }
    else
    {
        target = std::make_shared<GaussianCloud>(m_impl->device);
        target->allocateGPU(layout.count, 0, layout.presence);
        target->setShDegree(layout.shDegree);
        target->setAntialiased(layout.antialiased);
    }

    pass.mergeLayers(layers, *target);

    if (!inPlace)
    {
        m_impl->replaceCloud(std::move(target));
    }
    m_impl->invalidateFrames();
    m_impl->noteSceneEdit(inPlace && sameStructure);
    // The layers' ranges in the merged scene, for setSelectionHighlight(). Set after
    // noteSceneEdit, which ends whatever ranges were there before.
    std::vector<uint32_t> counts;
    counts.reserve(layers.size());
    for (const auto & layer : layers)
    {
        counts.push_back(static_cast<uint32_t>(layer.first->count()));
    }
    m_impl->mergedLayerCounts = std::move(counts);
}

EditPass & Renderer::editPass()
{
    return m_impl->ensureEditPass();
}

void Renderer::setSelectionHighlight(const std::vector<BufferView> & layerMasks,
                                     const HighlightSettings & settings)
{
    if (settings.enabled == 0)
    {
        // Clearing a highlight that is not on changes nothing on screen.
        if (m_impl->highlight.enabled != 0)
        {
            m_impl->highlight.enabled = 0;
            m_impl->invalidateFrames();
        }
        return;
    }

    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::setSelectionHighlight: no scene loaded");
    VK_VALIDATE(!m_impl->mergedLayerCounts.empty(),
                "Renderer::setSelectionHighlight: the scene is not the result of "
                "mergeLayersOnGpu() (or a scene change ended that merge's layer ranges)");
    if (layerMasks.size() != m_impl->mergedLayerCounts.size())
    {
        throw std::invalid_argument(
            "Renderer::setSelectionHighlight: " + std::to_string(layerMasks.size())
            + " layer masks, but the last mergeLayersOnGpu() merged "
            + std::to_string(m_impl->mergedLayerCounts.size()) + " layers");
    }
    if (!m_impl->highlightPass)
    {
        VK_VALIDATE(!m_impl->shaderDir.empty(),
                    "Renderer::setSelectionHighlight: needs a shader directory "
                    "(initialize() with one)");
        m_impl->highlightPass = std::make_unique<HighlightPass>(m_impl->device, m_impl->shaderDir);
    }
    // The masks are checked before any GPU work. The highlight is stored only once
    // the merged mask is built, so a throw leaves the previous highlight as it was.
    m_impl->highlightPass->buildMergedMask(
        layerMasks, m_impl->mergedLayerCounts,
        static_cast<uint32_t>(m_impl->gaussianCloud->count()));
    m_impl->highlight = settings;
    m_impl->highlight.enabled = 1;
    // The visible image changes with the tint, so the rendered frame ends here.
    m_impl->invalidateFrames();
}

void Renderer::setImageSize(uint32_t width, uint32_t height)
{
    VK_VALIDATE(!m_impl->swapchain.valid(),
                "Renderer::setImageSize: a surface is attached -- the swapchain sets the size");
    VK_VALIDATE(width > 0 && height > 0, "Renderer::setImageSize: width and height must be > 0");
    if (width == m_width && height == m_height)
    {
        return;
    }
    // Resizing resets ForwardPass's run record, which is what invalidates
    // backward()/imageView(); readImage() needs a new forward as well. Nothing is
    // assigned until the passes have resized, so a throw leaves width(), height()
    // and the rest of the state unchanged.
    const VkExtent2D size = m_impl->resizeTargets(width, height);
    m_width = size.width;
    m_height = size.height;
    m_impl->meshFrameActive = false;
    m_impl->differentiableGeneration = UINT64_MAX;
    m_impl->hasRenderedFrame = false;
    m_impl->hasLitFrame = false;
}

bool Renderer::reserveGaussians(uint32_t capacity)
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::reserveGaussians: no scene loaded");
    if (!m_impl->gaussianCloud->reserve(capacity))
    {
        return false;
    }
    // The last forward's record holds the old handles.
    m_impl->refitEligible = false;
    ++m_impl->sceneGeneration;
    m_impl->dropHighlight();
    return true;
}

void Renderer::setGaussianCount(uint32_t count)
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::setGaussianCount: no scene loaded");
    m_impl->gaussianCloud->setCount(count);
    m_impl->refitEligible = false; // the count changed: the structure must be rebuilt
    ++m_impl->sceneGeneration;
    m_impl->dropHighlight();
}

uint32_t Renderer::gaussianCapacity() const
{
    return m_impl->gaussianCloud ? static_cast<uint32_t>(m_impl->gaussianCloud->capacity()) : 0;
}

uint64_t Renderer::storageGeneration() const
{
    return m_impl->storageGenerationBase
           + (m_impl->gaussianCloud ? m_impl->gaussianCloud->storageGeneration() : 0);
}

void Renderer::readGaussians(const GaussianHostOutput & out)
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::readGaussians: no scene loaded");
    GaussianCloud & cloud = *m_impl->gaussianCloud;
    VK_VALIDATE(out.count == cloud.count(), "Renderer::readGaussians: count mismatch");
    VK_VALIDATE(out.means && out.scales && out.rotations && out.opacities && out.shCoefficients,
                "Renderer::readGaussians: every array must be non-null");
    VK_VALIDATE(out.visibility == nullptr || cloud.relightViews().visibility.valid(),
                "Renderer::readGaussians: visibility requested but the scene has no visibility stream");
    cloud.downloadFromGPU();
    const size_t n = cloud.count();
    if (out.visibility != nullptr)
    {
        std::memcpy(out.visibility, cloud.visibility().data(), n * kVisibilityCoefficients * sizeof(float));
    }
    std::memcpy(out.means, cloud.positions().data(), n * 4 * sizeof(float));
    std::memcpy(out.scales, cloud.scales().data(), n * 4 * sizeof(float));
    std::memcpy(out.rotations, cloud.rotations().data(), n * 4 * sizeof(float));
    std::memcpy(out.opacities, cloud.opacities().data(), n * sizeof(float));
    std::memcpy(out.shCoefficients, cloud.shCoefficients().data(),
                n * kShCoefficientsPerGaussian * 4 * sizeof(float));
}

CameraUniforms Renderer::lastForwardCamera() const
{
    VK_VALIDATE(m_impl->hasCompletedForward(),
                "Renderer::lastForwardCamera: no completed forward() of the current scene -- "
                "call forward() first");
    return m_impl->forwardPass->lastRun().camera;
}

void Renderer::forward(RenderMode mode)
{
    // Path selection, in this one place. A visible mesh makes the frame a mesh frame: its
    // opaque layer is rendered first, the transparent pass runs when a visible BLEND
    // primitive exists, the splat chain reads those layers when Gaussians or fragments
    // exist, and the composite finishes the frame. Without a visible mesh the splat path
    // below runs unchanged.
    const bool meshFrame = m_impl->meshSet && m_impl->meshSet->visibleCount() > 0;
    const bool blend = meshFrame && meshHasVisibleBlend(*m_impl->meshSet, m_impl->meshMaterials);
    // The mesh timings describe this frame only, so a frame without a mesh pass reads as invalid.
    if (m_impl->meshPass)
    {
        m_impl->meshPass->resetStageTimings();
    }
    // The relight G-buffer is always splatted in the default order, so a lit
    // Viewer frame in a color-reordering mode would disagree with it. Refused
    // before any work. Differentiable runs always force the default sort (see
    // ForwardPass::run), so their lit frame agrees with the G-buffer and is not
    // refused.
    if (mode != RenderMode::Differentiable && m_impl->lightingEnabled
        && sortModeIncompatibleWithLighting(m_impl->sortSettings.mode))
    {
        throw std::runtime_error(
            std::string("Renderer::forward: sort mode '")
            + sortModeName(m_impl->sortSettings.mode)
            + "' cannot be combined with lighting (it changes the color order but not the "
              "G-buffer); disable lighting or choose the default, stable or tile-ray-depth "
              "sort mode");
    }

    if (meshFrame)
    {
        m_impl->checkMeshFrame(mode, blend);
    }
    // The transparency mode this frame runs (plan 3.11.7). SortedLists unless WeightedOIT was
    // asked for and applies.
    const MeshTransparencyMode transparency =
        meshFrame ? m_impl->resolveTransparencyMode(mode, blend)
                  : MeshTransparencyMode::SortedLists;
    const bool oit = transparency == MeshTransparencyMode::WeightedOIT;
    m_impl->meshFrameActive = false;
    m_impl->meshFrameHasSplats = false;
    m_impl->meshFrameHasFragments = false;
    m_impl->meshFrameOit = oit;

    const bool splats = m_impl->gaussianCloud && m_impl->gaussianCloud->count() > 0;
    // A lit frame with visible meshes renders the lit triangle layer and lights it (plan 3.3).
    const bool lit = meshFrame && m_impl->lightingEnabled;
    // The splat chain runs unless the frame is mesh-only without transparent fragments. Such a
    // frame composites the triangle layer alone, and lights it when lit.
    const bool chainRan = !meshFrame || splats || blend;
    // An adaptive (variable rate shading) mesh frame (plan 6, 8.10 P8). Viewer frames only, lit or unlit,
    // SortedLists or WeightedOIT, and not the Stochastic sort: its splat stop reads the opaque color before
    // the shaded pass writes it. Differentiable frames are forward-only and stay Off. Any other frame
    // renders as Off, with shadingRateActive 0. The device check comes last, so an Off frame never creates
    // the MeshPass for this reason alone.
    const bool adaptive = meshFrame && mode != RenderMode::Differentiable
                          && m_impl->meshSettings.shadingRate == 1
                          && m_impl->sortSettings.mode != SortMode::Stochastic
                          && m_impl->adaptiveMeshAvailable();
    if (meshFrame)
    {
        if (!m_impl->renderMeshLayer(m_width, m_height, lit, adaptive))
        {
            return;
        }
        m_impl->meshStats.effectiveTransparencyMode = static_cast<uint32_t>(transparency);
        if (oit)
        {
            // The accumulation pass clears its own targets every frame, so a frame after a mode
            // switch starts from nothing.
            m_impl->meshPass->renderTransparentOit(m_impl->meshMaterials, m_impl->meshInstanceFlags,
                                                   m_impl->meshStats);
        }
        if (!chainRan)
        {
            if (adaptive)
            {
                m_impl->shadeAdaptiveMesh(false, lit, false);
            }
            m_impl->compositeMeshFrame(mode, false, m_width, m_height);
            if (!lit)
            {
                return;
            }
        }
    }

    // A mesh-only frame with transparent fragments has no Gaussians, so it needs no cloud.
    const bool needsCloud = !meshFrame || splats;
    if (!m_impl->forwardPass || (needsCloud && !m_impl->gaussianCloud) || !m_impl->camera.valid())
    {
        return;
    }

    glm::mat4 worldToCamera = m_impl->camera.worldToCamera();
    // Camera's world-space translation (column 3 of cameraToWorld), for the
    // SH view direction.
    glm::vec3 cameraPosition = glm::vec3(m_impl->camera.cameraToWorld[3]);
    if (m_impl->flipUpAxis)
    {
        // A 180-degree rotation about world X: Y and Z are negated, the
        // determinant is +1 (a proper rotation, so handedness is kept), and
        // the scene is rotated rather than the camera's own axes. Depth stays
        // positive for anything in front of the camera. Applied to the raw
        // asset-space points before the camera views them -- post-multiplying
        // worldToCamera, since the shader applies it to the loaded means.
        // Covariance goes through the same matrix via a congruence transform
        // (W * Sigma * W^T in forward_project.slang), so splat shape and
        // orientation rotate consistently with position -- no shader changes.
        glm::mat4 rotation(1.0f);
        rotation[1][1] = -1.0f;
        rotation[2][2] = -1.0f;
        worldToCamera = worldToCamera * rotation;

        // The SH view direction must be expressed in the ASSET's own space,
        // because that's the space its SH coefficients were authored in --
        // and the shader computes it against the raw, unrotated mean. With
        // the rotation active, a Gaussian at asset-space P is viewed as R*P,
        // so the direction seen is (R*P - C). Mapping that back to asset
        // space (R is its own inverse, R^-1 = R) gives (P - R*C): the camera
        // position is what carries the rotation. Skipping this would mirror
        // every view-dependent highlight on flipped scenes.
        cameraPosition.y = -cameraPosition.y;
        cameraPosition.z = -cameraPosition.z;
    }

    CameraUniforms uniforms{};
    uniforms.worldToCamera = worldToCamera;
    uniforms.fx = m_impl->camera.fx;
    uniforms.fy = m_impl->camera.fy;
    uniforms.cx = m_impl->camera.cx;
    uniforms.cy = m_impl->camera.cy;
    uniforms.imageWidth = m_width;
    uniforms.imageHeight = m_height;
    uniforms.tilesX = dispatchGroups(m_width, kTileSize);
    uniforms.tilesY = dispatchGroups(m_height, kTileSize);
    uniforms.gaussianCount = splats ? static_cast<uint32_t>(m_impl->gaussianCloud->count()) : 0u;
    uniforms.shDegree = m_impl->maxSHDegree;
    uniforms.renderFlags = m_impl->gaussianCloud && m_impl->gaussianCloud->antialiased()
                               ? kRenderFlagAntialiased
                               : 0u;
    uniforms.cameraPositionWorld = glm::vec4(cameraPosition, 0.0f);

    // Stable's sticky keys are per Gaussian, so a new scene must not inherit the
    // previous scene's keys. Differentiable runs always use the default order.
    if (m_impl->sortSettings.mode == SortMode::Stable && mode != RenderMode::Differentiable
        && m_impl->stableGeneration != m_impl->sceneGeneration)
    {
        m_impl->forwardPass->resetStableSort();
        m_impl->stableGeneration = m_impl->sceneGeneration;
    }
    // The Stochastic history blends frames of one scene, so a new scene starts it
    // over. Differentiable runs never touch it.
    if (m_impl->sortSettings.mode == SortMode::Stochastic && mode != RenderMode::Differentiable
        && m_impl->stochasticGeneration != m_impl->sceneGeneration)
    {
        m_impl->forwardPass->resetStochastic();
        m_impl->stochasticGeneration = m_impl->sceneGeneration;
    }
    // The Stochastic history also holds the triangle layer of the frames it blended (plan 3.3,
    // 3.11.8). It restarts when the mesh generation (transforms and visibility), or any
    // MeshRenderSettings field (a transparency mode switch included), changes under a mesh frame.
    // It also restarts when a mesh frame starts or ends, because the history would then mix frames
    // with and without triangles. Frames without visible meshes never reach the comparison, so
    // their keys and results are unchanged.
    if (m_impl->sortSettings.mode == SortMode::Stochastic && mode != RenderMode::Differentiable)
    {
        bool restart = false;
        if (meshFrame)
        {
            const uint64_t generation = meshGeneration();
            restart = !m_impl->stochasticHistoryHasMeshes
                      || generation != m_impl->stochasticMeshGeneration
                      || std::memcmp(&m_impl->meshSettings, &m_impl->stochasticMeshSettings,
                                     sizeof(MeshRenderSettings))
                             != 0;
            m_impl->stochasticMeshGeneration = generation;
            m_impl->stochasticMeshSettings = m_impl->meshSettings;
        }
        else
        {
            restart = m_impl->stochasticHistoryHasMeshes;
        }
        m_impl->stochasticHistoryHasMeshes = meshFrame;
        if (restart)
        {
            m_impl->forwardPass->resetStochastic();
        }
    }

    const bool differentiable = mode == RenderMode::Differentiable;
    m_impl->differentiableGeneration = UINT64_MAX; // until this run completes
    m_impl->renderedGeneration = UINT64_MAX;       // until this run completes
    m_impl->outputInTransferSrc = false;           // run() leaves the color image in GENERAL
    // The selection highlight tints a Viewer forward's unlit color, after projection.
    // It needs no shadow-cache key: the lit G-buffer never reads that color, and the
    // shadow frame cache restores visibility, which the color does not feed.
    // Differentiable runs are never tinted, so they clear it.
    if (!differentiable && m_impl->highlight.enabled != 0 && m_impl->highlightPass && splats)
    {
        m_impl->forwardPass->setHighlight(
            m_impl->highlightPass->mergedMask().view(static_cast<uint32_t>(sizeof(uint32_t))),
            m_impl->highlight.tint);
    }
    else
    {
        m_impl->forwardPass->clearHighlight();
    }
    const CanonicalGaussianBufferViews views =
        splats ? m_impl->gaussianCloud->views() : CanonicalGaussianBufferViews{};
    const ForwardMode forwardMode =
        differentiable ? ForwardMode::Differentiable : ForwardMode::Viewer;
    if (!meshFrame)
    {
        m_impl->forwardPass->run(views, uniforms, ForwardStage::Rasterize, forwardMode);
    }
    else if (!chainRan)
    {
        // A mesh-only frame without transparent fragments: composited above, no splat chain.
    }
    else if (oit)
    {
        // WeightedOIT (plan 3.11.4, 3.11.7): no fragment lists, so no fragment stages and no
        // regrow. The splat chain runs only with Gaussians; a mesh-only frame composites alone.
        if (splats)
        {
            const MeshLayerInputs layer = m_impl->meshLayerInputs(mode, false);
            m_impl->forwardPass->run(views, uniforms, ForwardStage::Rasterize, forwardMode, &layer);
            if (m_impl->forwardPass->lastRegrowSubmissions() > 0)
            {
                m_impl->meshPass->invalidateStageTimings(); // an instance regrow re-ran the chain
            }
        }
    }
    else
    {
        // The transparent pass and the chain run together. When the fragment records overflow
        // the capacity, the capacity is raised to what the pass produced and both run again
        // (plan 3.0 overflow paragraph). The instance regrow inside run() is counted too.
        uint32_t regrowSubmissions = 0;
        bool fragmentRegrow = false;
        for (;;)
        {
            if (blend)
            {
                m_impl->meshPass->renderTransparent(m_impl->meshSettings, m_impl->meshMaterials,
                                                    m_impl->meshInstanceFlags, lit, m_impl->meshStats);
            }
            const MeshLayerInputs layer = m_impl->meshLayerInputs(mode, blend);
            m_impl->forwardPass->run(views, uniforms, ForwardStage::Rasterize, forwardMode, &layer);
            regrowSubmissions += m_impl->forwardPass->lastRegrowSubmissions();
            if (!blend
                || !m_impl->meshPass->growTransparentCapacity(
                    m_impl->forwardPass->lastFragmentCounts().raw,
                    m_impl->meshSettings.maxTransparentFragments))
            {
                break;
            }
            ++regrowSubmissions;
            fragmentRegrow = true;
        }
        // The re-run is not timed (plan 3.6, as for an instance regrow).
        if (fragmentRegrow)
        {
            m_impl->forwardPass->invalidateStageTimings();
        }
        if (regrowSubmissions > 0)
        {
            m_impl->meshPass->invalidateStageTimings();
        }
        const ForwardFragmentCounts & counts = m_impl->forwardPass->lastFragmentCounts();
        m_impl->meshStats.regrowSubmissions = regrowSubmissions;
        m_impl->meshStats.transparentFragments = blend ? counts.stored : 0u;
        m_impl->meshStats.droppedFragments = blend ? counts.dropped : 0u;
        m_impl->meshFrameHasFragments = blend && counts.stored > 0;
    }
    if (differentiable)
    {
        m_impl->differentiableGeneration = m_impl->sceneGeneration;
    }
    m_impl->hasRenderedFrame = true;
    m_impl->renderedGeneration = m_impl->sceneGeneration;
    if (meshFrame && chainRan)
    {
        // Plan 3.0 step 5: S (written by the splat chain, which also ran for a frame with
        // fragments and no Gaussians) plus the opaque layer. A WeightedOIT frame has S only when
        // Gaussians ran the chain. A frame without the chain was composed above.
        if (adaptive)
        {
            // The shaded passes write T0 (and T1 to T3 when lit) at the rate image; the composite below
            // reads T0, and the lit resolve runs before the lit shadows and lighting (plan 6 steps 5-6).
            // A WeightedOIT frame has splat segments only when the splat stop ran.
            m_impl->shadeAdaptiveMesh(oit ? splats : true, lit, oit);
        }
        m_impl->compositeMeshFrame(mode, oit ? splats : true, uniforms.imageWidth,
                                   uniforms.imageHeight);
    }

    // G-buffer + deferred lighting (relighting) over this run's sorted lists.
    m_impl->hasLitFrame = false;
    if (m_impl->lightingEnabled)
    {
        if (!m_impl->relightPass)
        {
            m_impl->relightPass = std::make_unique<RelightPass>(
                m_impl->device, uniforms.imageWidth, uniforms.imageHeight, m_impl->shaderDir);
        }
        else if (m_impl->relightPass->width() != uniforms.imageWidth
                 || m_impl->relightPass->height() != uniforms.imageHeight)
        {
            m_impl->relightPass->resize(uniforms.imageWidth, uniforms.imageHeight);
        }
        // A lit frame with visible meshes (plan 3.3): the splat walk reads the triangle layer too,
        // and layer B's visibility exists when a shadow mode is active. Without meshes the legacy
        // G-buffer runs unchanged.
        std::optional<MeshLayerInputs> litLayer;
        if (meshFrame)
        {
            litLayer.emplace(m_impl->litMeshLayerInputs(mode, chainRan && blend));
            const RelightBufferViews relight =
                splats ? m_impl->gaussianCloud->relightViews() : RelightBufferViews{};
            m_impl->relightPass->runGBufferMesh(chainRan ? m_impl->forwardPass.get() : nullptr,
                                                relight, *litLayer);
            m_impl->relightPass->setLayerBVisibility(m_impl->shadowSettings.mode != ShadowMode::None);
        }
        else
        {
            m_impl->relightPass->runGBuffer(*m_impl->forwardPass, m_impl->gaussianCloud->relightViews());
        }

        m_impl->litUniforms = uniforms;

        // Fill the shadowing lights' visibility layers (ray-traced or baked), then
        // optionally replace them with a debug view.
        const ShadowSettings & shadows = m_impl->shadowSettings;
        const bool shadowed = shadows.mode != ShadowMode::None;
        const bool debugView = shadows.debug != VisibilityDebug::Off;
        m_impl->shadowStats = ShadowFrameStats{};
        // The triangle layer as the mesh shadow passes read it (plan 3.3), and whether a traced
        // mesh shadow used the textured variant (MeshFrameStats::texturedShadowAlpha).
        MeshShadowFrame meshShadow;
        bool texturedUsed = false;
        if (meshFrame && litLayer.has_value())
        {
            meshShadow.meshSet = m_impl->meshSet.get();
            meshShadow.meshPass = m_impl->meshPass.get();
            meshShadow.layer = &*litLayer;
            meshShadow.materials = m_impl->meshMaterials.data();
            meshShadow.materialCount = static_cast<uint32_t>(m_impl->meshMaterials.size());
            meshShadow.instanceFlags = m_impl->meshInstanceFlags.data();
            meshShadow.instanceCount = static_cast<uint32_t>(m_impl->meshInstanceFlags.size());
            meshShadow.nearDepth = m_impl->meshSettings.nearDepth;
            meshShadow.meshShadowBias = m_impl->meshSettings.meshShadowBias;
            meshShadow.occlusionDepthBias = m_impl->meshSettings.occlusionDepthBias;
        }
        if (shadowed || debugView)
        {
            const bool needsRays = shadows.mode == ShadowMode::RayTraced
                                   || shadows.debug == VisibilityDebug::ErrorVsReference;
            VK_VALIDATE(!needsRays || m_impl->device.features().rayQuery,
                        "Renderer::forward: ShadowMode::RayTraced and VisibilityDebug::ErrorVsReference "
                        "need ray query, which this device does not have enabled -- use ShadowMode::PCSS");
            VisibilityPass & visibility = m_impl->ensureVisibilityPass();

            // Reuse across frames: only while every input is known unchanged.
            // The keys cover the scene (generation + markSceneChanged), the
            // bake, the forward settings, the camera uniforms (pose,
            // intrinsics, size, flags) and the shadow settings; a light's
            // progressive key adds that one light, the frame key all of them.
            const bool tracked = m_impl->sceneTracked() && shadows.cacheAcrossFrames != 0;
            const auto mix = [](uint64_t h, const void * data, size_t size)
            {
                const auto * bytes = static_cast<const unsigned char *>(data);
                for (size_t i = 0; i < size; ++i)
                {
                    h = (h ^ bytes[i]) * 0x100000001B3ull; // FNV-1a
                }
                return h;
            };
            uint64_t baseKey = 0xCBF29CE484222325ull;
            const uint64_t edits[4] = {m_impl->sceneKey(), m_impl->visibilityEdits,
                                       m_impl->forwardSettingsEdits, m_impl->boundsEdits};
            baseKey = mix(baseKey, edits, sizeof(edits));
            baseKey = mix(baseKey, &uniforms, sizeof(uniforms));
            baseKey = mix(baseKey, &shadows, sizeof(shadows));
            if (meshFrame)
            {
                // Plan 3.3: a lit frame with visible meshes keys its caches on the triangle layer
                // (transforms, visibility and the MeshRenderSettings bytes), so any edit to them
                // invalidates the cache. Without meshes these bytes are not mixed, and the keys
                // are the ones they were before.
                const uint64_t meshEdits[2] = {m_impl->meshSet->meshGeneration(),
                                               m_impl->meshSet->visibilityGeneration()};
                baseKey = mix(baseKey, meshEdits, sizeof(meshEdits));
                baseKey = mix(baseKey, &m_impl->meshSettings, sizeof(MeshRenderSettings));
            }
            uint64_t frameKey = mix(baseKey, m_impl->lights.data(), m_impl->lights.size() * sizeof(Light));
            const bool progressive = shadows.mode == ShadowMode::RayTraced && tracked
                                     && shadows.progressiveSamplesPerFrame > 0;
            const bool frameCacheable = tracked && !progressive && shadows.debug == VisibilityDebug::Off
                                        && shadows.mode != ShadowMode::External;

            if (frameCacheable && m_impl->frameCacheValid && m_impl->frameCacheKey == frameKey)
            {
                visibility.restoreCache(*m_impl->relightPass);
                if (meshFrame)
                {
                    m_impl->relightPass->restoreVisibilityB();
                }
                m_impl->shadowStats.reusedFrame = 1;
            }
            else
            {
                m_impl->relightPass->clearVisibility();
                if (meshFrame)
                {
                    // Layer B is not cleared by clearVisibility(): a mesh shadow that traces nothing
                    // (no TLAS) must leave it at one, not at the last frame's values.
                    m_impl->relightPass->clearVisibilityB();
                }
                const auto runRaysOrPCSS = [&](const ShadowSettings & settings, bool accumulate)
                {
                    glm::vec3 focusCenter = settings.focusCenter;
                    float focusRadius = settings.focusRadius;
                    if (focusRadius <= 0.0f)
                    {
                        // The splat focus sphere, united with the triangle bounds when the frame has
                        // meshes (plan 3.3). Without meshes it is the splat sphere, unchanged.
                        bool haveFocus = false;
                        if (splats && m_impl->gaussianCloud->bounds().valid)
                        {
                            focusCenter = m_impl->gaussianCloud->bounds().focusCenter;
                            focusRadius = m_impl->gaussianCloud->bounds().radius();
                            haveFocus = true;
                        }
                        if (meshFrame)
                        {
                            const SceneBounds meshBox = m_impl->meshSet->bounds();
                            if (meshBox.valid)
                            {
                                if (!haveFocus)
                                {
                                    focusCenter = meshBox.center();
                                    focusRadius = meshBox.radius();
                                    haveFocus = true;
                                }
                                else
                                {
                                    // The smallest sphere that holds both: a containment, or the
                                    // sphere through the two far sides.
                                    const glm::vec3 other = meshBox.center();
                                    const float otherRadius = meshBox.radius();
                                    const float d = glm::length(other - focusCenter);
                                    if (d + otherRadius <= focusRadius)
                                    {
                                        // The splat sphere already holds the mesh sphere.
                                    }
                                    else if (d + focusRadius <= otherRadius)
                                    {
                                        focusCenter = other;
                                        focusRadius = otherRadius;
                                    }
                                    else
                                    {
                                        const float united = 0.5f * (d + focusRadius + otherRadius);
                                        focusCenter += (other - focusCenter) * ((united - focusRadius) / d);
                                        focusRadius = united;
                                    }
                                }
                            }
                        }
                        VK_VALIDATE(haveFocus,
                                    "Renderer::forward: shadows need a focus -- the scene has no bounds "
                                    "(e.g. it is borrowed), so set ShadowSettings::focusCenter/focusRadius");
                    }
                    if (!m_impl->shadowPass)
                    {
                        m_impl->shadowPass = std::make_unique<ShadowPass>(m_impl->device, m_impl->shaderDir);
                    }
                    const GaussianAccelerationStructure * as = nullptr;
                    if (settings.mode == ShadowMode::RayTraced)
                    {
                        // A mesh-only frame has no splats, so it builds no Gaussian structure.
                        as = splats ? &m_impl->sceneAccelerationStructure(tracked, settings.rayMinAlpha)
                                    : nullptr;
                        if (meshFrame)
                        {
                            // The scene TLAS over the Gaussian BLAS and the triangle BLASes, current for
                            // this frame (plan 3.3). The rebuilds it makes are keyed on the mesh and
                            // Gaussian generations, so a repeated call costs nothing.
                            m_impl->sceneTriangles().update(
                                *m_impl->meshSet,
                                std::span<const MeshMaterialHost>(m_impl->meshMaterials.data(),
                                                                  m_impl->meshMaterials.size()),
                                as);
                            meshShadow.scene = m_impl->sceneAS.get();
                        }
                    }
                    const uint32_t n = std::max(settings.raySamplesPerAxis, 1u);
                    // Receivers traced per sample (one per rayDownsample block).
                    const uint32_t step = std::max(settings.rayDownsample, 1u);
                    const uint64_t pixels = static_cast<uint64_t>((uniforms.imageWidth + step - 1) / step)
                                            * ((uniforms.imageHeight + step - 1) / step);
                    for (size_t i = 0; i < m_impl->lights.size(); ++i)
                    {
                        if (m_impl->lights[i].castsShadows == 0)
                        {
                            continue;
                        }
                        const uint32_t layer = static_cast<uint32_t>(i);
                        if (settings.mode != ShadowMode::RayTraced && meshFrame)
                        {
                            // Both receiver layers of this light, with the triangles as blockers (plan 3.3).
                            m_impl->shadowPass->runPCSSMesh(
                                *m_impl->relightPass, uniforms,
                                splats ? m_impl->gaussianCloud->views() : CanonicalGaussianBufferViews{},
                                splats && m_impl->gaussianCloud->antialiased(), m_impl->lights[i], layer,
                                settings, focusCenter, focusRadius, meshShadow);
                            continue;
                        }
                        if (settings.mode != ShadowMode::RayTraced)
                        {
                            m_impl->shadowPass->runPCSS(*m_impl->relightPass, uniforms,
                                                        m_impl->gaussianCloud->views(),
                                                        m_impl->gaussianCloud->antialiased(),
                                                        m_impl->lights[i], layer, settings, focusCenter,
                                                        focusRadius);
                            continue;
                        }
                        uint32_t first = 0;
                        uint32_t count = n * n;
                        if (accumulate)
                        {
                            // Restart this light when anything it depends on changed;
                            // once converged, only re-resolve the sum (no rays).
                            const uint64_t lightKey = mix(baseKey, &m_impl->lights[i], sizeof(Light));
                            if (m_impl->progressiveKey[i] != lightKey)
                            {
                                m_impl->progressiveKey[i] = lightKey;
                                m_impl->progressiveSamples[i] = 0;
                            }
                            first = m_impl->progressiveSamples[i];
                            count = std::min(settings.progressiveSamplesPerFrame, n * n - first);
                            m_impl->progressiveSamples[i] += count;
                            if (m_impl->progressiveSamples[i] == n * n)
                            {
                                ++m_impl->shadowStats.convergedLights;
                            }
                            else
                            {
                                ++m_impl->shadowStats.pendingLights;
                            }
                        }
                        else
                        {
                            // A full trace overwrites this layer's running sum.
                            m_impl->progressiveKey[i] = 0;
                        }
                        if (meshFrame)
                        {
                            // Layer A and layer B, each traced for the same emitter samples (plan 3.3).
                            for (uint32_t receiver = 0; receiver < 2; ++receiver)
                            {
                                const bool textured = m_impl->shadowPass->runRayTracedMesh(
                                    *m_impl->relightPass, uniforms,
                                    splats ? m_impl->gaussianCloud->views() : CanonicalGaussianBufferViews{},
                                    meshShadow, m_impl->lights[i], layer, receiver, settings, focusRadius,
                                    first, count);
                                texturedUsed = texturedUsed || textured;
                            }
                            m_impl->shadowStats.emitterSamplesDispatched += 2 * pixels * count;
                            continue;
                        }
                        m_impl->shadowPass->runRayTraced(*m_impl->relightPass, uniforms,
                                                         m_impl->gaussianCloud->views(), *as,
                                                         m_impl->lights[i], layer, settings, focusRadius,
                                                         first, count);
                        m_impl->shadowStats.emitterSamplesDispatched += pixels * count;
                    }
                };

                // The reference for the |error| view, traced first and
                // set aside; the layers are then refilled by the chosen source.
                if (shadows.debug == VisibilityDebug::ErrorVsReference)
                {
                    ShadowSettings reference = shadows;
                    reference.mode = ShadowMode::RayTraced;
                    reference.raySamplesPerAxis = shadows.referenceSamplesPerAxis;
                    runRaysOrPCSS(reference, false);
                    visibility.snapshotReference(*m_impl->relightPass);
                    m_impl->relightPass->clearVisibility();
                }

                switch (shadows.mode)
                {
                case ShadowMode::None:
                    break; // every layer stays 1
                case ShadowMode::PCSS:
                case ShadowMode::RayTraced:
                    runRaysOrPCSS(shadows, progressive);
                    break;
                case ShadowMode::BakedSH:
                    if (!meshFrame)
                    {
                        visibility.splatBaked(*m_impl->forwardPass, uniforms, *m_impl->relightPass,
                                              m_impl->gaussianCloud->views(),
                                              m_impl->gaussianCloud->relightViews().visibility, m_impl->lights);
                    }
                    else if (splats)
                    {
                        // Layer A is the baked splat with the triangle layer's front rule; layer B is one
                        // (plan 3.3). The bake itself stays Gaussian-only.
                        if (!m_impl->shadowPass)
                        {
                            m_impl->shadowPass = std::make_unique<ShadowPass>(m_impl->device, m_impl->shaderDir);
                        }
                        m_impl->shadowPass->runBakedMesh(*m_impl->forwardPass, uniforms, *m_impl->relightPass,
                                                         m_impl->gaussianCloud->views(),
                                                         m_impl->gaussianCloud->relightViews().visibility,
                                                         m_impl->lights, meshShadow);
                    }
                    // A mesh-only frame has no baked stream: every layer stays one.
                    break;
                case ShadowMode::External:
                    VK_VALIDATE(m_impl->externalVisibility.buffer != VK_NULL_HANDLE,
                                "Renderer::forward: ShadowMode::External needs setExternalVisibility()");
                    visibility.copyExternal(*m_impl->relightPass, m_impl->externalVisibility);
                    if (meshFrame)
                    {
                        // External shares one buffer for both layers (plan 3.3, documented).
                        m_impl->relightPass->copyVisibilityToB();
                    }
                    break;
                }

                if (shadows.debug == VisibilityDebug::ErrorVsReference)
                {
                    visibility.applyErrorVsReference(*m_impl->relightPass);
                }
                else if (shadows.debug == VisibilityDebug::SampleLocations)
                {
                    visibility.markSampleLocations(*m_impl->relightPass);
                }

                m_impl->frameCacheValid = frameCacheable;
                if (frameCacheable)
                {
                    visibility.saveCache(*m_impl->relightPass);
                    if (meshFrame)
                    {
                        m_impl->relightPass->saveVisibilityB();
                    }
                    m_impl->frameCacheKey = frameKey;
                }
            }
        }
        if (meshFrame)
        {
            m_impl->meshStats.texturedShadowAlpha = texturedUsed ? 1u : 0u;
        }
        if (litLayer.has_value())
        {
            m_impl->relightPass->runLightingMesh(uniforms, m_impl->lights, m_impl->environment,
                                                 m_impl->lightingSettings,
                                                 /*resetVisibility=*/!(shadowed || debugView),
                                                 *litLayer);
        }
        else
        {
            m_impl->relightPass->runLighting(*m_impl->forwardPass, m_impl->lights,
                                             m_impl->environment, m_impl->lightingSettings,
                                             /*resetVisibility=*/!(shadowed || debugView));
        }
        m_impl->hasLitFrame = true;
    }
}

void Renderer::setLightingEnabled(bool enabled)
{
    m_impl->lightingEnabled = enabled;
}

bool Renderer::lightingEnabled() const
{
    return m_impl->lightingEnabled;
}

void Renderer::setLights(const std::vector<Light> & lights)
{
    VK_VALIDATE(lights.size() <= kMaxLights,
                "Renderer::setLights: at most " + std::to_string(kMaxLights) + " lights");
    m_impl->lights = lights;
}

const std::vector<Light> & Renderer::lights() const
{
    return m_impl->lights;
}

void Renderer::setEnvironment(const EnvironmentLight & environment)
{
    m_impl->environment = environment;
}

void Renderer::setLightingSettings(const LightingSettings & settings)
{
    m_impl->lightingSettings = settings;
}

const LightingSettings & Renderer::lightingSettings() const
{
    return m_impl->lightingSettings;
}

void Renderer::setShadowSettings(const ShadowSettings & settings)
{
    m_impl->shadowSettings = settings;
}

const ShadowSettings & Renderer::shadowSettings() const
{
    return m_impl->shadowSettings;
}

std::vector<float> Renderer::readLitImage()
{
    VK_VALIDATE(m_impl->hasLitFrame,
                "Renderer::readLitImage: the last forward() did not run with lighting enabled");
    const Buffer & lit = m_impl->relightPass->litBuffer();
    std::vector<float> out(lit.size() / sizeof(float));
    lit.download(out.data(), lit.size());
    return out;
}

BufferView Renderer::litImageView() const
{
    VK_VALIDATE(m_impl->relightPass, "Renderer::litImageView: no lit forward() yet");
    return m_impl->relightPass->litBuffer().view(sizeof(glm::vec4));
}

BufferView Renderer::visibilityView() const
{
    VK_VALIDATE(m_impl->relightPass, "Renderer::visibilityView: no lit forward() yet");
    return m_impl->relightPass->visibility().view(sizeof(float));
}

std::vector<float> Renderer::readVisibility()
{
    VK_VALIDATE(m_impl->hasLitFrame,
                "Renderer::readVisibility: the last forward() did not run with lighting enabled");
    const Buffer & visibility = m_impl->relightPass->visibility();
    std::vector<float> out(visibility.size() / sizeof(float));
    visibility.download(out.data(), visibility.size());
    return out;
}

std::vector<float> Renderer::readVisibilityLayerB()
{
    VK_VALIDATE(m_impl->hasLitFrame,
                "Renderer::readVisibilityLayerB: the last forward() did not run with lighting enabled");
    VK_VALIDATE(m_impl->relightPass->hasLayerBVisibility(),
                "Renderer::readVisibilityLayerB: the last forward() had no triangle layer B "
                "(a mesh frame with ShadowMode::None has none)");
    const Buffer & visibility = m_impl->relightPass->layerBVisibility();
    std::vector<float> out(visibility.size() / sizeof(float));
    visibility.download(out.data(), visibility.size());
    return out;
}

Renderer::GBufferData Renderer::readGBuffer()
{
    VK_VALIDATE(m_impl->hasLitFrame,
                "Renderer::readGBuffer: the last forward() did not run with lighting enabled");
    const RelightPass & pass = *m_impl->relightPass;
    GBufferData out;
    const auto read = [](const Buffer & b, std::vector<glm::vec4> & dst)
    {
        dst.resize(b.size() / sizeof(glm::vec4));
        b.download(dst.data(), b.size());
    };
    read(pass.gNormalDepth(), out.normalDepth);
    read(pass.gBaseRoughness(), out.baseRoughness);
    read(pass.gMetalAmbientCoverage(), out.metalAmbientCoverage);
    return out;
}

void Renderer::bakeVisibility(const VisibilityBakeSettings & settings)
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::bakeVisibility: no scene loaded");
    GaussianCloud & cloud = *m_impl->gaussianCloud;
    float rayLength = settings.rayLength;
    if (rayLength <= 0.0f)
    {
        VK_VALIDATE(cloud.bounds().valid,
                    "Renderer::bakeVisibility: the scene has no bounds (e.g. it is borrowed) -- set "
                    "VisibilityBakeSettings::rayLength");
        rayLength = 4.0f * cloud.bounds().radius();
    }
    const BufferView & visibility = cloud.ensureVisibilityStream();
    const bool tracked = m_impl->sceneTracked() && m_impl->shadowSettings.cacheAcrossFrames != 0;
    m_impl->ensureVisibilityPass().bake(cloud.views(), m_impl->sceneAccelerationStructure(tracked),
                                        visibility, settings, rayLength);
    ++m_impl->visibilityEdits; // BakedSH frames depend on the stream
}

uint32_t Renderer::generateTeacherSamples(const TeacherSettings & settings)
{
    VK_VALIDATE(m_impl->hasLitFrame,
                "Renderer::generateTeacherSamples: needs a lit forward() of the current scene first "
                "(setLightingEnabled(true))");
    const ShadowSettings & shadows = m_impl->shadowSettings;
    float focusRadius = shadows.focusRadius;
    if (focusRadius <= 0.0f)
    {
        const SceneBounds & bounds = m_impl->gaussianCloud->bounds();
        VK_VALIDATE(bounds.valid,
                    "Renderer::generateTeacherSamples: the scene has no bounds (e.g. it is borrowed) "
                    "-- set ShadowSettings::focusRadius");
        focusRadius = bounds.radius();
    }
    const bool tracked = m_impl->sceneTracked() && shadows.cacheAcrossFrames != 0;
    const GaussianAccelerationStructure & as = m_impl->sceneAccelerationStructure(tracked);
    return m_impl->ensureVisibilityPass().generateTeacherSamples(
        *m_impl->relightPass, m_impl->litUniforms, m_impl->gaussianCloud->views(), as, m_impl->lights,
        settings, shadows, focusRadius);
}

void Renderer::markSceneChanged()
{
    ++m_impl->contentEdits;
    // A user-declared edit says nothing about what changed, so it is never a refit.
    m_impl->refitEligible = false;
}

const ShadowFrameStats & Renderer::shadowFrameStats() const
{
    return m_impl->shadowStats;
}

BufferView Renderer::teacherSampleView() const
{
    VK_VALIDATE(m_impl->visibilityPass && m_impl->visibilityPass->samples(),
                "Renderer::teacherSampleView: no generateTeacherSamples() yet");
    BufferView view = m_impl->visibilityPass->samples()->view(sizeof(VisibilityTrainingSample));
    view.size = static_cast<VkDeviceSize>(m_impl->visibilityPass->sampleCount())
                * sizeof(VisibilityTrainingSample);
    return view;
}

std::vector<VisibilityTrainingSample> Renderer::readTeacherSamples()
{
    VK_VALIDATE(m_impl->visibilityPass && m_impl->visibilityPass->samples(),
                "Renderer::readTeacherSamples: no generateTeacherSamples() yet");
    std::vector<VisibilityTrainingSample> out(m_impl->visibilityPass->sampleCount());
    if (!out.empty())
    {
        m_impl->visibilityPass->samples()->download(out.data(), out.size() * sizeof(out[0]));
    }
    return out;
}

std::vector<uint32_t> Renderer::readTeacherSamplePixels()
{
    VK_VALIDATE(m_impl->visibilityPass && m_impl->visibilityPass->samplePixels(),
                "Renderer::readTeacherSamplePixels: no generateTeacherSamples() yet");
    std::vector<uint32_t> out(m_impl->visibilityPass->sampleCount());
    if (!out.empty())
    {
        m_impl->visibilityPass->samplePixels()->download(out.data(), out.size() * sizeof(out[0]));
    }
    return out;
}

uint32_t Renderer::teacherSmoothSampleCount() const
{
    return m_impl->visibilityPass ? m_impl->visibilityPass->smoothSampleCount() : 0u;
}

void Renderer::setExternalVisibility(const BufferView & visibility)
{
    m_impl->externalVisibility = visibility;
}

void Renderer::backward(const float * dLoss_dImage)
{
    backward(dLoss_dImage, static_cast<const float *>(nullptr));
}

void Renderer::backward(const BufferView & dLoss_dImage)
{
    backward(dLoss_dImage, BufferView{});
}

void Renderer::backward(const float * dLoss_dImage, const float * dLoss_dDepth)
{
    VK_VALIDATE(dLoss_dImage != nullptr, "Renderer::backward: null image gradient");
    VK_VALIDATE(dLoss_dDepth == nullptr || m_depthLayout != DepthLayout::None,
                "Renderer::backward: a depth gradient was given but the renderer was created with "
                "DepthLayout::None");
    m_impl->prepareBackward().run(*m_impl->forwardPass, dLoss_dImage, dLoss_dDepth,
                                  m_impl->gaussianCloud->gradientViews());
}

void Renderer::backward(const BufferView & dLoss_dImage, const BufferView & dLoss_dDepth)
{
    VK_VALIDATE(!dLoss_dDepth.valid() || m_depthLayout != DepthLayout::None,
                "Renderer::backward: a depth gradient was given but the renderer was created with "
                "DepthLayout::None");
    m_impl->prepareBackward().run(*m_impl->forwardPass, dLoss_dImage, dLoss_dDepth,
                                  m_impl->gaussianCloud->gradientViews());
}

std::vector<float> Renderer::readImage()
{
    VK_VALIDATE(m_impl->forwardPass && m_impl->hasRenderedFrame,
                "Renderer::readImage: nothing rendered yet");
    if (m_impl->meshFrameActive || m_impl->hasDifferentiableForward())
    {
        // A mesh frame's composite is in the output buffer too, for both modes.
        // Same values, already in the row-major layout: a plain buffer
        // download, no image layout transition.
        const Buffer & buffer = m_impl->forwardPass->outputBuffer();
        std::vector<float> out(buffer.size() / sizeof(float));
        buffer.download(out.data(), buffer.size());
        return out;
    }
    std::vector<glm::vec4> pixels = m_impl->forwardPass->downloadOutputImage();
    std::vector<float> out(pixels.size() * 4);
    std::memcpy(out.data(), pixels.data(), out.size() * sizeof(float));
    return out;
}

GaussianGradients Renderer::readGradients()
{
    VK_VALIDATE(m_impl->gaussianCloud && m_impl->gaussianCloud->hasGradientBuffers(),
                "Renderer::readGradients: no backward() has run on the current scene");
    return m_impl->gaussianCloud->downloadGradients();
}

BufferView Renderer::imageView() const
{
    VK_VALIDATE(m_impl->hasDifferentiableForward(),
                "Renderer::imageView: no Differentiable forward() of the current scene -- call "
                "forward(RenderMode::Differentiable) first");
    const Buffer & buffer = m_impl->forwardPass->outputBuffer();
    BufferView view;
    view.buffer = buffer.handle();
    view.offset = 0;
    view.size = buffer.size();
    view.stride = sizeof(glm::vec4);
    return view;
}

DepthLayout Renderer::depthLayout() const
{
    return m_depthLayout;
}

std::vector<float> Renderer::readDepth()
{
    VK_VALIDATE(m_depthLayout != DepthLayout::None,
                "Renderer::readDepth: the renderer was created with DepthLayout::None");
    VK_VALIDATE(!(m_impl->meshFrameActive && !m_impl->meshFrameHasSplats),
                "Renderer::readDepth: a frame with triangle meshes and no Gaussians has no depth "
                "layout (the splat stop does not run)");
    VK_VALIDATE(m_impl->hasDifferentiableForward(),
                "Renderer::readDepth: no Differentiable forward() of the current scene -- call "
                "forward(RenderMode::Differentiable) first");
    const Buffer & buffer = m_impl->forwardPass->depthBuffer();
    std::vector<float> out(buffer.size() / sizeof(float));
    buffer.download(out.data(), buffer.size());
    return out;
}

BufferView Renderer::depthView() const
{
    VK_VALIDATE(m_depthLayout != DepthLayout::None,
                "Renderer::depthView: the renderer was created with DepthLayout::None");
    VK_VALIDATE(!(m_impl->meshFrameActive && !m_impl->meshFrameHasSplats),
                "Renderer::depthView: a frame with triangle meshes and no Gaussians has no depth "
                "layout (the splat stop does not run)");
    VK_VALIDATE(m_impl->hasDifferentiableForward(),
                "Renderer::depthView: no Differentiable forward() of the current scene -- call "
                "forward(RenderMode::Differentiable) first");
    const Buffer & buffer = m_impl->forwardPass->depthBuffer();
    BufferView view;
    view.buffer = buffer.handle();
    view.offset = 0;
    view.size = buffer.size();
    view.stride = static_cast<uint32_t>(m_depthLayout) * sizeof(float);
    return view;
}

BufferView Renderer::renderDebugView(DebugView view, const DebugViewScales & scales)
{
    VK_VALIDATE(
        m_impl->forwardPass && m_impl->debugVisualizer,
        "Renderer::renderDebugView: the renderer was initialized without a shader directory");
    if (m_impl->meshFrameActive && !m_impl->meshFrameHasSplats)
    {
        // The splat chain did not run, so its buffers (projected, tile ranges, SH degrees)
        // may not exist. Final reads the composite and needs nothing else.
        VK_VALIDATE(m_impl->hasRenderedFrame && view == DebugView::Final,
                    "Renderer::renderDebugView: with triangle meshes and no Gaussians only "
                    "DebugView::Final is available (the other views need Gaussians in the same frame)");
    }
    else
    {
        VK_VALIDATE(m_impl->hasCompletedForward(),
                    "Renderer::renderDebugView: no completed forward() of the current scene -- call "
                    "forward() first");
    }
    // The SHDegree walk reads each tile entry's Gaussian, and a fragment entry has none
    // (plan 3.2). TileDensity needs no change: it counts every entry of the tile range.
    VK_VALIDATE(!(m_impl->meshFrameActive && m_impl->meshFrameHasFragments
                  && view == DebugView::SHDegree),
                "Renderer::renderDebugView: DebugView::SHDegree is not available for a frame with "
                "transparent mesh fragments, because its walk reads Gaussian entries only");
    // A WeightedOIT frame writes no depth image: tile_rasterize_mesh_oit has no depth output, and
    // zNear is not the Depth view's data (plan 3.11.8 names the front-segment depth instead, which
    // is not built in 1.2). Final, Alpha, TileDensity and SHDegree are available.
    VK_VALIDATE(!(m_impl->meshFrameActive && m_impl->meshFrameOit && view == DebugView::Depth),
                "Renderer::renderDebugView: DebugView::Depth is not available for a WeightedOIT "
                "frame (its splat stop writes no depth image)");
    VK_VALIDATE(static_cast<uint32_t>(view) <= static_cast<uint32_t>(DebugView::SHDegree),
                "Renderer::renderDebugView: unknown DebugView");
    VK_VALIDATE(scales.depth > 0.0f && scales.density > 0.0f,
                "Renderer::renderDebugView: the scales must be positive");
    const VkImageLayout layout = m_impl->outputInTransferSrc ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                             : VK_IMAGE_LAYOUT_GENERAL;
    m_impl->ensureDebugTargets();
    const Buffer & buffer = m_impl->debugVisualizer->renderHeadless(
        view, *m_impl->forwardPass, scales.depth, scales.density, layout);
    m_impl->outputInTransferSrc = false;
    return buffer.view(sizeof(glm::vec4));
}

std::vector<float> Renderer::readDebugView(DebugView view, const DebugViewScales & scales)
{
    const BufferView v = renderDebugView(view, scales);
    std::vector<float> out(v.size / sizeof(float));
    downloadView(m_impl->device, v, out.data(), v.size);
    return out;
}

CanonicalGaussianBufferViews Renderer::gaussianViews() const
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::gaussianViews: no scene loaded");
    // The caller can now write the parameters in place, so reuse across
    // frames (acceleration structure, cached shadows) stops for this scene.
    m_impl->viewsExposed = true;
    return m_impl->gaussianCloud->views();
}

CanonicalGaussianGradientViews Renderer::gradientViews() const
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::gradientViews: no scene loaded");
    m_impl->gaussianCloud->ensureGradientBuffers();
    return m_impl->gaussianCloud->gradientViews();
}

bool Renderer::backwardSupported() const
{
    return m_impl->device.features().shaderBufferFloat32AtomicAdd;
}

namespace internal
{

void recordPresentBlit(VkCommandBuffer cmd, VkImage source, uint32_t sourceWidth,
                       uint32_t sourceHeight, VkImage destination, uint32_t destinationWidth,
                       uint32_t destinationHeight)
{
    VkImageBlit blitRegion{};
    blitRegion.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blitRegion.srcSubresource.layerCount = 1;
    blitRegion.srcOffsets[1] = {static_cast<int32_t>(sourceWidth),
                                static_cast<int32_t>(sourceHeight), 1};
    blitRegion.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blitRegion.dstSubresource.layerCount = 1;
    blitRegion.dstOffsets[1] = {static_cast<int32_t>(destinationWidth),
                                static_cast<int32_t>(destinationHeight), 1};
    // NEAREST: always-supported per spec, and this is a same-size blit
    // in the common case (ForwardPass is kept in lockstep with the
    // swapchain extent) so filtering quality isn't in play anyway.
    // No color conversion is wanted: the source is display-referred and the
    // destination is UNORM, so the blit stores the values as they are.
    vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blitRegion, VK_FILTER_NEAREST);
}

} // namespace internal

// Display contract: every image this blits is already in display space. The
// forward color is sRGB-encoded (3DGS SH color, like the training photos),
// the lit output is display-encoded by the lighting pass, and the debug views
// are raw data shown as-is. The swapchain is therefore a UNORM format
// (chooseSurfaceFormat), so the blit stores these values unchanged. An _SRGB
// swapchain would encode them a second time, and everything would look washed out.
void Renderer::present()
{
    if (!m_impl->surfaceAttached())
    {
        return; // headless: nothing to present
    }
    if (m_impl->meshFrameActive && m_impl->meshFrameOit && m_impl->debugView == DebugView::Depth)
    {
        throw std::runtime_error("Renderer::present: DebugView::Depth is not available for a "
                                 "WeightedOIT frame (its splat stop writes no depth image)");
    }
    // A mesh frame without Gaussians has only the composite, so only the Final view can be
    // presented (see renderDebugView).
    if (m_impl->meshFrameActive && !m_impl->meshFrameHasSplats
        && m_impl->debugView != DebugView::Final)
    {
        throw std::runtime_error("Renderer::present: with triangle meshes and no Gaussians only "
                                 "DebugView::Final is available (the other views need Gaussians in the same frame)");
    }

    // The surface's current size decides the swapchain. A zero size means
    // minimized (Win32): there is nothing to show and no swapchain can be
    // built, so the frame is skipped and the app's width()/height() stay at
    // the last real size.
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                 m_impl->device.physicalDevice(), m_impl->surface, &caps),
             "Failed to query surface capabilities");
    if (caps.currentExtent.width == 0 || caps.currentExtent.height == 0)
    {
        return;
    }
    // Adopts the swapchain's extent as the renderer's size and drops what was
    // rendered at the old size. Shared by a plain recreate and a frame rebuild.
    const auto adoptSwapchainExtent = [this]()
    {
        m_width = m_impl->swapchainExtent.width;
        m_height = m_impl->swapchainExtent.height;
        m_impl->differentiableGeneration = UINT64_MAX;
        m_impl->hasRenderedFrame = false;
        m_impl->hasLitFrame = false;
    };
    // Recreates the swapchain and adopts its extent. The image the app just
    // rendered is at the old size and is gone, so the frame is not presented;
    // the next forward() uses the new size.
    const auto recreate = [this, &adoptSwapchainExtent]()
    {
        m_impl->recreateSwapchain(m_width, m_height);
        adoptSwapchainExtent();
    };
    // On Wayland currentExtent is "undefined" (UINT32_MAX) and the size comes
    // from the request, so there is nothing to compare against.
    if (caps.currentExtent.width != UINT32_MAX
        && (caps.currentExtent.width != m_impl->swapchainExtent.width
            || caps.currentExtent.height != m_impl->swapchainExtent.height))
    {
        recreate();
        return;
    }
    // A previous present() failed after the swapchain or frame state was touched.
    // Rebuild before any fence is waited on: the failed frame may hold a signaled
    // acquire semaphore or an in-flight batch that the rebuild drains.
    if (m_impl->framesNeedRebuild)
    {
        m_impl->rebuildFrames(m_width, m_height);
        adoptSwapchainExtent();
        return;
    }
    // Rebuilt before any fence is waited on or any semaphore is acquired, so a throw
    // here leaves the frame state untouched.
    if (m_impl->debugView != DebugView::Final)
    {
        m_impl->ensureDebugTargets();
    }

    Impl::FrameContext & frame = m_impl->frames[m_impl->currentFrame];
    VkDevice dev = m_impl->device.handle();

    // The bridge fence also covers the last bridge batch this slot submitted:
    // it must finish before presentDone is signaled again.
    VkFence waitFences[2] = {frame.inFlight.get(), frame.bridgeFence.get()};
    VK_CHECK(vkWaitForFences(dev, m_impl->bridgeEnabled ? 2u : 1u, waitFences, VK_TRUE,
                             UINT64_MAX),
             "Failed to wait for in-flight fence");

    uint32_t imageIndex = 0;
    VkResult acquireResult = vkAcquireNextImageKHR(dev,
                                                   m_impl->swapchain.get(),
                                                   UINT64_MAX,
                                                   frame.imageAvailable.get(),
                                                   VK_NULL_HANDLE,
                                                   &imageIndex);
    if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreate();
        return;
    }
    VK_VALIDATE(acquireResult == VK_SUCCESS || acquireResult == VK_SUBOPTIMAL_KHR,
                "Failed to acquire swapchain image");

    // Failure rules for everything below. The in-flight fence is reset only right
    // before the graphics submit, so a throw earlier leaves it signaled and the next
    // present() can wait on it. Recording flags (outputInTransferSrc) are rolled back
    // when the graphics batch was never submitted, because the barrier recorded for
    // it never runs. Once the graphics submit succeeds, the batch is in flight and
    // the catch waits for it before rethrowing. Every throw sets framesNeedRebuild.
    enum class Stage
    {
        Acquired,
        GraphicsSubmitted
    };
    Stage stage = Stage::Acquired;
    const bool outputInTransferSrcBefore = m_impl->outputInTransferSrc;
    try
    {
        VK_CHECK(vkResetCommandBuffer(frame.cmd, 0), "Failed to reset per-frame command buffer");

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(frame.cmd, &beginInfo),
                 "Failed to begin per-frame command buffer");

        VkImage image = m_impl->swapchainImages[imageIndex];

        VkImageSubresourceRange range{};
        range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        range.levelCount = 1;
        range.layerCount = 1;

        // No render pass / graphics pipeline here -- this library is pure
        // compute (see PERFORMANCE.md). ForwardPass renders into its own
        // offscreen storage image; this barrier just gets the swapchain image
        // ready to receive either that (via blit, once a frame has actually
        // been rendered) or a clear (the pre-forward()/headless fallback).
        VkImageMemoryBarrier toTransferDst{};
        toTransferDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransferDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toTransferDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransferDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransferDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransferDst.image = image;
        toTransferDst.subresourceRange = range;
        toTransferDst.srcAccessMask = 0;
        toTransferDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        // The acquire semaphore (imageAvailable) is waited at TRANSFER (see
        // waitStage below), and this barrier's srcStageMask must equal that stage
        // so the layout transition chains to the wait. TOP_OF_PIPE would not
        // chain and races the presentation engine.
        vkCmdPipelineBarrier(frame.cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &toTransferDst);

        if (m_impl->hasRenderedFrame && m_impl->forwardPass)
        {
            const Image * source = &m_impl->forwardPass->outputImage();
            if (m_impl->debugView == DebugView::Final && m_impl->hasLitFrame)
            {
                // The lit image (or its selected G-buffer channel).
                m_impl->relightPass->prepareLitForRead(frame.cmd);
                source = &m_impl->relightPass->litImage();
            }
            else if (m_impl->debugView == DebugView::Final)
            {
                m_impl->restoreOutputToGeneral(frame.cmd);
                m_impl->forwardPass->prepareOutputForRead(frame.cmd);
                m_impl->outputInTransferSrc = true;
            }
            else
            {
                m_impl->restoreOutputToGeneral(frame.cmd);
                const DebugViewScales scales;
                m_impl->debugVisualizer->record(frame.cmd, m_impl->debugView, *m_impl->forwardPass,
                                                scales.depth, scales.density, m_impl->currentFrame);
                source = &m_impl->debugVisualizer->displayImage(m_impl->currentFrame);
            }

            internal::recordPresentBlit(frame.cmd,
                                        source->getHandle(),
                                        source->getWidth(),
                                        source->getHeight(),
                                        image,
                                        m_impl->swapchainExtent.width,
                                        m_impl->swapchainExtent.height);
        }
        else
        {
            // Nothing rendered yet (no forward() call, no cloud loaded, or a
            // headless build with no shaderDir) -- clear so the window isn't
            // showing garbage.
            VkClearColorValue clearColor{};
            clearColor.float32[0] = 0.02f;
            clearColor.float32[1] = 0.02f;
            clearColor.float32[2] = 0.05f;
            clearColor.float32[3] = 1.0f;
            vkCmdClearColorImage(
                frame.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearColor, 1, &range);
        }

        if (m_impl->uiRenderCallback)
        {
            // The blit/clear above left the image in TRANSFER_DST_OPTIMAL;
            // vkCmdBeginRendering's color attachment needs COLOR_ATTACHMENT_
            // OPTIMAL. LOAD_OP_LOAD preserves what was just blitted/cleared --
            // the UI draws over it, not instead of it.
            VkImageMemoryBarrier toColorAttachment = toTransferDst;
            toColorAttachment.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toColorAttachment.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            toColorAttachment.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            // LOAD_OP_LOAD reads the blitted/cleared pixels, so the barrier must
            // also make them visible to color attachment reads (else syncval
            // reports READ_AFTER_WRITE at vkCmdBeginRendering).
            toColorAttachment.dstAccessMask =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(frame.cmd,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0,
                                 0,
                                 nullptr,
                                 0,
                                 nullptr,
                                 1,
                                 &toColorAttachment);

            VkRenderingAttachmentInfo colorAttachment{};
            colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            colorAttachment.imageView = m_impl->swapchainImageViews[imageIndex].get();
            colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo renderingInfo{};
            renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            renderingInfo.renderArea.extent = m_impl->swapchainExtent;
            renderingInfo.layerCount = 1;
            renderingInfo.colorAttachmentCount = 1;
            renderingInfo.pColorAttachments = &colorAttachment;

            vkCmdBeginRendering(frame.cmd, &renderingInfo);
            m_impl->uiRenderCallback(frame.cmd);
            vkCmdEndRendering(frame.cmd);
        }

        VkImageMemoryBarrier toPresent = toTransferDst;
        toPresent.oldLayout = m_impl->uiRenderCallback ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                                       : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        toPresent.srcAccessMask = m_impl->uiRenderCallback ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                                           : VK_ACCESS_TRANSFER_WRITE_BIT;
        toPresent.dstAccessMask = 0;
        vkCmdPipelineBarrier(frame.cmd,
                             m_impl->uiRenderCallback
                                 ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                                 : VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             1,
                             &toPresent);

        VK_CHECK(vkEndCommandBuffer(frame.cmd), "Failed to end per-frame command buffer");

        // This must stay equal to the srcStageMask of the first (toTransferDst)
        // barrier above.
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = frame.imageAvailable.ptr();
        submitInfo.pWaitDstStageMask = &waitStage;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &frame.cmd;
        // The imageAvailable wait orders this signal after the previous present
        // of imageIndex. The frame fence alone cannot establish that ordering.
        const VkSemaphore presentReady = m_impl->presentReady[imageIndex].get();
        // With the bridge, the same batch also signals presentDone, which the
        // bridge submit below consumes.
        const VkSemaphore signalSemaphores[2] = {presentReady, frame.presentDone.get()};
        submitInfo.signalSemaphoreCount = m_impl->bridgeEnabled ? 2u : 1u;
        submitInfo.pSignalSemaphores = signalSemaphores;

        // Reset only right before the submit that signals it (see the failure rules above).
        VK_CHECK(vkResetFences(dev, 1, frame.inFlight.ptr()), "Failed to reset in-flight fence");
        VK_CHECK(vkQueueSubmit(m_impl->device.graphicsQueue(), 1, &submitInfo,
                               frame.inFlight.get()),
                 "Failed to submit frame command buffer");
        stage = Stage::GraphicsSubmitted;

        if (m_impl->bridgeEnabled)
        {
            // Present bridge (two queues only). The present batch runs on
            // graphicsQueue(), while the other Sabercat work runs on submitQueue().
            // This batch waits presentDone, which the graphics submit signals, so
            // it cannot start until the present batch has finished. The batch has
            // no command buffers: it still performs its semaphore wait and signals
            // bridgeFence. The semaphore wait is what orders every later submission
            // on submitQueue() after the present batch: for vkQueueSubmit, the
            // wait's second synchronization scope, limited to the ALL_COMMANDS wait
            // stage, includes all commands later in submission order, and the
            // wait's second access scope makes the present batch's writes visible
            // to them. presentDone is consumed here exactly once, with no CPU wait.
            // bridgeFence is waited at the top of this slot's next use, so
            // presentDone is unsignaled again before the next graphics submit
            // signals it. Only this success path resets the fence and submits, so
            // the early returns above leave the bridge untouched.
            VK_CHECK(vkResetFences(dev, 1, frame.bridgeFence.ptr()),
                     "Failed to reset present bridge fence");

            const VkPipelineStageFlags bridgeWaitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo bridgeSubmit{};
            bridgeSubmit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            bridgeSubmit.waitSemaphoreCount = 1;
            bridgeSubmit.pWaitSemaphores = frame.presentDone.ptr();
            bridgeSubmit.pWaitDstStageMask = &bridgeWaitStage;
            bridgeSubmit.commandBufferCount = 0;
            VK_CHECK(vkQueueSubmit(m_impl->device.submitQueue(), 1, &bridgeSubmit,
                                   frame.bridgeFence.get()),
                     "Failed to submit present bridge");
        }

        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = &presentReady;
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = m_impl->swapchain.ptr();
        presentInfo.pImageIndices = &imageIndex;

        VkResult presentResult = vkQueuePresentKHR(m_impl->device.graphicsQueue(), &presentInfo);
        if (presentResult == VK_ERROR_OUT_OF_DATE_KHR || presentResult == VK_SUBOPTIMAL_KHR)
        {
            recreate();
        }
        else
        {
            if (presentResult != VK_SUCCESS)
            {
                // Rebuild on the next present(): this frame's bridge and presentReady
                // state is not known to be consistent.
                m_impl->framesNeedRebuild = true;
            }
            VK_VALIDATE(presentResult == VK_SUCCESS, "Failed to present swapchain image");
        }

        m_impl->currentFrame = (m_impl->currentFrame + 1) % kMaxFramesInFlight;
    }
    catch (...)
    {
        // This path must not throw.
        if (stage == Stage::Acquired)
        {
            m_impl->outputInTransferSrc = outputInTransferSrcBefore;
            // The recorded transition never ran; the next record() must start from UNDEFINED.
            if (m_impl->debugVisualizer)
            {
                m_impl->debugVisualizer->discardRecordedLayout(m_impl->currentFrame);
            }
            // A successful acquire left imageAvailable signaled with no waiter. This
            // batch consumes it once so the rebuild that follows can destroy it. If the
            // submit fails, the semaphore is leaked, not destroyed. This also covers a
            // failed graphics vkQueueSubmit, which leaves the semaphore state unchanged.
            try
            {
                const VkPipelineStageFlags consumeStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                VkSubmitInfo consumeSubmit{};
                consumeSubmit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                consumeSubmit.waitSemaphoreCount = 1;
                consumeSubmit.pWaitSemaphores = frame.imageAvailable.ptr();
                consumeSubmit.pWaitDstStageMask = &consumeStage;
                const VkResult consumeResult = vkQueueSubmit(m_impl->device.graphicsQueue(), 1,
                                                             &consumeSubmit, VK_NULL_HANDLE);
                if (consumeResult != VK_SUCCESS)
                {
                    frame.imageAvailableOrphaned = true;
                    Logger::warning("Renderer::present: the acquire semaphore could not be "
                                    "consumed after a failed present; one handle is leaked");
                }
            }
            catch (...)
            {
            }
        }
        else
        {
            // Graphics batch is in flight; with no bridge nothing else orders later
            // submitQueue() work after it, so wait on the host. Result ignored.
            vkWaitForFences(dev, 1, frame.inFlight.ptr(), VK_TRUE, UINT64_MAX);
        }
        m_impl->framesNeedRebuild = true;
        throw;
    }
}

uint32_t Renderer::gaussianCount() const
{
    return m_impl->gaussianCloud ? static_cast<uint32_t>(m_impl->gaussianCloud->count()) : 0;
}

SceneBounds Renderer::sceneBounds() const
{
    return m_impl->gaussianCloud ? m_impl->gaussianCloud->bounds() : SceneBounds{};
}

void Renderer::setSceneBounds(const SceneBounds & bounds)
{
    VK_VALIDATE(m_impl->gaussianCloud, "Renderer::setSceneBounds: no scene loaded");
    // Only the shadow focus reads the bounds, so a no-op change keeps the cache.
    if (!sameBounds(m_impl->gaussianCloud->bounds(), bounds))
    {
        ++m_impl->boundsEdits;
    }
    m_impl->gaussianCloud->setBounds(bounds);
}

uint32_t Renderer::sceneSHDegree() const
{
    return m_impl->gaussianCloud ? m_impl->gaussianCloud->shDegree() : 0;
}

uint32_t Renderer::lastInstanceCount() const
{
    return m_impl->forwardPass ? m_impl->forwardPass->lastInstanceCount() : 0;
}

MeshLoadResult Renderer::loadMeshes(const std::string & path)
{
    m_impl->device.requireMeshRendering();
    const std::shared_ptr<MeshScene> scene = readMeshes(path);
    for (const std::string & warning : scene->warnings)
    {
        Logger::warning(path + ": " + warning);
    }
    return addMeshes(*scene);
}

namespace
{

// The winding flag MeshSet derives for an instance: set when det(objectToWorld) < 0.
// The same double-precision expansion as MeshSet's instance record, so the two agree.
uint32_t instanceFlipFlags(const glm::mat4 & objectToWorld)
{
    double m[3][3]; // m[row][column]; glm stores columns
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
        {
            m[r][c] = static_cast<double>(objectToWorld[c][r]);
        }
    }
    const double cof00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const double cof01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    const double cof02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const double det = m[0][0] * cof00 + m[0][1] * cof01 + m[0][2] * cof02;
    return det < 0.0 ? mesh_gpu::kMeshInstanceFlipWindingBit : 0u;
}

} // namespace

MeshLoadResult Renderer::addMeshes(const MeshScene & scene)
{
    m_impl->device.requireMeshRendering();
    if (!m_impl->meshSet)
    {
        m_impl->meshSet = std::make_unique<MeshSet>(m_impl->device);
    }
    const MeshSceneRange range = m_impl->meshSet->addScene(scene);
    m_impl->meshSet->sync();
    m_impl->meshLoadWarnings = scene.warnings;
    // MeshSet appends one record per material and per instance, in this order.
    for (const Material & material : scene.materials)
    {
        MeshMaterialHost host;
        host.alphaMode = static_cast<uint32_t>(material.alphaMode);
        host.doubleSided = material.doubleSided != 0 ? 1u : 0u;
        m_impl->meshMaterials.push_back(host);
    }
    for (const MeshInstance & instance : scene.instances)
    {
        m_impl->meshInstanceFlags.push_back(instanceFlipFlags(instance.objectToWorld));
    }
    MeshLoadResult result;
    result.firstInstance = range.firstInstance;
    result.instanceCount = range.instanceCount;
    return result;
}

void Renderer::clearMeshes()
{
    if (m_impl->meshSet)
    {
        m_impl->meshSet->clear();
    }
    m_impl->meshMaterials.clear();
    m_impl->meshInstanceFlags.clear();
    m_impl->meshLoadWarnings.clear();
}

uint32_t Renderer::meshInstanceCount() const
{
    return m_impl->meshSet ? m_impl->meshSet->instanceCount() : 0;
}

void Renderer::setMeshInstanceTransform(uint32_t instance, const glm::mat4 & objectToWorld)
{
    if (instance >= meshInstanceCount())
    {
        throw std::out_of_range("Renderer::setMeshInstanceTransform: instance "
                                + std::to_string(instance) + " is out of range ("
                                + std::to_string(meshInstanceCount()) + " mesh instances)");
    }
    m_impl->meshSet->setInstanceTransform(instance, objectToWorld);
    m_impl->meshInstanceFlags[instance] = instanceFlipFlags(objectToWorld);
}

void Renderer::setMeshInstanceVisible(uint32_t instance, bool visible)
{
    if (instance >= meshInstanceCount())
    {
        throw std::out_of_range("Renderer::setMeshInstanceVisible: instance "
                                + std::to_string(instance) + " is out of range ("
                                + std::to_string(meshInstanceCount()) + " mesh instances)");
    }
    m_impl->meshSet->setInstanceVisible(instance, visible);
}

void Renderer::setMeshRenderSettings(const MeshRenderSettings & settings)
{
    validateMeshRenderSettings(settings, m_impl->device.features().maxMsaaSamples);
    m_impl->meshSettings = settings;
    // The next run that overrides the request reports it again.
    m_impl->oitWarnedDifferentiable = false;
    m_impl->oitWarnedStochastic = false;
    m_impl->oitWarnedNoIndependentBlend = false;
}

const MeshRenderSettings & Renderer::meshRenderSettings() const
{
    return m_impl->meshSettings;
}

const MeshFrameStats & Renderer::meshFrameStats() const
{
    return m_impl->meshStats;
}

bool Renderer::meshesSupported() const
{
    return m_impl->device.meshRenderingSupported();
}

SceneBounds Renderer::meshBounds() const
{
    return m_impl->meshSet ? m_impl->meshSet->bounds() : SceneBounds{};
}

uint64_t Renderer::meshGeneration() const
{
    return m_impl->meshSet ? m_impl->meshSet->meshGeneration() : 0;
}

bool Renderer::hasVisibleTransparentMeshes() const
{
    return m_impl->meshSet && meshHasVisibleBlend(*m_impl->meshSet, m_impl->meshMaterials);
}

const std::vector<std::string> & Renderer::lastMeshLoadWarnings() const
{
    return m_impl->meshLoadWarnings;
}

const ForwardPass & Renderer::forwardPassForVerification() const
{
    if (!m_impl->forwardPass)
    {
        throw std::runtime_error("Renderer::forwardPassForVerification: no ForwardPass exists yet "
                                 "(initialize() with a shader directory first)");
    }
    return *m_impl->forwardPass;
}

MeshLayerReadback Renderer::readMeshLayer()
{
    if (!m_impl->meshFrameActive || !m_impl->meshPass)
    {
        throw std::runtime_error(
            "Renderer::readMeshLayer: the last forward() did not run the mesh path");
    }
    MeshLayerReadback out;
    m_impl->meshPass->readLayer(out);
    return out;
}

LitMeshLayerReadback Renderer::readLitMeshLayer()
{
    if (!m_impl->meshFrameActive || !m_impl->meshPass || !m_impl->hasLitFrame)
    {
        throw std::runtime_error(
            "Renderer::readLitMeshLayer: the last forward() was not a lit mesh frame");
    }
    LitMeshLayerReadback out;
    m_impl->meshPass->readLitLayer(out);
    // Layer A's emission plane is owned by the relight pass.
    const Buffer & emission = m_impl->relightPass->gEmission();
    out.emissionA.resize(emission.size() / sizeof(glm::vec4));
    emission.download(out.emissionA.data(), emission.size());
    return out;
}

OitLayerReadback Renderer::readOitLayer()
{
    if (!m_impl->meshFrameActive || !m_impl->meshFrameOit || !m_impl->meshPass)
    {
        throw std::runtime_error("Renderer::readOitLayer: the last forward() did not run in "
                                 "MeshTransparencyMode::WeightedOIT");
    }
    OitLayerReadback out;
    m_impl->meshPass->readOitLayer(out);
    return out;
}

MeshTransparentReadback Renderer::readTransparentFragments()
{
    if (!m_impl->meshFrameActive || !m_impl->meshPass || !m_impl->meshFrameHasFragments)
    {
        throw std::runtime_error("Renderer::readTransparentFragments: the last forward() had no "
                                 "transparent mesh fragments");
    }
    MeshTransparentReadback out;
    out.rawCount = m_impl->meshStats.transparentFragments + m_impl->meshStats.droppedFragments;
    m_impl->meshPass->readFragments(m_impl->meshStats.transparentFragments, out.fragments);
    return out;
}

void Renderer::setTransparentFragmentCapacityForTest(uint32_t capacity)
{
    if (capacity == 0)
    {
        throw std::invalid_argument("Renderer::setTransparentFragmentCapacityForTest: the "
                                    "capacity must be at least 1");
    }
    if (!m_impl->meshSet)
    {
        throw std::runtime_error("Renderer::setTransparentFragmentCapacityForTest: no mesh scene "
                                 "is loaded (loadMeshes() or addMeshes() first)");
    }
    if (!m_impl->meshPass)
    {
        m_impl->meshPass = std::make_unique<MeshPass>(m_impl->device, *m_impl->meshSet,
                                                      m_impl->shaderDir);
        m_impl->meshPass->setStageTimingEnabled(m_impl->stageTiming);
    }
    m_impl->meshPass->setTransparentFragmentCapacityForTest(capacity);
}

void Renderer::Impl::checkMeshFrame(RenderMode mode, bool blend) const
{
    // Plan 3.11.6: WeightedOIT is unlit in 1.2. It is checked before the lighting gate below, so
    // a lit OIT frame gets this message.
    if (blend && lightingEnabled
        && meshSettings.transparencyMode == MeshTransparencyMode::WeightedOIT)
    {
        throw std::runtime_error("WeightedOIT transparency is unlit only in 1.2; use "
                                 "MeshTransparencyMode::SortedLists with lighting");
    }
    // Lit meshes (plan 3.3). Differentiable frames are never lit with meshes: their gradients
    // are defined on the splat stop, and the lit path is not differentiable.
    if (lightingEnabled)
    {
        if (mode == RenderMode::Differentiable)
        {
            throw std::runtime_error("lit meshes are not supported in Differentiable forward passes: "
                                     "disable lighting, or use a Viewer forward for lit meshes");
        }
        // Every shadow mode lights the triangle layer (plan 3.3). The visibility debug views are not
        // extended to layer B in 1.2: they read and write layer A only, so they are refused here.
        if (shadowSettings.debug != VisibilityDebug::Off)
        {
            throw std::runtime_error("lit meshes with a visibility debug view are not supported in 1.2: "
                                     "the debug views read layer A only; use VisibilityDebug::Off");
        }
    }
    // Q9 (plan 3.2, 3.11.7): PixelWindow and Hybrid are refused for visible BLEND primitives.
    // Differentiable runs always use the Default order (ForwardPass::run), so only Viewer frames
    // can ask for one of those modes.
    if (mode != RenderMode::Differentiable)
    {
        const SortMode sort = sortSettings.mode;
        if (!sortModeCompatibleWithMeshes(sort, blend))
        {
            throw std::runtime_error(std::string("sort mode ") + sortModeName(sort)
                                     + " does not support transparent meshes: use Default, "
                                       "Stable, TileRayDepth or Stochastic");
        }
    }
}

bool sortModeCompatibleWithMeshes(SortMode mode, bool hasTransparentMeshes)
{
    return !hasTransparentMeshes || (mode != SortMode::PixelWindow && mode != SortMode::Hybrid);
}

MeshTransparencyMode Renderer::Impl::resolveTransparencyMode(RenderMode mode, bool blend)
{
    if (!blend || meshSettings.transparencyMode != MeshTransparencyMode::WeightedOIT)
    {
        return MeshTransparencyMode::SortedLists;
    }
    // Differentiable frames use the exact sorted layers, which the gradients are defined on
    // (plan 3.11.7).
    if (mode == RenderMode::Differentiable)
    {
        if (!oitWarnedDifferentiable)
        {
            Logger::warning("MeshTransparencyMode::WeightedOIT is not used by Differentiable forward "
                            "passes: they run SortedLists");
            oitWarnedDifferentiable = true;
        }
        return MeshTransparencyMode::SortedLists;
    }
    // Stochastic keeps its own per-sample fragment candidates (plan 3.11.7), so it ignores the
    // mode and reports SortedLists (one warning per settings change).
    if (sortSettings.mode == SortMode::Stochastic)
    {
        if (!oitWarnedStochastic)
        {
            Logger::warning("MeshTransparencyMode::WeightedOIT is not used with the Stochastic sort "
                            "mode: transparent meshes run SortedLists");
            oitWarnedStochastic = true;
        }
        return MeshTransparencyMode::SortedLists;
    }
    // The window modes are refused for visible BLEND primitives before this point.
    if (sortSettings.mode != SortMode::Default && sortSettings.mode != SortMode::Stable
        && sortSettings.mode != SortMode::TileRayDepth)
    {
        return MeshTransparencyMode::SortedLists;
    }
    // The OIT pass blends two color attachments with different states, which needs
    // independentBlend on the device. Without it the frame keeps the exact sorted layers.
    if (!device.enabledFeatures().independentBlend)
    {
        if (!oitWarnedNoIndependentBlend)
        {
            Logger::warning("WeightedOIT needs independentBlend; rendering with SortedLists");
            oitWarnedNoIndependentBlend = true;
        }
        return MeshTransparencyMode::SortedLists;
    }
    return MeshTransparencyMode::WeightedOIT;
}

MeshLayerInputs Renderer::Impl::meshLayerInputs(RenderMode mode, bool withFragments) const
{
    // Differentiable frames are forced to the Default order, which is the one with monotone
    // lists (ForwardPass::run).
    const SortMode effective =
        mode == RenderMode::Differentiable ? SortMode::Default : sortSettings.mode;
    if (meshFrameOit)
    {
        // The OIT layer has no fragment lists, so withFragments is false for it.
        return MeshLayerInputs::weightedOit(meshPass->opaqueView(),
                                            meshPass->oitFrontView(),
                                            meshPass->oitMiddleView(),
                                            meshPass->oitBehindView(),
                                            meshPass->oitZNearView(),
                                            meshSettings.occlusionDepthBias,
                                            effective == SortMode::Default);
    }
    BufferView fragments;
    BufferView counter;
    if (withFragments)
    {
        fragments = meshPass->fragmentView();
        counter = meshPass->fragmentCounterView();
    }
    MeshLayerInputs inputs(meshPass->opaqueView(),
                           meshPass->transmittanceView(),
                           meshSettings.occlusionDepthBias,
                           effective == SortMode::Default,
                           withFragments,
                           fragments,
                           counter);
    if (withFragments)
    {
        inputs.setFragmentTie(meshPass->fragmentTieView());
    }
    // T0 for the stochastic splat stop, which samples it; the other stops ignore it.
    inputs.setColor(meshPass->colorView());
    return inputs;
}

MeshLayerInputs Renderer::Impl::litMeshLayerInputs(RenderMode mode, bool withFragments) const
{
    MeshLayerInputs layer = meshLayerInputs(mode, withFragments);
    // The lit payload exists only when the lit transparent pass ran (the fragments).
    BufferView litExtra;
    if (withFragments)
    {
        litExtra = meshPass->litExtraView();
    }
    layer.setLit(meshPass->layerBView(0), meshPass->layerBView(1), meshPass->layerBView(2), litExtra);
    return layer;
}

bool Renderer::Impl::adaptiveMeshAvailable()
{
    if (!device.enabledFeatures().fragmentShadingRate)
    {
        return false;
    }
    if (!meshPass)
    {
        meshPass = std::make_unique<MeshPass>(device, *meshSet, shaderDir);
        meshPass->setStageTimingEnabled(stageTiming);
    }
    return meshPass->adaptiveSupported(meshSettings.msaaSamples);
}

void Renderer::Impl::shadeAdaptiveMesh(bool hasSplats, bool lit, bool oit)
{
    meshPass->renderShadingRate(meshSettings, hasSplats, oit, meshStats);
    meshPass->renderShadedColor(meshMaterials, meshInstanceFlags, lit);
    if (lit)
    {
        meshPass->renderShadedLit(meshMaterials, meshInstanceFlags);
        meshPass->renderLitResolve();
    }
}

bool Renderer::Impl::renderMeshLayer(uint32_t width, uint32_t height, bool lit, bool adaptive)
{
    meshFrameActive = false;
    // A zero-sized frame renders nothing.
    if (!forwardPass || !camera.valid() || width == 0 || height == 0)
    {
        return false;
    }
    differentiableGeneration = UINT64_MAX; // until this frame completes
    renderedGeneration = UINT64_MAX;

    if (!meshPass)
    {
        meshPass = std::make_unique<MeshPass>(device, *meshSet, shaderDir);
        meshPass->setStageTimingEnabled(stageTiming);
    }
    meshSet->sync();

    // The world-to-camera transform, built as forward() builds it, including the
    // up-axis flip (a proper rotation about world X).
    glm::mat4 worldToCamera = camera.worldToCamera();
    if (flipUpAxis)
    {
        glm::mat4 rotation(1.0f);
        rotation[1][1] = -1.0f;
        rotation[2][2] = -1.0f;
        worldToCamera = worldToCamera * rotation;
    }

    mesh_gpu::MeshFrameParams frame{};
    frame.worldToCamera = worldToCamera;
    frame.fx = camera.fx;
    frame.fy = camera.fy;
    frame.cx = camera.cx;
    frame.cy = camera.cy;
    frame.width = width;
    frame.height = height;
    frame.nearDepth = meshSettings.nearDepth;

    // The world camera position of the double-sided flip: the splat path's camera position,
    // with the up-axis flip applied as it is to the splat path (the asset space).
    glm::vec3 cameraPosition = glm::vec3(camera.cameraToWorld[3]);
    if (flipUpAxis)
    {
        cameraPosition.y = -cameraPosition.y;
        cameraPosition.z = -cameraPosition.z;
    }

    MeshFrameStats stats;
    if (adaptive)
    {
        // A lit adaptive frame shades its lit layer after the splat chain (shadeAdaptiveMesh).
        meshPass->renderPrepass(frame, meshSettings.msaaSamples, meshMaterials, meshInstanceFlags,
                                stats, lit, cameraPosition);
    }
    else
    {
        meshPass->renderLayer(frame, meshSettings.msaaSamples, meshMaterials, meshInstanceFlags, stats);
        if (lit)
        {
            meshPass->renderLitLayer(frame, meshSettings.msaaSamples, meshMaterials, meshInstanceFlags,
                                     cameraPosition);
        }
    }
    meshStats = stats;
    return true;
}

void Renderer::Impl::compositeMeshFrame(RenderMode mode, bool hasSplats, uint32_t width,
                                        uint32_t height)
{
    // The composite lands in the forward output image (present, debug views) and in the
    // output buffer (readImage, imageView). Both are the forward pass's own images.
    const Buffer & output = forwardPass->outputBuffer();
    if (meshFrameOit)
    {
        meshPass->compositeOit(width, height, hasSplats, forwardPass->outputImage(), output.handle(),
                               output.size(), meshStats);
    }
    else
    {
        meshPass->composite(width, height, hasSplats, forwardPass->outputImage(), output.handle(),
                            output.size());
    }
    hasRenderedFrame = true;
    outputInTransferSrc = false; // the composite leaves the image in GENERAL
    meshFrameHasSplats = hasSplats;
    meshFrameDifferentiable = mode == RenderMode::Differentiable;
    meshFrameActive = true;
}

} // namespace sabercat
