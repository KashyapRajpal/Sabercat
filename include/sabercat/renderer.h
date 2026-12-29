// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include "sabercat/buffer_view.h"
#include "sabercat/camera.h"
#include "sabercat/highlight_settings.h"
#include "sabercat/layer_transform.h"
#include "sabercat/lighting.h"
#include "sabercat/mesh.h"
#include "sabercat/render_config.h"
#include "sabercat/scene_bounds.h"
#include "sabercat/sort_settings.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sabercat
{

struct Camera;
struct LODParams;
struct GaussianGradients;
struct DeviceFeatures;
struct VulkanContext;
struct EnabledDeviceFeatures;
struct BorrowedGaussians;
class Device;
class EditPass;
class ForwardPass;

// What forward() renders for. Viewer honors the viewer-only knobs
// (setLODParams: geometry/appearance LOD, minScreenRadius); Differentiable
// pins them all off and saves the per-pixel state backward() needs. backward()
// only accepts a Differentiable forward. See ForwardMode for the mechanism.
enum class RenderMode
{
    Viewer,
    Differentiable,
};

// Host-side Gaussian arrays at the canonical strides (see docs/formats.md): means,
// scales, rotations (xyzw) as 4 floats per Gaussian (w/pad lane ignored on
// input), opacities 1 float, SH 16 coefficients x 4 floats (RGB + pad),
// band-ascending. Values are the ACTIVATED ones: linear scale, opacity in
// [0,1], normalized quaternion, raw SH.
struct GaussianHostInput
{
    uint32_t count = 0;
    const float * means = nullptr;
    const float * scales = nullptr;
    const float * rotations = nullptr;
    const float * opacities = nullptr;
    const float * shCoefficients = nullptr;
    uint32_t shDegree = 3;
    bool antialiased = false;
    // GPU storage to reserve, in Gaussians; max(count, capacity) is
    // allocated. 0 = exactly `count`. See reserveGaussians().
    uint32_t capacity = 0;
    // Optional relightable streams (null = absent; the relight
    // pass derives a default). normals and baseColorRoughness 4 floats per
    // Gaussian (unit normal + pad; linear rgb + roughness), metallic 1,
    // visibility kVisibilityCoefficients (mono SH, degree 3).
    const float * normals = nullptr;
    const float * baseColorRoughness = nullptr;
    const float * metallic = nullptr;
    const float * visibility = nullptr;
};

// Same layout, for readback. Every pointer must hold `count` Gaussians'
// worth of floats.
struct GaussianHostOutput
{
    uint32_t count = 0;
    float * means = nullptr;
    float * scales = nullptr;
    float * rotations = nullptr;
    float * opacities = nullptr;
    float * shCoefficients = nullptr;
    // Optional: kVisibilityCoefficients floats per Gaussian
    // (e.g. after bakeVisibility); throws if set and the scene has none.
    float * visibility = nullptr;
};

// What present() shows on screen. Debug channels read buffers ForwardPass
// already produces (or, for TileDensity, derives cheaply from tileRanges)
// -- none of them affect what forward() computes.
enum class DebugView
{
    Final,       // the rasterized color image (default)
    Alpha,       // coverage channel, grayscale
    Depth,       // frontmost-contributor depth, grayscale
    TileDensity, // instances-per-tile heatmap
    // Effective SH degree per pixel -- the blend-weighted mean of
    // the contributing Gaussians' (band-faded, so fractional) degrees, as a
    // blue(0) -> green -> yellow -> red(3) heatmap scaled by coverage.
    SHDegree,
};

// Display scales for the debug views. The defaults are the ones present() uses.
struct DebugViewScales
{
    float depth = 50.0f;   // Depth view: front depth / depth -> [0,1] grayscale
    float density = 64.0f; // TileDensity view: instances per tile / density -> [0,1] heat
};

// Frames-in-flight count (PERFORMANCE.md design rule 3): command buffers,
// per-frame descriptor sets, acquire semaphores and fences are duplicated this many
// times so the CPU can record frame N+1 while the GPU still works on frame
// N. Shared here rather than kept as a renderer.cpp-local constant because
// DebugVisualizer's own per-frame descriptor set/display image must use the
// exact same count to stay in lockstep with Renderer's frame index -- a
// mismatch would silently reopen the same "descriptor set in use by a
// pending command buffer" race N-buffering this constant exists to close.
// Present-wait semaphores are instead owned by individual swapchain images:
// completing a frame's submission does not prove its presentation is finished.
constexpr uint32_t kMaxFramesInFlight = 2;

// What loadMeshes() and addMeshes() added: the instance range of the new meshes,
// in the order the instances were appended.
struct MeshLoadResult
{
    uint32_t firstInstance = 0;
    uint32_t instanceCount = 0;
};

// Verification readback of the opaque layer of the last mesh frame (see
// Renderer::readMeshLayer()). Pixel (x, y) is at index y * width + x; color has four
// floats per pixel, RGBA.
struct MeshLayerReadback
{
    uint32_t width = 0;
    uint32_t height = 0;
    // dO, the linear view depth of the nearest covered sample. +inf where nothing is
    // covered (MeshOpaqueDC.x).
    std::vector<float> depth;
    // Covered samples over the sample count, 0 where nothing is covered (.y).
    std::vector<float> coverage;
    // The resolved opaque color T0, premultiplied by coverage, converted from fp16.
    std::vector<float> color;
};

// One stored transparent fragment of the last mesh frame (see
// Renderer::readTransparentFragments()). rgba is the display color and alpha as the
// fp16 records hold them (alpha already multiplied by the MSAA coverage), as float.
struct MeshFragmentReadback
{
    uint32_t x = 0;
    uint32_t y = 0;
    float depth = 0.0f; // linear camera depth d = -z
    float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t index = 0; // position of the record in the fragment buffer
};

// The stored fragments of the last mesh frame and the count the transparent pass
// produced. fragments.size() is the number stored, and rawCount minus that number was
// dropped at MeshRenderSettings::maxTransparentFragments. The fragments are in buffer
// order, which is nondeterministic: fragments written by the same atomic counter race
// have no fixed relative order.
struct MeshTransparentReadback
{
    uint32_t rawCount = 0;
    std::vector<MeshFragmentReadback> fragments;
};

// Verification readback of the lit triangle layer of the last lit mesh frame (plan 3.3, see
// Renderer::readLitMeshLayer()). Pixel (x, y) is at index y * width + x.
struct LitMeshLayerReadback
{
    uint32_t width = 0;
    uint32_t height = 0;
    // Layer A's fourth plane: (sum w emission rgb, 0), the transparent fragments' emission. Zero
    // for a frame without fragments.
    std::vector<glm::vec4> emissionA;
    // Layer B, divided by coverage (plan 3.3): B0 = (N.xyz, roughness), B1 = (base.rgb, metallic),
    // B2 = (emission.rgb, 0).
    std::vector<glm::vec4> layerB0;
    std::vector<glm::vec4> layerB1;
    std::vector<glm::vec4> layerB2;
    // Tf, the splat walk's front transmittance (plan 3.1.3). 1 where no splat is in front, and
    // everywhere in a mesh-only frame.
    std::vector<float> transmittance;
};

// Verification readback of the WeightedOIT layer of the last forward() that ran in that mode
// (see Renderer::readOitLayer()). Pixel (x, y) is at index y * width + x. Every vector is
// filled from the GPU, with fp16 values converted exactly to float.
struct OitLayerReadback
{
    uint32_t width = 0;
    uint32_t height = 0;
    // The resolved accum, RGBA (plan 3.11.2): the weighted premultiplied color sum and the
    // weight sum. Four floats per pixel. Coverage-weighted under MSAA (plan 3.11.5).
    std::vector<float> accum;
    // The resolved revealage, one float per pixel: the product of (1 - alpha) over the layers.
    std::vector<float> revealage;
    // The zNear image: the smallest linear depth of an OIT fragment, as float bits. +inf where
    // no OIT fragment reached the pixel.
    std::vector<float> zNear;
    // out0 = (C_f, T_f) and out1 = (M, T_m), four floats per pixel, and out2 = (1 - cov) * T_b,
    // one float per pixel, from tile_rasterize_mesh_oit. A frame without Gaussians has no splat
    // layer, so these hold the values the composite assumes then: (0, 0, 0, 1) for out0 and out1,
    // and 1 for out2.
    std::vector<float> front;
    std::vector<float> middle;
    std::vector<float> behind;
    // The counters of the frame (plan 3.11.8): NaN or inf fragments discarded by the
    // accumulation pass, and pixels whose accum overflowed fp16 in the composite.
    uint32_t oitRejectedFragments = 0;
    uint32_t oitOverflowPixels = 0;
    // The per-frame depth range the frame used (plan 3.11.2): the GPU's zLo and invRange, so a
    // reference can use the identical weight range. Filled by readOitLayer().
    float zLo = 0.0f;
    float invRange = 0.0f;
};

// Whether a sort mode can render a frame with visible meshes (plan 3.1.2, Q9). PixelWindow and
// Hybrid cannot order visible BLEND primitives (their window holds no fragment entries), so they
// are refused for such a frame, and the Viewer disables them then, as it does for lighting. Every
// mode renders opaque and MASK meshes, and every other mode renders BLEND meshes.
bool sortModeCompatibleWithMeshes(SortMode mode, bool hasTransparentMeshes);

// Differentiable 3D Gaussian Splatting renderer -- the reusable rendering core.
//
// It exposes a FORWARD pass (rasterize Gaussians into an image, for real-time
// viewing) and a BACKWARD pass (given the gradient of a loss w.r.t. the output
// image, accumulate gradients w.r.t. the Gaussian parameters). The optimizer,
// loss function, and training loop live in a SEPARATE trainer layer built on
// top of this class -- so a pure viewer app calls forward() only and links no
// training code.
//
// The renderer is windowing-agnostic: it depends on Vulkan only. Applications
// create their own window + surface (from instance()) and hand the surface
// back via attachSurface(). Initial Gaussian clouds are produced by a separate
// generation project and loaded here.
class Renderer
{
  public:
    // depthLayout fixes the per-pixel depth output for this renderer's life
    // (see DepthLayout and readDepth()); None writes nothing.
    Renderer(uint32_t width, uint32_t height, DepthLayout depthLayout = DepthLayout::None);
    ~Renderer();

    Renderer(const Renderer &) = delete;
    Renderer & operator=(const Renderer &) = delete;

    // Bring up the Vulkan core. Apps that will present pass the instance
    // extensions their windowing layer requires (e.g. from GLFW); leave empty
    // for headless/offscreen use. shaderDir must contain the compiled
    // forward-rasterizer *.comp.spv (see shaders/CMakeLists.txt's
    // sabercat_shaders target) -- leave empty to skip building the forward
    // pass (forward()/present() become no-ops), for tests that don't render.
    bool initialize(const std::vector<const char *> & instanceExtensions = {},
                    bool enableValidation = true, const std::string & shaderDir = "");

    // Bring up on a device the APPLICATION
    // created -- or another Renderer's (vulkanContext() +
    // enabledDeviceFeatures()), e.g. a second image size over the same
    // scene. `enabled` declares what the owner enabled at vkCreateDevice
    // (DeviceRequirements builds both); every handle and declaration is
    // checked first (validateBorrowedContext) and a failure throws
    // std::invalid_argument naming it. Sabercat creates its own allocator,
    // pools and pipelines on the device and destroys only those; the owner
    // keeps the context alive until shutdown() or destruction. A
    // compute-only context is enough headless; presenting needs the
    // graphics queue and a declared swapchain. Unlike initialize(), throws
    // instead of returning false.
    void initializeBorrowed(const VulkanContext & context, const EnabledDeviceFeatures & enabled,
                            const std::string & shaderDir);
    void shutdown();

    // This renderer's device, in the form initializeBorrowed()
    // takes. Valid after initialize()/initializeBorrowed().
    const VulkanContext & vulkanContext() const;
    const EnabledDeviceFeatures & enabledDeviceFeatures() const;
    // False when the device is borrowed (initializeBorrowed).
    bool ownsDevice() const;
    // The Sabercat Device this renderer runs on, for the host-side calls that
    // take one (loadScene, mergeLayers, ProjectIO::load, the writers' readers).
    // Valid after initialize()/initializeBorrowed(); throws std::runtime_error
    // otherwise. Borrowers must not shut it down -- shutdown() does that.
    Device & sabercatDevice();

    // Vulkan instance -- the application creates its window surface from this.
    VkInstance instance() const;

    // Raw Vulkan accessors for apps that need to hang their own rendering
    // off this device/queue -- Dear ImGui's Vulkan backend is the motivating
    // case (the borrowed-context seam, but for a same-process UI library
    // rather than another Vulkan library). Valid after initialize();
    // swapchainFormat() is only meaningful after attachSurface().
    VkPhysicalDevice physicalDevice() const;
    VkDevice device() const;
    VkQueue graphicsQueue() const;
    uint32_t graphicsQueueFamily() const;
    VkFormat swapchainFormat() const;

    // The queue every Sabercat submission goes to except present()'s
    // (the compute queue), for a consumer borrowing this device -- e.g.
    // the borrowed context's compute_queue. Submit work
    // that touches Sabercat's buffers HERE and no barriers or waits are
    // needed around Sabercat calls; see docs/library.md, synchronization
    // contract. The queue is externally synchronized: never submit to it
    // from another thread while a Renderer call is running.
    VkQueue computeQueue() const;
    uint32_t computeQueueFamily() const;
    // What the device was created with (fp32 atomics, subgroup size, ...).
    // A borrower cannot enable more features on a device it didn't create.
    const DeviceFeatures & deviceFeatures() const;

    // Lets an app draw its own UI (e.g. Dear ImGui) into the swapchain image
    // after present()'s blit, before the final present transition.
    // `callback` receives an already-recording command buffer and the
    // swapchain image already transitioned to
    // VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL inside an active
    // vkCmdBeginRendering scope (LOAD_OP_LOAD, so it draws over the existing
    // content) -- it should record draw commands only, not its own
    // begin/end-rendering or layout transitions. Pass an empty
    // std::function to remove the hook.
    void setUiRenderCallback(std::function<void(VkCommandBuffer)> callback);

    // Hand the renderer an app-created surface to present into; builds the
    // swapchain. The app retains ownership of the surface and must destroy
    // it itself -- but only once `onSurfaceRelease` fires. That happens
    // during shutdown() or destruction, whichever comes first, after the
    // swapchain built from the surface is torn down but before the renderer's
    // VkInstance is destroyed (surfaces must die before the instance that
    // created them).
    // Any throw (no swapchain support, no graphics queue, graphics and submit queues in
    // different families, a surface that cannot present, or a failed swapchain or
    // frame-context creation) leaves the renderer unattached: the caller still owns the
    // surface and must destroy it, and onSurfaceRelease is never called.
    void attachSurface(VkSurfaceKHR surface, uint32_t width, uint32_t height,
                       std::function<void()> onSurfaceRelease);

    // Load a Gaussian cloud from a file in any supported format (.ply, .splat,
    // .spz, .ksplat, .sog or a SOG meta.json, .gltf/.glb with
    // KHR_gaussian_splatting, or a sabercat-cloud-v1 directory /
    // manifest.json).
    // Throws std::runtime_error if the format is unsupported or the file is invalid.
    void loadScene(const char * path);

    // Camera used by subsequent forward()/backward() passes.
    void setCamera(const Camera & camera);

    // What present() shows. Purely a presentation choice -- switching it
    // doesn't re-run forward().
    void setDebugView(DebugView view);

    // Corrects the common COLMAP/INRIA 3DGS authoring convention (Y-down)
    // some pretrained/exported .ply scenes use, which otherwise renders
    // upside down in this renderer's Y-up convention (see docs/architecture.md). Rotates
    // the scene 180 degrees about the world X axis (Y and Z negated on the
    // world side of the world->camera transform), the textbook
    // COLMAP-to-OpenGL fix. It is a proper rotation, so the image is not
    // mirrored, and since the scene (not the camera's own axes) is rotated,
    // depth stays positive for points in front of the camera. View-dependent
    // color uses the camera position mapped by the same rotation, so SH
    // highlights stay attached to the surfaces. Toggleable at runtime;
    // doesn't touch the loaded Gaussian data or require a reload.
    void setFlipUpAxis(bool flip);

    // Dynamic LOD tuning knobs for the viewer only. `enabled` in
    // LODParams defaults to false/0 -- forward() never turns this on by
    // itself, so a caller that never calls this sees the same
    // every-Gaussian-rendered behavior it always did (and a future
    // differentiable backward pass simply never calls it). A no-op before
    // initialize()'s forward pass is built.
    void setLODParams(const LODParams & params);

    // Sort order for the forward pass (see SortMode). Viewer only:
    // RenderMode::Differentiable always uses SortMode::Default, whatever is set
    // here, because BackwardPass assumes the default order. Validates first and
    // throws std::invalid_argument naming the field.
    // With lighting enabled, forward(RenderMode::Viewer) also throws for the
    // modes where sortModeIncompatibleWithLighting() is true (PixelWindow,
    // Hybrid, Stochastic): they change the color order but not the relight
    // G-buffer, so the lit image would disagree with it. The refusal is Viewer
    // only; a Differentiable forward always uses the default order, so lighting
    // is fine there. Changing the value invalidates cached frames.
    void setSortSettings(const SortSettings & settings);
    const SortSettings & sortSettings() const;

    // Opt-in GPU stage timing for the forward pass (see ForwardPass::
    // setStageTimingEnabled). Off by default; it adds no GPU commands while off.
    void setStageTimingEnabled(bool enabled);
    // Per-stage times of the last forward(). All NaN with valid == false when
    // timing is off, unsupported, or the forward did not stamp (capacity
    // re-run, or no forward() yet).
    const ForwardStageTimings & lastStageTimings() const;
    // Per-stage times of the last forward()'s triangle passes (MeshStageTimings, plan 3.6). Enabled by
    // setStageTimingEnabled() and nothing else. All NaN with valid == false for a frame without visible
    // meshes, when timing is off or unsupported, and after a regrow re-run.
    const MeshStageTimings & lastMeshStageTimings() const;

    // Max spherical-harmonic degree to evaluate, clamped to
    // [0, 3]. Degree 0 is the flat DC term (no view-dependent color); 3 is
    // full quality and the default, so a caller that never touches this sees
    // the best the loaded scene can produce. Lower degrees both skip
    // arithmetic and read fewer coefficients per Gaussian.
    void setMaxSHDegree(uint32_t degree);

    // Overrides whether the loaded scene is rendered with the
    // dilation opacity compensation (mip-splatting/gsplat "antialiased").
    // Loaders set it from the file (.spz header; .ply/.splat cannot say, so
    // off); this is for a mip-splatting .ply that has no way to declare it.
    // Applies to the current scene only -- a new loadScene() resets it.
    void setAntialiased(bool antialiased);
    bool sceneAntialiased() const;

    // Replaces the scene with host arrays (see GaussianHostInput) --
    // the C ABI's and tests' path to a scene without a file. Throws on null
    // pointers or count 0.
    void setGaussians(const GaussianHostInput & input);
    // Reads the CURRENT GPU parameters back (picking up any edits made
    // through gaussianViews()). out.count must equal gaussianCount().
    void readGaussians(const GaussianHostOutput & out);
    // Removes the current scene (owned or borrowed) without loading another.
    // Owned GPU buffers are released; a borrowed scene's buffers are the
    // application's and are left alone. Afterwards gaussianCount() is 0,
    // sceneBounds() is invalid, storageGeneration() has advanced, forward()
    // is a no-op, and readImage(), imageView() and readLitImage() throw until
    // a forward() of a new scene. present() shows the clear color. Camera,
    // lights and the other settings are kept. Safe to call twice and with no
    // scene (then it does nothing).
    void clearScene();

    // Replaces the scene with application-owned
    // GPU streams, rendered and differentiated in place (no copy). Checked
    // by validateBorrowedGaussians() first -- a failure throws
    // std::invalid_argument naming the stream and leaves the current scene
    // untouched. Gradients are borrowed too when all six views are given,
    // otherwise allocated by Sabercat as usual. Capacity is what the
    // buffers hold: setGaussianCount() moves within it, reserveGaussians()
    // throws (the owner grows its buffers and borrows again). Advances
    // storageGeneration(); gaussianViews()/gradientViews() return the
    // borrowed views. The buffers must outlive this scene (until the next
    // scene replacement or shutdown()). Requirements: see docs/library.md.
    void borrowGaussians(const BorrowedGaussians & scene);
    // Whether the current scene's parameter streams are borrowed.
    bool gaussiansBorrowed() const;

    // Replaces the scene with the merge of GPU-resident layer clouds, each placed by its
    // LayerTransform. The layers' GPU streams are read (owned or borrowed); their host
    // copies are not. The rules are the host mergeLayers()' rules: SH degree = max,
    // antialiased only if every layer is, and a relight stream is kept only if every
    // layer has it (one warning per dropped stream). Throws on an empty list, a null
    // layer, an invalid transform, or a layer that is the current scene; a throw before
    // the merge starts leaves the current scene in place.
    //
    // Storage: when the current scene is owned, has capacity for the merged count and
    // has exactly the merged relight streams, the merge writes into its buffers
    // (storageGeneration() does not move, gaussianCount() becomes the merged count).
    // Otherwise the merged scene gets newly allocated buffers and storageGeneration()
    // advances. A throw partway through the in-place merge leaves the scene partly
    // merged; the renderer still records the change, so nothing stale is reused.
    // After a merge (either path) readImage(), readLitImage(), imageView() and the
    // debug views throw until the next forward(), as after clearScene().
    //
    // The merged scene has no host copy, so sceneBounds() is invalid afterwards until
    // setSceneBounds() sets it (mergedLayerBounds() computes the exact bounds from the
    // layers' host positions). To clear the scene instead, use clearScene().
    //
    // The renderer records the change itself: cached shadows are recomputed, and so
    // markSceneChanged() is not needed. When the merge keeps the Gaussian count and the
    // layout in place, the acceleration structure is refit on the next shadowed frame
    // rather than rebuilt (ShadowFrameStats::accelerationRefits).
    //
    // Synchronous, on the submit queue (see the synchronization contract in
    // docs/library.md). Needs a shader directory (initialize() with one).
    void mergeLayersOnGpu(
        const std::vector<std::pair<const GaussianCloud *, LayerTransform>> & layers);

    // The renderer's edit kernels (EditPass: selection, the layer stream edits, the
    // mask operations), created on the first call. The Studio drives selection and
    // edits through it. Every call is a synchronous submission on the renderer's
    // single queue (the synchronization contract in docs/library.md), so a frame
    // never overlaps an edit. Needs a shader directory (initialize() with one). The
    // object is destroyed by shutdown().
    EditPass & editPass();

    // --- Selection highlight ---
    //
    // Tints the selected Gaussians of the scene the last mergeLayersOnGpu() produced.
    // layerMasks holds the SelectionMask::view() of each layer, in the order the
    // layers were given to mergeLayersOnGpu(). Each layer's bits are gathered into one
    // merged mask on the GPU; the merged mask is a SNAPSHOT, so call this again after
    // the selection changes. The layer count must match the last merge, else
    // std::invalid_argument; a scene that is not a layer merge throws std::runtime_error.
    // settings.enabled == 0 clears the highlight, and layerMasks may then be empty.
    //
    // While enabled, forward(RenderMode::Viewer) moves each selected Gaussian's color
    // toward settings.tint[0..2] by tint[3], right after projection. The tint shows in
    // the unlit color image (readImage(), present() and DebugView::Final) and NOT in
    // the lit image, which shades the G-buffer and never reads the color. A
    // Differentiable forward ignores it. Any scene change disables it, including the
    // merge itself: apply it again afterwards. Synchronous. Like any change of the
    // visible image, it ends the rendered frame: readImage() and the debug views throw
    // until the next forward().
    void setSelectionHighlight(const std::vector<BufferView> & layerMasks,
                               const HighlightSettings & settings);

    // --- Resizable storage (densification) ---
    //
    // std::vector semantics over the GPU streams. gaussianCapacity() is how
    // many Gaussians the parameter (and gradient) buffers hold;
    // gaussianCount() is how many forward/backward process. Views always
    // span the full capacity, so a trainer writes new Gaussians into
    // [count, newCount) through gaussianViews() and then raises the count.

    // Grows storage to `capacity` Gaussians, GPU-copying the first
    // gaussianCount() of every parameter stream. The ONLY call (besides
    // loadScene/setGaussians) that replaces buffer handles: views and
    // descriptor sets built from earlier views are stale afterwards, and
    // storageGeneration() advances. Gradient buffers are reallocated with
    // undefined contents. Returns false, changing nothing, if `capacity` <=
    // gaussianCapacity(). Throws without a scene.
    bool reserveGaussians(uint32_t capacity);
    // Sets how many Gaussians forward/backward process, 1 <= count <=
    // gaussianCapacity(). No allocation, no copy, no GPU work: every handle
    // stays valid. Gaussians in [old count, count) are whatever the trainer
    // wrote there (undefined if it wrote nothing). Invalidates the last
    // differentiable forward -- backward() needs a fresh forward() first.
    void setGaussianCount(uint32_t count);
    uint32_t gaussianCapacity() const;

    // Changes the output image size of a HEADLESS renderer (with a
    // surface attached, the swapchain decides the size). Reallocates the
    // image and per-pixel state, so imageView()'s handle changes and the
    // last forward is invalidated: forward() again before readImage(),
    // imageView() or backward(). Camera intrinsics must match the new size.
    // A no-op if the size is unchanged. A throw leaves the size and the last
    // forward unchanged; a debug view that could not follow the new size is
    // rebuilt on its next use, which may throw.
    void setImageSize(uint32_t width, uint32_t height);
    // Advances whenever parameter or gradient buffer handles change (scene
    // load/set, a growing reserve, gradient buffers being allocated);
    // never on setGaussianCount(). 0 before any scene.
    uint64_t storageGeneration() const;

    // --- Differentiable rasterizer core ---

    // Forward: rasterize the current Gaussians into the output image.
    // Viewer (default) is the real-time path; Differentiable is what a
    // training step must use before backward().
    // With at least one visible mesh instance the frame takes the triangle path:
    // the opaque meshes are rasterized and composited with the splats (if any) into
    // the output buffer (readImage(), imageView()) and the output image (present()).
    // Viewer and Differentiable frames both support meshes. With meshes, every sort mode
    // renders opaque and MASK triangles; PixelWindow and Hybrid throw while a visible BLEND
    // primitive exists (sortModeCompatibleWithMeshes), and Stochastic keeps its BLEND fragments
    // as per-sample candidates. Lit frames light the triangle layer too (plan 3.3) with every
    // ShadowMode. A lit frame throws for a Differentiable forward, for WeightedOIT with a visible
    // BLEND primitive (plan 3.11.6), and for a VisibilityDebug other than Off.
    // Differentiable frames with
    // meshes are forward-only: backward() throws. readDepth() is written for frames with splats,
    // not for mesh-only frames. With meshes, DebugView::Final and Alpha read the
    // composite, Depth reads the splat stop's depth (which includes the triangle
    // front), TileDensity and SHDegree describe the splat chain and ignore the
    // triangles, and mesh-only frames support DebugView::Final only.
    void forward(RenderMode mode = RenderMode::Viewer);

    // The camera uniforms the last COMPLETED forward() of the current scene pushed:
    // the up-axis flip, the intrinsics and the rasterizer's own flag bits, exactly as
    // the rasterizer saw them. A Rectangle selection (EditPass::select) projects with
    // exactly this camera and selects through all depths, so the screen rectangle
    // matches the image the user sees. Throws std::runtime_error when there is no
    // completed forward() of the current scene (a scene change ends it: call forward()
    // again).
    CameraUniforms lastForwardCamera() const;

    // Backward: given dL/d(output image), compute dL/d(Gaussian params) into
    // the gradient buffers -- OVERWRITING them (pure function; summing views
    // is the trainer's job). dLoss_dImage is width*height RGBA floats,
    // row-major (the readImage() layout); the alpha channel is the coverage
    // 1 - T, so a trainer can composite its own background with correct
    // gradients. Differentiates exactly what the last forward() rendered (its
    // camera, its flags): throws unless that was a Differentiable forward of
    // the current scene. Builds the backward pass on first use and throws if
    // the device lacks fp32 buffer atomics (forward is unaffected).
    void backward(const float * dLoss_dImage);
    // Zero-copy variant: a device buffer holding the same layout.
    void backward(const BufferView & dLoss_dImage);

    // As above, plus dL/d(depth output) for a renderer built with a depth
    // layout. dLoss_dDepth is in the readDepth() layout: width*height*n floats,
    // n = floats per pixel of depthLayout(). Only component 0 is read, the
    // gradient of D = sum T*alpha*z (not normalized). The other components
    // are ignored, so the whole readDepth() buffer can be passed. Coverage
    // (component 1) flows through dLoss_dImage's alpha, and front depth
    // (component 2) is not differentiated. The gradients are overwritten, as
    // with the color one. nullptr, or an invalid (default) view, means no
    // depth gradient and gives exactly backward(dLoss_dImage). Throws if a
    // depth gradient is given and the renderer has DepthLayout::None.
    void backward(const float * dLoss_dImage, const float * dLoss_dDepth);
    // Zero-copy variant: a device buffer in the depthView() layout.
    void backward(const BufferView & dLoss_dImage, const BufferView & dLoss_dDepth);

    // Last forward()'s image, width*height RGBA floats (headless use: the
    // image must not have been present()ed since). Display-referred: rgb is
    // sRGB-encoded and premultiplied by coverage (alpha); composite a
    // background over it in that same display-referred space.
    std::vector<float> readImage();
    // Zero-copy variant: the last forward()'s image as a device buffer,
    // width*height RGBA floats row-major (the readImage()/dL/dImage layout;
    // stride 16, offset 0), so a trainer can compute its loss on the GPU.
    // Throws unless the last forward() was a completed Differentiable run of
    // the current scene (the image buffer is written only by those). The
    // handle is stable across forwards and changes only on a resize;
    // contents are valid from forward() returning until the next forward().
    // Validity rules: see docs/library.md.
    BufferView imageView() const;

    // The per-pixel depth output this renderer was created with (see
    // DepthLayout). Fixed for the renderer's lifetime.
    DepthLayout depthLayout() const;
    // Last forward()'s depth output: width*height*n floats, row-major, where
    // n = floats per pixel of depthLayout() (n = 1 D; 2 D, coverage; 4 D,
    // coverage, front depth, 0). D = sum of T*alpha*z over the blended
    // Gaussians, camera depth and NOT normalized (divide by coverage for the
    // expected depth). Coverage is 1 - T, bit-equal to the image's alpha.
    // Front depth is the depth of the frontmost contributing Gaussian, 0
    // where none contributes. Written only by a Differentiable forward().
    // Throws with layout None, and under the same rules as imageView()
    // otherwise: no completed Differentiable forward() of the current scene.
    std::vector<float> readDepth();
    // Zero-copy variant of readDepth(): stride n*4, offset 0, size
    // width*height*n*4. The handle is stable across forwards and changes
    // only on a resize; contents are valid from forward() returning until
    // the next forward(). Same throw rules as readDepth().
    BufferView depthView() const;

    // Runs `view` over the last forward() (either RenderMode) into a headless
    // image and returns it as a device buffer of width*height RGBA floats,
    // row-major (stride 16, offset 0), display-referred: exactly what
    // present() shows for that view with the same scales. DebugView::Final
    // is the forward color image (the readImage() values, bit for bit) -- not
    // the lit image. Does not re-run forward() and writes nothing forward()
    // or backward() read, so it may be called any number of times, and after
    // present(). Throws before any forward(), after the scene changed since
    // the last forward() (loadScene, setGaussians, ..., clearScene) or a
    // resize, and if the last forward() did not complete; also if the
    // renderer was initialized without a shader directory, or a scale is not
    // positive. The buffer is allocated on the first call (nothing is paid by
    // an app that never calls this). One buffer is reused: its handle is
    // stable across calls and changes only on a resize, and its contents are
    // valid until the next renderDebugView()/readDebugView() or resize.
    // Validity rules: see docs/library.md.
    BufferView renderDebugView(DebugView view, const DebugViewScales & scales = {});
    // Host copy of renderDebugView(): width*height RGBA floats, row-major.
    std::vector<float> readDebugView(DebugView view, const DebugViewScales & scales = {});

    // --- Relighting ---
    //
    // With lighting enabled, every forward() also splats a G-buffer (normal,
    // base color, roughness, metallic, ambient visibility, depth) over the
    // same sorted lists and shades it against the lights and environment
    // (relightable splats; see docs/architecture.md); present() then shows the lit
    // image (or the G-buffer channel LightingSettings::output selects). The
    // color image, readImage() and imageView() are unchanged. Lights are in
    // the scene's own (asset) space. Scenes without relightable streams get
    // derived defaults (see GaussianHostInput / relight_prepare.slang).
    void setLightingEnabled(bool enabled);
    bool lightingEnabled() const;
    // At most kMaxLights.
    void setLights(const std::vector<Light> & lights);
    const std::vector<Light> & lights() const;
    void setEnvironment(const EnvironmentLight & environment);
    void setLightingSettings(const LightingSettings & settings);
    const LightingSettings & lightingSettings() const;
    // Shadows for lights with castsShadows set. PCSS renders
    // each such light's view of the splats and filters it; RayTraced traces
    // transmittance through the Gaussians (needs ray query). Light cameras
    // frame ShadowSettings' focus sphere, or the scene's bounds when its
    // radius is 0 (a borrowed scene has no bounds -- set the focus then).
    void setShadowSettings(const ShadowSettings & settings);
    const ShadowSettings & shadowSettings() const;
    // The last lit forward()'s output, width*height RGBA floats (alpha =
    // coverage). For LightingOutput::Lit, rgb is display-referred sRGB: the
    // composite is formed in linear light and then encoded (see
    // LightingSettings). The data outputs are raw values. Throws unless the
    // last forward() ran with lighting enabled.
    std::vector<float> readLitImage();
    // Zero-copy views of the same, and of the visibility buffer (kMaxLights
    // layers of width*height floats, layer i = light i) that the lighting
    // multiplies direct lights by. Valid until the next resize.
    BufferView litImageView() const;
    BufferView visibilityView() const;
    // Host copy of the visibility buffer (kMaxLights layers of
    // width*height floats) after the last lit forward() -- verification.
    std::vector<float> readVisibility();
    // The same for layer B (the triangle layer's opaque receivers, plan 3.3). Throws when the last
    // lit forward() had no layer B (a mesh frame with ShadowMode::None has none, see setLayerBVisibility).
    std::vector<float> readVisibilityLayerB();
    // The premultiplied G-buffer sums of the last lit forward() (verification
    // and tooling): per pixel (sum w*n, sum w*depth), (sum w*base, sum
    // w*roughness), (sum w*metallic, sum w*ambient, coverage, 0). With visible meshes these
    // are the splat and transparent-fragment layer only (layer A): the triangle layer and the
    // emission plane are not returned.
    struct GBufferData
    {
        std::vector<glm::vec4> normalDepth;
        std::vector<glm::vec4> baseRoughness;
        std::vector<glm::vec4> metalAmbientCoverage;
    };
    GBufferData readGBuffer();

    // --- Baked visibility + teacher samples ---
    //
    // Bakes every Gaussian's visibility SH into the scene's `visibility`
    // stream (created for an owned scene; a borrowed scene must have borrowed
    // one), traced with ray query, in submissions of bounded size. Then
    // ShadowMode::BakedSH shadows in real time, and the environment term's
    // ambient occlusion uses it. Synchronous.
    void bakeVisibility(const VisibilityBakeSettings & settings = {});
    // Selects and traces teacher samples over the last LIT forward()'s
    // G-buffer, for the lights with castsShadows (needs ray query; light sizes
    // and offsets from ShadowSettings, as RayTraced uses them). Returns the
    // count. Synchronous: a trainer reads teacherSampleView() on the compute
    // queue after this returns (one queue; see docs/library.md); the view's
    // contents stay valid until the next call.
    uint32_t generateTeacherSamples(const TeacherSettings & settings = {});
    // count VisibilityTrainingSample (32 B each), smooth samples first.
    BufferView teacherSampleView() const;
    std::vector<VisibilityTrainingSample> readTeacherSamples();
    // Per sample: its pixel index, top bit set for an edge sample.
    std::vector<uint32_t> readTeacherSamplePixels();
    // How many of the samples came from the smooth (random) set.
    uint32_t teacherSmoothSampleCount() const;
    // Reuse across frames (ShadowSettings::cacheAcrossFrames): the Gaussian
    // acceleration structure is rebuilt, and cached or progressively
    // accumulated shadows restarted, only when the scene could have changed.
    // The renderer sees every change to an owned scene made through its API
    // (load, setGaussians, reserve, setGaussianCount, mergeLayersOnGpu), but not in-place GPU
    // writes: once gaussianViews() is handed out, or the scene is borrowed,
    // it stops reusing for that scene and rebuilds every frame. Call this
    // after editing parameters in place through any other route. It always
    // forces a full acceleration-structure rebuild, never a refit.
    void markSceneChanged();
    // What the last lit forward() did for visibility: rays dispatched,
    // acceleration-structure builds, frame-cache reuse, progressive state.
    const ShadowFrameStats & shadowFrameStats() const;
    // ShadowMode::External's source: kMaxLights layers of width*height floats
    // (visibilityView()'s layout), e.g. a trainer's learned visibility,
    // copied in on every lit forward(). The view is borrowed: keep it valid
    // while the mode is External. An invalid view clears it.
    void setExternalVisibility(const BufferView & visibility);

    // Gradients from the last backward(); see CanonicalGaussianGradientViews
    // for what each stream is w.r.t.
    GaussianGradients readGradients();

    // Zero-copy access for a borrowing application: the parameter streams the
    // renderer reads and the gradient streams backward() writes. Both span
    // gaussianCapacity() (size = capacity * stride) and report
    // gaussianCount(). gradientViews() allocates the gradient buffers on
    // first request, so a trainer can bind them before its first backward()
    // (contents are undefined until one runs); that first allocation
    // advances storageGeneration(). Validity rules: see docs/library.md.
    CanonicalGaussianBufferViews gaussianViews() const;
    CanonicalGaussianGradientViews gradientViews() const;
    // Whether backward() can run on this device (fp32 buffer atomics).
    bool backwardSupported() const;

    // Present the most recent forward() result to the attached surface.
    void present();

    uint32_t gaussianCount() const;

    // World-space bounds of the loaded scene. `valid` is false before a scene
    // loads. Scene scale varies by orders of magnitude across formats and
    // datasets -- the .spz samples are ~500 units across where a reference
    // .ply sits a few units from the origin -- so a viewer needs this to place
    // a camera that can actually see what it loaded. After mergeLayersOnGpu()
    // (no host copy) they are invalid until setSceneBounds() sets them.
    SceneBounds sceneBounds() const;
    // Sets the bounds of the current scene: the exact ones from mergedLayerBounds()
    // after a merge, or the caller's own for a borrowed scene. Shadows that take their
    // focus from the bounds (ShadowSettings::focusRadius <= 0) change with them, so
    // cached shadows are recomputed when the bounds change. Nothing else is affected.
    // Throws without a scene.
    void setSceneBounds(const SceneBounds & bounds);
    // Max spherical-harmonic degree the LOADED SCENE actually carries, as
    // discovered by its loader -- not the cap set by setMaxSHDegree(). A
    // .splat is always 0 (DC-only), so the viewer can say so instead of
    // leaving a dead SH slider looking like a bug. 0 before a scene loads.
    uint32_t sceneSHDegree() const;
    // Tile-instance count from the most recent forward() -- a rough proxy
    // for how much culling/LOD is currently doing (not an exact surviving-
    // Gaussian count: one Gaussian can emit several tile instances). 0
    // before the first forward() call.
    uint32_t lastInstanceCount() const;

    // --- Triangle meshes (1.2) ---
    //
    // Meshes are a second scene next to the splats. Each load appends to the
    // mesh scene; nothing here clears it, and clearScene() does not touch it.
    // Splat-only use allocates nothing for meshes. The mesh state is created by
    // the first load or add. Every mesh call needs a device with mesh rendering
    // (meshesSupported()): the submit queue's family must have graphics, and
    // dynamicRendering and fragmentStoresAndAtomics must be enabled.
    //
    // Loads .obj, .gltf and .glb by extension (case-insensitive). Any other
    // extension throws std::runtime_error naming the path. Reader warnings go to
    // the log. The up-axis flip (setFlipUpAxis) applies at render time, so the
    // mesh transforms are the ones the caller set.
    MeshLoadResult loadMeshes(const std::string & path);
    // Appends an already-read scene. Indices and offsets are rebased, and the
    // scene's materials and textures keep their own base index.
    MeshLoadResult addMeshes(const MeshScene & scene);
    // Removes every mesh instance and mesh. Keeps the GPU capacity. The splat
    // scene is unchanged.
    void clearMeshes();
    uint32_t meshInstanceCount() const;
    // Sets an instance's object-to-world transform. The change reaches the GPU
    // on the next mesh frame, and it moves meshGeneration() at once. Throws
    // std::out_of_range for an unknown instance, and std::invalid_argument for a
    // non-finite transform.
    void setMeshInstanceTransform(uint32_t instance, const glm::mat4 & objectToWorld);
    // Hides or shows an instance. Invisible instances are skipped by every mesh
    // pass. Throws std::out_of_range for an unknown instance.
    void setMeshInstanceVisible(uint32_t instance, bool visible);
    // Validated against the device's maxMsaaSamples; throws std::invalid_argument
    // naming the field. Stored as given. Adaptive (shadingRate 1) applies to lit and unlit
    // frames and to SortedLists and WeightedOIT; the Stochastic sort and Differentiable forwards
    // render it as Off (shadingRateActive 0), a 1.2 named limitation.
    void setMeshRenderSettings(const MeshRenderSettings & settings);
    const MeshRenderSettings & meshRenderSettings() const;
    // Counters of the last mesh frame. Zero until a mesh frame has run.
    const MeshFrameStats & meshFrameStats() const;
    // Whether this device can run mesh rendering (device.meshRenderingSupported()).
    bool meshesSupported() const;
    // World-space bounds of the visible mesh instances, in the same type as
    // sceneBounds(), which is unchanged. Invalid when no mesh instance is visible.
    // The focus fields are the center and the bounding-sphere radius of the box.
    SceneBounds meshBounds() const;
    // Changes whenever the mesh instances, their transforms or their visibility
    // change. Frame caches include it, and only when meshes are active.
    uint64_t meshGeneration() const;
    // Whether a visible BLEND (transparent) triangle primitive exists. The Viewer gates the sort
    // modes that cannot order transparent meshes with it (sortModeCompatibleWithMeshes).
    bool hasVisibleTransparentMeshes() const;
    // The reader warnings of the last loadMeshes() or addMeshes() (missing textures, unsupported
    // glTF features). The same warnings are logged. clearMeshes() empties the list.
    const std::vector<std::string> & lastMeshLoadWarnings() const;

    // Verification only: the opaque layer of the last forward() when it ran the
    // mesh path (see MeshLayerReadback). Copies it back with a synchronous
    // submission. Throws std::runtime_error when the last forward() did not run
    // the mesh path (no visible mesh, or no forward() yet).
    MeshLayerReadback readMeshLayer();

    // Verification only: the lit triangle layer of the last forward() when it was a lit mesh frame
    // (layer A's emission plane, layer B's planes and Tf; see LitMeshLayerReadback). Throws
    // std::runtime_error otherwise. Copies the planes back with a synchronous submission.
    LitMeshLayerReadback readLitMeshLayer();

    // Verification only: the WeightedOIT layer of the last forward(), when that forward() ran
    // in WeightedOIT mode (MeshFrameStats::effectiveTransparencyMode). Throws
    // std::runtime_error when the last forward() did not run in that mode. Copies the layer
    // back with a synchronous submission.
    OitLayerReadback readOitLayer();

    // Verification only: the transparent fragments stored by the last forward() that ran
    // the transparent pass (a visible BLEND primitive). Throws std::runtime_error when the
    // last forward() had no fragments. Reads the fragment records back with a synchronous
    // submission, so it costs one copy of the stored records.
    MeshTransparentReadback readTransparentFragments();

    // Test hook only: sets the transparent fragment buffer's capacity (its initial size is
    // 1 << 16, clamped to maxTransparentFragments). A smaller capacity makes a frame overflow
    // it and run the regrow path, which a test needs without a multi-million-fragment scene.
    // Creates the mesh pass when it does not exist yet, so loadMeshes() or addMeshes() must
    // have run. Throws std::invalid_argument for 0.
    void setTransparentFragmentCapacityForTest(uint32_t capacity);

    // Verification only, not part of the rendering API: the ForwardPass that runs the splat
    // stop, so a test can read its per-Gaussian and per-tile intermediates (projected,
    // sortedValues, tileRanges, lastInstanceCount()) after a forward(). Throws
    // std::runtime_error before the first forward() has built it. Invalidated by resize().
    const ForwardPass & forwardPassForVerification() const;

    uint32_t width() const
    {
        return m_width;
    }
    uint32_t height() const
    {
        return m_height;
    }

  private:
    uint32_t m_width;
    uint32_t m_height;
    DepthLayout m_depthLayout;

    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace sabercat
