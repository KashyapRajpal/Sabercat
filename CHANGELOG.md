# Changelog

All notable changes to Sabercat are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-30

This release raises the minimum to Vulkan 1.4, so it is 1.3.0 and not a patch release. The C++ API, the C ABI and the CMake package are unchanged, and `find_package(Sabercat 1.0)` still finds it. Sabercat 1.2.0 remains the release for Vulkan 1.3 GPUs.

### Added

- `DebugVisualizer::discardRecordedLayout(frameIndex)`: marks a frame slot's debug-view image as not yet transitioned, so a frame dropped by a failed `present()` does not leave a stale layout. It is a non-virtual, ABI-compatible addition.
- CI builds Sabercat and runs the CPU tests and the GPU tests, on Mesa lavapipe, under AddressSanitizer on Linux (with UBSan) and on Windows (MSVC, which has no UBSan or LeakSanitizer). The C ABI test (`c_api_test`) is among them. The `SABERCAT_SANITIZE` CMake option turns the sanitizers on for a local build. It is off by default, and `cmake --install` refuses a sanitizer build, so one is never packaged. Every test runs under the sanitizers, the apps' self-tests and the Viewer smoke tests included: `tests/sanitizer-excluded.txt` lists no test, and the cases that lavapipe cannot run skip themselves (see [docs/testing.md](docs/testing.md)). `compare_selftest` runs on Windows only, because Compare is Windows-only. `scene_suite_test` reports itself skipped unless a scene suite is supplied.
- A Linux CPU job in CI, and a POSIX package script that writes a `.tar.gz` with a `manifest.json`. The SPIR-V manifest check takes a per-platform overlay for kernels whose bytes differ.
- `Renderer::attachSurface()` refuses a graphics queue family that differs from the family of the queue Sabercat submits to, because presentation across families is not supported. It throws, and the renderer stays unattached.
- Tests that need a feature a device lacks now skip that case and say so, instead of failing or being excluded: depth MAX resolve for MSAA, the shading-rate extension, and an allocation larger than the device limit. A test that skips some cases prints `[PASS] <name> (partial: N sub-case(s) skipped, ...)`. On CPU (software) devices such as lavapipe, the numeric bounds that only a hardware GPU meets are relaxed case by case, and the timing bounds are skipped, as they are in AddressSanitizer builds. The measurements still run and print. See [docs/testing.md](docs/testing.md).
- `backward_regression_test`: hashes every gradient buffer of the backward pass over seeded fixtures, checks that two runs agree bit for bit, and on the reference device compares against stored hashes. `--dump` and `--compare` prove that a backward kernel change leaves every gradient unchanged.
- Two synchronization-validation runs, `borrowed_test_syncval` and `renderer_test_syncval` (labels `gpu` and `syncval`), rerun the borrowed and renderer tests with the validation layer's synchronization validation. A `SYNC-HAZARD` fails them.
- `viewer_smoke` and `viewer_smoke_mesh`: the Viewer opens a splat file and a mesh file with validation and renders for a few seconds. A load or frame error fails the test. The Viewer's diagnostic mode now exits 1 on a start-up load error, a frame error or no presented frame.

### Changed

- **Breaking requirement: Vulkan 1.4 is the minimum.** The owned device, borrowed contexts and the C ABI need Vulkan 1.4 (SDK 1.4.303 or newer headers). A borrowed context or `SabercatDeviceInfo` below 1.4 is rejected with an error that names both versions. The owned device picks a discrete GPU first, then an integrated one, then a CPU device. macOS is not a supported platform in this release; planned macOS support will require Vulkan 1.3 instead (see [Platforms](ROADMAP.md#platforms) in the ROADMAP).
- **One queue on a Sabercat-created device.** It creates one queue, from the first family that has graphics and compute, and uses it for presentation and every other submission. `computeQueue()`, `graphicsQueue()` and `submitQueue()` return the same queue, and `DeviceFeatures::hasDedicatedComputeQueue` is false there. A GPU with no such family falls back to the first graphics family and the first compute family; headless work runs and presenting is refused.
- **Borrowed contexts with two queues.** When a context lends separate graphics (present) and compute queues of one family, `present()` signals a semaphore and a small submit on the compute queue waits on it, so work submitted after `present()` runs after the present. With one queue no extra objects are created.
- `present()` is asynchronous: its GPU work runs on `graphicsQueue()`, and every later submission to `computeQueue()` is ordered after it.
- `Logger` is thread-safe: log timestamps use `localtime_s` or `localtime_r`, and `Logger::setLevel()` may be called from any thread. The level is read and written atomically (relaxed), so a message logged during the change uses the old or the new level.
- The apps close their file dialogs before teardown, so a dialog still open at exit no longer outlives the window it belongs to. The Browse button is hidden where native dialogs are not available (anywhere but Windows). The Viewer and Studio check GLFW start-up and report a named error instead of continuing.
- Vulkan debug callbacks in the library and the apps no longer throw and tolerate a missing message. The known-harmless AMD switchable-graphics layer warning is no longer printed.
- Reader and shader files open through UTF-8 paths on Windows (`.ply`, `.splat`, `.ksplat`, OBJ and shader files), so a non-ASCII folder name works. The installed shader folder is resolved the same way. The examples read `SABERCAT_SHADER_DIR` as UTF-8, and MSVC compiles Sabercat's own sources with `/utf-8`.
- **Queue-scoped waits.** Sabercat waits on the queues it submits to (`graphicsQueue()` and `submitQueue()`) instead of calling `vkDeviceWaitIdle()`, in swapchain recreation, frame rebuilds, debug-view resizes and teardown. It does not wait for queues the host uses on other threads, so a host that shares a device must not submit to its own queues during a recreate. See [docs/library.md](docs/library.md).
- **Present bridge.** On a borrowed context with two queues, the bridge submit that orders later compute work after `present()` carries no command buffer, so it needs no per-frame command objects.
- `backward_rasterize` composites the color and depth behind each contributor with one accumulator, updated after the contributor's alpha gradient is formed. Shader and header comments describe behavior instead of naming other implementations.
- The Viewer and Studio default MSAA count is 1x on a device without depth MAX resolve (it was 4x unlit or 2x lit up to the device maximum, which made every mesh frame fail on such a device, for example Mesa lavapipe).
- Compare's FLIP code runs single-threaded in AddressSanitizer builds on MSVC, which does not support OpenMP; release builds are unchanged.

### Fixed

- A `present()` that failed between acquiring a swapchain image and submitting no longer leaves the frame in a half-updated state: the fence is reset only just before the submit, and the frames are rebuilt on the next `present()`. A failed swapchain recreation also rebuilds the frames.
- A `present()` that drops a recorded frame resets that frame's debug-view slot (`DebugVisualizer::discardRecordedLayout`).
- A failed `attachSurface()` leaves the renderer unattached, with the caller still owning the surface and `onSurfaceRelease` never called.
- The first swapchain barrier now chains to the image-acquire wait, which synchronization validation had reported as a hazard.
- A compute-only borrowed context (a compute queue and no graphics queue) now reports `hasDedicatedComputeQueue` as false. It was true before, because a missing graphics queue counted as different from the compute queue.
- A `present()` that fails after acquiring a swapchain image but before its submit no longer leaves the acquire semaphore signaled and unconsumed: a wait-only batch consumes it before the frames are rebuilt.
- The destructor of `Renderer` now releases everything `shutdown()` does, in the same order: it waits for Sabercat's queues, frees the passes, the frame objects and the swapchain, calls `onSurfaceRelease`, then shuts the device down. The swapchain, its image views and the frame objects belong to the renderer, so they are freed even when `initialize()` failed partway. Calling `shutdown()` and then destroying the renderer is safe.
- A failed `setImageSize()`, surface resize or attach no longer leaves the forward image, the debug-view images and the renderer size disagreeing: nothing changes when the forward resize throws, and a failed debug-view resize is retried at the next debug use.
- One-shot submits (`immediateSubmit()` and the forward and mesh passes' internal submits) no longer free a command buffer the GPU may still be reading when a fence wait fails. They wait for the queue to go idle first, and if that also fails they leak the command buffer and retire its pool.
- The apps' Dear ImGui layer releases each setup step through a guard, so a failed `init` undoes only what had completed. Its `shutdown()` is safe to call twice, and it clears the UI render callback.
- The C ABI error path no longer throws: the error-reporting function is `noexcept`, so a failure while reporting a failure cannot escape across the C boundary.
- Comments and `docs/architecture.md` say that `immediateSubmit()` is synchronous one-shot work and no longer refer to load time.

### Numerics

- Changed: the `forward_regression_test` hashes of `sort_window16` and `sort_hybrid8` were re-recorded on the reference RTX 5070 Ti. With the Vulkan 1.4 instance, the driver fuses the color accumulation of `tile_rasterize_window` (`accumulated += transmittance * alpha * color`) into a fused multiply-add, which the SPIR-V allows. 28.6k of 196.6k output floats differ, by at most 3-4 ULP (largest absolute difference 1.79e-7). Alpha and the sort order are bit-identical, the kernel's SPIR-V is unchanged, and the result is the same on every run. The other 15 hashes are unchanged.
- Unchanged: every gradient. `backward_rasterize` has new SPIR-V (see Changed), and its gradients are bit-identical to 1.2.0, per contribution, on an RTX 5070 Ti and on lavapipe, as `backward_regression_test` checks. Every other kernel shipped in 1.2.0 is byte-identical, as `spirv_manifest_test` checks.

## [1.2.0] - 2026-12-16

### Added

- **Hybrid rendering.** Triangle meshes draw in the same frame as the splats, with occlusion and blending between the two.
  - Meshes load from glTF and GLB (triangle primitives) and from Wavefront OBJ with its MTL file: `Renderer::loadMeshes()`, `ObjReader` and `GltfReader::readMeshes()`. `probeSceneContents()` reports whether a file holds splats, meshes or both.
  - Materials use a minimal glTF PBR subset: base color factor and base color texture, metallic and roughness factors, an emissive factor with `KHR_materials_emissive_strength`, `KHR_texture_transform` on the base color texture, alpha modes (opaque, MASK and BLEND) and double-sided rendering. Textures are PNG or JPEG, and WebP in glTF through `EXT_texture_webp`. Other textures and extensions are ignored with one warning.
  - Opaque and alpha-tested (MASK) triangles occlude the splats in every sort mode.
  - Transparent (BLEND) triangles are fragments in the per-tile lists, sorted with the splats in the Default, Stable and TileRayDepth modes. Fragments that tie are ordered by a deterministic tie word, so a frame is the same on every run. Stochastic uses them as per-sample candidates. PixelWindow and Hybrid are refused while a visible BLEND triangle exists.
  - Opt-in weighted blended OIT, `MeshTransparencyMode::WeightedOIT`, for unlit BLEND triangles. It is approximate (see Numerics), so the sorted lists stay the default. A one-layer 1080p merge takes 0.06 ms against 1.7 ms for the sorted merge.
  - Lit hybrid rendering: a two-layer deferred shade of splats and triangles, emission on triangles, and shadows through triangles. Ray-traced shadows use a scene acceleration structure, PCSS takes opaque triangles as blockers, BakedSH lets triangles receive full light, and External applies to both layers.
  - MSAA for triangle edges (`MeshRenderSettings::msaaSamples`: 1, 2, 4 or 8), with hardware resolve and a coverage-aware composite. The library default is 1x. The Viewer defaults to 4x unlit and 2x lit.
  - Opt-in variable rate shading, `MeshRenderSettings::shadingRate = Adaptive`. It is off by default. The color pass drops by up to 17%, but the whole frame is slower in every measured case.
  - Mesh stage timings: `Renderer::lastMeshStageTimings()` returns `MeshStageTimings`, one value per stage, NaN for a stage that did not run.
  - C ABI: eight mesh functions (`sabercat_renderer_load_meshes`, `_add_meshes`, `_clear_meshes`, `_set_mesh_instance_transform`, `_set_mesh_instance_visible`, `_get_mesh_instance_count`, `_get_mesh_render_settings` and `_set_mesh_render_settings`) and `sabercat_renderer_get_mesh_support`, which reports whether a renderer can draw meshes. `SabercatDeviceInfo` is unchanged.
  - Viewer: a Meshes panel (MSAA, transparency mode, frame statistics and stage timings) and `.obj` and glTF mesh loading. The Viewer opens one asset at a time and is view-only: it opens a splat file, a mesh file or a `.sabercat` project read-only. It has no Add, `--meshes` or editing controls. A Scene objects list shows the splats and each mesh instance, with per-instance visibility. Selecting a row enables its debug view or render settings, and with nothing selected they are disabled.
  - Compare: mesh scenes (`.obj`, `.gltf`, `.glb`) render beside images. They are read-only.
  - Scene suite harness, `examples/scene_suite_test` and [docs/testing.md](docs/testing.md). It renders local scenes at several sizes and poses and compares the results with a recorded baseline. It skips when no suite is supplied.
  - New public headers: `sabercat/mesh.h` (`MeshScene`, `MeshInstance`, `MeshRenderSettings`, `MeshFrameStats`, `MeshStageTimings`), `sabercat/material.h` (`Material`, `AlphaMode`) and `sabercat/obj_reader.h` (`ObjReader`).
  - New tests. GPU: `graphics_smoke_test`, `mesh_render_test`, `mesh_composite_test`, `mesh_glass_test`, `mesh_oit_test`, `mesh_sortmodes_test`, `mesh_lit_test`, `mesh_shadow_test`, `mesh_vrs_test` and `scene_suite_test`. CPU: `mesh_io_test`, `c_abi_layout_test`, `spirv_manifest_test` and `viewer_readonly_scan`. `spirv_manifest_test` checks the SHA-256 of each shipped kernel. Kernels new in 1.2 are listed in `tests/spirv/new-in-1.2.txt`. `hybrid_bench` times the mesh passes by hand and is not a test.
- **Studio mesh layers.** Studio adds `.obj`, `.gltf` and `.glb` files as mesh layers. A mesh layer refers to its source file by path and is not embedded in the project. Its placement is a translation, a rotation and a scale per axis. Its Inspector has a source panel (reload, and locate when the source is unavailable) and a list of instances, where each instance has a transform and a visibility. A mixed glTF adds its splats and its meshes as two layers in one undo step. Materials come from the file and are read-only.
- **Studio transform gizmo.** Move, Rotate and Scale handles in World or Local space, with the keys W, R, S and X, Ctrl snapping (15 degrees, a scale step of 2^0.1, and a move step from the scene size), and the same state as the numeric fields. Each drag is one undo step. Esc, or Ctrl+Z or Ctrl+Y, cancels a drag. Light drags, made with the gizmo, are not recorded in the undo history.
- **Project format version 2.** It adds mesh layers, as described under Changed.
- `readMeshes()` in `sabercat/scene_loader.h` reads the triangles of a `.obj`, `.gltf` or `.glb` file by extension, and needs no device. New project types: `ProjectMeshLayer`, `MeshLayerPlacement` and `MeshInstanceOverride`, with `ProjectLayer::mesh`, `Project::loadedFormatVersion` and the helpers `meshInstanceToLayer()`, `meshInstanceToWorld()` and `meshInstanceVisible()`.
- CMake option `SABERCAT_STUDIO_INSTANCE_EDITING` (default `ON`). `OFF` removes the instance editing UI and its undo commands from Studio. Projects with instance edits still load, render and save with the edits kept.

### Changed

- `EnabledDeviceFeatures` grows from 8 to 16 bytes. The new bools are appended after `rayQuery`: `fragmentStoresAndAtomics`, `fragmentShadingRate`, `sampledImageNonUniformIndexing`, `samplerAnisotropy` and `independentBlend`, then three reserved bools that must stay false. Code that checks its size with `static_assert` must change.
- `DeviceFeatures` gains appended fields: `meshRendering`, `graphicsOnSubmitQueue`, the shading-rate texel size, the MSAA and shared-memory limits, and the feature bits above.
- `DeviceRequirements::Options` gains `meshes` (default `Need::None`). `Required` throws when dynamic rendering or fragment stores and atomics are missing. The owned device path requests meshes as `IfSupported`, so dynamic rendering is enabled headless when the GPU has it.
- `SceneFormat::OBJ` is appended. `detectFormat(".obj")` returns it. `loadScene()` on an `.obj` throws "holds meshes; use loadMeshes". `loadScene()` is otherwise unchanged and loads splats only.
- `Renderer::forward()` renders a frame that has visible meshes and no splats. Such a frame supports `DebugView::Final` only.
- Projects are saved in format version 2, which adds mesh layers. Sabercat 1.2.0 opens version 1 and version 2 projects and saves every project as version 2. A project saved by 1.2.0 cannot be opened by Sabercat 1.1 or earlier, which refuse it with "project format version 2 is newer than this Sabercat reads". A version 1 project is converted in memory when it is opened, and saving over it writes version 2.
- `ProjectLayer` gained a member (`mesh`). Positional aggregate initialization of a `ProjectLayer` breaks. Designated initialization and member assignment keep working.
- `MeshSet` bounds are now conservative boxes for rotated instances: the eight corners of each mesh's local box, transformed. They are exact for translation and axis-aligned scale.
- glTF splat loading applies the buffer URI rules and the size and depth caps listed under Security.
- New dependency: stb_image, pinned to commit 6b5799b and checked by SHA-256, for PNG and JPEG decoding. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Security

- glTF external buffer URIs that are absolute, UNC, device, alternate-data-stream or URL-scheme paths are rejected. A `..` that leaves the scene folder still resolves, with a warning.
- glTF and GLB files are capped at 4 GiB, and node hierarchies at 256 levels of depth.
- Asset paths for MTL files, textures and glTF images are checked. Absolute, rooted, drive-letter, UNC, device, URL-scheme and alternate-stream names are rejected, and so are reserved device names (CON, NUL, COM1 to COM9, LPT1 to LPT9). A reference that leaves the scene folder is rejected unless `MeshReadOptions::allowPathsOutsideSceneFolder` is set.
- Textures that exceed the dimension caps, and images that do not decode, fall back to the material factor with a warning. An MTL file over 64 MiB is skipped with a warning.
- A project's mesh source path that is a UNC, device, URL-scheme or alternate-data-stream path is refused. The layer is shown as unavailable, and the project still loads. Relative paths and local absolute paths are read.

### Numerics

- Unchanged: the splat forward pass and every 1.1.0 regression hash are bit-identical. The four original hashes and the ten rows added to `forward_regression_test` before the mesh work are unchanged. Kernels shipped in 1.1.0 are byte-identical, as `spirv_manifest_test` checks.
- Weighted blended OIT is approximate. Against SortedLists on the measured scenes, the mean absolute error per channel reaches 0.013 on interpenetrating glass and 0.062 on eight stacked panes of alpha 0.2 (FLIP 0.21). Behind or in front of splat fog, it stays within 1/255 on the mean. The numbers are in [docs/architecture.md](docs/architecture.md).
- Variable rate shading (Adaptive) is opt-in. On an RTX 5070 Ti at 1080p, unlit and WeightedOIT frames stay within the threshold tau; lit frames stay within tau + 1e-3 (measured 0.418 at tau 1.0). At a threshold of 1e-6 it is bit-identical to Off. The speed targets were not met, so the Viewer default is Off. The measurements are in [PERFORMANCE.md](PERFORMANCE.md).

### Known limitations

- TileRayDepth with transparent meshes is approximate. On a bonsai probe the error reaches 0.35.
- Mesh-only frames support only `DebugView::Final`, and they write no depth layout.
- At 4x MSAA, a pixel on an edge shared by two triangles can have alpha 0.4375 instead of 0.5.
- Adaptive variable rate shading is off for the Stochastic sort and for Differentiable forwards.
- WeightedOIT is unlit only. A lit frame with a visible BLEND triangle is refused.
- `backward()` is not supported with meshes. It throws, and the C ABI returns `SABERCAT_ERROR_UNSUPPORTED`.
- Studio's mesh instances are picked in the Inspector's list, not in the viewport. Mesh layers have no Gaussian selection, their materials are read-only, and they are not exported. The PLY, GLB and SPZ exports write the visible splat layers.
- Lit frames are refused with a visibility debug view.
- Studio's debug view does not follow the layer selection. Views the scene cannot show are disabled by scene content only.
- The 1.1.0 package's C self-test passes against the 1.2 library.

## [1.1.1] - 2026-12-03

### Fixed

- A library-only configure (`SABERCAT_BUILD_APPS`, `SABERCAT_BUILD_EXAMPLES` and `SABERCAT_BUILD_TESTS` all OFF, such as building `sabercat_c` alone) no longer fetches GLFW from GitHub. GLFW is fetched only when an app, example or test is built and no system `glfw3` is found. The build options are now declared before the GLFW decision in `CMakeLists.txt`.


## [1.1.0] - 2026-11-22

### Added

- Zip64 support in the project archive reader and writer (`src/renderer/zip_archive.cpp`). Projects over 4 GiB or with more than 65,534 entries now load and save. The writer uses Zip64 only when a classic zip cannot hold the project, so classic ZIP output is unchanged.
- `SPZWriter::write()` writes `.spz` files, the inverse of `SpzReader`. Container version 3 (gzip) is the default, and version 4 (zstd) is accepted. Positions outside about +-2048 are refused. Scale, opacity, DC color and SH are clamped, with one warning per write.
- Studio: **Export SPZ...** in the File menu and in the Type a Path submenu. It writes the visible layers as one merged SPZ.
- `Renderer::renderDebugView()` and `readDebugView()` render the debug views (alpha, depth, tile density, SH degree, final color) headless as RGBA float images, with `DebugViewScales` for the depth and density display scales. present() shows the same images.
- **Sabercat Compare** (`sabercat_compare`): compares two images or scenes. It is one executable that runs from the command line and will also open a window (GUI) when run with no arguments.
  - Command line: PSNR, FLIP and HDR-FLIP on the CPU. Inputs are PNG, JPEG, WebP, OpenEXR (`.exr`) and raw `.rgba32f` captures. It writes FLIP, HDR and difference maps as PNG, and a comparison report as JSON or CSV (`--report`). The exit codes are unchanged.
  - Window views: split and 2x2 views with synced zoom and pan, single, wipe, flicker and difference views, a pixel probe, and GPU PSNR and MSE. Vulkan is loaded only for the window, and `--selftest <dir>` runs its checks headless.
  - Splat scenes (`.ply`, `.spz`, `.splat`, `.ksplat`, `.sog`, `.gltf`, `.glb`) render beside images on one shared camera, with per-scene up-axis flip, antialias, SH cap and debug view, Depth, Alpha, Depth diff and Alpha diff maps, a depth readout in the probe, and the scene settings in project files.
  - LDR-FLIP is computed on the GPU. The window has a FLIP view, a ppd control (1 to 1000, default about 67), the FLIP mean in the metrics panel and the report, and a FLIP map export.
  - HDR-FLIP is computed on the GPU for Linear (EXR) pairs. It has an LDR/HDR toggle, a tone mapper, an auto or set exposure range and count, a progress bar with Cancel, an exposure map PNG export, and the HDR fields in the report.
  - MP4 (H.264) and WEBM (VP9) videos as sources, decoded with Media Foundation and converted from BT.709 on the GPU, with a transport bar (play, pause, step, seek, speed, loop), per-video trim, loop and time offset, and per-frame metrics.
  - Split with two sources is one image with a draggable divider (A left, B right), saved as `splitDivider` in the project.
  - Live scene updates: scenes render on every frame of a camera drag, metrics and LDR-FLIP update at up to 4 Hz (`flip.liveHz`) and once at rest, scene files reload when they change, and a render size change waits for the camera to rest.
  - `*.sabercat-compare` project files, exports (view PNG, difference map, report) and session logs: the window writes one log per run like the Viewer and Studio (`--log <path>` and `--no-log`); the command line writes none.
  - The apps package includes the comparer (`sabercat_compare`).
  ![Sabercat Compare](docs/media/sabercat-compare.gif)
- Release packages are built in CI: a tag-triggered workflow (`.github/workflows/release.yml`) builds both zips on a clean hosted runner, writes `SHA256SUMS.txt` and publishes build-provenance attestations, so a download can be verified against its commit with `gh attestation verify`. `tools/release.ps1 -VerifyCi` cross-checks the CI build against the locally tested one. The GPU tests still run locally before a release.
- Repository checks in CI (`tools/check_repo.py`, `.github/workflows/repo-checks.yml`): every source file needs the copyright and SPDX header, secret scanning, and no absolute local paths.
- Opt-in sort modes for the Viewer and the library: `Stable`, `TileRayDepth`, `PixelWindow`, `Hybrid` and `Stochastic`, set with `Renderer::setSortSettings()` and `SortSettings` (`sabercat/sort_settings.h`). The default sort is unchanged, and Differentiable runs always use it.
  ![Sort modes](docs/media/sabercat-sort-modes.gif)
- GPU stage timestamps in `ForwardPass` and `Renderer`: `setStageTimingEnabled()` and `lastStageTimings()`, off by default.
- Sorting study report in `docs/sorting-study.md`, with the `sabercat_sort_study` tool and the `sort_modes_test` checks.
- Viewer **Sort mode** panel for choosing the sort mode and its settings.
- Trainer example (`examples/trainer_example`): a small training loop that fits 512 Gaussians to renders of a synthetic torus with Adam, using only the C ABI (`backward_depth_view`, the image, depth and gradient views) and raw Vulkan kernels, with a finite-difference gradient check and the CTest entry `trainer_example`.
- Studio editing: box, sphere and rectangle selection of the active layer, with a highlight view. Transform of the selection (rigid and uniform scale, with a live preview), delete with compaction, duplicate, and undo and redo from the Edit menu (`Ctrl+Z`, `Ctrl+Y`) with a History window that lists every step and jumps to any of them. Adding, removing, moving, renaming and hiding or showing a layer are undoable steps, and so are Inspector transform edits.
  ![Studio editing](docs/media/sabercat-studio-editing.gif)
- Studio merges the visible layers on the GPU (`Renderer::mergeLayersOnGpu()`). The host merge stays for the PLY and SPZ exports and as the fallback.
- Library additions for editing: `Renderer::mergeLayersOnGpu()`, `setSceneBounds()`, `setSelectionHighlight()` with `HighlightSettings`, `lastForwardCamera()`, `Renderer::editPass()` with `EditPass`, `SelectionMask`, the `edit_math.h` helpers, `mergedLayerBounds()`, `GaussianCloud::allocateGPU()` and `setBounds()`, and the `ShadowFrameStats` refit counters.

### Fixed

- `GaussianCloud::downloadFromGPU()` now also refreshes the normals, base color and roughness, and metallic streams, not only the core streams and visibility.

## [1.0.1] - 2026-11-03

### Fixed

- Associate presentation wait semaphores with acquired swapchain images instead
  of frame slots, preventing reuse while the presentation engine may still own
  them. Recreate these semaphores with the swapchain.
- Limit Viewer to 240 FPS by default to avoid unbounded mailbox rendering.
  `--max-fps 0` restores unlimited rendering; `--diagnostic-seconds` provides
  bounded frame-timing runs for investigating responsiveness problems.
- Free scoped Vulkan command buffers after completed submissions. Previously,
  rendering retained another command-buffer allocation each frame until the
  pool was destroyed, causing memory growth and increasing pool-reset work
  even with relighting disabled.

## [1.0.0] - 2026-10-28

First public release.

### Added

- **Rendering** (`Sabercat::sabercat`, C++20, Vulkan 1.3 compute, Slang shaders)
  - Forward splat rendering with antialiasing, spherical harmonics up to the scene's degree, and level-of-detail parameters.
  - Optional per-pixel depth output from the differentiable forward. `Renderer` takes a `DepthLayout` (`None`, `Depth`, `DepthCoverage` or `DepthCoverageFront`) at construction, read with `readDepth()` or the zero-copy `depthView()`.
  - `Renderer::clearScene()`, for applications that hide every layer.
- **Training support**
  - Backward pass with gradients for the Gaussian parameters, using 32-bit float atomics.
  - Depth gradients: the `Renderer::backward()` overloads take dL/d(depth) in the depth layout. Color-only backward is unchanged.
- **Lighting and relighting**
  - Directional, point and rectangle lights and an environment light, with deferred shading.
  - Ray-traced shadows and a visibility bake (requires ray query). The bake sizes its GPU submissions to a time budget (`VisibilityBakeSettings::targetSubmitMilliseconds`), so dense scenes stay clear of the driver timeout.
- **Scene formats**
  - Read: PLY (including the SuperSplat compressed layout), `.splat`, SPZ, `.ksplat`, SOG (`.sog` bundle or `meta.json`), glTF / GLB with `KHR_gaussian_splatting`, and the cloud-v1 directory format (`sabercat.cloud-v1`).
  - Write: PLY, GLB, and cloud-v1 with its relight sidecar (`sabercat.relight-v1`).
- **Projects**: layer transforms and project files (`.sabercat`, format `sabercat.project`). A project round-trips bit for bit.
- **Integration**
  - Owned or borrowed Vulkan device, so an application can share its own device and Gaussian buffers with the renderer.
  - C ABI (`Sabercat::sabercat_c`, `c_api.h`) with lifecycle functions, error reporting and `struct_size` versioning for input and output structs. The depth layout and depth gradients are available through it (`SabercatRendererDesc::depth_layout`, `sabercat_renderer_read_depth()`, `sabercat_renderer_get_depth_view()`, `sabercat_renderer_backward_depth()` and `sabercat_renderer_backward_depth_view()`).
  - CMake package: `find_package(Sabercat 1.0 CONFIG)` finds any 1.x release.
- **Applications**
  - Sabercat Viewer (`sabercat_viewer`): orbit camera, drag and drop, relighting, and an ImGui debug panel.
  - Sabercat Studio (`sabercat_studio`): layers, an inspector, project save and open, PLY and GLB export, and a `--selftest` mode.
  - Native Windows Open and Save dialogs in both apps. A cloud-v1 folder is opened by its `manifest.json`.
  - Per-user `.sabercat` file association for Studio (Help > Register `.sabercat` files), under HKEY_CURRENT_USER and without administrator rights. See [Studio](docs/studio.md#register-sabercat-files).
  - Session logs, and Help > About with the logo, the log folder and Copy system info.
  - App icons and version information on both executables.
- **Testing**
  - 30 GPU tests registered with CTest. They fail on any Vulkan validation message.
  - A forward-output regression test with stored checksums (`forward_regression_test`).
  - CPU unit tests for the apps' GPU-free logic, run in CI.
- **Packaging**: a Windows x64 release zip (`sabercat-<version>-win64.zip`) with a self-test, and an apps zip (`sabercat-<version>-win64-apps.zip`) for people who only want to run the apps.
- **Documentation and policies**: README, build, viewer, Studio, library, C ABI, consuming, formats and architecture guides. Apache-2.0 license, NOTICE, third-party notices, Code of Conduct, contributing guide and security policy.

### Security

- Release packages do not embed the build machine's source or build paths. The release script builds from a mapped drive and fails if a package contains them.

### Numerics

Numerical behavior is covered by `forward_regression_test`, which stores hashes of the forward output. Any change that alters a stored hash gets an entry under Numerics in the release that makes it.

[1.3.0]: https://github.com/KashyapRajpal/Sabercat/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/KashyapRajpal/Sabercat/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/KashyapRajpal/Sabercat/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/KashyapRajpal/Sabercat/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/KashyapRajpal/Sabercat/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/KashyapRajpal/Sabercat/releases/tag/v1.0.0
