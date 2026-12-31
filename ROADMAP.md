# Roadmap

This page lists planned work after 1.0.0, grouped by the release it is
aimed at. It has no dates. Items are not promises, and an item can move
between releases. What ships today is in [CHANGELOG.md](CHANGELOG.md) and
[docs/architecture.md](docs/architecture.md).

| Release | Theme |
| --- | --- |
| 1.1 | Evaluation tooling; a sorting study against popping; release packages built in CI; repository checks (headers, secrets, local paths); Zip64 and an SPZ writer; Studio editing (first part of S2) |
| 1.2 (done) | Hybrid rendering (triangles and splats together) with dynamic rendering, OBJ import, triangle edge anti-aliasing (MSAA), opt-in variable rate shading and opt-in weighted blended OIT; Studio mesh layers and the transform gizmo, with project format version 2 |
| 1.3 (done) | Threading and queue safety, the Vulkan 1.4 floor, sanitizer CI on a software Vulkan device, a Linux CI build |
| 1.4 | Material system: a shared material table, a layered model, glTF materials and KTX2 textures |
| 1.5 | Reflections: reflection rays through the splats, a high-frequency environment and one-bounce reflections |
| 2.0 | Volumetric and neural rendering |

Sabercat Studio phases land during 1.x as they are ready (see
[Sabercat Studio](#sabercat-studio)).

## 1.1

- **Perceptual image comparison.** An image-comparison tool with PSNR and the
  FLIP perceptual metric, with error maps that show where two images differ.
- **Release packages built in CI.** A tag-triggered GitHub Actions workflow
  builds the packages on a clean runner and publishes build-provenance
  attestations, so a download can be verified against its commit. The GPU tests
  keep running on a local GPU before a release, and the CI build is
  cross-checked against the locally tested one.
- **Repository checks in CI.** A workflow that fails when a source file lacks
  the copyright and SPDX header, when a secret or credential is committed
  (secret scanning), or when a file contains an absolute local path (such as
  a drive-letter or user-profile path).
- **Sorting study.** The rasterizer sorts per tile by Gaussian center depth,
  which can pop when splats overlap. Measure the alternatives against the
  current sort for quality and cost:
  - per-pixel and hybrid sorting;
  - a stable depth sort across frames, so equal or near-equal depths do not
    swap order from one frame to the next;
  - stochastic transparency: order-independent blending from blue-noise
    samples with temporal reuse and a resolve pass, which avoids sorting
    artifacts at the price of noise.

  The study is time-boxed and ends in a measured report with a
  recommendation. The default sort does not change in 1.1; the alternatives
  are opt-in. Stochastic transparency is measured last.
- **Zip64.** The ZIP reader and writer in `src/renderer/zip_archive.cpp` read
  and write Zip64, so projects over 4 GiB or with more than 65,534 entries
  load and save. Archives that fit classic ZIP are written exactly as before.
- **SPZ writer.** Scenes export to SPZ (the reader exists today).
- **Trainer-side example.** A small example that drives the backward pass
  and the C ABI backward views from a training loop.
- **Studio editing, first part of S2.** GPU layer merge; a selection buffer
  with box, sphere and rectangle selection and a highlight view; transform
  (rigid and uniform scale), delete with compaction, and duplicate of the
  selection; undo and redo with a history panel. Lasso, polygon, brush, the
  screen-space outline, the transform gizmo and general affine transforms
  follow in a later 1.x release.

## 1.2: hybrid rendering (done)

Everything in this section is done in 1.2.0. [CHANGELOG.md](CHANGELOG.md) lists what
shipped and the known limitations.

**Hybrid rendering.** Triangle meshes in the same scene as splats, with
correct blending between the two.

- Triangles are rasterized with Vulkan dynamic rendering (no render pass
  objects, matching the rest of the engine).
- Opaque triangles render first and write depth. The splat tile rasterizer
  stops accumulating at each pixel's triangle depth, so opaque geometry
  occludes splats at almost no cost.
- Transparent triangle fragments go into the same per-tile, depth-sorted lists
  as the splats, so both blend in one front-to-back pass. This is exact where
  transparent triangles and splats interpenetrate, at the cost of a larger
  sort.
- Variable rate shading (`VK_KHR_fragment_shading_rate`) for the triangle
  pass. It is opt-in with a default of off, because the measured gains did not
  reach the bar set for a default.
- Shadows and visibility through both: the acceleration structure holds
  triangles next to the Gaussian boxes.
- **OBJ import.** Wavefront OBJ meshes load as triangle meshes beside glTF.
- **Anti-aliasing for triangle edges.** Triangle edges would otherwise alias
  against smooth splats. MSAA (chosen in the 1.2 plan), with hardware resolve
  and a coverage-aware composite.
- **Wider test scenes** (moved from 1.1). Regular checks on user-made phone
  captures (for example Scaniverse PLY exports) in addition to the classic
  research scenes. The scene suite harness is in 1.2 (`docs/testing.md`);
  scenes stay local and are not redistributed.
- **Order-independent transparency (opt-in).** Weighted blended OIT for unlit
  transparent triangles. It is approximate, so the sorted lists stay the
  default.
- **Moved to 1.4 or later:** the hardware-rasterized splat evaluation (splats
  drawn as quads through the graphics pipeline) and the splat per-tile shading
  rate. The per-tile prototype was not built.
- Candidates after 1.2: forward-lit order-independent transparency (lit glass
  with OIT is refused in 1.2), and fixed-occluder gradients for meshes
  (`backward()` is refused with meshes in 1.2).

**Studio mesh layers and transform gizmo.** Studio places `.obj`, `.gltf` and
`.glb` files as mesh layers that refer to their source files. Their placement,
instances and visibility are edited with numeric fields and with a transform
gizmo. Projects are saved in format version 2. The Viewer is view-only.

| Item | Done when |
| --- | --- |
| Hybrid rendering | Opaque and transparent triangles composite with splats to match a CPU reference compositor on test scenes, within a stated tolerance |

## 1.4: material system

**Material system.** Extends the per-Gaussian metallic, roughness and base
color values with a material table that splats and triangles share.

- A material table, and a per-Gaussian (and per-triangle) material index.
- A layered model: base metallic-roughness, plus clearcoat, sheen,
  transmission and emission.
- Mapping to and from glTF materials (the core model and the `KHR_materials_*`
  extensions).
- KTX2 and Basis textures (`KHR_texture_basisu`), so material textures can
  ship in compressed form.
- Studio's material painting (phase S5) writes material parameters.

| Item | Done when |
| --- | --- |
| Material system | Every material layer matches a CPU port of the shading model; glTF materials round-trip through import and export |

## 1.5: reflections

**Reflections.**

- Reflection rays through the splat acceleration structure. Unlike shadow
  rays, which need only an order-independent transmittance product, reflection
  rays composite color in depth order through many semi-transparent splats.
- A high-frequency environment (a cube map or equirectangular map) for
  specular, alongside today's degree-2 spherical-harmonic environment, which
  stays for diffuse light, so mirror-like and metallic surfaces reflect
  sharply.
- One-bounce reflections: a reflected ray may hit a surface that is itself
  reflective, and the reflection shows that reflection once.

| Item | Done when |
| --- | --- |
| Reflections | Reflection rays match a CPU reference ray compositor through the splats; a chrome sphere reflects its surroundings |

## 2.0: volumetric and neural rendering

A volumetric rendering track, shown in a new app (`sabercat_volumes`), with
the core passes in the library so Studio can use them. It is a major release
because the scene and rendering API grow beyond splats and triangles.

| Milestone | Scope | Done when |
| --- | --- | --- |
| V1 | Ray-marched participating media: fog, clouds and smoke with single scattering, light shadowing and a sky. Fog composited into splat scenes using their depth. Gaussian volumes: media stored as volumetric 3D Gaussians, integrated in closed form along rays through the existing Gaussian acceleration structure | Homogeneous media match the analytic transmittance `exp(-sigma * d)`. Every pass matches a CPU reference marcher within a stated tolerance |
| V2 | Neural volumes: a small multilayer perceptron with a hash-grid encoding predicts density and color. It is trained on the GPU to reproduce a procedural or grid volume, then rendered in real time | The forward pass matches a CPU port. Gradients match finite differences. The fitted volume renders within a stated error of its source |
| V3 | Neural volumes trained from multi-view images | A captured scene reconstructs within a stated image error |

## Sabercat Studio

Studio phases are described in [docs/studio-design.md](docs/studio-design.md).

| Phase | Scope | Done when |
| --- | --- | --- |
| S2 | Editing. In 1.1: GPU layer merge (layer transforms applied by a kernel instead of on the host), box, sphere and rectangle selection, transform, delete, duplicate, undo. Later in 1.x: lasso, polygon and brush selection, a screen-space outline around the selected splats, a gizmo | Every operation matches a CPU reference on a synthetic cloud. Undo restores the buffers bit-exactly |
| S3 | Trainer plugin: time-sliced training and refine-to-photo inside Studio, with an index remap after edits | A capture trains while the viewport stays interactive. Editing during training keeps the optimizer state consistent |
| S4 | Generation: a generator plugin interface, a sidecar backend, then an in-process backend | One image becomes splats inside Studio. Both backends render the same result within a stated tolerance |
| S5 | Material painting and relight export: a brush for material parameters (base color, roughness, metallic, normals, and the material system's layers from 1.4), a vendor glTF extension for relight data, and PLY attributes that other 3DGS tools read | A painted, relit scene exports and reloads with identical streams |

Studio items that are not yet in a phase:

- Lights, environment and bake settings saved in project files.
- **Share as a web page.** Export a scene with a standalone HTML viewer, so it
  can be opened in a browser without installing anything.
- **Automation.** A scripting surface for Studio (for example embedded Python)
  and a Model Context Protocol (MCP) server, so scripts and tools can load,
  edit, render and export scenes.

The plugin interface is a proposal. See the "Plugin interface (proposed)"
section of [docs/studio-design.md](docs/studio-design.md).

## Engine

- **Occlusion culling** in the forward pass. Deferred when the frustum and
  LOD culling landed.
- **Threading and scheduling follow-ups.** The 1.3.0 release fixes the
  queue and teardown lifetime risks found in a threading audit. What it
  leaves is listed here. The items for 1.4 and later are recommendations
  and wait for measurements.
  - 1.4: present fences through `VK_EXT_swapchain_maintenance1` on devices
    Sabercat creates, so the presentation engine's use of the per-image
    semaphores and the swapchain is waited on formally. Borrowed contexts
    would need a new feature declaration.
  - 1.4: background parse and decode for Viewer load, Studio import and
    Compare image open (uploads and scene replacement stay on the owner
    thread), and Studio save and export from an immutable snapshot.
  - 1.4: fewer host waits inside a frame, with the public synchronous
    contract unchanged.
  - 1.5: a resumable visibility bake with progress and cancellation.
  - After 1.4, with measurements: parallel secondary-buffer recording and
    async compute on a second queue. Timeline semaphores come with async
    compute, because borrowed contexts would need a new feature declaration.
    Compare video decode and prefetch belong to the Compare app. A UI and
    render thread split is not planned.
- **Shader compile in a non-ASCII build folder.** `slangc` cannot write its output into a
  folder whose path is not ASCII, so a build tree in such a folder fails while compiling shaders
  (MSVC's `/utf-8` fixes the compiler targets, not `slangc`). Build in an ASCII folder for now. A
  fix needs a `slangc` change or a build step that writes to an ASCII temporary folder. See the
  Troubleshooting table in [docs/building.md](docs/building.md).

## Platforms

- **macOS.** The first macOS release runs on Vulkan 1.3 through the Vulkan
  loader, with LunarG's KosmicKrisp driver (Apple silicon, macOS 26 or later)
  or MoltenVK (macOS 14 or later). macOS builds require Vulkan 1.3; Windows and
  Linux require Vulkan 1.4. Ray-traced shadows, the visibility bake and
  variable rate shading are not available on macOS unless the driver adds
  them. Intel Macs run through MoltenVK on a best-effort basis, with no release
  target. The Viewer, Studio and Compare ship as `.app` bundles. Aimed at a 1.x
  minor release, with no number yet.
- **Metal (later).** A native Metal backend for Apple silicon, so macOS gets
  ray tracing and does not depend on a Vulkan layer. It needs a rendering
  abstraction inside the library, planned for the 2.0 cycle, and then lands in
  2.x minor releases. The C ABI keeps its current functions and gains
  Metal-specific ones.
- **Linux.** CI builds Sabercat on Linux (GCC 12 and Clang) and runs the CPU tests, the sanitizer job runs the GPU tests on Mesa lavapipe, and a POSIX script packages a `.tar.gz`. Linux is not a supported release target yet: it is untested on real GPUs, and the native file dialogs and Browse button are Windows-only. Compare is Windows-only.

## Formats

Writers to add, so scenes leave Sabercat in compressed delivery formats as
well as PLY and glTF:

- SOG (PlayCanvas's WebP-based bundle; the reader exists today).

Formats that the readers do not load yet:

- `.splatv` (4D, animated splats). It needs the per-Gaussian time stream
  that the cloud already reserves (`GaussianCloud::times`), and its own
  loader.
- SOG v1, and streamed `lod-meta.json` scenes.
- `.ksplat` files with spherical harmonics degree 3, if the reference
  implementation defines a layout for them. It defines degrees 0 to 2 today,
  and the reader supports those.
- glTF compression extensions other than SPZ.

## Not planned

- Mesh authoring. (Hybrid rendering in 1.2 renders imported triangle meshes;
  it does not edit them.)
- Cloud services.
