# Sabercat Viewer

`sabercat_viewer` is an interactive window for Gaussian splat scenes. It
loads a scene, lets you move the camera, and shows the scene with the
renderer's debug views and lighting.

The viewer is a test and inspection tool. It is not an editor, and it is
view-only: it opens one asset at a time (a scene file, a mesh file or a
`.sabercat` project) and never writes a file. To combine layers, edit Gaussians
or export a scene, use [Sabercat Studio](studio.md).

## Start the viewer

```powershell
sabercat_viewer.exe [scene] [flags]
```

| Argument | Effect |
|----------|--------|
| `scene` | A scene file, a mesh file or a `.sabercat` project to open at start-up. Only the first non-flag argument is used. See [Projects](#projects). |
| `--relight` | Start with the Relight window's lighting turned on. |
| `--borrowed` | The app creates the Vulkan device and lends it to the renderer. Without it, the renderer creates its own device. |
| `--validation` | Turn the Vulkan validation layer on, also in Release builds. |
| `--no-validation` | Turn the validation layer off, also in Debug builds. |
| `--log <path>` | Write the session log to this file instead of the default place. See [Logs and system info](#logs-and-system-info). |
| `--no-log` | Write no session log file. |
| `--max-fps <n>` | Limit rendering to at most this many frames per second. Default: 240; 0 disables the limit. |
| `--diagnostic-seconds <n>` | Log FPS, average forward/present times, maximum frame work time, tile-instance count and relight state once per second; exit after this many seconds of the render loop. 0 disables diagnostics. |

The default frame limit leaves GPU time for the desktop and other applications,
including when a small scene could render hundreds of times per second. The
Debug panel shows the active limit. Use `--max-fps 0` for throughput measurements.
Diagnostic timing starts after scene loading; it cannot interrupt a blocked GPU call.

With no scene argument, the viewer loads the first scene it finds in the
`assets` folder. See [Scenes](#scenes).

Supported scene inputs:

| Format | Notes |
|--------|-------|
| `.ply` | 3D Gaussian Splatting PLY. |
| `.splat` | Binary splat format. Carries DC color only, so the scene is SH degree 0. |
| `.spz` | Compressed splat format. The file also sets antialiasing. |
| `.ksplat` | Compressed splat format. |
| `.sog` or `meta.json` | SOG scene: a set of WebP images with a `meta.json`. |
| `.gltf`, `.glb` | glTF with the `KHR_gaussian_splatting` extension, or with triangle meshes, or both. See [Meshes](#meshes). |
| `.obj` | Wavefront OBJ triangle meshes, with their `.mtl` file. See [Meshes](#meshes). |
| `manifest.json` | A cloud-v1 directory, which is a folder with a `manifest.json`. |
| `.sabercat` | A Sabercat project, opened read only. See [Projects](#projects). |

## Window

The viewer draws the scene full screen. Three windows sit on top of it. **Scene objects** is a section of the Sabercat Debug window, not a window of its own: it lists the splats and each mesh instance, with a visibility checkbox per mesh instance, and selecting a row enables its settings. See [Debug views](#debug-views).

| Window | Contents |
|--------|----------|
| Sabercat Debug | Scene list, file path, the **Scene objects** section, debug views, Meshes, camera, rendering options and LOD |
| Relight | Lighting, shadows, lights and baked visibility. See [Relight window](#relight-window). |
| About Sabercat | The logo, version, license, third-party notices, the log file, and the **Copy system info** and **Open logs folder** buttons. Opened with the **About** button in the Sabercat Debug window. |

The window title shows the version, with the pre-release suffix when the
build has one (for example `Sabercat Viewer 1.0.0-beta.1`). The debug window
shows the frame rate, frame time and the number of Gaussians in the scene.

## Logs and system info

Each run writes a log file to `%LOCALAPPDATA%\Sabercat\logs`, named
`viewer-<yyyymmdd-hhmmss>.log`. The newest 10 viewer logs are kept and older
ones are deleted at start-up. Every line the console shows also goes to the file.
Use `--log <path>` to write to another file, or `--no-log` to write none.

**About > Copy system info** puts a plain-text block on the clipboard:
the version and git commit, the build configuration, the Windows version, the
GPU, its driver and Vulkan version, ray query and float atomics support, the
validation state and the log file path. Paste it into a bug report together
with the log file. **Open logs folder** opens the folder in Explorer.

## Camera

| Input | Action |
|-------|--------|
| Left-drag | Orbit around the pivot |
| Right-drag | Pan |
| Mouse wheel | Zoom |
| `Q` / `E` | Roll the camera left or right |

The camera orbits around a pivot. Full rotation is allowed, including past
straight up or down.

Camera input is ignored while the pointer is over a window, so dragging a
slider does not move the camera.

| Button | Action |
|--------|--------|
| Reset camera | Return to the default camera. |
| Frame scene | Move the camera back until the whole scene fits. It frames the 90th-percentile radius, so a few distant background Gaussians do not shrink the subject. |

The debug window shows the focus radius, the full radius and the camera
distance under **Frame scene**. Hover over the button for a note on how the
framing is chosen.

## Scenes

The scene list shows the scene files found under `assets`, searched
recursively. The viewer looks for `assets` in the current folder and in the
folders above it, and in the usual build output folders.

The list shows `.ply`, `.splat`, `.spz`, `.ksplat`, `.sog`, `.gltf`, `.glb` and
`.obj` files, and the `meta.json` of an unbundled SOG folder. cloud-v1
`manifest.json` files and `.sabercat` projects are not listed.

Ways to load a scene:

- Select a name in the scene list, then click **Load**. Load replaces the
  open splats and meshes.
- Click **Browse...** and choose a scene, mesh or project file in the Windows
  Open dialog. The file is added to the top of the scene list, selected, shown
  in the path box and loaded. For a cloud-v1 scene, choose its `manifest.json`.
- Type or paste a path in the path box and press Enter. The path is added
  to the top of the scene list, selected, and loaded. A cloud-v1 scene can
  also be given as its folder. If there is no file or folder at the path, the
  box shows an error and nothing loads.
- Drop a file or folder onto the window. It is added to the list, selected and
  loaded.

The list keeps the paths you added for the session, most recent first, with no
duplicates. **Load** reloads the selected entry, or loads another one you pick
from the list. While the Browse
dialog is open the window keeps drawing, and **Load**, **Browse...** and Enter
in the path box wait until the dialog closes. Canceling the dialog changes
nothing.

If a dialog cannot be shown (the reason is written to the log), type the path
in the path box and press Enter instead.

A failed load shows the error in red under the buttons. Click the message
to clear it. A failed splat load keeps the previous splats, and a project that
cannot be read keeps the current asset. A mesh load that fails after the splats
of the same file loaded leaves those splats without meshes, and a failed
mesh-only load leaves the scene empty (the error says why). A failure while a
project is applied can leave the scene partly changed.

After a load, the camera frames the new scene (the splats and the visible
meshes together) and the maximum SH degree is lowered to what the new scene
carries. A project that stores a camera keeps it (see [Projects](#projects)).

### Sample scene

Sabercat ships no sample scenes. Open any scene you have in a supported
format. The scene list shows what it finds under `assets\`.

## Projects

A `.sabercat` file is a Studio project. The viewer opens it read only: it shows
the file as it was last saved, and it never writes a file. There is no save and no
gizmo here. You can select a splat or mesh instance in the **Scene objects** list to
change its settings, but the file is never changed. Open a project with the command line, the path
box, **Browse...** (the dialog offers projects with the scene files) or a drop.

The viewer applies these parts of the project:

- **Layers.** The visible splat layers are merged into the splat scene. A
  hidden splat layer stays out of the scene. The triangles of each mesh layer
  are added as meshes, and the layer's visibility sets its instances' drawn
  state: a hidden layer's instances stay hidden.
- **Mesh sources.** A mesh layer records the path of its source file (a
  relative path when there is one), not the triangles. The viewer reads the
  source when it opens the project. A source that is missing or cannot be read
  is listed in the **Project** section, and that layer is not drawn. A project
  moved without its sources loses those meshes.
- **Camera, SH degree and debug view.** These are the values the project
  stores. A project that stores no camera is framed like any other scene. A
  stored debug view opens with Splats selected in **Scene objects**, when the
  frame can show it. Otherwise it is shown as Final.
- **Relight.** The scalar settings come from the project: enabled, output,
  exposure, environment preset and intensity, shadow mode and map resolution,
  ray samples, ray-tracing quality and progressive shadows. The lights are not
  in the project. They are placed at the Relight window's defaults, from the
  scene's bounds, as Studio does after an open.

The **Project** section of the panel lists the file name, the Sabercat version
that saved it, its format version, and for each layer its name, its kind, its
Gaussian or triangle count, whether it is visible, and any problem or reader
warning. The section has no controls.

The viewer shows the file as last saved. Changes that Studio has not saved are
not visible, and the viewer does not reload when the file changes: open the
project again to see a newer save. A project saved by Sabercat 1.2.0 cannot be
opened by Sabercat 1.1.x or 1.0.x.

A project that cannot be read keeps the current asset, and the error is shown
in red.

## Meshes

The viewer draws triangle meshes next to the splats, from `.obj` files and from
`.gltf`/`.glb` files with triangle primitives. Opaque, MASK and BLEND materials
are supported, with a base color texture and the PBR factors of glTF. Other
textures and extensions are ignored, and the reader says so in the warnings.

What a file loads depends on what it holds:

- Splats only: the splats load, as before.
- Meshes only (`.obj`, or a glTF with only triangles): the meshes load.
- Both (a mixed glTF): the splats and the meshes load.

A plain **Load**, a drop or a Browse replaces the splats and the meshes. A
project shows the meshes it holds, as described in [Projects](#projects).

If a mesh texture is missing, or the reader meets something it does not
support, the material uses its factor and the warning is listed under the
**Meshes** section. Meshes can be refused on a device whose submit queue has no
graphics support (for example with `--borrowed`, if the app's queue cannot draw).
The **Meshes** section then says so, a mesh-only file is refused, and a mixed
glTF loads its splats only.

The **Meshes** section of the Sabercat Debug window has the settings below.
They apply to all meshes (labelled "Applies to all meshes") and are enabled
when a mesh instance is selected in **Scene objects**.

Each mesh instance has a visibility checkbox in **Scene objects**. Unticked
instances are not drawn. The checkboxes apply to this session only: they are
not saved and never change a file.

| Control | Effect |
|---------|--------|
| Antialiasing (MSAA) | 1x, 2x, 4x or 8x, up to the device's limit. Until you pick a count the viewer uses 4x, or 2x with Relight on. |
| Shading rate | Off or Adaptive. Shown only when the device supports variable rate shading. Off is the default. Adaptive is opt-in: it coarsens the shading of flat regions, and it measured slower or neutral on the test hardware ([PERFORMANCE.md](../PERFORMANCE.md), Hybrid rendering). Stochastic and Differentiable frames run Off. |
| Occlusion depth bias | A splat counts as in front of a triangle only when it is this much closer, in view-space units. 0 by default. |
| Transparency | **Sorted lists** (exact, the default) or **Weighted OIT** (order-independent, approximate, unlit only). Weighted OIT is disabled while Relight is on. |
| Stats | Visible instances, draws, transparent fragments stored, dropped and capacity, the transparency mode the last frame used, whether variable rate shading ran, and the MSAA count. |
| Mesh stage timings | A table of the GPU time of each mesh stage for the last frame, when **Show stage timings** is on. A stage that did not run in that frame shows n/a. |

Two sort modes depend on the transparent meshes. Pixel window and Hybrid are
disabled in the sort mode list while a visible transparent (BLEND) mesh exists,
and the viewer falls back to Default when one is selected and a transparent mesh
appears. Stochastic is allowed with meshes, and is disabled with Relight, as
before. See [Sort mode](#sort-mode).

Debug views with meshes: the debug views need Splats selected in **Scene
objects**, and a mesh-only scene (no splats) shows only Final. Depth is not
available while Weighted OIT draws transparent meshes, and SHDegree is not
available while transparent meshes are visible in the sorted-list mode. For
those views the frame shows Final and the panel says so.

Framing and picking: the camera frames the splats and the visible meshes
together. The viewer has no picking: you select the splats or a mesh instance from the
**Scene objects** list only, not in the viewport.

Limitations in this version:

- Studio does not support meshes in 1.2.
- Relight shadows cover the meshes in the shadow modes the splats use. Ray
  traced shadows need ray query on the device, as before.
- Weighted OIT is unlit only. With Relight on, the transparency mode is Sorted
  lists.
- Adaptive shading does not run for Stochastic or Differentiable frames.

## Debug views

The **Debug view** radio buttons switch what is drawn. Press `V` to step through
the enabled views. The debug views and the splat settings (Antialiased, Max SH
degree, LOD, sort and stage timings) are enabled only when Splats is selected in
**Scene objects**. With nothing selected they are disabled, and the panel shows
the hint "Select Splats or a mesh in Scene objects to change its debug settings."
With a mesh instance selected, the Meshes settings are enabled instead and the
debug views stay on Final. A selection change that makes the current view
unavailable returns it to Final. `V` does nothing when only Final is enabled.
A load clears the selection and sets Final.

| View | Shows |
|------|-------|
| Final | The rendered image. This is the normal view. |
| Alpha | Coverage, in grayscale. |
| Depth | Depth of the frontmost contributing Gaussian, in grayscale. |
| TileDensity | A heatmap of how many Gaussians land in each tile. Useful for finding dense areas. |
| SHDegree | A heatmap of the effective SH degree per pixel, from blue (degree 0) to red (degree 3), scaled by coverage. Shows the appearance LOD at work. |

## Rendering options

| Control | Effect |
|---------|--------|
| Flip up axis | Flips the scene's up axis. Use it for scenes authored with Y pointing down, which are common from COLMAP and the INRIA 3DGS convention. They render upside down otherwise. |
| Antialiased (opacity compensation) | Scales each Gaussian's opacity by its true-to-dilated footprint ratio. The file sets the default for `.spz`. `.ply` and `.splat` default to off. Turn it on for a mip-splatting `.ply` that looks oversaturated. |
| Max SH degree (SH0 to SH3) | Limits the view-dependent color. SH0 is flat color, SH3 is full quality. Degrees above the scene's own degree are disabled. |

The **Tile instances** line shows how many tile entries the last frame used,
out of the scene's Gaussian count.

### Sort mode

The **Sort mode** list in the Sabercat Debug window chooses the order in which
each tile's Gaussians are blended. `Default` is the shipped order and the
start-up choice. The other entries are opt-in and apply to Viewer runs only.

| Entry | Settings shown |
|-------|----------------|
| Default | None. Depth-sorted blending. |
| Stable (sticky keys, not recommended) | **Buckets per octave** (64 to 4096) and **Hysteresis (buckets)** (0 to 8). |
| Tile ray depth | None. |
| Pixel window | **16 px** or **32 px**. |
| Hybrid (ray depth + window 8) | None. The window is fixed at 8 px. |
| Stochastic | **Samples** (4 or 8), **Accumulation frames** (1 to 256) and **Temporal mode**. **EMA weight** (0.02 to 1.0) appears for Exponential average. |

With **Relight** on, Pixel window, Hybrid and Stochastic are disabled in the
list, and hovering over them shows "needs Relight off". With a visible
transparent mesh, Pixel window and Hybrid are disabled too (see [Meshes](#meshes)). **Show stage timings**
adds a table of the GPU time of each forward stage for the last frame. A new
scene resets the Stable keys and the Stochastic history.

The measurements behind these modes are in [sorting-study.md](sorting-study.md).
The rules for each mode are in [architecture.md](architecture.md#sort-modes).

## Level of detail

The LOD controls reduce the work per frame. They change only the viewer's
output. They never change a training pass. All of them are off by default.

| Control | Effect |
|---------|--------|
| Min screen radius (px) | Culls Gaussians whose projected size is below this many pixels. `0` is off. Values up to 1.5 px cull nothing. |
| Drop Gaussians (geometry LOD) | Drops Gaussians by distance and by how many are in a tile. |
| Reduce SH degree (appearance LOD) | Lowers the SH degree with the same distance and density measures. Quality falls before Gaussians disappear. |

When either LOD is on, these sliders appear:

| Slider | Meaning |
|--------|---------|
| LOD near distance | Distance below which nothing is reduced. |
| LOD far distance | Distance at which the maximum reduction applies. |
| Density reference | Tile density scale used by the density measure. |
| Max drop (distance) | Largest fraction of Gaussians the distance rule may drop. |
| Max drop (density) | Largest fraction of Gaussians the density rule may drop. |
| SH falloff (distance) | Largest fraction of SH bands the distance rule may reduce. Shown with appearance LOD. |
| SH falloff (density) | Largest fraction of SH bands the density rule may reduce. Shown with appearance LOD. |
| SH band fade width | How smoothly a band fades out before it switches off. `0` is a hard switch. `1` is continuous. |

The **SHDegree** debug view shows the appearance LOD result.

## Relight window

The Relight window turns on deferred lighting for the scene. It is off
unless you start the viewer with `--relight` or tick the box.

| Control | Effect |
|---------|--------|
| Relight (G-buffer + deferred lighting) | Turns the lighting pass on. |
| Show | What the lighting pass displays: Lit, Normal, Base color, Roughness, Metallic, Ambient occlusion, Visibility (light 0) or Depth. |
| Exposure | Logarithmic exposure scale. |
| Environment | None, Uniform or Sky. |
| Environment intensity | Scale of the environment light. |
| Shadows | Off, PCSS (soft, fast), Ray traced (reference), or Baked SH. Baked SH is available after **Bake visibility** has run for the current scene. |
| Shadow map | Shadow map size for PCSS, 256 to 4096. |
| Rays per axis, Progressive, RT quality | Ray-traced shadow settings. Progressive traces one ray per frame and becomes exact once it converges. RT quality trades accuracy for speed. |
| Shadows status line | Shows whether the shadows are reused or still converging. |

### Baked visibility and teacher samples

These need ray query. When the GPU lacks it, the section says so and the
buttons are disabled.

| Control | Effect |
|---------|--------|
| Bake directions | Number of directions used for each Gaussian's visibility bake, 16 to 1024. |
| Bake visibility | Precomputes visibility for every Gaussian. Baked SH shadows then run in real time. |
| Teacher samples | Generates visibility training samples from the last lit frame, for a trainer. |
| Visibility debug | Off, the error against the ray-traced reference, or the sample locations. |

The bake belongs to the loaded scene. Loading another scene removes it.

### Lights

| Control | Effect |
|---------|--------|
| Type, Color, Intensity | Per light. Types are Directional, Point and Rect. |
| Direction, Position, Half width, Half height | Shown for the matching light type. |
| Casts shadows | Per light. |
| Remove | Removes that light. |
| Add point light | Adds a point light near the scene, up to the maximum number of lights. |
| Reset to scene | Removes the lights and places the default lights for the scene again. |

## Troubleshooting

| Symptom | What to check |
|---------|---------------|
| Black or empty window | The scene may be outside the view. Click **Frame scene** or **Reset camera**. Check the Gaussian count. |
| Scene upside down | Tick **Flip up axis**. |
| Scene looks oversaturated (`.ply`) | Tick **Antialiased (opacity compensation)**. |
| Load error in red | Read the message. It names the reader's error, for example a bad header or an unsupported format. |
| `Validation layer ... not installed` warning | Install the Vulkan SDK, or ignore it. The viewer runs without the layer. |
| Shadow or bake controls are grayed out | The GPU lacks ray query, or you have not baked the scene yet. |
| Mesh file loads but nothing shows | Check the instance checkboxes in **Scene objects** and the Visible instances count. Click **Frame scene**. |
| **Meshes** section says meshes are not supported | The device's submit queue cannot draw (for example a `--borrowed` device on a queue without graphics). Mesh files are refused there. |
| A layer in the **Project** section has a problem | Its mesh source is missing or unreadable at the path the project records. Put the file back at that path, then open the project again. |
