# C API guide

`sabercat_c` is the C ABI of Sabercat. It is a shared library, `sabercat_c.dll`
on Windows, with the header `sabercat/c_api.h`. Use it from C, from any language
that can call C (Python ctypes or cffi, for example), or from C++ code that
prefers not to link the C++ library.

The C++ API is in [library.md](library.md). Both APIs drive the same renderer.
The C ABI covers the renderer's main calls, but not all of them. See
[Not in the C ABI](#not-in-the-c-abi).

## Contents

- [Linking](#linking)
- [Lifecycle](#lifecycle)
- [Error handling](#error-handling)
- [Struct versioning](#struct-versioning)
- [Data layout](#data-layout)
- [Threading](#threading)
- [Functions](#functions)
- [Not in the C ABI](#not-in-the-c-abi)

## Linking

| Item | Value |
|---|---|
| Header | `sabercat/c_api.h`. Needs only `<stdint.h>` and `<stddef.h>`. |
| CMake target | `Sabercat::sabercat_c` (shared) |
| Runtime library | `sabercat_c.dll`, beside your executable. `sabercat_copy_runtime_dlls(<target>)` copies it. |
| API version | `SABERCAT_C_API_VERSION` (1), and `sabercat_api_version()` at run time |

On Windows the functions are `__declspec(dllimport)` unless you define
`SABERCAT_C_BUILD` while building the DLL itself. A non-Windows build uses default
visibility, but Sabercat targets Windows.

## Lifecycle

A renderer is created, used, and destroyed by the caller. Each `sabercat_renderer_*`
function that takes a renderer handle needs one from `sabercat_renderer_create`
or `sabercat_renderer_create_borrowed`.

```c
#include <stdio.h>
#include "sabercat/c_api.h"

int main(void)
{
    SabercatRendererDesc desc = {0};
    desc.struct_size = sizeof(desc);
    desc.width = 512;
    desc.height = 512;
    desc.shader_dir = "path/to/shaders";     /* directory with *.comp.spv */
    desc.enable_validation = 0;

    SabercatRenderer * r = NULL;
    if (sabercat_renderer_create(&desc, &r) != SABERCAT_OK)
    {
        fprintf(stderr, "create failed: %s\n", sabercat_last_error());
        return 1;
    }

    if (sabercat_renderer_load_scene(r, "scene.ply") != SABERCAT_OK)
    {
        fprintf(stderr, "load failed: %s\n", sabercat_last_error());
    }

    /* set a camera, render, read the image ... */

    sabercat_renderer_destroy(r);            /* accepts NULL */
    return 0;
}
```

| Function | Creates or destroys |
|---|---|
| `sabercat_renderer_create(desc, &out)` | A renderer on a device Sabercat creates (ownership model A) |
| `sabercat_renderer_create_borrowed(desc, device, &out)` | A renderer on a device the caller created (model B). See below. |
| `sabercat_renderer_destroy(r)` | Releases the renderer. Accepts NULL. |

`SabercatRendererDesc` fields:

| Field | Meaning |
|---|---|
| `struct_size` | `sizeof(SabercatRendererDesc)` |
| `width`, `height` | Output image size |
| `shader_dir` | Directory with the compiled `*.comp.spv`. Required for rendering. |
| `enable_validation` | Non-zero turns on the Khronos validation layer, if installed. Ignored by `sabercat_renderer_create_borrowed`. |
| `reserved0`, `reserved1` | Padding for the ABI layout. Not read. Set them to 0 (a zero-initialized desc does). |
| `depth_layout` | A `SabercatDepthLayout` value (0, 1, 2 or 4) that fixes the depth output for the renderer's life. 0 writes no depth output. Other values return `SABERCAT_ERROR_INVALID_ARGUMENT`. See [Depth output](#depth-output). |

### Borrowed device

`sabercat_renderer_create_borrowed` runs on a device the caller created. Get the
device description from another renderer with `sabercat_renderer_get_device_info`,
or fill a `SabercatDeviceInfo` yourself.

| `SabercatDeviceInfo` field | Meaning |
|---|---|
| `instance`, `physical_device`, `device` | Vulkan handles, as `void *` |
| `compute_queue`, `compute_queue_family` | The queue all Sabercat work runs on |
| `vulkan_api_version` | The instance's API version. Must be at least 1.4. |
| `float32_atomic_add` | Whether `shaderBufferFloat32AtomicAdd` was enabled. Needed for backward. |
| `ray_query` | Whether ray query was enabled. Read only when `struct_size` covers the field. |
| `reserved0` | Written as 0, never read. |

The device is checked first. A failure returns `SABERCAT_ERROR_INVALID_ARGUMENT` with
a message that names the problem. The renderer does not own the device. Destroy
the renderer before the owner destroys the device.

## Error handling

Every function returns `SabercatResult`, except `sabercat_api_version`,
`sabercat_last_error` and `sabercat_renderer_destroy`. No C++ exception crosses
the boundary.

| Value | Meaning |
|---|---|
| `SABERCAT_OK` (0) | Success |
| `SABERCAT_ERROR_INVALID_ARGUMENT` (1) | A null pointer, a size mismatch, or a bad value |
| `SABERCAT_ERROR_INVALID_STATE` (2) | For example, backward before a differentiable forward |
| `SABERCAT_ERROR_UNSUPPORTED` (3) | For example, the device lacks fp32 buffer atomics |
| `SABERCAT_ERROR_RUNTIME` (4) | Vulkan, I/O, or any other failure |

`sabercat_last_error()` returns a message for the last failing call on the calling
thread. The string is thread-local. It stays valid until the next failing call on
that thread. Copy it if you need it later.

## Struct versioning

Structs that start with `struct_size` let the library add fields without breaking
callers.

- Set `struct_size` to `sizeof` the struct you pass.
- An older caller with a smaller `struct_size` is honored. Fields after its
  size are not read, and a newer library does not write past it.
- Output structs are written only up to the `struct_size` the caller passed.
- Set `struct_size` on output structs too, for example `SabercatGaussianStorage`,
  `SabercatDeviceInfo` and `SabercatLightingSettings`.
- `SabercatRendererDesc` is 40 bytes on 64-bit. A caller built against the
  earlier 32-byte header passes `struct_size` 32, and its `depth_layout` is then
  read as 0 (no depth output). The create functions accept any `struct_size` of
  28 or more.

These structs carry `struct_size`: `SabercatRendererDesc`, `SabercatGaussians`,
`SabercatGradients`, `SabercatCamera`, `SabercatDeviceInfo`,
`SabercatBorrowedGaussians`, `SabercatGaussianStorage`, `SabercatLight`,
`SabercatEnvironment`, `SabercatLightingSettings`, `SabercatShadowSettings`,
`SabercatMaterial`, `SabercatTexture`, `SabercatMeshData` and
`SabercatMeshRenderSettings`.

The view structs (`SabercatBufferView`, `SabercatGaussianViews`,
`SabercatGradientViews`, `SabercatRelightViews`) have no `struct_size`. Their
layout is fixed. The mesh records (`SabercatMeshPrimitive`, `SabercatMesh`,
`SabercatMeshInstance`) have no `struct_size` either, and their arrays are
dense.

The 1.2 structs (the mesh ones) are new, so there is no older caller: a
`struct_size` below the struct's own size is `SABERCAT_ERROR_INVALID_ARGUMENT`.
The versioned arrays of the mesh data (materials, textures) take their stride
from element 0's `struct_size`, as lights do.

`SabercatDeviceInfo` is 56 B in 1.2, the 1.1 layout unchanged. `reserved0` at
byte 52 is always written as 0 and never read. Mesh support is not a field: ask
`sabercat_renderer_get_mesh_support` instead.

Additive changes keep `SABERCAT_C_API_VERSION` at 1. A change that breaks
existing callers raises it.

## Data layout

The layout matches the C++ API. See [library.md](library.md#scenes).

| Data | Layout |
|---|---|
| `means`, `scales`, `rotations` | 4 floats per Gaussian (the 4th is padding). Rotations are `xyzw`. |
| `opacities` | 1 float per Gaussian, in `[0, 1]` |
| `sh_coefficients` | 16 coefficients x 4 floats (RGB + padding), band-ascending |
| Image and image gradients | `width * height` RGBA floats, row-major. Alpha is coverage. |
| Depth output and depth gradients | `width * height * n` floats, row-major, with `n` = 1, 2 or 4 from `depth_layout`. See [Depth output](#depth-output). |
| Values | Activated: linear scale, opacity in `[0, 1]`, normalized quaternion, raw SH |
| Gradients | Taken with respect to the same stored values. The caller applies its own activations. |
| Camera | `camera_to_world` is a column-major 4x4. Convention: right-handed, +Y up, looking down local -Z. |

Vulkan handles in `SabercatBufferView` and `SabercatDeviceInfo` are `uint64_t` for
non-dispatchable handles and `void *` for dispatchable ones.

## Threading

A renderer handle is not thread-safe. Call it from one thread at a time. The
`compute_queue` in `SabercatDeviceInfo` is externally synchronized. Do not submit
to it from another thread while a `sabercat_*` call runs. There is no thread
affinity: any thread may call, one call at a time per renderer and per set of
renderers sharing a queue. `compute_queue` is the queue every Sabercat
submission goes to, and a device Sabercat creates has just that one queue.

Views and the image handle follow the rules in
[library.md](library.md#ownership-and-synchronization). In short: a Sabercat
call is synchronous, and views stay valid until the storage generation changes
or the renderer is destroyed.

## Functions

Most functions return `SabercatResult` (exceptions listed above).

### Version and errors

| Function | Purpose |
|---|---|
| `sabercat_api_version()` | Returns the API version (`uint32_t`) |
| `sabercat_last_error()` | Returns the last error message on this thread |

### Lifecycle

| Function | Purpose |
|---|---|
| `sabercat_renderer_create(desc, out)` | Create on a Sabercat-owned device |
| `sabercat_renderer_create_borrowed(desc, device, out)` | Create on a caller-owned device |
| `sabercat_renderer_destroy(r)` | Destroy (accepts NULL) |
| `sabercat_renderer_get_device_info(r, out)` | Fill `SabercatDeviceInfo` for sharing the device |

### Scene

| Function | Purpose |
|---|---|
| `sabercat_renderer_load_scene(r, path)` | Load any format `loadScene()` accepts |
| `sabercat_renderer_set_gaussians(r, g)` | Replace the scene with host arrays (`SabercatGaussians`). Reads `capacity` and the optional relight pointers. |
| `sabercat_renderer_get_gaussians(r, out)` | Read the current parameters into host arrays. `out->count` must equal the current count. |
| `sabercat_renderer_get_gaussian_count(r, &count)` | The count forward and backward process |
| `sabercat_renderer_clear_scene(r)` | Remove the scene (owned or borrowed) without loading another. Count 0; forward does nothing; `read_image`, `get_image_view` and `read_lit_image` are INVALID_STATE until a forward of a new scene. Borrowed buffers stay yours. Fine with no scene. |
| `sabercat_renderer_set_gaussian_views(r, scene)` | Replace the scene with caller-owned buffers (`SabercatBorrowedGaussians`) |
| `sabercat_renderer_get_gaussian_views(r, out)` | Views of the parameter streams |
| `sabercat_renderer_get_gradient_views(r, out)` | Views of the gradient streams. Allocates the gradient buffers on first call. |
| `sabercat_renderer_get_gaussian_storage(r, out)` | Count, capacity and storage generation (`SabercatGaussianStorage`) |
| `sabercat_renderer_set_gaussian_count(r, count)` | Set the processed count, within capacity. No GPU work. |
| `sabercat_renderer_reserve_gaussians(r, capacity, &grew)` | Grow storage. `*grew` (may be NULL) is 0 if nothing changed. Replaces buffer handles. |
| `sabercat_renderer_set_antialiased(r, flag)` | Override the opacity-compensation flag |

### Camera and rendering

| Function | Purpose |
|---|---|
| `sabercat_renderer_set_camera(r, cam)` | Set the `SabercatCamera` for later forward and backward calls |
| `sabercat_renderer_set_sh_degree(r, d)` | Max SH degree evaluated, 0 to 3 |
| `sabercat_renderer_forward(r)` | Differentiable forward pass over the Gaussians and the visible meshes (see [Triangle meshes](#triangle-meshes)) |
| `sabercat_renderer_read_image(r, rgba, n)` | Copy the image to host memory. `n` must be `width * height * 4`. |
| `sabercat_renderer_get_image_view(r, out)` | The image as a device buffer view. Needs a forward of the current scene. |
| `sabercat_renderer_set_image_size(r, w, h)` | Change the output size. Invalidates the last forward. |
| `sabercat_renderer_backward(r, dl_dimage, n)` | Backward from a host dL/d(image). Overwrites the gradients. |
| `sabercat_renderer_backward_view(r, dl_dimage)` | Backward from a device buffer, same layout |
| `sabercat_renderer_read_gradients(r, out)` | Copy the gradients to host memory (`SabercatGradients`) |

Backward needs a differentiable forward of the current scene with the same camera.
It returns `SABERCAT_ERROR_INVALID_STATE` otherwise. After a forward that drew
visible meshes, every backward function returns `SABERCAT_ERROR_UNSUPPORTED`:
mesh frames are forward-only in 1.2.

### Depth output

The depth output is fixed when the renderer is created, with
`SabercatRendererDesc::depth_layout`. `sabercat_renderer_forward()` writes it.
Each pixel holds `n` floats, row-major, so the host buffer is
`width * height * n` floats.

| `SabercatDepthLayout` | `n` | Components per pixel |
|---|---|---|
| `SABERCAT_DEPTH_LAYOUT_NONE` (0) | 0 | No depth output. The depth functions return `SABERCAT_ERROR_INVALID_STATE`. |
| `SABERCAT_DEPTH_LAYOUT_DEPTH` (1) | 1 | D |
| `SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE` (2) | 2 | D, coverage |
| `SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE_FRONT` (4) | 4 | D, coverage, front depth, 0 |

- **D** is the sum of `T * alpha * z` over the blended Gaussians, where `z` is
  camera depth. D is **not normalized**. Divide it by coverage to get the
  expected depth.
- **Coverage** is `1 - T`. It is bit-equal to the image's alpha.
- **Front depth** is the camera depth of the frontmost contributing Gaussian,
  or 0 where no Gaussian contributes.

Color is bit-identical whatever the layout.

| Function | Purpose |
|---|---|
| `sabercat_renderer_read_depth(r, values, float_count)` | Copy the depth output to host memory. `float_count` must be `width * height * n`. |
| `sabercat_renderer_get_depth_view(r, out)` | The depth output as a device buffer view: stride `n * 4`, offset 0, size `width * height * n * 4` |
| `sabercat_renderer_backward_depth(r, dl_dimage, image_float_count, dl_ddepth, depth_float_count)` | Backward from a host dL/d(image) and dL/d(depth). See below. |
| `sabercat_renderer_backward_depth_view(r, dl_dimage, dl_ddepth)` | The same, with device buffers. `dl_dimage` follows `sabercat_renderer_backward_view`. |

The read and view functions need a forward of the current scene. Without one,
or with layout NONE, they return `SABERCAT_ERROR_INVALID_STATE`. A wrong
`float_count` returns `SABERCAT_ERROR_INVALID_ARGUMENT`.

Depth gradients. `dl_ddepth` is dL/d(depth output) in the `read_depth` layout.
Only component 0 (dL/dD) is read. The other components are ignored, so the
whole depth output can be passed. Coverage's gradient flows through the alpha
of `dl_dimage`. The front-depth component is not differentiated.

- `dl_ddepth` NULL means color-only. Then `depth_float_count` must be 0, and
  the call is the same as `sabercat_renderer_backward()`.
- Otherwise `depth_float_count` must be `width * height * n`
  (`SABERCAT_ERROR_INVALID_ARGUMENT` if not). Layout NONE returns
  `SABERCAT_ERROR_INVALID_STATE`.
- For the view, a NULL pointer or a buffer of 0 means no depth gradient. The
  stride must be `4 * n`, and the size at least `width * height * n * 4`, or the
  call returns `SABERCAT_ERROR_INVALID_ARGUMENT`.
- Both calls share the usage and queue rules of `sabercat_renderer_backward_view`.
  They need a forward of the current scene, and they return
  `SABERCAT_ERROR_UNSUPPORTED` without fp32 atomic add.
- Gradients are overwritten, as in the color-only backward.

### Training loop

A training loop uses the C ABI for the renderer and its own compute kernels for
the loss and the optimizer. `examples/trainer_example` is a complete, runnable
loop (512 Gaussians, Adam, a synthetic scene). See
[its README](../examples/trainer_example/README.md).

Each step:

1. Activate the raw parameters. Write the activated values into the parameter
   views from `sabercat_renderer_get_gaussian_views()`: linear scale, opacity in
   `[0, 1]`, normalized quaternion, and raw SH.
2. `sabercat_renderer_set_camera()`, then `sabercat_renderer_forward()`.
3. The loss kernel reads `sabercat_renderer_get_image_view()` and
   `sabercat_renderer_get_depth_view()` on the compute queue. It writes dL/d(image)
   and dL/d(depth) into its own buffers.
4. `sabercat_renderer_backward_depth_view()` with those two buffers.
5. The optimizer reads `sabercat_renderer_get_gradient_views()`. It converts the
   gradients to raw parameters (table below) and updates its raw parameters.

Synchronization:

- Every Sabercat call is synchronous. It returns after its GPU work completes.
- Sabercat and the caller share one queue, `compute_queue` in `SabercatDeviceInfo`.
  Submit the caller's work that touches these buffers to that queue.
- Each of the caller's command buffers starts and ends with a full memory
  barrier (`VkMemoryBarrier`, all commands, read and write).
- Do not wait on a fence around Sabercat calls.
- Wait on a fence only when the host needs a result, for example before reading
  it on the host.
- The views stay valid while `sabercat_renderer_get_gaussian_storage()` reports
  the same `generation`. Check it before each step.

Chain rule from a gradient with respect to an activated value `g` to the raw
parameter. `S` is the scale, `a` the opacity, and `q` the raw quaternion, with
`qh = q / |q|`:

| Raw parameter | Activation | Raw gradient |
|---|---|---|
| Log scale (xyz) | `S = exp(s)` | `g * S` |
| Opacity logit | `a = 1 / (1 + exp(-o))` | `g * a * (1 - a)` |
| Quaternion (xyzw) | `qh = q / \|q\|` | `(I - qh * qh^T) * g / \|q\|` |
| Mean and SH | identity | `g` |

The host path is a cross-check. Copy dL/d(image) and dL/d(depth) to host memory,
call `sabercat_renderer_backward_depth()`, then `sabercat_renderer_read_gradients()`.
It computes the same gradients as the device path, and the example compares the two.

### Lighting and shadows

| Function | Purpose |
|---|---|
| `sabercat_renderer_set_lighting_enabled(r, flag)` | Turn the lit image on or off. Off by default. |
| `sabercat_renderer_set_lights(r, lights, count)` | Replace the lights. `count` is at most `SABERCAT_MAX_LIGHT_COUNT` (8). Zero clears them. |
| `sabercat_renderer_set_environment(r, env)` | Set the environment light (`SabercatEnvironment`) |
| `sabercat_renderer_set_lighting_settings(r, s)` | Set `SabercatLightingSettings` |
| `sabercat_renderer_get_lighting_settings(r, out)` | Read `SabercatLightingSettings` |
| `sabercat_renderer_set_shadow_settings(r, s)` | Set `SabercatShadowSettings`. Ray-traced mode needs `ray_query` on the device. |
| `sabercat_renderer_get_shadow_settings(r, out)` | Read `SabercatShadowSettings` |
| `sabercat_renderer_read_lit_image(r, rgba, n)` | Copy the lit image to host memory. Needs a lit forward. |
| `sabercat_renderer_get_lit_image_view(r, out)` | The lit image as a device buffer view |

Lights and environment persist across scenes. They apply from the next forward.

Color spaces. `read_image` returns display-referred sRGB rgb, premultiplied by
coverage, and alpha = coverage. The lit image is display-referred too, but only
for `SABERCAT_LIGHTING_OUTPUT_LIT`: the shading is composited in linear light and
then sRGB-encoded. The other outputs (normal, base color, roughness, metallic,
ambient occlusion, visibility, depth) are raw data. The base color is linear,
and a default base color derived from the DC color is decoded to linear.
`background` is sRGB for LIT and raw for the data outputs.

Enum values:

| Enum | Values |
|---|---|
| `SabercatLightType` | `SABERCAT_LIGHT_DIRECTIONAL` (0), `SABERCAT_LIGHT_POINT` (1), `SABERCAT_LIGHT_RECT` (2) |
| `SabercatLightingOutput` | `SABERCAT_LIGHTING_OUTPUT_LIT` (0), `_NORMAL` (1), `_BASE_COLOR` (2), `_ROUGHNESS` (3), `_METALLIC` (4), `_AMBIENT_OCCLUSION` (5), `_VISIBILITY` (6), `_DEPTH` (7) |
| `SabercatShadowMode` | `SABERCAT_SHADOW_NONE` (0), `SABERCAT_SHADOW_PCSS` (1), `SABERCAT_SHADOW_RAY_TRACED` (2) |
| `SabercatDepthLayout` | `SABERCAT_DEPTH_LAYOUT_NONE` (0), `_DEPTH` (1), `_DEPTH_COVERAGE` (2), `_DEPTH_COVERAGE_FRONT` (4) |

Enum-typed struct fields are `uint32_t`, because the size of an enum is the
compiler's choice.

### Triangle meshes

Triangle meshes (1.2) are drawn in the same frame as the Gaussians. A mesh scene
is a host triangle set (`SabercatMeshData`, or a `.obj`, `.gltf` or `.glb` file)
with instances. Each instance has an object-to-world transform and a visible
flag. Instance indices count from 0 in the order they were loaded or added.

| Function | Purpose |
|---|---|
| `sabercat_renderer_get_mesh_support(r, &supported)` | 1 when this renderer can draw meshes, else 0 (a borrowed renderer reports 0) |
| `sabercat_renderer_load_meshes(r, path, &first, &count)` | Load the triangles of a file and append their instances. `first` and `count` (each may be NULL) receive the new range. |
| `sabercat_renderer_add_meshes(r, data, &first)` | Append a host scene (`SabercatMeshData`). `first` may be NULL. |
| `sabercat_renderer_clear_meshes(r)` | Remove every instance. The splats are unchanged. |
| `sabercat_renderer_get_mesh_instance_count(r, &count)` | The number of instances |
| `sabercat_renderer_set_mesh_instance_transform(r, i, m)` | Set instance `i`'s object-to-world matrix: 16 floats, column-major |
| `sabercat_renderer_set_mesh_instance_visible(r, i, flag)` | Show (nonzero) or hide (0) instance `i` |
| `sabercat_renderer_set_mesh_render_settings(r, s)` | Set `SabercatMeshRenderSettings` |
| `sabercat_renderer_get_mesh_render_settings(r, out)` | Read `SabercatMeshRenderSettings` |

Rules:

- **Device.** Load and add need `sabercat_renderer_get_mesh_support` to report 1:
  a Sabercat-created device whose submit queue's family has graphics, with
  dynamicRendering and fragmentStoresAndAtomics enabled. Otherwise they return
  `SABERCAT_ERROR_UNSUPPORTED`. A renderer created with
  `sabercat_renderer_create_borrowed` reports 0, because this struct cannot
  declare those features. The other mesh calls work on any device.
- **Transforms.** A matrix is column-major, the memory layout of `glm::mat4`: the
  translation is in elements 12, 13 and 14. A NaN or infinite matrix is
  `SABERCAT_ERROR_INVALID_ARGUMENT`. The winding flip for a mirroring transform
  (determinant below 0) is derived from the matrix.
- **Forward.** `sabercat_renderer_forward` renders the Gaussians and every visible
  instance together. It is `SABERCAT_ERROR_INVALID_STATE` only without a camera,
  or without both Gaussians and a visible instance, so a mesh alone is a scene.
  `read_image` and `get_image_view` work for a mesh-only frame. `read_depth` and
  `get_depth_view` return `SABERCAT_ERROR_RUNTIME` for a frame with no
  Gaussians, because the depth output is defined for splats.
- **Lighting.** The C forward is always differentiable, and lit meshes need the
  C++ Viewer path. With lighting enabled and a visible mesh, forward returns
  `SABERCAT_ERROR_RUNTIME`. Lighting for splats alone is unchanged.
- **Backward.** Every backward function returns `SABERCAT_ERROR_UNSUPPORTED`
  after a frame with a visible mesh. A later splat-only forward is
  differentiable again.
- **Host data (`SabercatMeshData`).** Every array is copied during the call.
  - `positions`: 3 floats per vertex. Required when `vertex_count` is nonzero.
  - `normals`: 3 floats per vertex, or NULL. With NULL, each triangle gets its face
    normal, and each of its corners becomes its own vertex, so the shading stays
    flat. The vertex count of the scene then grows to `index_count`.
  - `uv0`: 2 floats per vertex, or NULL (zeros).
  - `indices`: `uint32`, with `index_count` a multiple of 3. Each index plus its
    primitive's `base_vertex` addresses `positions`.
  - Primitives `{first_index, index_count, material, base_vertex}`, meshes
    `{first_primitive, primitive_count}` and instances
    `{transform[16], mesh, flags}`. The only defined flag is
    `SABERCAT_MESH_INSTANCE_VISIBLE` (1). Other bits are `SABERCAT_ERROR_INVALID_ARGUMENT`.
  - Materials are `SabercatMaterial`, the glTF core PBR subset with linear factors.
    `alpha_mode` is `SABERCAT_ALPHA_OPAQUE`, `_MASK` or `_BLEND`. A material's
    texture is an index into `textures`, or -1.
  - Textures are `SabercatTexture`: 8-bit RGBA with straight alpha. `srgb` must be
    1 (sRGB encoded, decoded on sampling). A linear texture is
    `SABERCAT_ERROR_INVALID_ARGUMENT` in 1.2.
- **Limits.** Above these, `SABERCAT_ERROR_INVALID_ARGUMENT`: 2^28 vertices, 2^28
  triangles, 65535 materials, 4096 textures, a texture side of 16384 texels, a
  texture of 2^26 texels, and 2 GiB of texel data in all.
- **Transparency.** `transparency_mode` is `SABERCAT_MESH_TRANSPARENCY_SORTED_LISTS`
  (0, the exact default) or `SABERCAT_MESH_TRANSPARENCY_WEIGHTED_OIT` (1, an opt-in
  approximation for BLEND triangles, less accurate for stacked or interpenetrating
  panes). Any other value is `SABERCAT_ERROR_INVALID_ARGUMENT`.
- **Settings.** `SabercatMeshRenderSettings` has the defaults listed in its
  header comment. A value out of range is `SABERCAT_ERROR_INVALID_ARGUMENT`, and the
  current settings are kept.

## Not in the C ABI

These C++ calls have no C equivalent yet. Use the C++ API for them.

- Baked visibility (`bakeVisibility`) and teacher samples
  (`generateTeacherSamples` and its readers)
- External visibility (`setExternalVisibility`) and `ShadowMode::BakedSH`
- The G-buffer readback (`readGBuffer`) and the visibility layers
  (`visibilityView`, `readVisibility`)
- Viewer controls: LOD parameters, debug views, and the up-axis flip
- The Viewer render mode itself (`forward_viewer`, `RenderMode::Viewer`). The C
  `forward` is always differentiable, so lit meshes are C++ only.
- Sort settings (`setSortSettings`: the window, stochastic, hybrid and tile-ray
  depth modes). The C forward uses the renderer's default sort.
- Stage timings (`setStageTimingEnabled`, `lastStageTimings`,
  `lastMeshStageTimings`) and mesh frame statistics (`meshFrameStats`)
- Presentation to a window
- Project files (`ProjectIO`) and layer transforms

The C ABI loads scenes from files, but it has no file writers. Use the C++ API
for PLY, glTF and cloud-v1 export.
