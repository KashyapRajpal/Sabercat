// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

/*
 * Sabercat stable C ABI -- forward/backward as a bindable op.
 *
 * Exposes the differentiable rasterizer to anything that can call C: the
 * a Python training stack (ctypes/cffi), other languages, or a C++ application
 * when it would rather not link the C++ API. Shipped as the `sabercat_c` shared
 * library (see CMakeLists.txt). A C++ application may also use
 * sabercat::Renderer directly -- this ABI is the language-neutral option, not
 * a replacement.
 *
 * Contract:
 *  - Pure op: forward renders, backward computes gradients. No loss, no
 *    optimizer, no training state (PERFORMANCE.md design rule 2).
 *  - Every call returns a SabercatResult; no C++ exception ever crosses the
 *    boundary. On failure, sabercat_last_error() describes it (thread-local,
 *    valid until the next failing call on the same thread).
 *  - A renderer handle is NOT thread-safe: call it from one thread at a time.
 *  - Structs that begin with `struct_size` (set it to sizeof(the struct))
 *    can gain appended fields without breaking callers: an older caller's
 *    smaller struct_size is honored, and output structs are only written up
 *    to the struct_size the caller passed.
 *  - This header needs only <stdint.h>/<stddef.h>. Vulkan handles appear as
 *    uint64_t (non-dispatchable) or void* (dispatchable).
 *
 * Data layout (see docs/formats.md, canonical strides): means, scales, rotations
 * (xyzw) are 4 floats per Gaussian with the 4th lane padding; opacity is 1
 * float; SH is 16 coefficients x 4 floats (RGB + pad) per Gaussian,
 * band-ascending. Values are the ACTIVATED ones (linear scale, opacity in
 * [0,1], normalized quaternion, raw SH); gradients are w.r.t. those same
 * stored values -- the caller chains through its own activations. Images and
 * image gradients are width*height RGBA floats, row-major, alpha = coverage.
 */
#ifndef SABERCAT_C_API_H
#define SABERCAT_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(SABERCAT_C_BUILD)
#define SABERCAT_C_API __declspec(dllexport)
#else
#define SABERCAT_C_API __declspec(dllimport)
#endif
#else
#define SABERCAT_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any incompatible change; additive changes keep it. */
#define SABERCAT_C_API_VERSION 1u

/* Limits: lights per renderer, and SH coefficients in a
 * Gaussian's visibility stream (mono SH, degree 3). */
#define SABERCAT_MAX_LIGHT_COUNT 8u
#define SABERCAT_VISIBILITY_COEFFICIENTS 16u

typedef enum SabercatResult
{
    SABERCAT_OK = 0,
    SABERCAT_ERROR_INVALID_ARGUMENT = 1, /* null pointer, size mismatch, ... */
    SABERCAT_ERROR_INVALID_STATE = 2,    /* e.g. backward before a forward  */
    SABERCAT_ERROR_UNSUPPORTED = 3,      /* e.g. no fp32 buffer atomics     */
    SABERCAT_ERROR_RUNTIME = 4,          /* Vulkan/IO/anything else         */
} SabercatResult;

typedef struct SabercatRenderer SabercatRenderer; /* opaque */

/* Per-pixel depth output of a differentiable forward, fixed at create time
 * (SabercatRendererDesc::depth_layout). The value is the floats per pixel:
 * D = sum T*alpha*z (camera depth, not normalized), coverage = 1 - T (the
 * image's alpha), front = depth of the frontmost contributing Gaussian. */
typedef enum SabercatDepthLayout
{
    SABERCAT_DEPTH_LAYOUT_NONE = 0,                 /* nothing written */
    SABERCAT_DEPTH_LAYOUT_DEPTH = 1,                /* D */
    SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE = 2,       /* D, coverage */
    SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE_FRONT = 4, /* D, coverage, front, 0 */
} SabercatDepthLayout;

typedef struct SabercatRendererDesc
{
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    const char * shader_dir; /* directory holding the compiled *.comp.spv */
    int32_t enable_validation;
    /* Appended later (a 32-byte struct_size from before them reads as NONE).
     * reserved0 fills what was the earlier struct's tail padding; it is never
     * read (an older caller's padding lands there) -- set it to 0. depth_layout
     * (SabercatDepthLayout) is fixed for the renderer's lifetime; reserved1
     * keeps the struct free of tail padding (40 B on 64-bit). */
    uint32_t reserved0;
    uint32_t depth_layout;
    uint32_t reserved1;
} SabercatRendererDesc;

/* Host Gaussian arrays (layout above). For set_gaussians the pointers are
 * read; for get_gaussians they are written and must hold `count` Gaussians. */
typedef struct SabercatGaussians
{
    uint32_t struct_size;
    uint32_t count;
    float * means;
    float * scales;
    float * rotations;
    float * opacities;
    float * sh_coefficients;
    uint32_t sh_degree;  /* set_gaussians only: 0-3 */
    int32_t antialiased; /* set_gaussians only: trained with opacity compensation */
    /* Appended later (callers built against the older header omit it).
     * set_gaussians only: GPU storage to reserve, in Gaussians; max(count,
     * capacity) is allocated, 0 = exactly count. See reserve_gaussians. */
    uint32_t capacity;
    /* Appended later. reserved0 fills what was the earlier struct's
     * tail padding; it is never read (an older caller's padding lands
     * there) -- set it to 0. */
    uint32_t reserved0;
    /* set_gaussians only (get_gaussians ignores them): the optional
     * relightable streams, ACTIVATED values in the scene's own space; each
     * NULL = absent (the relight pass derives a default: base color = the
     * DC color, clamped and sRGB-decoded to linear, roughness 0.8, metallic
     * 0, ambient visibility 1, normal = the shortest ellipsoid axis facing
     * the camera). normals: 4 floats
     * (unit xyz + pad); base_color_roughness: 4 floats (linear rgb +
     * roughness, [0,1]); metallic: 1 float ([0,1]); visibility:
     * SABERCAT_VISIBILITY_COEFFICIENTS floats (mono SH, degree 3,
     * band-ascending), all per Gaussian. */
    const float * normals;
    const float * base_color_roughness;
    const float * metallic;
    const float * visibility;
} SabercatGaussians;

/* Host gradient arrays, same layout as SabercatGaussians plus screen_means:
 * dL/d(u, v) of each projected center in pixels (+2 pad), the per-view
 * statistic 3DGS densification thresholds on. */
typedef struct SabercatGradients
{
    uint32_t struct_size;
    uint32_t count;
    float * means;
    float * scales;
    float * rotations;
    float * opacities;
    float * sh_coefficients;
    float * screen_means;
} SabercatGradients;

/* Pinhole camera, Sabercat convention: right-handed, +Y up, looking down
 * local -Z; u = fx x/d + cx, v = cy - fy y/d. camera_to_world is a 4x4
 * column-major matrix (glm/OpenGL order). */
typedef struct SabercatCamera
{
    uint32_t struct_size;
    float camera_to_world[16];
    float fx, fy, cx, cy;
} SabercatCamera;

/* Zero-copy access: a Vulkan buffer range (VkBuffer as uint64_t). */
typedef struct SabercatBufferView
{
    uint64_t buffer;
    uint64_t offset;
    uint64_t size;
    uint32_t stride;
} SabercatBufferView;

typedef struct SabercatGaussianViews
{
    SabercatBufferView means, scales, rotations, opacities, sh_coefficients;
    uint32_t count;
} SabercatGaussianViews;

typedef struct SabercatGradientViews
{
    SabercatBufferView means, scales, rotations, opacities, sh_coefficients, screen_means;
    uint32_t count;
} SabercatGradientViews;

/* The optional relightable streams as caller-owned GPU
 * buffers (layout as in SabercatGaussians). Each is independently optional:
 * buffer 0 = absent. Strides: normals and base_color_roughness 16,
 * metallic 4, visibility 4 (per coefficient, SABERCAT_VISIBILITY_COEFFICIENTS
 * per Gaussian). */
typedef struct SabercatRelightViews
{
    SabercatBufferView normals, base_color_roughness, metallic, visibility;
} SabercatRelightViews;

/* The renderer's Vulkan objects, for a consumer sharing the device
 * (ownership model A: Sabercat created them and destroys them in
 * renderer_destroy; the borrower destroys none). Dispatchable handles as
 * void*. compute_queue is the queue EVERY Sabercat submission goes to:
 * submit work touching Sabercat's buffers there and no barriers or waits
 * are needed around Sabercat calls (see docs/library.md, synchronization).
 * It is externally synchronized -- never submit to it from another thread
 * while a sabercat_* call is running. Output struct: set struct_size. */
typedef struct SabercatDeviceInfo
{
    /* Grouped by size so the struct has no padding (56 B on 64-bit). */
    uint32_t struct_size;
    uint32_t compute_queue_family;
    void * instance;        /* VkInstance */
    void * physical_device; /* VkPhysicalDevice */
    void * device;          /* VkDevice */
    void * compute_queue;   /* VkQueue */
    uint32_t vulkan_api_version; /* VK_API_VERSION_* the instance/device target */
    int32_t float32_atomic_add;  /* shaderBufferFloat32AtomicAdd enabled */
    /* Appended later (a 48-byte struct_size omits them). ray_query:
     * VK_KHR_acceleration_structure (+ VK_KHR_deferred_host_operations) and
     * VK_KHR_ray_query are enabled with their accelerationStructure /
     * rayQuery features and bufferDeviceAddress -- what
     * SABERCAT_SHADOW_RAY_TRACED needs. reserved0 keeps the struct
     * padding-free (56 B): written as 0, never read. */
    int32_t ray_query;
    uint32_t reserved0;
} SabercatDeviceInfo;

/* A borrowed scene whose GPU buffers the caller owns, for
 * sabercat_renderer_set_gaussian_views. Views use the canonical strides
 * (means/scales/rotations/sh 16 B, opacity 4 B, 16 SH coefficients per
 * Gaussian); capacity is what the smallest parameter view holds. Gradient
 * views: all six buffers non-zero (borrowed too) or all zero (Sabercat
 * allocates). The `count` fields inside the two view structs are ignored.
 * Every requirement is checked (INVALID_ARGUMENT names the failing stream);
 * what Vulkan cannot check (usage flags, same device) is in docs/library.md.
 * Grouped by size: the four 4-byte fields keep the views 8-aligned. */
typedef struct SabercatBorrowedGaussians
{
    uint32_t struct_size;
    uint32_t count;     /* Gaussians to render, 1..capacity */
    uint32_t sh_degree; /* highest SH band the data holds, 0-3 */
    int32_t antialiased;
    SabercatGaussianViews parameters;
    SabercatGradientViews gradients;
    /* Appended later (a struct_size from before it omits it): optional
     * relightable streams, each covering the capacity when given and not
     * overlapping any other stream. */
    SabercatRelightViews relight;
} SabercatBorrowedGaussians;

/* The Gaussian storage's shape. Views span `capacity` elements and
 * forward/backward process `count`. `generation` advances whenever buffer
 * handles change (new scene, a growing reserve, gradient buffers allocated)
 * and never on set_gaussian_count: re-fetch views when it moves. Output
 * struct: set struct_size. */
typedef struct SabercatGaussianStorage
{
    /* 3 x uint32 + uint64: 4 B of tail padding is unavoidable here. */
    uint32_t struct_size;
    uint32_t count;
    uint32_t capacity;
    uint64_t generation;
} SabercatGaussianStorage;

/* --- Relighting and shadows ---
 *
 * Enum-typed struct fields are uint32_t (an enum's size is the compiler's
 * choice); the enums below name their values. Every struct here holds only
 * 4-byte fields, so none has padding. */

typedef enum SabercatLightType
{
    SABERCAT_LIGHT_DIRECTIONAL = 0, /* irradiance color*intensity arriving along `direction` */
    SABERCAT_LIGHT_POINT = 1,       /* radiant intensity color*intensity, inverse-square falloff */
    SABERCAT_LIGHT_RECT = 2,        /* one-sided area emitter of radiance color*intensity */
} SabercatLightType;

/* One light, in the scene's own (asset) space -- the space its means and
 * normals are in. Every field is read (the unused ones may be anything
 * finite). In an array, lights[0].struct_size is the stride and every
 * element must carry the same value. */
typedef struct SabercatLight
{
    uint32_t struct_size;
    uint32_t type;         /* SabercatLightType */
    int32_t casts_shadows; /* consult the shadow mode's visibility */
    float intensity;       /* scales color */
    float color[3];        /* linear rgb */
    float position[3];     /* POINT, RECT: center */
    float direction[3];    /* DIRECTIONAL: the way the light travels (normalized internally) */
    float axis_x[3];       /* RECT: unit width axis */
    float axis_y[3];       /* RECT: unit height axis; emits along cross(axis_x, axis_y) */
    float half_width;      /* RECT: half extent along axis_x */
    float half_height;     /* RECT: half extent along axis_y */
} SabercatLight;

/* Distant environment light: radiance SH of degree 2 (9 RGB coefficients,
 * band-ascending, in Sabercat's 3DGS-signed real SH basis -- the color SH's
 * basis). All zero = no environment. Shaded as cosine-convolved diffuse
 * irradiance plus a rough specular term, attenuated by each Gaussian's
 * ambient visibility. */
typedef struct SabercatEnvironment
{
    uint32_t struct_size;
    float intensity;
    float sh[9 * 3]; /* coefficient k's rgb at sh[k*3 .. k*3+2] */
} SabercatEnvironment;

typedef enum SabercatLightingOutput
{
    SABERCAT_LIGHTING_OUTPUT_LIT = 0,               /* display-referred sRGB rgb (see read_lit_image) */
    SABERCAT_LIGHTING_OUTPUT_NORMAL = 1,            /* world normal, n*0.5+0.5 (raw data) */
    SABERCAT_LIGHTING_OUTPUT_BASE_COLOR = 2,        /* linear base color (raw data) */
    SABERCAT_LIGHTING_OUTPUT_ROUGHNESS = 3,
    SABERCAT_LIGHTING_OUTPUT_METALLIC = 4,
    SABERCAT_LIGHTING_OUTPUT_AMBIENT_OCCLUSION = 5, /* splatted ambient visibility */
    SABERCAT_LIGHTING_OUTPUT_VISIBILITY = 6,        /* light `visibility_light`'s shadow layer */
    SABERCAT_LIGHTING_OUTPUT_DEPTH = 7,             /* expected depth * depth_scale */
} SabercatLightingOutput;

/* What the lit image holds. Defaults: get_lighting_settings on a new
 * renderer (background 0, exposure 1, LIT, rect_samples 16). */
typedef struct SabercatLightingSettings
{
    uint32_t struct_size;
    uint32_t output;           /* SabercatLightingOutput */
    uint32_t rect_samples;     /* stratified samples per RECT light per pixel (rounded to a square) */
    uint32_t visibility_light; /* which light OUTPUT_VISIBILITY shows */
    float background[3];       /* composited where coverage < 1: sRGB for LIT, raw for the data outputs */
    float exposure;            /* linear multiplier on the result, before LIT's encode */
    float depth_scale;         /* OUTPUT_DEPTH multiplier */
} SabercatLightingSettings;

typedef enum SabercatShadowMode
{
    SABERCAT_SHADOW_NONE = 0,       /* every light fully visible (the default) */
    SABERCAT_SHADOW_PCSS = 1,       /* percentage-closer soft shadows over a splat shadow map */
    SABERCAT_SHADOW_RAY_TRACED = 2, /* transmittance traced through the Gaussians; needs
                                       SabercatDeviceInfo::ray_query */
} SabercatShadowMode;

/* Shadows for lights with casts_shadows set. PCSS light cameras frame the
 * focus sphere (focus_center, focus_radius); focus_radius 0 = the loaded
 * scene's bounds, which a borrowed scene (set_gaussian_views) does not
 * have -- set the focus explicitly there, or the forward fails. The
 * fractions are of the focus radius. Defaults: get_shadow_settings on a new
 * renderer. */
typedef struct SabercatShadowSettings
{
    uint32_t struct_size;
    uint32_t mode;                     /* SabercatShadowMode */
    uint32_t map_resolution;           /* PCSS shadow-map texels per side, >= 1 */
    uint32_t blocker_samples_per_axis; /* PCSS blocker search grid, >= 1 */
    uint32_t filter_samples_per_axis;  /* PCSS filter grid, >= 1 */
    uint32_t ray_samples_per_axis;     /* RAY_TRACED stratified emitter samples per axis, >= 1 */
    float focus_center[3];
    float focus_radius;       /* >= 0 */
    float point_light_radius; /* POINT emitter radius, fraction of focus_radius */
    float sun_angular_radius; /* DIRECTIONAL angular radius, radians */
    float depth_bias;         /* fraction of focus_radius */
    float normal_offset;      /* fraction of focus_radius */
    float max_filter_texels;  /* PCSS search/filter clamp */
} SabercatShadowSettings;

SABERCAT_C_API uint32_t sabercat_api_version(void);
SABERCAT_C_API const char * sabercat_last_error(void);

SABERCAT_C_API SabercatResult sabercat_renderer_create(const SabercatRendererDesc * desc,
                                                       SabercatRenderer ** out_renderer);
/* A headless renderer on a device the caller
 * created -- or another renderer's, straight from get_device_info (e.g. a
 * second image size over one scene). `device` is read as a declaration:
 * vulkan_api_version is the instance's apiVersion and must be 1.4 or higher
 * (a lower value returns INVALID_ARGUMENT, naming both versions), and
 * float32_atomic_add whether shaderBufferFloat32AtomicAdd (with
 * VK_EXT_shader_atomic_float) was enabled; ray_query (read only when
 * struct_size covers it -- a 48-byte struct declares 0) whether the ray
 * query set it describes was. A borrowed renderer cannot declare
 * dynamicRendering and fragmentStoresAndAtomics, so its mesh support is 0
 * (sabercat_renderer_get_mesh_support) and its mesh calls are UNSUPPORTED.
 * Everything is checked first;
 * INVALID_ARGUMENT names the problem. desc->enable_validation is ignored
 * (the owner decides). Destroy this renderer before the device's owner
 * destroys the device. */
SABERCAT_C_API SabercatResult sabercat_renderer_create_borrowed(const SabercatRendererDesc * desc,
                                                                const SabercatDeviceInfo * device,
                                                                SabercatRenderer ** out_renderer);
/* Accepts NULL. */
SABERCAT_C_API void sabercat_renderer_destroy(SabercatRenderer * renderer);

/* Scene: from a file (.ply/.splat/.spz/.ksplat/.sog) or from host arrays. */
SABERCAT_C_API SabercatResult sabercat_renderer_load_scene(SabercatRenderer * renderer,
                                                           const char * path);
SABERCAT_C_API SabercatResult sabercat_renderer_set_gaussians(SabercatRenderer * renderer,
                                                              const SabercatGaussians * gaussians);
SABERCAT_C_API SabercatResult sabercat_renderer_get_gaussians(SabercatRenderer * renderer,
                                                              SabercatGaussians * out);
SABERCAT_C_API SabercatResult sabercat_renderer_get_gaussian_count(SabercatRenderer * renderer,
                                                                   uint32_t * out_count);
/* Removes the scene (owned or borrowed) without loading another. Afterwards
 * get_gaussian_count is 0, forward does nothing, and read_image,
 * get_image_view and read_lit_image are INVALID_STATE until a forward of a
 * new scene. Borrowed buffers stay the caller's. Also fine with no scene. */
SABERCAT_C_API SabercatResult sabercat_renderer_clear_scene(SabercatRenderer * renderer);

SABERCAT_C_API SabercatResult sabercat_renderer_set_camera(SabercatRenderer * renderer,
                                                           const SabercatCamera * camera);
/* Max SH degree evaluated (0-3); training typically raises it over time. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_sh_degree(SabercatRenderer * renderer,
                                                              uint32_t degree);
/* Overrides the scene's antialiased (opacity compensation) flag. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_antialiased(SabercatRenderer * renderer,
                                                                int32_t antialiased);

/* Always a differentiable forward: viewer LOD knobs never apply here. Renders
 * the Gaussians and the visible mesh instances together. INVALID_STATE only
 * without a camera, or without both Gaussians and a visible mesh. A frame with
 * visible meshes is forward-only (see backward). */
SABERCAT_C_API SabercatResult sabercat_renderer_forward(SabercatRenderer * renderer);
/* Display-referred sRGB rgb, premultiplied by coverage, alpha = coverage
 * (the forward color is not linear; composite your background over it).
 * float_count must be width*height*4. */
SABERCAT_C_API SabercatResult sabercat_renderer_read_image(SabercatRenderer * renderer,
                                                           float * rgba, size_t float_count);
/* Differentiates the last forward. Gradients are OVERWRITTEN, not summed.
 * float_count must be width*height*4. UNSUPPORTED after a forward that drew
 * visible meshes (every backward function below does the same). */
SABERCAT_C_API SabercatResult sabercat_renderer_backward(SabercatRenderer * renderer,
                                                         const float * dl_dimage_rgba,
                                                         size_t float_count);
SABERCAT_C_API SabercatResult sabercat_renderer_read_gradients(SabercatRenderer * renderer,
                                                               SabercatGradients * out);

/* Zero-copy views of the GPU streams. Each spans the storage capacity
 * (size = capacity * stride) and reports the active count. Handles stay
 * valid until the storage generation changes (see SabercatGaussianStorage)
 * or the renderer is destroyed. get_gradient_views allocates the gradient
 * buffers on first call (contents undefined until a backward). */
SABERCAT_C_API SabercatResult sabercat_renderer_get_gaussian_views(SabercatRenderer * renderer,
                                                                   SabercatGaussianViews * out);
SABERCAT_C_API SabercatResult sabercat_renderer_get_gradient_views(SabercatRenderer * renderer,
                                                                   SabercatGradientViews * out);

/* --- Device sharing and resizable storage (densification) --- */

SABERCAT_C_API SabercatResult sabercat_renderer_get_device_info(SabercatRenderer * renderer,
                                                                SabercatDeviceInfo * out);
SABERCAT_C_API SabercatResult sabercat_renderer_get_gaussian_storage(
    SabercatRenderer * renderer, SabercatGaussianStorage * out);
/* Zero-copy view of the last forward's image: width*height RGBA floats,
 * row-major (the read_image / backward layout), stride 16, offset 0.
 * INVALID_STATE without a forward of the current scene. The handle is
 * stable across forwards; contents are valid from forward returning until
 * the next forward. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_image_view(SabercatRenderer * renderer,
                                                               SabercatBufferView * out);
/* Zero-copy backward: dL/dImage read from a device buffer in the read_image
 * layout (stride 16, size >= width*height*16) instead of host memory. The
 * buffer needs VK_BUFFER_USAGE_STORAGE_BUFFER_BIT and must have been written
 * on the compute queue (or host-waited); see docs/library.md, synchronization
 * contract. Otherwise identical to sabercat_renderer_backward. */
SABERCAT_C_API SabercatResult sabercat_renderer_backward_view(SabercatRenderer * renderer,
                                                              const SabercatBufferView * dl_dimage);
/* Backward with a depth gradient. dl_ddepth is dL/d(depth output) in the
 * read_depth layout: width*height*n floats, n = depth_layout, and only
 * component 0 (dL/dD) is read. dl_ddepth NULL means no depth gradient, and
 * then depth_float_count must be 0 (this is then sabercat_renderer_backward).
 * Otherwise depth_float_count must be width*height*n, and layout NONE is
 * INVALID_STATE. Gradients are OVERWRITTEN, as with sabercat_renderer_backward. */
SABERCAT_C_API SabercatResult sabercat_renderer_backward_depth(SabercatRenderer * renderer,
                                                               const float * dl_dimage_rgba,
                                                               size_t image_float_count,
                                                               const float * dl_ddepth,
                                                               size_t depth_float_count);
/* Zero-copy variant of sabercat_renderer_backward_depth. dl_dimage follows
 * sabercat_renderer_backward_view. dl_ddepth is a view in the get_depth_view
 * layout (stride 4*n, size >= width*height*4*n); NULL or buffer 0 means no
 * depth gradient. The same usage and queue contract as backward_view applies
 * to both views. */
SABERCAT_C_API SabercatResult sabercat_renderer_backward_depth_view(
    SabercatRenderer * renderer, const SabercatBufferView * dl_dimage,
    const SabercatBufferView * dl_ddepth);
/* The last forward's depth output in the renderer's depth layout (see
 * SabercatDepthLayout): width*height*n floats, row-major, n = depth_layout.
 * float_count must be width*height*n. INVALID_STATE with layout NONE or
 * without a forward of the current scene (as read_image). */
SABERCAT_C_API SabercatResult sabercat_renderer_read_depth(SabercatRenderer * renderer,
                                                           float * values, size_t float_count);
/* Zero-copy view of the same: stride n*4, offset 0, size width*height*n*4.
 * Same INVALID_STATE rule and validity as get_image_view. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_depth_view(SabercatRenderer * renderer,
                                                               SabercatBufferView * out);

/* --- Borrowed device and image size --- */

/* Replaces the scene with caller-owned GPU buffers (see
 * SabercatBorrowedGaussians), rendered in place. reserve_gaussians then
 * fails: grow your buffers and call this again. The buffers must outlive
 * the scene. On INVALID_ARGUMENT the current scene is untouched. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_gaussian_views(
    SabercatRenderer * renderer, const SabercatBorrowedGaussians * scene);
/* Changes the output image size. Invalidates the last forward; the image
 * view handle changes. Set a camera whose intrinsics match. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_image_size(SabercatRenderer * renderer,
                                                               uint32_t width, uint32_t height);
/* Grows storage to `capacity` Gaussians, GPU-copying the active prefix of
 * every parameter stream; gradients are reallocated (undefined until the
 * next backward). Replaces every buffer handle -- re-fetch views after.
 * *out_grew (may be NULL) is 0, with nothing changed, if capacity <= the
 * current capacity. */
SABERCAT_C_API SabercatResult sabercat_renderer_reserve_gaussians(SabercatRenderer * renderer,
                                                                  uint32_t capacity,
                                                                  int32_t * out_grew);
/* Sets how many Gaussians forward/backward process, 1 <= count <= capacity.
 * No allocation, no copy, no GPU work; every handle stays valid. Write new
 * Gaussians into [old count, count) through the views first. A forward is
 * needed before the next backward/read_image/read_gradients. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_gaussian_count(SabercatRenderer * renderer,
                                                                   uint32_t count);

/* --- Relighting and shadows ---
 *
 * Relightable streams come with the scene: SabercatGaussians' normals ..
 * visibility for set_gaussians, SabercatBorrowedGaussians::relight for
 * set_gaussian_views, or the file for load_scene (an R3DG-style .ply). With
 * lighting enabled every forward also splats a G-buffer over the same
 * sorted lists and shades it into the LIT IMAGE; read_image, get_image_view
 * and backward are unchanged (the lit image is not differentiated). Lights,
 * environment and settings persist across scenes and apply from the next
 * forward. */

/* Off by default. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_lighting_enabled(SabercatRenderer * renderer,
                                                                     int32_t enabled);
/* Replaces every light; light_count <= SABERCAT_MAX_LIGHT_COUNT (0 clears;
 * lights may then be NULL). Light i's shadow is visibility layer i. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_lights(SabercatRenderer * renderer,
                                                           const SabercatLight * lights,
                                                           uint32_t light_count);
SABERCAT_C_API SabercatResult sabercat_renderer_set_environment(
    SabercatRenderer * renderer, const SabercatEnvironment * environment);
SABERCAT_C_API SabercatResult sabercat_renderer_set_lighting_settings(
    SabercatRenderer * renderer, const SabercatLightingSettings * settings);
/* Output struct: set struct_size. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_lighting_settings(
    SabercatRenderer * renderer, SabercatLightingSettings * out);
/* UNSUPPORTED for SABERCAT_SHADOW_RAY_TRACED on a device without ray query
 * (SabercatDeviceInfo::ray_query == 0; use PCSS); INVALID_ARGUMENT for an
 * unknown mode, a zero resolution/sample count or a negative focus radius.
 * On any failure the current settings are kept. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_shadow_settings(
    SabercatRenderer * renderer, const SabercatShadowSettings * settings);
/* Output struct: set struct_size. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_shadow_settings(SabercatRenderer * renderer,
                                                                    SabercatShadowSettings * out);
/* The last forward's lit image: width*height RGBA floats, row-major (the
 * read_image layout). For OUTPUT_LIT, rgb is display-referred sRGB: the
 * composite is formed in linear light, rgb = sRGB(clamp01((shaded *
 * coverage + srgbToLinear(background) * (1 - coverage)) * exposure)), with
 * alpha = coverage. The data outputs (normal, base color, roughness,
 * metallic, ambient, visibility, depth) are raw values: rgb = (value *
 * coverage + background * (1 - coverage)) * exposure, alpha = coverage.
 * float_count must be width*height*4. INVALID_STATE unless the last forward
 * of the current scene ran with lighting enabled. */
SABERCAT_C_API SabercatResult sabercat_renderer_read_lit_image(SabercatRenderer * renderer,
                                                               float * rgba, size_t float_count);
/* Zero-copy view of the same: stride 16, offset 0, size width*height*16.
 * Same INVALID_STATE rule and validity as get_image_view (contents valid
 * from forward returning until the next forward); the handle changes on the
 * first lit forward after a set_image_size. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_lit_image_view(SabercatRenderer * renderer,
                                                                   SabercatBufferView * out);

/* --- Triangle meshes (1.2) ---
 *
 * Meshes are a second scene beside the Gaussians, drawn in the same frame by
 * sabercat_renderer_forward. Each load or add appends instances; their indices
 * count from 0 in that order, and a change to one instance leaves the others'
 * indices alone. clear_meshes removes every instance. Transforms are
 * object-to-world 4x4 matrices in column-major order, the memory layout of
 * glm::mat4 (element 12..14 is the translation).
 *
 * Load and add return UNSUPPORTED unless sabercat_renderer_get_mesh_support
 * reports 1. The other mesh calls work on any device (instance queries and settings
 * simply have nothing to act on without meshes). Meshes are forward-only: a
 * frame with visible meshes cannot be differentiated. */

/* Alpha handling of a material (the glTF alphaMode). */
typedef enum SabercatAlphaMode
{
    SABERCAT_ALPHA_OPAQUE = 0, /* alpha ignored */
    SABERCAT_ALPHA_MASK = 1,   /* discarded below alpha_cutoff */
    SABERCAT_ALPHA_BLEND = 2,  /* composited in the transparent pass */
} SabercatAlphaMode;

/* How BLEND triangles are composited (SabercatMeshRenderSettings::
 * transparency_mode). SORTED_LISTS is the exact default. WEIGHTED_OIT is an
 * opt-in approximation (weighted blended order-independent transparency) that
 * is faster on large layers and less accurate for interpenetrating or
 * stacked panes. */
typedef enum SabercatMeshTransparencyMode
{
    SABERCAT_MESH_TRANSPARENCY_SORTED_LISTS = 0,
    SABERCAT_MESH_TRANSPARENCY_WEIGHTED_OIT = 1,
} SabercatMeshTransparencyMode;

/* SabercatMeshInstance::flags: the instance is drawn. Other bits must be 0. */
#define SABERCAT_MESH_INSTANCE_VISIBLE 1u

/* A material: the glTF core PBR subset, with linear factors. In an array,
 * materials[0].struct_size is the stride, and every element must carry it.
 * A struct_size below this struct's size is INVALID_ARGUMENT. base_color is
 * multiplied with the texture (if any); alpha is base_color[3] * texture
 * alpha. */
typedef struct SabercatMaterial
{
    uint32_t struct_size;
    float base_color[4];        /* linear rgba factor */
    float emissive[3];          /* linear rgb */
    float metallic;             /* [0, 1] */
    float roughness;            /* [0, 1] */
    float alpha_cutoff;         /* [0, 1], used by MASK */
    int32_t base_color_texture; /* index into SabercatMeshData::textures, -1 = none */
    uint32_t alpha_mode;        /* SabercatAlphaMode */
    uint32_t double_sided;      /* 0 or 1 */
} SabercatMaterial;

/* An 8-bit RGBA base color texture with straight alpha. srgb must be 1 in 1.2:
 * the RGB is sRGB encoded and decoded when sampled, and a linear texture is
 * INVALID_ARGUMENT. Sampler fields use the encodings of sabercat::MeshSampler:
 * wrap 0 repeat, 1 clamp to edge, 2 mirrored repeat; filters 0 nearest, 1
 * linear; mipmap 0 off, 1 on. In an array, textures[0].struct_size is the
 * stride, as for materials. Limits (INVALID_ARGUMENT above them): width and
 * height at most 16384, width * height at most 2^26, 2 GiB of texels in all,
 * 4096 textures. */
typedef struct SabercatTexture
{
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    int32_t srgb;        /* must be 1 in 1.2 */
    uint32_t wrap_s;
    uint32_t wrap_t;
    uint32_t mag_filter;
    uint32_t min_filter;
    uint32_t mipmap;
    uint32_t reserved0;  /* 0: fills the padding before rgba8 */
    const uint8_t * rgba8; /* width * height * 4 bytes, row-major, texel (0, 0) first */
} SabercatTexture;

/* Indices [first_index, first_index + index_count) are one material's triangles;
 * each index plus base_vertex addresses SabercatMeshData::positions.
 * index_count is a multiple of 3. */
typedef struct SabercatMeshPrimitive
{
    uint32_t first_index;
    uint32_t index_count;
    uint32_t material; /* index into SabercatMeshData::materials */
    uint32_t base_vertex;
} SabercatMeshPrimitive;

/* A named group of primitives: [first_primitive, first_primitive + primitive_count). */
typedef struct SabercatMesh
{
    uint32_t first_primitive;
    uint32_t primitive_count;
} SabercatMesh;

/* One placed copy of a mesh. */
typedef struct SabercatMeshInstance
{
    float transform[16]; /* object to world, column-major (glm::mat4 order) */
    uint32_t mesh;       /* index into SabercatMeshData::meshes */
    uint32_t flags;      /* SABERCAT_MESH_INSTANCE_VISIBLE */
} SabercatMeshInstance;

/* A host triangle scene for sabercat_renderer_add_meshes. Sabercat copies every
 * array during the call; none is kept. Each pointer must hold its count when
 * the count is nonzero (INVALID_ARGUMENT otherwise), and the counts are capped
 * at 2^28 vertices and 2^28 triangles, 65535 materials, 4096 textures.
 *
 *   positions  vertex_count * 3 floats (required when vertex_count is nonzero)
 *   normals    vertex_count * 3 floats, or NULL. NULL gives every triangle its
 *              face normal: each of its corners becomes its own vertex, so
 *              the flat shading survives. The vertex count then grows to
 *              index_count.
 *   uv0        vertex_count * 2 floats, or NULL (zeros).
 *   indices    index_count uint32, each less than vertex_count after base_vertex
 *              is added. index_count is a multiple of 3.
 *   primitives, meshes, instances, materials, textures: arrays of the counts
 *              given; materials and textures are versioned (see SabercatMaterial).
 *
 * struct_size is sizeof(SabercatMeshData). A material's base_color_texture,
 * and every primitive's material, must name an element that exists. */
typedef struct SabercatMeshData
{
    uint32_t struct_size;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t primitive_count;
    uint32_t mesh_count;
    uint32_t instance_count;
    uint32_t material_count;
    uint32_t texture_count;
    const float * positions;
    const float * normals;
    const float * uv0;
    const uint32_t * indices;
    const SabercatMeshPrimitive * primitives;
    const SabercatMesh * meshes;
    const SabercatMeshInstance * instances;
    const SabercatMaterial * materials;
    const SabercatTexture * textures;
} SabercatMeshData;

/* The mesh render settings (sabercat::MeshRenderSettings). Set and get follow
 * the struct_size rule: a struct shorter than this one is INVALID_ARGUMENT.
 * Defaults: near_depth 0.01, occlusion_depth_bias 0, mesh_shadow_bias 1e-4,
 * shading_rate_threshold 0.05, msaa_samples 1, shading_rate 0 (Off),
 * max_transparent_fragments 2^23, transparency_mode SORTED_LISTS. A value out
 * of range is INVALID_ARGUMENT and the current settings are kept. */
typedef struct SabercatMeshRenderSettings
{
    uint32_t struct_size;
    float near_depth;                   /* (0, 0.2] */
    float occlusion_depth_bias;         /* >= 0, view-space units */
    float mesh_shadow_bias;             /* [0, 0.1], relative to view depth */
    float shading_rate_threshold;       /* (0, 1] */
    uint32_t msaa_samples;              /* 1, 2, 4 or 8, within the device limit */
    uint32_t shading_rate;              /* 0 Off, 1 Adaptive */
    uint32_t max_transparent_fragments; /* [1, 2^28], SortedLists only */
    uint32_t transparency_mode;         /* SabercatMeshTransparencyMode */
} SabercatMeshRenderSettings;

/* 1 when this renderer can draw triangle meshes (the submit queue's family has
 * graphics, and dynamicRendering and fragmentStoresAndAtomics are enabled),
 * else 0. A borrowed renderer reports 0. INVALID_ARGUMENT for a null
 * argument. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_mesh_support(SabercatRenderer * renderer,
                                                                 int32_t * supported);
/* Loads a .obj, .gltf or .glb file's triangles and appends their instances.
 * *first_instance and *instance_count (each may be NULL) receive the new
 * range. INVALID_ARGUMENT for a null argument; RUNTIME for a file that cannot
 * be read, or an extension other than .obj/.gltf/.glb. UNSUPPORTED unless
 * sabercat_renderer_get_mesh_support reports 1. Splats in a glTF file are not
 * loaded here (use sabercat_renderer_load_scene for them). */
SABERCAT_C_API SabercatResult sabercat_renderer_load_meshes(SabercatRenderer * renderer,
                                                            const char * path,
                                                            uint32_t * first_instance,
                                                            uint32_t * instance_count);
/* Appends a host scene (see SabercatMeshData). *first_instance (may be NULL)
 * receives the index of the first new instance; the new instances are
 * data->instance_count in number. UNSUPPORTED unless get_mesh_support is 1. */
SABERCAT_C_API SabercatResult sabercat_renderer_add_meshes(SabercatRenderer * renderer,
                                                           const SabercatMeshData * data,
                                                           uint32_t * first_instance);
/* Removes every mesh instance and mesh. The splats are unchanged. */
SABERCAT_C_API SabercatResult sabercat_renderer_clear_meshes(SabercatRenderer * renderer);
SABERCAT_C_API SabercatResult sabercat_renderer_get_mesh_instance_count(SabercatRenderer * renderer,
                                                                        uint32_t * out_count);
/* Sets an instance's object-to-world matrix (column-major, 16 floats). The
 * change applies from the next forward. INVALID_ARGUMENT for an unknown
 * instance or a non-finite matrix. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_mesh_instance_transform(
    SabercatRenderer * renderer, uint32_t instance, const float m[16]);
/* Shows (nonzero) or hides (0) an instance. INVALID_ARGUMENT for an unknown
 * instance. */
SABERCAT_C_API SabercatResult sabercat_renderer_set_mesh_instance_visible(
    SabercatRenderer * renderer, uint32_t instance, int32_t visible);
SABERCAT_C_API SabercatResult sabercat_renderer_set_mesh_render_settings(
    SabercatRenderer * renderer, const SabercatMeshRenderSettings * settings);
/* Output struct: set struct_size. */
SABERCAT_C_API SabercatResult sabercat_renderer_get_mesh_render_settings(
    SabercatRenderer * renderer, SabercatMeshRenderSettings * out);

#ifdef __cplusplus
}
#endif

#endif /* SABERCAT_C_API_H */
