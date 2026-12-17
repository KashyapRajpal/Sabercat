// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

/*
 * C ABI layout guard for include/sabercat/c_api.h.
 *
 * Freezes the 1.1 layout of every struct in the stable C header. Each struct's
 * size and each field's offset is checked at compile time against values
 * computed by hand for x64 (natural alignment, 8-byte pointers and uint64_t).
 * A layout change fails the build here instead of silently breaking a binding.
 *
 * Why it exists: 1.2 adds mesh work to the C API, and that work may append
 * fields to these structs. Appended fields are the supported way to grow a
 * struct, but existing offsets must not move. SabercatDeviceInfo is unchanged
 * from 1.1 (56 bytes); mesh support is a function, not a field. The 1.2 mesh
 * structs are checked at the end.
 *
 * x64 only: the asserts encode 8-byte pointers. The file is C, not C++, and
 * only needs <stddef.h>, <stdio.h> and the public header.
 */

#include <stddef.h>
#include <stdio.h>

#include "sabercat/c_api.h"

_Static_assert(sizeof(void *) == 8, "x64 only");

/* --- Version and limits --- */

_Static_assert(SABERCAT_C_API_VERSION == 1u, "C API version is 1");
_Static_assert(SABERCAT_MAX_LIGHT_COUNT == 8u, "max light count is 8");
_Static_assert(SABERCAT_VISIBILITY_COEFFICIENTS == 16u, "visibility coefficients is 16");

/* --- Enum values fixed by the header --- */

_Static_assert(SABERCAT_OK == 0, "SabercatResult::OK is 0");
_Static_assert(SABERCAT_ERROR_INVALID_ARGUMENT == 1, "SabercatResult::INVALID_ARGUMENT is 1");
_Static_assert(SABERCAT_ERROR_INVALID_STATE == 2, "SabercatResult::INVALID_STATE is 2");
_Static_assert(SABERCAT_ERROR_UNSUPPORTED == 3, "SabercatResult::UNSUPPORTED is 3");
_Static_assert(SABERCAT_ERROR_RUNTIME == 4, "SabercatResult::RUNTIME is 4");

_Static_assert(SABERCAT_DEPTH_LAYOUT_NONE == 0, "SabercatDepthLayout::NONE is 0");
_Static_assert(SABERCAT_DEPTH_LAYOUT_DEPTH == 1, "SabercatDepthLayout::DEPTH is 1");
_Static_assert(SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE == 2, "SabercatDepthLayout::DEPTH_COVERAGE is 2");
_Static_assert(SABERCAT_DEPTH_LAYOUT_DEPTH_COVERAGE_FRONT == 4,
               "SabercatDepthLayout::DEPTH_COVERAGE_FRONT is 4");

_Static_assert(SABERCAT_LIGHT_DIRECTIONAL == 0, "SabercatLightType::DIRECTIONAL is 0");
_Static_assert(SABERCAT_LIGHT_POINT == 1, "SabercatLightType::POINT is 1");
_Static_assert(SABERCAT_LIGHT_RECT == 2, "SabercatLightType::RECT is 2");

_Static_assert(SABERCAT_LIGHTING_OUTPUT_LIT == 0, "SabercatLightingOutput::LIT is 0");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_NORMAL == 1, "SabercatLightingOutput::NORMAL is 1");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_BASE_COLOR == 2, "SabercatLightingOutput::BASE_COLOR is 2");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_ROUGHNESS == 3, "SabercatLightingOutput::ROUGHNESS is 3");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_METALLIC == 4, "SabercatLightingOutput::METALLIC is 4");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_AMBIENT_OCCLUSION == 5,
               "SabercatLightingOutput::AMBIENT_OCCLUSION is 5");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_VISIBILITY == 6, "SabercatLightingOutput::VISIBILITY is 6");
_Static_assert(SABERCAT_LIGHTING_OUTPUT_DEPTH == 7, "SabercatLightingOutput::DEPTH is 7");

_Static_assert(SABERCAT_SHADOW_NONE == 0, "SabercatShadowMode::NONE is 0");
_Static_assert(SABERCAT_SHADOW_PCSS == 1, "SabercatShadowMode::PCSS is 1");
_Static_assert(SABERCAT_SHADOW_RAY_TRACED == 2, "SabercatShadowMode::RAY_TRACED is 2");

/* --- Structs: size, then every field's offset --- */

/* SabercatRendererDesc: 40 B. */
_Static_assert(sizeof(SabercatRendererDesc) == 40, "SabercatRendererDesc is 40 bytes");
_Static_assert(offsetof(SabercatRendererDesc, struct_size) == 0, "SabercatRendererDesc::struct_size at 0");
_Static_assert(offsetof(SabercatRendererDesc, width) == 4, "SabercatRendererDesc::width at 4");
_Static_assert(offsetof(SabercatRendererDesc, height) == 8, "SabercatRendererDesc::height at 8");
_Static_assert(offsetof(SabercatRendererDesc, shader_dir) == 16, "SabercatRendererDesc::shader_dir at 16");
_Static_assert(offsetof(SabercatRendererDesc, enable_validation) == 24,
               "SabercatRendererDesc::enable_validation at 24");
_Static_assert(offsetof(SabercatRendererDesc, reserved0) == 28, "SabercatRendererDesc::reserved0 at 28");
_Static_assert(offsetof(SabercatRendererDesc, depth_layout) == 32, "SabercatRendererDesc::depth_layout at 32");
_Static_assert(offsetof(SabercatRendererDesc, reserved1) == 36, "SabercatRendererDesc::reserved1 at 36");

/* SabercatGaussians: 96 B. */
_Static_assert(sizeof(SabercatGaussians) == 96, "SabercatGaussians is 96 bytes");
_Static_assert(offsetof(SabercatGaussians, struct_size) == 0, "SabercatGaussians::struct_size at 0");
_Static_assert(offsetof(SabercatGaussians, count) == 4, "SabercatGaussians::count at 4");
_Static_assert(offsetof(SabercatGaussians, means) == 8, "SabercatGaussians::means at 8");
_Static_assert(offsetof(SabercatGaussians, scales) == 16, "SabercatGaussians::scales at 16");
_Static_assert(offsetof(SabercatGaussians, rotations) == 24, "SabercatGaussians::rotations at 24");
_Static_assert(offsetof(SabercatGaussians, opacities) == 32, "SabercatGaussians::opacities at 32");
_Static_assert(offsetof(SabercatGaussians, sh_coefficients) == 40,
               "SabercatGaussians::sh_coefficients at 40");
_Static_assert(offsetof(SabercatGaussians, sh_degree) == 48, "SabercatGaussians::sh_degree at 48");
_Static_assert(offsetof(SabercatGaussians, antialiased) == 52, "SabercatGaussians::antialiased at 52");
_Static_assert(offsetof(SabercatGaussians, capacity) == 56, "SabercatGaussians::capacity at 56");
_Static_assert(offsetof(SabercatGaussians, reserved0) == 60, "SabercatGaussians::reserved0 at 60");
_Static_assert(offsetof(SabercatGaussians, normals) == 64, "SabercatGaussians::normals at 64");
_Static_assert(offsetof(SabercatGaussians, base_color_roughness) == 72,
               "SabercatGaussians::base_color_roughness at 72");
_Static_assert(offsetof(SabercatGaussians, metallic) == 80, "SabercatGaussians::metallic at 80");
_Static_assert(offsetof(SabercatGaussians, visibility) == 88, "SabercatGaussians::visibility at 88");

/* SabercatGradients: 56 B. */
_Static_assert(sizeof(SabercatGradients) == 56, "SabercatGradients is 56 bytes");
_Static_assert(offsetof(SabercatGradients, struct_size) == 0, "SabercatGradients::struct_size at 0");
_Static_assert(offsetof(SabercatGradients, count) == 4, "SabercatGradients::count at 4");
_Static_assert(offsetof(SabercatGradients, means) == 8, "SabercatGradients::means at 8");
_Static_assert(offsetof(SabercatGradients, scales) == 16, "SabercatGradients::scales at 16");
_Static_assert(offsetof(SabercatGradients, rotations) == 24, "SabercatGradients::rotations at 24");
_Static_assert(offsetof(SabercatGradients, opacities) == 32, "SabercatGradients::opacities at 32");
_Static_assert(offsetof(SabercatGradients, sh_coefficients) == 40,
               "SabercatGradients::sh_coefficients at 40");
_Static_assert(offsetof(SabercatGradients, screen_means) == 48, "SabercatGradients::screen_means at 48");

/* SabercatCamera: 84 B (float alignment only, so no tail padding). */
_Static_assert(sizeof(SabercatCamera) == 84, "SabercatCamera is 84 bytes");
_Static_assert(offsetof(SabercatCamera, struct_size) == 0, "SabercatCamera::struct_size at 0");
_Static_assert(offsetof(SabercatCamera, camera_to_world) == 4, "SabercatCamera::camera_to_world at 4");
_Static_assert(offsetof(SabercatCamera, fx) == 68, "SabercatCamera::fx at 68");
_Static_assert(offsetof(SabercatCamera, fy) == 72, "SabercatCamera::fy at 72");
_Static_assert(offsetof(SabercatCamera, cx) == 76, "SabercatCamera::cx at 76");
_Static_assert(offsetof(SabercatCamera, cy) == 80, "SabercatCamera::cy at 80");

/* SabercatBufferView: 32 B. */
_Static_assert(sizeof(SabercatBufferView) == 32, "SabercatBufferView is 32 bytes");
_Static_assert(offsetof(SabercatBufferView, buffer) == 0, "SabercatBufferView::buffer at 0");
_Static_assert(offsetof(SabercatBufferView, offset) == 8, "SabercatBufferView::offset at 8");
_Static_assert(offsetof(SabercatBufferView, size) == 16, "SabercatBufferView::size at 16");
_Static_assert(offsetof(SabercatBufferView, stride) == 24, "SabercatBufferView::stride at 24");

/* SabercatGaussianViews: 168 B (5 views x 32, then count, then tail padding). */
_Static_assert(sizeof(SabercatGaussianViews) == 168, "SabercatGaussianViews is 168 bytes");
_Static_assert(offsetof(SabercatGaussianViews, means) == 0, "SabercatGaussianViews::means at 0");
_Static_assert(offsetof(SabercatGaussianViews, scales) == 32, "SabercatGaussianViews::scales at 32");
_Static_assert(offsetof(SabercatGaussianViews, rotations) == 64, "SabercatGaussianViews::rotations at 64");
_Static_assert(offsetof(SabercatGaussianViews, opacities) == 96, "SabercatGaussianViews::opacities at 96");
_Static_assert(offsetof(SabercatGaussianViews, sh_coefficients) == 128,
               "SabercatGaussianViews::sh_coefficients at 128");
_Static_assert(offsetof(SabercatGaussianViews, count) == 160, "SabercatGaussianViews::count at 160");

/* SabercatGradientViews: 200 B (6 views x 32, then count, then tail padding). */
_Static_assert(sizeof(SabercatGradientViews) == 200, "SabercatGradientViews is 200 bytes");
_Static_assert(offsetof(SabercatGradientViews, means) == 0, "SabercatGradientViews::means at 0");
_Static_assert(offsetof(SabercatGradientViews, scales) == 32, "SabercatGradientViews::scales at 32");
_Static_assert(offsetof(SabercatGradientViews, rotations) == 64, "SabercatGradientViews::rotations at 64");
_Static_assert(offsetof(SabercatGradientViews, opacities) == 96, "SabercatGradientViews::opacities at 96");
_Static_assert(offsetof(SabercatGradientViews, sh_coefficients) == 128,
               "SabercatGradientViews::sh_coefficients at 128");
_Static_assert(offsetof(SabercatGradientViews, screen_means) == 160,
               "SabercatGradientViews::screen_means at 160");
_Static_assert(offsetof(SabercatGradientViews, count) == 192, "SabercatGradientViews::count at 192");

/* SabercatRelightViews: 128 B (4 views x 32). */
_Static_assert(sizeof(SabercatRelightViews) == 128, "SabercatRelightViews is 128 bytes");
_Static_assert(offsetof(SabercatRelightViews, normals) == 0, "SabercatRelightViews::normals at 0");
_Static_assert(offsetof(SabercatRelightViews, base_color_roughness) == 32,
               "SabercatRelightViews::base_color_roughness at 32");
_Static_assert(offsetof(SabercatRelightViews, metallic) == 64, "SabercatRelightViews::metallic at 64");
_Static_assert(offsetof(SabercatRelightViews, visibility) == 96, "SabercatRelightViews::visibility at 96");

/* SabercatDeviceInfo: 56 B, the 1.1 layout. reserved0 at 52 is written as 0 and never read. */
_Static_assert(sizeof(SabercatDeviceInfo) == 56, "SabercatDeviceInfo is 56 bytes");
_Static_assert(offsetof(SabercatDeviceInfo, struct_size) == 0, "SabercatDeviceInfo::struct_size at 0");
_Static_assert(offsetof(SabercatDeviceInfo, compute_queue_family) == 4,
               "SabercatDeviceInfo::compute_queue_family at 4");
_Static_assert(offsetof(SabercatDeviceInfo, instance) == 8, "SabercatDeviceInfo::instance at 8");
_Static_assert(offsetof(SabercatDeviceInfo, physical_device) == 16,
               "SabercatDeviceInfo::physical_device at 16");
_Static_assert(offsetof(SabercatDeviceInfo, device) == 24, "SabercatDeviceInfo::device at 24");
_Static_assert(offsetof(SabercatDeviceInfo, compute_queue) == 32, "SabercatDeviceInfo::compute_queue at 32");
_Static_assert(offsetof(SabercatDeviceInfo, vulkan_api_version) == 40,
               "SabercatDeviceInfo::vulkan_api_version at 40");
_Static_assert(offsetof(SabercatDeviceInfo, float32_atomic_add) == 44,
               "SabercatDeviceInfo::float32_atomic_add at 44");
_Static_assert(offsetof(SabercatDeviceInfo, ray_query) == 48, "SabercatDeviceInfo::ray_query at 48");
_Static_assert(offsetof(SabercatDeviceInfo, reserved0) == 52, "SabercatDeviceInfo::reserved0 at 52");

/* SabercatBorrowedGaussians: 512 B. */
_Static_assert(sizeof(SabercatBorrowedGaussians) == 512, "SabercatBorrowedGaussians is 512 bytes");
_Static_assert(offsetof(SabercatBorrowedGaussians, struct_size) == 0,
               "SabercatBorrowedGaussians::struct_size at 0");
_Static_assert(offsetof(SabercatBorrowedGaussians, count) == 4, "SabercatBorrowedGaussians::count at 4");
_Static_assert(offsetof(SabercatBorrowedGaussians, sh_degree) == 8,
               "SabercatBorrowedGaussians::sh_degree at 8");
_Static_assert(offsetof(SabercatBorrowedGaussians, antialiased) == 12,
               "SabercatBorrowedGaussians::antialiased at 12");
_Static_assert(offsetof(SabercatBorrowedGaussians, parameters) == 16,
               "SabercatBorrowedGaussians::parameters at 16");
_Static_assert(offsetof(SabercatBorrowedGaussians, gradients) == 184,
               "SabercatBorrowedGaussians::gradients at 184");
_Static_assert(offsetof(SabercatBorrowedGaussians, relight) == 384,
               "SabercatBorrowedGaussians::relight at 384");

/* SabercatGaussianStorage: 24 B (uint64 generation forces 8-byte alignment). */
_Static_assert(sizeof(SabercatGaussianStorage) == 24, "SabercatGaussianStorage is 24 bytes");
_Static_assert(offsetof(SabercatGaussianStorage, struct_size) == 0,
               "SabercatGaussianStorage::struct_size at 0");
_Static_assert(offsetof(SabercatGaussianStorage, count) == 4, "SabercatGaussianStorage::count at 4");
_Static_assert(offsetof(SabercatGaussianStorage, capacity) == 8, "SabercatGaussianStorage::capacity at 8");
_Static_assert(offsetof(SabercatGaussianStorage, generation) == 16,
               "SabercatGaussianStorage::generation at 16");

/* SabercatLight: 84 B (4-byte fields only). */
_Static_assert(sizeof(SabercatLight) == 84, "SabercatLight is 84 bytes");
_Static_assert(offsetof(SabercatLight, struct_size) == 0, "SabercatLight::struct_size at 0");
_Static_assert(offsetof(SabercatLight, type) == 4, "SabercatLight::type at 4");
_Static_assert(offsetof(SabercatLight, casts_shadows) == 8, "SabercatLight::casts_shadows at 8");
_Static_assert(offsetof(SabercatLight, intensity) == 12, "SabercatLight::intensity at 12");
_Static_assert(offsetof(SabercatLight, color) == 16, "SabercatLight::color at 16");
_Static_assert(offsetof(SabercatLight, position) == 28, "SabercatLight::position at 28");
_Static_assert(offsetof(SabercatLight, direction) == 40, "SabercatLight::direction at 40");
_Static_assert(offsetof(SabercatLight, axis_x) == 52, "SabercatLight::axis_x at 52");
_Static_assert(offsetof(SabercatLight, axis_y) == 64, "SabercatLight::axis_y at 64");
_Static_assert(offsetof(SabercatLight, half_width) == 76, "SabercatLight::half_width at 76");
_Static_assert(offsetof(SabercatLight, half_height) == 80, "SabercatLight::half_height at 80");

/* SabercatEnvironment: 116 B (9 RGB coefficients = 27 floats). */
_Static_assert(sizeof(SabercatEnvironment) == 116, "SabercatEnvironment is 116 bytes");
_Static_assert(offsetof(SabercatEnvironment, struct_size) == 0, "SabercatEnvironment::struct_size at 0");
_Static_assert(offsetof(SabercatEnvironment, intensity) == 4, "SabercatEnvironment::intensity at 4");
_Static_assert(offsetof(SabercatEnvironment, sh) == 8, "SabercatEnvironment::sh at 8");

/* SabercatLightingSettings: 36 B. */
_Static_assert(sizeof(SabercatLightingSettings) == 36, "SabercatLightingSettings is 36 bytes");
_Static_assert(offsetof(SabercatLightingSettings, struct_size) == 0,
               "SabercatLightingSettings::struct_size at 0");
_Static_assert(offsetof(SabercatLightingSettings, output) == 4, "SabercatLightingSettings::output at 4");
_Static_assert(offsetof(SabercatLightingSettings, rect_samples) == 8,
               "SabercatLightingSettings::rect_samples at 8");
_Static_assert(offsetof(SabercatLightingSettings, visibility_light) == 12,
               "SabercatLightingSettings::visibility_light at 12");
_Static_assert(offsetof(SabercatLightingSettings, background) == 16,
               "SabercatLightingSettings::background at 16");
_Static_assert(offsetof(SabercatLightingSettings, exposure) == 28,
               "SabercatLightingSettings::exposure at 28");
_Static_assert(offsetof(SabercatLightingSettings, depth_scale) == 32,
               "SabercatLightingSettings::depth_scale at 32");

/* SabercatShadowSettings: 60 B (4-byte fields only). */
_Static_assert(sizeof(SabercatShadowSettings) == 60, "SabercatShadowSettings is 60 bytes");
_Static_assert(offsetof(SabercatShadowSettings, struct_size) == 0,
               "SabercatShadowSettings::struct_size at 0");
_Static_assert(offsetof(SabercatShadowSettings, mode) == 4, "SabercatShadowSettings::mode at 4");
_Static_assert(offsetof(SabercatShadowSettings, map_resolution) == 8,
               "SabercatShadowSettings::map_resolution at 8");
_Static_assert(offsetof(SabercatShadowSettings, blocker_samples_per_axis) == 12,
               "SabercatShadowSettings::blocker_samples_per_axis at 12");
_Static_assert(offsetof(SabercatShadowSettings, filter_samples_per_axis) == 16,
               "SabercatShadowSettings::filter_samples_per_axis at 16");
_Static_assert(offsetof(SabercatShadowSettings, ray_samples_per_axis) == 20,
               "SabercatShadowSettings::ray_samples_per_axis at 20");
_Static_assert(offsetof(SabercatShadowSettings, focus_center) == 24,
               "SabercatShadowSettings::focus_center at 24");
_Static_assert(offsetof(SabercatShadowSettings, focus_radius) == 36,
               "SabercatShadowSettings::focus_radius at 36");
_Static_assert(offsetof(SabercatShadowSettings, point_light_radius) == 40,
               "SabercatShadowSettings::point_light_radius at 40");
_Static_assert(offsetof(SabercatShadowSettings, sun_angular_radius) == 44,
               "SabercatShadowSettings::sun_angular_radius at 44");
_Static_assert(offsetof(SabercatShadowSettings, depth_bias) == 48,
               "SabercatShadowSettings::depth_bias at 48");
_Static_assert(offsetof(SabercatShadowSettings, normal_offset) == 52,
               "SabercatShadowSettings::normal_offset at 52");
_Static_assert(offsetof(SabercatShadowSettings, max_filter_texels) == 56,
               "SabercatShadowSettings::max_filter_texels at 56");

/* --- Triangle mesh structs (1.2) --- */

/* Enum values and the instance flag are fixed by the header. */
_Static_assert(SABERCAT_ALPHA_OPAQUE == 0 && SABERCAT_ALPHA_MASK == 1 && SABERCAT_ALPHA_BLEND == 2,
               "SabercatAlphaMode is 0, 1, 2");
_Static_assert(SABERCAT_MESH_TRANSPARENCY_SORTED_LISTS == 0
                   && SABERCAT_MESH_TRANSPARENCY_WEIGHTED_OIT == 1,
               "SabercatMeshTransparencyMode is 0, 1");
_Static_assert(SABERCAT_MESH_INSTANCE_VISIBLE == 1u, "the visible instance flag is bit 0");

/* SabercatMaterial: 56 B, all 4-byte fields. */
_Static_assert(sizeof(SabercatMaterial) == 56, "SabercatMaterial is 56 bytes");
_Static_assert(offsetof(SabercatMaterial, struct_size) == 0, "SabercatMaterial::struct_size at 0");
_Static_assert(offsetof(SabercatMaterial, base_color) == 4, "SabercatMaterial::base_color at 4");
_Static_assert(offsetof(SabercatMaterial, emissive) == 20, "SabercatMaterial::emissive at 20");
_Static_assert(offsetof(SabercatMaterial, metallic) == 32, "SabercatMaterial::metallic at 32");
_Static_assert(offsetof(SabercatMaterial, roughness) == 36, "SabercatMaterial::roughness at 36");
_Static_assert(offsetof(SabercatMaterial, alpha_cutoff) == 40,
               "SabercatMaterial::alpha_cutoff at 40");
_Static_assert(offsetof(SabercatMaterial, base_color_texture) == 44,
               "SabercatMaterial::base_color_texture at 44");
_Static_assert(offsetof(SabercatMaterial, alpha_mode) == 48, "SabercatMaterial::alpha_mode at 48");
_Static_assert(offsetof(SabercatMaterial, double_sided) == 52,
               "SabercatMaterial::double_sided at 52");

/* SabercatTexture: 48 B (8-byte rgba8 pointer at 40). */
_Static_assert(sizeof(SabercatTexture) == 48, "SabercatTexture is 48 bytes");
_Static_assert(offsetof(SabercatTexture, struct_size) == 0, "SabercatTexture::struct_size at 0");
_Static_assert(offsetof(SabercatTexture, width) == 4, "SabercatTexture::width at 4");
_Static_assert(offsetof(SabercatTexture, height) == 8, "SabercatTexture::height at 8");
_Static_assert(offsetof(SabercatTexture, srgb) == 12, "SabercatTexture::srgb at 12");
_Static_assert(offsetof(SabercatTexture, wrap_s) == 16, "SabercatTexture::wrap_s at 16");
_Static_assert(offsetof(SabercatTexture, wrap_t) == 20, "SabercatTexture::wrap_t at 20");
_Static_assert(offsetof(SabercatTexture, mag_filter) == 24, "SabercatTexture::mag_filter at 24");
_Static_assert(offsetof(SabercatTexture, min_filter) == 28, "SabercatTexture::min_filter at 28");
_Static_assert(offsetof(SabercatTexture, mipmap) == 32, "SabercatTexture::mipmap at 32");
_Static_assert(offsetof(SabercatTexture, reserved0) == 36, "SabercatTexture::reserved0 at 36");
_Static_assert(offsetof(SabercatTexture, rgba8) == 40, "SabercatTexture::rgba8 at 40");

/* SabercatMeshPrimitive: 16 B. */
_Static_assert(sizeof(SabercatMeshPrimitive) == 16, "SabercatMeshPrimitive is 16 bytes");
_Static_assert(offsetof(SabercatMeshPrimitive, first_index) == 0,
               "SabercatMeshPrimitive::first_index at 0");
_Static_assert(offsetof(SabercatMeshPrimitive, index_count) == 4,
               "SabercatMeshPrimitive::index_count at 4");
_Static_assert(offsetof(SabercatMeshPrimitive, material) == 8,
               "SabercatMeshPrimitive::material at 8");
_Static_assert(offsetof(SabercatMeshPrimitive, base_vertex) == 12,
               "SabercatMeshPrimitive::base_vertex at 12");

/* SabercatMesh: 8 B. */
_Static_assert(sizeof(SabercatMesh) == 8, "SabercatMesh is 8 bytes");
_Static_assert(offsetof(SabercatMesh, first_primitive) == 0, "SabercatMesh::first_primitive at 0");
_Static_assert(offsetof(SabercatMesh, primitive_count) == 4, "SabercatMesh::primitive_count at 4");

/* SabercatMeshInstance: 72 B (16 floats, then mesh and flags). */
_Static_assert(sizeof(SabercatMeshInstance) == 72, "SabercatMeshInstance is 72 bytes");
_Static_assert(offsetof(SabercatMeshInstance, transform) == 0,
               "SabercatMeshInstance::transform at 0");
_Static_assert(offsetof(SabercatMeshInstance, mesh) == 64, "SabercatMeshInstance::mesh at 64");
_Static_assert(offsetof(SabercatMeshInstance, flags) == 68, "SabercatMeshInstance::flags at 68");

/* SabercatMeshData: 104 B (8 counts, then 9 pointers). */
_Static_assert(sizeof(SabercatMeshData) == 104, "SabercatMeshData is 104 bytes");
_Static_assert(offsetof(SabercatMeshData, struct_size) == 0, "SabercatMeshData::struct_size at 0");
_Static_assert(offsetof(SabercatMeshData, vertex_count) == 4,
               "SabercatMeshData::vertex_count at 4");
_Static_assert(offsetof(SabercatMeshData, index_count) == 8, "SabercatMeshData::index_count at 8");
_Static_assert(offsetof(SabercatMeshData, primitive_count) == 12,
               "SabercatMeshData::primitive_count at 12");
_Static_assert(offsetof(SabercatMeshData, mesh_count) == 16, "SabercatMeshData::mesh_count at 16");
_Static_assert(offsetof(SabercatMeshData, instance_count) == 20,
               "SabercatMeshData::instance_count at 20");
_Static_assert(offsetof(SabercatMeshData, material_count) == 24,
               "SabercatMeshData::material_count at 24");
_Static_assert(offsetof(SabercatMeshData, texture_count) == 28,
               "SabercatMeshData::texture_count at 28");
_Static_assert(offsetof(SabercatMeshData, positions) == 32, "SabercatMeshData::positions at 32");
_Static_assert(offsetof(SabercatMeshData, normals) == 40, "SabercatMeshData::normals at 40");
_Static_assert(offsetof(SabercatMeshData, uv0) == 48, "SabercatMeshData::uv0 at 48");
_Static_assert(offsetof(SabercatMeshData, indices) == 56, "SabercatMeshData::indices at 56");
_Static_assert(offsetof(SabercatMeshData, primitives) == 64, "SabercatMeshData::primitives at 64");
_Static_assert(offsetof(SabercatMeshData, meshes) == 72, "SabercatMeshData::meshes at 72");
_Static_assert(offsetof(SabercatMeshData, instances) == 80, "SabercatMeshData::instances at 80");
_Static_assert(offsetof(SabercatMeshData, materials) == 88, "SabercatMeshData::materials at 88");
_Static_assert(offsetof(SabercatMeshData, textures) == 96, "SabercatMeshData::textures at 96");

/* SabercatMeshRenderSettings: 36 B, all 4-byte fields. */
_Static_assert(sizeof(SabercatMeshRenderSettings) == 36, "SabercatMeshRenderSettings is 36 bytes");
_Static_assert(offsetof(SabercatMeshRenderSettings, struct_size) == 0,
               "SabercatMeshRenderSettings::struct_size at 0");
_Static_assert(offsetof(SabercatMeshRenderSettings, near_depth) == 4,
               "SabercatMeshRenderSettings::near_depth at 4");
_Static_assert(offsetof(SabercatMeshRenderSettings, occlusion_depth_bias) == 8,
               "SabercatMeshRenderSettings::occlusion_depth_bias at 8");
_Static_assert(offsetof(SabercatMeshRenderSettings, mesh_shadow_bias) == 12,
               "SabercatMeshRenderSettings::mesh_shadow_bias at 12");
_Static_assert(offsetof(SabercatMeshRenderSettings, shading_rate_threshold) == 16,
               "SabercatMeshRenderSettings::shading_rate_threshold at 16");
_Static_assert(offsetof(SabercatMeshRenderSettings, msaa_samples) == 20,
               "SabercatMeshRenderSettings::msaa_samples at 20");
_Static_assert(offsetof(SabercatMeshRenderSettings, shading_rate) == 24,
               "SabercatMeshRenderSettings::shading_rate at 24");
_Static_assert(offsetof(SabercatMeshRenderSettings, max_transparent_fragments) == 28,
               "SabercatMeshRenderSettings::max_transparent_fragments at 28");
_Static_assert(offsetof(SabercatMeshRenderSettings, transparency_mode) == 32,
               "SabercatMeshRenderSettings::transparency_mode at 32");

int main(void)
{
    printf("c_abi_layout_test OK\n");
    return 0;
}
