# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Compiles the forward-rasterizer kernels (.slang -> SPIR-V) once,
# shared by every consumer (examples/forward_test, apps/viewer) instead of
# each target repeating the slangc invocation. First multi-file shader
# target in the repo -- existing examples (compute_test, triangle) each
# only ever compiled one .slang file.

find_program(SLANGC
    NAMES slangc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

set(SABERCAT_SHADER_SOURCES
    forward_project.slang
    prefix_sum.slang
    tile_binning.slang
    instance_dispatch.slang
    radix_sort_histogram.slang
    radix_sort_scatter.slang
    # transparent-fragment tie passes (the least significant key word, 1.2): new kernels, the
    # legacy radix kernels above are unchanged
    radix_sort_tie_histogram.slang
    radix_sort_tie_scatter.slang
    tile_ranges.slang
    tile_rasterize.slang
    tile_rasterize_mesh.slang
    # WeightedOIT (plan 3.11): the three-segment splat stop, and the composite
    tile_rasterize_mesh_oit.slang
    # transparent fragments (plan 3.0 step 4.2-4.3, 3.2): instance sizing and sort keys
    fragment_dispatch.slang
    fragment_binning.slang
    debug_visualize.slang
    # backward pass (gradients)
    backward_rasterize.slang
    backward_project.slang
    relight_prepare.slang
    gbuffer_rasterize.slang
    deferred_lighting.slang
    # lit triangle layer (plan 3.3): layer A splat and fragment G-buffer, and the two-layer composite
    gbuffer_rasterize_mesh.slang
    deferred_lighting_mesh.slang
    shadow_map.slang
    shadow_pcss.slang
    # Gaussian ray-tracing core (plain compute: no ray query inside)
    gaussian_aabbs.slang
    # teacher-sample selection + baked-visibility splat + debug views
    sample_select.slang
    visibility_splat.slang
    visibility_debug.slang
    shadow_upsample.slang
    # sorting study
    ray_depth_form.slang
    sort_stable_update.slang
    sort_stable_keys.slang
    sort_tile_ray_keys.slang
    stochastic_resolve.slang
    # Studio edit kernels
    layer_merge.slang
    edit_select.slang
    edit_mask_ops.slang
    edit_compact.slang
    edit_transform.slang
    selection_merge.slang
    highlight_tint.slang
    # triangle (mesh) passes: final composite. The resolve kernels are variants below.
    mesh_composite.slang
    mesh_composite_oit.slang
    # lit triangle layer B resolve (plan 3.3)
    mesh_resolve_lit.slang
    # lit triangle shadows (plan 3.3, 8.9 P7): PCSS with triangle blockers, the merged light map,
    # the upsample with the layer's receiver planes, and the baked-visibility splat with the front rule
    shadow_pcss_mesh.slang
    shadow_map_mesh.slang
    shadow_upsample_mesh.slang
    visibility_splat_mesh.slang
)

# The shared headers -- a change to any must invalidate every kernel that
# includes it (directly or via forward_common.slangh -> config.slangh).
set(SABERCAT_SHADER_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/config.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/forward_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/relight_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/color_space.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/gaussian_ray.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/light_visibility.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/sort_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/sort_stable_key.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/edit_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/edit_select_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh_oit_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh_sort_modes_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh_lit_common.slangh
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh_shadow_common.slangh
)

# Extra slangc flags for any kernel that TRACES rays (calls
# gaussian_ray.slangh's gaussianTransmittance / uses RayQuery). Slang's direct
# SPIR-V emitter (2025.6) declares OpCapability RayTracingKHR +
# SPV_KHR_ray_tracing for every acceleration-structure type, and that
# capability requires the rayTracingPipeline feature -- which Sabercat does
# not enable (ray query only), so the pipeline would fail validation. The
# GLSL route (Slang -> GLSL -> glslang) declares exactly RayQueryKHR +
# SPV_KHR_ray_query (SPIR-V 1.4). Usage:
#   slangc k.slang -I ${SABERCAT_SHADER_INCLUDE_DIR} -target spirv
#          ${SABERCAT_RAY_QUERY_SLANGC_FLAGS} -fvk-use-entrypoint-name ...
set(SABERCAT_RAY_QUERY_SLANGC_FLAGS -emit-spirv-via-glsl)
set(SABERCAT_RAY_QUERY_SLANGC_FLAGS ${SABERCAT_RAY_QUERY_SLANGC_FLAGS} PARENT_SCOPE)
set(SABERCAT_SHADER_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)
set(SABERCAT_SHADER_HEADER_FILES ${SABERCAT_SHADER_HEADERS} PARENT_SCOPE)

set(SABERCAT_SHADER_SPV_FILES)
foreach(shader ${SABERCAT_SHADER_SOURCES})
    get_filename_component(shaderName ${shader} NAME_WE)
    set(shaderSrc ${CMAKE_CURRENT_SOURCE_DIR}/${shader})
    set(shaderSpv ${CMAKE_CURRENT_BINARY_DIR}/${shaderName}.comp.spv)

    add_custom_command(
        OUTPUT ${shaderSpv}
        COMMAND ${SLANGC} ${shaderSrc} -target spirv -fvk-use-entrypoint-name -stage compute -entry main -o ${shaderSpv}
        DEPENDS ${shaderSrc} ${SABERCAT_SHADER_HEADERS}
        COMMENT "Compiling ${shader} (Slang -> SPIR-V)"
        VERBATIM
    )
    list(APPEND SABERCAT_SHADER_SPV_FILES ${shaderSpv})
endforeach()

# Kernels that TRACE rays: same, with the ray-query flags above.
set(SABERCAT_RAY_QUERY_SHADER_SOURCES
    shadow_rt.slang
    # baked visibility and teacher samples
    bake_visibility.slang
    teacher.slang
)
foreach(shader ${SABERCAT_RAY_QUERY_SHADER_SOURCES})
    get_filename_component(shaderName ${shader} NAME_WE)
    set(shaderSrc ${CMAKE_CURRENT_SOURCE_DIR}/${shader})
    set(shaderSpv ${CMAKE_CURRENT_BINARY_DIR}/${shaderName}.comp.spv)

    add_custom_command(
        OUTPUT ${shaderSpv}
        COMMAND ${SLANGC} ${shaderSrc} -I ${CMAKE_CURRENT_SOURCE_DIR} -target spirv
                ${SABERCAT_RAY_QUERY_SLANGC_FLAGS} -fvk-use-entrypoint-name -stage compute
                -entry main -o ${shaderSpv}
        DEPENDS ${shaderSrc} ${SABERCAT_SHADER_HEADERS}
        COMMENT "Compiling ${shader} (Slang -> SPIR-V, ray query)"
        VERBATIM
    )
    list(APPEND SABERCAT_SHADER_SPV_FILES ${shaderSpv})
endforeach()

# Sort-study variants: one .slang compiled again with preprocessor defines, so a
# variant needs no copy of the source. Usage:
#   sabercat_add_shader_variant(<name> <source.slang> [RAYQUERY] <DEFINE=VALUE> ...)
# Writes ${CMAKE_CURRENT_BINARY_DIR}/<name>.comp.spv, the same file name shape
# as the kernels above, and adds it to SABERCAT_SHADER_SPV_FILES. RAYQUERY adds
# the ray-query flags (SABERCAT_RAY_QUERY_SLANGC_FLAGS); without it the command
# line is the one this macro always produced. This is a macro rather than a
# function because that list append must reach the caller's scope. The window
# rasterizer and the stochastic rasterizer variants are both declared below.
macro(sabercat_add_shader_variant variantName variantSource)
    set(variantDefines)
    set(variantRayQuery OFF)
    foreach(variantDefine ${ARGN})
        if(variantDefine STREQUAL "RAYQUERY")
            set(variantRayQuery ON)
        else()
            list(APPEND variantDefines -D${variantDefine})
        endif()
    endforeach()
    set(variantRayQueryFlags)
    if(variantRayQuery)
        set(variantRayQueryFlags ${SABERCAT_RAY_QUERY_SLANGC_FLAGS})
    endif()
    set(variantSrc ${CMAKE_CURRENT_SOURCE_DIR}/${variantSource})
    set(variantSpv ${CMAKE_CURRENT_BINARY_DIR}/${variantName}.comp.spv)

    add_custom_command(
        OUTPUT ${variantSpv}
        COMMAND ${SLANGC} ${variantSrc} -target spirv -fvk-use-entrypoint-name -stage compute
                -entry main -I ${CMAKE_CURRENT_SOURCE_DIR} ${variantDefines} ${variantRayQueryFlags}
                -o ${variantSpv}
        DEPENDS ${variantSrc} ${SABERCAT_SHADER_HEADERS}
        COMMENT "Compiling ${variantSource} as ${variantName} (Slang -> SPIR-V, variant)"
        VERBATIM
    )
    list(APPEND SABERCAT_SHADER_SPV_FILES ${variantSpv})
endmacro()

# Graphics kernel: one .slang with a vsMain and an fsMain, built as
# ${CMAKE_CURRENT_BINARY_DIR}/<name>.vert.spv and <name>.frag.spv, both added
# to SABERCAT_SHADER_SPV_FILES. Usage:
#   sabercat_add_graphics_shader(<name> <source.slang>)
# A macro for the same reason as sabercat_add_shader_variant.
macro(sabercat_add_graphics_shader graphicsName graphicsSource)
    set(graphicsSrc ${CMAKE_CURRENT_SOURCE_DIR}/${graphicsSource})
    set(graphicsVertSpv ${CMAKE_CURRENT_BINARY_DIR}/${graphicsName}.vert.spv)
    set(graphicsFragSpv ${CMAKE_CURRENT_BINARY_DIR}/${graphicsName}.frag.spv)

    add_custom_command(
        OUTPUT ${graphicsVertSpv}
        COMMAND ${SLANGC} ${graphicsSrc} -target spirv -fvk-use-entrypoint-name -stage vertex
                -entry vsMain -I ${CMAKE_CURRENT_SOURCE_DIR} -o ${graphicsVertSpv}
        DEPENDS ${graphicsSrc} ${SABERCAT_SHADER_HEADERS}
        COMMENT "Compiling ${graphicsSource} vsMain as ${graphicsName}.vert.spv (Slang -> SPIR-V)"
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${graphicsFragSpv}
        COMMAND ${SLANGC} ${graphicsSrc} -target spirv -fvk-use-entrypoint-name -stage fragment
                -entry fsMain -I ${CMAKE_CURRENT_SOURCE_DIR} -o ${graphicsFragSpv}
        DEPENDS ${graphicsSrc} ${SABERCAT_SHADER_HEADERS}
        COMMENT "Compiling ${graphicsSource} fsMain as ${graphicsName}.frag.spv (Slang -> SPIR-V)"
        VERBATIM
    )
    list(APPEND SABERCAT_SHADER_SPV_FILES ${graphicsVertSpv} ${graphicsFragSpv})
endmacro()

# Window-resort rasterizer, one variant per window size K (the per-pixel window of
# the WindowRayDepth model; K = 8 is Hybrid, 16 and 32 are PixelWindow).
sabercat_add_shader_variant(tile_rasterize_window_k8 tile_rasterize_window.slang SABERCAT_SORT_WINDOW=8)
sabercat_add_shader_variant(tile_rasterize_window_k16 tile_rasterize_window.slang SABERCAT_SORT_WINDOW=16)
sabercat_add_shader_variant(tile_rasterize_window_k32 tile_rasterize_window.slang SABERCAT_SORT_WINDOW=32)

# Stochastic-transparency rasterizer, one variant per samples-per-pixel count S
# (the Stochastic mode's ST4 and ST8).
sabercat_add_shader_variant(tile_rasterize_stochastic_s4 tile_rasterize_stochastic.slang SABERCAT_ST_SAMPLES=4)
sabercat_add_shader_variant(tile_rasterize_stochastic_s8 tile_rasterize_stochastic.slang SABERCAT_ST_SAMPLES=8)

# Window and stochastic rasterizers with a triangle layer (plan 3.1.2, 3.1.3, 3.2). The same
# sources with the opaque stop added; the legacy variants above are unchanged.
sabercat_add_shader_variant(tile_rasterize_window_mesh_k8 tile_rasterize_window_mesh.slang SABERCAT_SORT_WINDOW=8)
sabercat_add_shader_variant(tile_rasterize_window_mesh_k16 tile_rasterize_window_mesh.slang SABERCAT_SORT_WINDOW=16)
sabercat_add_shader_variant(tile_rasterize_window_mesh_k32 tile_rasterize_window_mesh.slang SABERCAT_SORT_WINDOW=32)
sabercat_add_shader_variant(tile_rasterize_stochastic_mesh_s4 tile_rasterize_stochastic_mesh.slang SABERCAT_ST_SAMPLES=4)
sabercat_add_shader_variant(tile_rasterize_stochastic_mesh_s8 tile_rasterize_stochastic_mesh.slang SABERCAT_ST_SAMPLES=8)

# Triangle (mesh) passes. The resolve is one kernel for every sample count (the MSAA
# depth is resolved by the opaque pass), and the opaque pass is a vertex and fragment pair.
sabercat_add_shader_variant(mesh_resolve mesh_resolve.slang)
sabercat_add_graphics_shader(mesh_opaque mesh_opaque.slang)
sabercat_add_graphics_shader(mesh_transparent mesh_transparent.slang)
# WeightedOIT (plan 3.11.2): the accumulation pass, with its own attachments and zNear.
sabercat_add_graphics_shader(mesh_transparent_oit mesh_transparent_oit.slang)
# Lit triangle layer (plan 3.3): the opaque G-buffer attachments and the lit transparent records
sabercat_add_graphics_shader(mesh_opaque_lit mesh_opaque_lit.slang)
sabercat_add_graphics_shader(mesh_transparent_lit mesh_transparent_lit.slang)

# Lit triangle shadows (plan 3.3, 8.9 P7). shadow_rt_mesh traces through the scene TLAS (ray query,
# GLSL route, A9). The _tex variant samples the base texture for the triangle alpha through a
# descriptor array. mesh_depth is the light-view depth pass of the triangles that cast PCSS shadows.
sabercat_add_shader_variant(shadow_rt_mesh shadow_rt_mesh.slang RAYQUERY)
sabercat_add_shader_variant(shadow_rt_mesh_tex shadow_rt_mesh.slang RAYQUERY MESH_SHADOW_TEXTURED=1)
sabercat_add_graphics_shader(mesh_depth mesh_depth.slang)

# Adaptive (VRS) mesh passes (plan 6, 8.10 P8): the depth and coverage prepass, and the shading-rate
# image build (compute, one thread per rate texel).
sabercat_add_graphics_shader(mesh_prepass mesh_prepass.slang)
sabercat_add_shader_variant(shading_rate_build shading_rate_build.slang)
sabercat_add_shader_variant(shading_rate_build_oit shading_rate_build_oit.slang)

add_custom_target(sabercat_shaders DEPENDS ${SABERCAT_SHADER_SPV_FILES})

# Consumers (examples/forward_test, apps/viewer) add_dependencies() on
# sabercat_shaders and read SABERCAT_SHADER_DIR for the runtime SPIR-V path.
set(SABERCAT_SHADER_DIR ${CMAKE_CURRENT_BINARY_DIR} PARENT_SCOPE)

# Installed for find_package(Sabercat) consumers, who get the path as
# SABERCAT_SHADER_DIR from SabercatConfig.cmake. SPIR-V is configuration-
# independent, so one copy serves Debug and Release.
install(FILES ${SABERCAT_SHADER_SPV_FILES} DESTINATION ${CMAKE_INSTALL_DATADIR}/sabercat/shaders)
