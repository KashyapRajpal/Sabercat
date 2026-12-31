# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Integration tests: the GPU-backed examples/*_test programs, registered with
# CTest. Each one exits 0 on success and prints "[validation]" lines on any
# Vulkan validation-layer error. Hosted CI runners have no GPU: the build job runs
# only the cpu tests, and the sanitizer jobs run these on Mesa lavapipe, a software
# Vulkan 1.4 driver (see .github/workflows/build.yml).
#
# Requires SABERCAT_BUILD_EXAMPLES. A target that is not built is skipped
# silently (guarded by if(TARGET)), so the list below can name optional
# programs. This file is processed after examples/ (see tests/CMakeLists.txt).

set(_sabercat_integration_tests
    backward_test
    backward_regression_test
    borrowed_test
    c_api_test
    cloud_v1_reader_test
    compute_test
    debug_view_test
    depth_gradient_test
    depth_output_test
    device_test
    forward_regression_test
    forward_test
    gaussian_cloud_test
    gaussian_raytrace_test
    gltf_reader_test
    gltf_writer_test
    graphics_smoke_test
    image_view_test
    ksplat_reader_test
    mesh_composite_test
    mesh_glass_test
    mesh_lit_test
    mesh_oit_test
    mesh_render_test
    mesh_shadow_test
    mesh_sortmodes_test
    mesh_vrs_test
    ply_writer_test
    project_test
    relight_test
    renderer_test
    scene_loader_test
    resize_test
    sh_lod_test
    shadow_test
    sog_reader_test
    sort_modes_test
    splat_reader_test
    spz_reader_test
    spz_writer_test
    trainer_example
    visibility_test
    zip_archive_test
    edit_test
)

# A listed program with no target is a configure error when the examples are
# built: a misspelt or removed name must not drop a test silently. Each test is
# given a timeout, so a hang fails instead of stalling the run. The timeout is
# 900 s because the Debug builds (-O0, validation layer) are several times slower
# than Release on the large synthetic scenes.
# A sanitizer build on a software device (the CI sanitizer jobs, on two cores) runs the large
# synthetic scenes several times slower, so the limit is three times as long there.
set(_sabercat_timeout 900)
if(SABERCAT_SANITIZE)
    set(_sabercat_timeout 2700)
endif()
foreach(_sabercat_t IN LISTS _sabercat_integration_tests)
    if(TARGET sabercat_${_sabercat_t})
        # Run from the source root so the relative asset paths resolve.
        add_test(NAME ${_sabercat_t}
            COMMAND $<TARGET_FILE:sabercat_${_sabercat_t}>
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        set_tests_properties(${_sabercat_t} PROPERTIES LABELS gpu TIMEOUT ${_sabercat_timeout}
            FAIL_REGULAR_EXPRESSION "\\[validation\\]")
    elseif(SABERCAT_BUILD_EXAMPLES AND SABERCAT_HAVE_GLFW)
        message(FATAL_ERROR "tests/integration: ${_sabercat_t} is listed, but sabercat_${_sabercat_t} is not a target")
    endif()
endforeach()

# The synchronization-validation runs: the borrowed and renderer checks again, with the Khronos
# validation layer's synchronization validation switched on from the environment. The layer reads
# VK_LAYER_ENABLES when the instance is created, so this covers both the owned and the borrowed
# instance. A SYNC-HAZARD or any [validation] line fails the run. A missing validation layer also
# fails the run: the owned instance would otherwise continue without validation. borrowed_test_syncval
# fails closed on its own: its instance requests VK_LAYER_KHRONOS_validation, so vkCreateInstance fails.
if(TARGET sabercat_borrowed_test)
    add_test(NAME borrowed_test_syncval
        COMMAND $<TARGET_FILE:sabercat_borrowed_test>
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(borrowed_test_syncval PROPERTIES LABELS "gpu;syncval" TIMEOUT ${_sabercat_timeout}
        FAIL_REGULAR_EXPRESSION "\\[validation\\]|SYNC-HAZARD"
        ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
endif()

if(TARGET sabercat_renderer_test)
    add_test(NAME renderer_test_syncval
        COMMAND $<TARGET_FILE:sabercat_renderer_test>
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(renderer_test_syncval PROPERTIES LABELS "gpu;syncval" TIMEOUT ${_sabercat_timeout}
        FAIL_REGULAR_EXPRESSION "\\[validation\\]|SYNC-HAZARD|Validation layer requested but not available"
        ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
endif()

# The trainer example runs in well under 180 s on a Debug build, so a 300 s limit is enough.
if(TARGET sabercat_trainer_example)
    set_tests_properties(trainer_example PROPERTIES TIMEOUT 300)
endif()

# The wider scene suite needs assets the repository does not hold (assets/ is git-ignored), so it
# exits 77 when no suite is supplied, and ctest reports it as skipped (SKIP_RETURN_CODE, a convention
# used only by asset-dependent tests). Its report goes to the build tree, since the working directory
# is the source root.
if(TARGET sabercat_scene_suite_test)
    add_test(NAME scene_suite_test
        COMMAND $<TARGET_FILE:sabercat_scene_suite_test>
                --report ${CMAKE_BINARY_DIR}/tests/scene_suite/report.json
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(scene_suite_test PROPERTIES LABELS gpu TIMEOUT ${_sabercat_timeout} SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "\\[validation\\]")
endif()

# The Studio's headless self-test with no scene files: a synthetic two-layer
# project, its PLY checked against mergeLayers, and export refused with nothing
# visible. Needs the apps; the output directory is per configuration.
if(TARGET sabercat_studio)
    add_test(NAME studio_selftest
        COMMAND $<TARGET_FILE:sabercat_studio> --selftest
                ${CMAKE_BINARY_DIR}/tests/studio_selftest-$<CONFIG>)
    set_tests_properties(studio_selftest PROPERTIES LABELS "gpu;apps" TIMEOUT ${_sabercat_timeout}
        FAIL_REGULAR_EXPRESSION "\\[validation\\]")
endif()

# The compare window's headless self-test: the GPU metric and compositor against the CPU
# reference, the device copies, and the PNG and report exports. Needs the compare app;
# the output directory is per configuration.
if(TARGET sabercat_compare)
    add_test(NAME compare_selftest
        COMMAND $<TARGET_FILE:sabercat_compare> --selftest
                ${CMAKE_BINARY_DIR}/tests/compare_selftest-$<CONFIG>)
    set_tests_properties(compare_selftest PROPERTIES LABELS "gpu;apps" TIMEOUT ${_sabercat_timeout}
        FAIL_REGULAR_EXPRESSION "\\[validation\\]")
endif()

# The Viewer's own diagnostic mode as a smoke test: open a file, render for at least 3 seconds and 3 frames
# with validation on. Exit code 1 (and a failing test) for a start-up load error, no presented frame, or
# any frame exception. --no-log keeps the session log out of CI machines.
if(TARGET sabercat_viewer)
    # A unit quad as an OBJ, written at configure time, for the mesh path of the Viewer smoke test.
    file(WRITE ${CMAKE_BINARY_DIR}/tests/viewer_smoke/quad.obj
        "v -0.5 -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv -0.5 0.5 0\nf 1 2 3\nf 1 3 4\n")

    add_test(NAME viewer_smoke
        COMMAND $<TARGET_FILE:sabercat_viewer> --validation --no-log --diagnostic-seconds 3
                ${PROJECT_SOURCE_DIR}/examples/ksplat_reader_test/fixtures/splat_transform_minimal.splat
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(viewer_smoke PROPERTIES LABELS "gpu;apps" TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "\\[validation\\]")

    add_test(NAME viewer_smoke_mesh
        COMMAND $<TARGET_FILE:sabercat_viewer> --validation --no-log --diagnostic-seconds 3
                ${CMAKE_BINARY_DIR}/tests/viewer_smoke/quad.obj
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(viewer_smoke_mesh PROPERTIES LABELS "gpu;apps" TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "\\[validation\\]")
endif()
