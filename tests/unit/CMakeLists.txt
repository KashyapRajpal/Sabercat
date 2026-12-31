# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Unit tests (CPU-only, label `cpu`). See README.md in this directory.

# Intercepts command-buffer allocation/free to check bounded ownership without
# a Vulkan device. Keep this independent of the optional application targets.
add_executable(sabercat_command_buffer_test test_command_buffer.cpp)
target_link_libraries(sabercat_command_buffer_test PRIVATE sabercat)
if(TARGET zlib)
    add_custom_command(TARGET sabercat_command_buffer_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_command_buffer_test>)
endif()
add_test(NAME command_buffer_test COMMAND $<TARGET_FILE:sabercat_command_buffer_test>)
set_tests_properties(command_buffer_test PROPERTIES LABELS cpu TIMEOUT 60)

# Host mesh readers (OBJ and MTL, glTF triangles, asset paths, probing) on fixtures
# generated in a scratch folder. CPU only: it creates no Vulkan device.
add_executable(sabercat_mesh_io_test mesh_io_test.cpp)
target_link_libraries(sabercat_mesh_io_test PRIVATE sabercat)
target_include_directories(sabercat_mesh_io_test PRIVATE ${PROJECT_SOURCE_DIR}/src/renderer)
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_io_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_io_test>)
endif()
add_test(NAME mesh_io_test COMMAND $<TARGET_FILE:sabercat_mesh_io_test>)
set_tests_properties(mesh_io_test PROPERTIES LABELS cpu TIMEOUT 300)

# C ABI layout guard. Compiled as C against the public header only: every
# struct size and field offset in include/sabercat/c_api.h is checked at
# compile time. Nothing is linked; the test just runs the asserts.
add_executable(sabercat_c_abi_layout_test c_abi_layout_test.c)
set_target_properties(sabercat_c_abi_layout_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_include_directories(sabercat_c_abi_layout_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME c_abi_layout_test COMMAND $<TARGET_FILE:sabercat_c_abi_layout_test>)
set_tests_properties(c_abi_layout_test PROPERTIES LABELS cpu TIMEOUT 60)

# SPIR-V manifest: the SHA-256 of every shipped .comp.spv kernel must match
# tests/spirv/manifest-sdk-<ver>.txt (checked by tests/spirv/check_spirv_manifest.cmake).
# It is a CMake script, so it needs no GPU. It is registered before the optional
# sabercat_compare block so that it runs even when no application is built.
# SABERCAT_SPIRV_MANIFEST_SDK names the SDK when SLANGC's path does not (CI passes
# 1.4.309.0). SABERCAT_SPIRV_MANIFEST_REQUIRED turns a skip into a failure (CI sets it).
# Both defaults keep the local behavior: detect the SDK, skip when no manifest applies.
# SABERCAT_SPIRV_MANIFEST_PLATFORM picks the overlay (tests/spirv/manifest-sdk-<ver>.<platform>.txt)
# that applies on top of the base manifest. Empty means the platform from CMAKE_SYSTEM_NAME.
set(SABERCAT_SPIRV_MANIFEST_SDK "" CACHE STRING
    "SDK version for spirv_manifest_test when SLANGC's path does not name it, e.g. 1.4.309.0")
option(SABERCAT_SPIRV_MANIFEST_REQUIRED
    "spirv_manifest_test fails, rather than skips, when no SPIR-V manifest applies" OFF)
set(SABERCAT_SPIRV_MANIFEST_PLATFORM "" CACHE STRING
    "Platform key for the SPIR-V manifest overlay: windows, linux or macos. Empty = from CMAKE_SYSTEM_NAME")
if(SABERCAT_SPIRV_MANIFEST_PLATFORM STREQUAL "")
    if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        set(spirvManifestPlatform windows)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(spirvManifestPlatform linux)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set(spirvManifestPlatform macos)
    else()
        string(TOLOWER "${CMAKE_SYSTEM_NAME}" spirvManifestPlatform)
    endif()
else()
    set(spirvManifestPlatform "${SABERCAT_SPIRV_MANIFEST_PLATFORM}")
endif()
add_test(NAME spirv_manifest_test COMMAND ${CMAKE_COMMAND}
        -DSABERCAT_SHADER_DIR=${SABERCAT_SHADER_DIR}
        -DMANIFEST_DIR=${PROJECT_SOURCE_DIR}/tests/spirv
        -DSLANGC=${SLANGC}
        -DSDK_VERSION=${SABERCAT_SPIRV_MANIFEST_SDK}
        -DREQUIRE_MANIFEST=${SABERCAT_SPIRV_MANIFEST_REQUIRED}
        -DPLATFORM=${spirvManifestPlatform}
        -P ${PROJECT_SOURCE_DIR}/tests/spirv/check_spirv_manifest.cmake)
set_tests_properties(spirv_manifest_test PROPERTIES LABELS cpu TIMEOUT 60
    SKIP_REGULAR_EXPRESSION "\\[SKIP\\]")

# Golden-output test for the image comparison CLI. It runs sabercat_compare on
# fixed fixtures and compares stdout, stderr, the exit code and any PNG it writes
# byte-for-byte with files captured from a known-good build (see
# tests/compare_golden/run_golden.cmake). It also compares the decoded pixels of every
# PNG, with sabercat_compare_png_pixels, and prints that result for each PNG. A full
# build (the ALL target) builds the pixel tool, so the test needs a full build.
if(TARGET sabercat_compare)
    include(FetchContent)
    # apps/compare fetches FLIP, but FetchContent sets <name>_SOURCE_DIR only in
    # the directory that made the call. The global property works from here.
    FetchContent_GetProperties(flip SOURCE_DIR flip_source_dir)
    # Decodes two PNGs with the compare loader and compares the pixels exactly.
    add_executable(sabercat_compare_png_pixels ${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/compare_png_pixels.cpp)
    target_link_libraries(sabercat_compare_png_pixels PRIVATE sabercat_compare_core)
    add_test(NAME test_cli_golden COMMAND ${CMAKE_COMMAND}
        -DEXE=$<TARGET_FILE:sabercat_compare>
        -DPIXEL_TOOL=$<TARGET_FILE:sabercat_compare_png_pixels>
        -DFIXTURES=${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/fixtures
        -DFLIP_IMAGES=${flip_source_dir}/images
        -DEXPECTED=${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/expected
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/golden_work
        -DMODE=check
        -P ${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/run_golden.cmake)
    set_tests_properties(test_cli_golden PROPERTIES LABELS cpu TIMEOUT 60)

    # CLI checks for the HDR, report and launch-mode flags: exit codes, the output
    # lines, the files written, and the GUI message (see run_cli_checks.cmake).
    add_test(NAME test_cli_hdr COMMAND ${CMAKE_COMMAND}
        -DEXE=$<TARGET_FILE:sabercat_compare>
        -DFLIP_IMAGES=${flip_source_dir}/images
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_hdr_work
        -P ${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/run_cli_checks.cmake)
    set_tests_properties(test_cli_hdr PROPERTIES LABELS cpu TIMEOUT 600)
    if(SABERCAT_SANITIZE)
        # Single-threaded FLIP (no OpenMP under MSVC AddressSanitizer) on a two-core CI runner.
        set_tests_properties(test_cli_hdr PROPERTIES TIMEOUT 1800)
    endif()
endif()

# Source scan of the read-only Viewer (apps/viewer/*.cpp): no project write path and no editing
# control (see viewer_readonly_scan.cmake). A CMake script with no GPU; it needs only the Viewer
# sources, so it is registered before the early return below.
add_test(NAME viewer_readonly_scan COMMAND ${CMAKE_COMMAND}
        -DVIEWER_DIR=${PROJECT_SOURCE_DIR}/apps/viewer
        -P ${CMAKE_CURRENT_SOURCE_DIR}/viewer_readonly_scan.cmake)
set_tests_properties(viewer_readonly_scan PROPERTIES LABELS cpu TIMEOUT 60)

#
# One executable covers the GPU-free parts of the apps: the orbit camera, the
# Studio's document model and the app policy. It links their libraries, so it
# exists only when the apps are built.
if(NOT TARGET sabercat_studio_core)
    message(STATUS "tests/unit: the apps are not built (SABERCAT_BUILD_APPS), so no unit tests")
    return()
endif()

add_executable(sabercat_unit_test
    main.cpp
    test_app_policy.cpp
    test_blue_noise.cpp
    test_debug_gate.cpp
    test_edit_history.cpp
    test_edit_math.cpp
    test_file_association.cpp
    test_file_dialog.cpp
    test_gizmo.cpp
    test_gizmo_targets.cpp
    test_known_vulkan_messages.cpp
    test_mesh_placement.cpp
    test_orbit_camera.cpp
    test_queue_selection.cpp
    test_shader_load.cpp
    test_studio_state.cpp
    test_surface_format.cpp
    test_system_info.cpp
    test_transform_fields.cpp
)
# The image comparison tool is optional with the apps; its test is added only
# when that library is built.
if(TARGET sabercat_compare_core)
    target_sources(sabercat_unit_test PRIVATE test_image_compare.cpp test_compare_launch_mode.cpp test_compare_loaders.cpp
        test_compare_timeline.cpp test_compare_project.cpp test_compare_layout.cpp)
    # The loader test writes EXR fixtures with tinyexr's own save API, so it needs the
    # header (the implementation is in sabercat_compare_core). Populated by apps/compare.
    include(FetchContent)
    FetchContent_GetProperties(tinyexr SOURCE_DIR tinyexr_source_dir)
    target_include_directories(sabercat_unit_test PRIVATE ${tinyexr_source_dir})
    # The cheap FLIP HDR checks are here; the full-resolution reference checks are in
    # compare_flip_reference, below.
    target_sources(sabercat_unit_test PRIVATE test_compare_flip_hdr.cpp test_compare_report.cpp)
    # The WebP loader check reads its committed fixture (tests/compare_golden/fixtures/webp).
    target_compile_definitions(sabercat_unit_test PRIVATE
        SABERCAT_COMPARE_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../compare_golden/fixtures")
endif()
# The sort study's CPU reference and metrics (examples/sort_study). Added only when
# that library is built; the tests need no GPU.
if(TARGET sabercat_sort_study_core)
    target_sources(sabercat_unit_test PRIVATE test_sort_reference.cpp test_sort_metrics.cpp test_sort_stable_model.cpp
        test_sort_stochastic.cpp)
    target_link_libraries(sabercat_unit_test PRIVATE sabercat_sort_study_core)
    target_compile_definitions(sabercat_unit_test PRIVATE SABERCAT_HAVE_SORT_STUDY)
endif()
# surface_format.h is internal to the renderer; it needs only the Vulkan headers.
target_include_directories(sabercat_unit_test PRIVATE ${PROJECT_SOURCE_DIR}/src/renderer)
# sabercat_app_common holds file_dialog.cpp, whose pure helpers are tested here.
# Linking it pulls in the window and ImGui libraries but creates no window.
target_link_libraries(sabercat_unit_test PRIVATE
    sabercat_studio_core
    sabercat_app_core
    sabercat_app_common
    nlohmann_json::nlohmann_json
)
if(TARGET sabercat_compare_core)
    target_link_libraries(sabercat_unit_test PRIVATE sabercat_compare_core)
    target_compile_definitions(sabercat_unit_test PRIVATE SABERCAT_HAVE_COMPARE)
endif()

# The full-resolution FLIP reference checks (compare_flip_reference.cpp) read FLIP's sample
# images from the FLIP source tree (not copied into the repo) and take about two minutes in
# Debug, so they have their own executable and CTest entry. A missing folder fails them.
if(TARGET sabercat_compare_core)
    include(FetchContent)
    FetchContent_GetProperties(flip SOURCE_DIR flip_source_dir)
    add_executable(sabercat_compare_flip_reference compare_flip_reference.cpp)
    target_link_libraries(sabercat_compare_flip_reference PRIVATE sabercat_compare_core)
    target_compile_definitions(sabercat_compare_flip_reference PRIVATE
        SABERCAT_FLIP_IMAGES_DIR="${flip_source_dir}/images")
    # omp.h is used by the thread-count check in compare_flip_reference.cpp.
    if(MSVC AND NOT SABERCAT_SANITIZE)
        set_source_files_properties(compare_flip_reference.cpp PROPERTIES COMPILE_OPTIONS "/openmp")
    elseif(MSVC)
        # MSVC AddressSanitizer does not support OpenMP; the thread comparison is skipped.
        target_compile_definitions(sabercat_compare_flip_reference PRIVATE SABERCAT_NO_OPENMP_UNDER_SANITIZER=1)
    endif()
    if(TARGET zlib)
        add_custom_command(TARGET sabercat_compare_flip_reference POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_compare_flip_reference>)
    endif()
    add_test(NAME compare_flip_reference COMMAND $<TARGET_FILE:sabercat_compare_flip_reference>)
    set_tests_properties(compare_flip_reference PROPERTIES LABELS cpu TIMEOUT 900)
    if(SABERCAT_SANITIZE)
        set_tests_properties(compare_flip_reference PROPERTIES TIMEOUT 2700)
    endif()
endif()

# The renderer library is static, but its spz dependency is a shared zlib: the
# executable needs zlib.dll beside it to start (see the root CMakeLists.txt).
if(TARGET zlib)
    add_custom_command(TARGET sabercat_unit_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_unit_test>)
endif()

add_test(NAME unit_test COMMAND $<TARGET_FILE:sabercat_unit_test>)
# The full-resolution FLIP checks run in compare_flip_reference, with their own timeout, so
# this suite finishes well within 120 s even in Debug.
set_tests_properties(unit_test PROPERTIES LABELS cpu TIMEOUT 120)
