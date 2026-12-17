# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Wider test scenes (plan 7, phase P11): runs the caller's own scene suite (SABERCAT_SCENE_SUITE, or
# assets/scene-suite/suite.json) through the Viewer path with the hybrid invariant, timing report and
# baseline hashes (main.cpp). Without a suite it exits 77 and ctest reports the test as skipped.
# Registered with the gpu label, SKIP_RETURN_CODE 77 and TIMEOUT 900 in tests/integration/CMakeLists.txt.

add_executable(sabercat_scene_suite_test main.cpp)
add_dependencies(sabercat_scene_suite_test sabercat_shaders)
# nlohmann is PRIVATE to sabercat, so the test links it to parse suite.json and to write the reports.
target_link_libraries(sabercat_scene_suite_test PRIVATE sabercat nlohmann_json::nlohmann_json)

target_compile_definitions(sabercat_scene_suite_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
    SABERCAT_REPO_ROOT="${PROJECT_SOURCE_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/mesh_render_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_scene_suite_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_scene_suite_test>)
endif()
