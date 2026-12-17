# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of opt-in weighted blended OIT (plan 3.11, phase P5b): the layer, segment and composite
# checks against the independent CPU reference (examples/common/cpu_oit_reference.h), the plan 3.11.9
# edge cases, and the Release-only error report of plan 8.7b (main.cpp). Registered with the gpu
# label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_oit_test main.cpp)
add_dependencies(sabercat_mesh_oit_test sabercat_shaders)
# The CPU compositor links the sort study's stable key model (examples/sort_study).
target_link_libraries(sabercat_mesh_oit_test PRIVATE sabercat sabercat_sort_study_core)

target_compile_definitions(sabercat_mesh_oit_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/mesh_glass_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_oit_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_oit_test>)
endif()
