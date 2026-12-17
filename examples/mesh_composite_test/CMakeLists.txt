# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of the splat stop with a triangle layer: mesh_composite_test checks the Tier 1
# composite (GPU lists against cpu::compositeTileLists) and the Tier 2 end-to-end render
# (cpu::cpuRenderWithMeshes) for the Default, Stable and TileRayDepth sort modes, with the
# depth layouts, and runs the Release-only performance report (main.cpp).
# Registered with the gpu label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_composite_test main.cpp)
add_dependencies(sabercat_mesh_composite_test sabercat_shaders)
# The CPU compositor links the sort study's stable key model (examples/sort_study).
target_link_libraries(sabercat_mesh_composite_test PRIVATE sabercat sabercat_sort_study_core)

target_compile_definitions(sabercat_mesh_composite_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/mesh_render_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_composite_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_composite_test>)
endif()
