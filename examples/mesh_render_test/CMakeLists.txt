# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of the triangle mesh path: mesh_render_test renders built-in scenes with
# Renderer::forward() and compares the opaque layer with the CPU reference (main.cpp).
# Registered with the gpu label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_render_test main.cpp)
add_dependencies(sabercat_mesh_render_test sabercat_shaders)
target_link_libraries(sabercat_mesh_render_test PRIVATE sabercat)

target_compile_definitions(sabercat_mesh_render_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/hybrid_bench.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_render_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_render_test>)
endif()
