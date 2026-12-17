# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of the triangle shadows (plan 8.9, phase P7): shadow_rt_mesh against the brute-force CPU
# visibility (examples/common/cpu_ray_mesh.h) on layers A and B, PCSS, BakedSH, External, the
# TLAS and frame-cache behavior, progressive accumulation, and the Release timings (main.cpp).
# Registered with the gpu label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_shadow_test main.cpp)
add_dependencies(sabercat_mesh_shadow_test sabercat_shaders)
target_link_libraries(sabercat_mesh_shadow_test PRIVATE sabercat)

target_compile_definitions(sabercat_mesh_shadow_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/mesh_composite_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_shadow_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_shadow_test>)
endif()
