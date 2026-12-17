# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of adaptive variable rate shading for the mesh color pass (plan 6, phase P8; acceptance in
# 8.10 and gate G1). The reference is the same renderer with shading rate Off (main.cpp). Registered
# with the gpu label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_vrs_test main.cpp)
add_dependencies(sabercat_mesh_vrs_test sabercat_shaders)
target_link_libraries(sabercat_mesh_vrs_test PRIVATE sabercat)

target_compile_definitions(sabercat_mesh_vrs_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The library pulls in a shared zlib, and the executable needs zlib.dll beside it to start (see the
# root CMakeLists.txt). Same step as examples/mesh_oit_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_vrs_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_vrs_test>)
endif()
