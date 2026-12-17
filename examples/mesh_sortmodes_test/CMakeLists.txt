# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# GPU test of the window and stochastic sort modes with a triangle layer (plan 8.8, phase P6).
# Window modes (PixelWindow K16 and K32, Hybrid K8) match cpu::renderMeshWindowModel on the
# GPU-read lists, the Stochastic modes (S4 and S8) match cpu::renderMeshStochasticModel frame by
# frame, and the opaque seeding, the history reset, the WeightedOIT rule and the refusals are
# checked on the GPU. Registered with the gpu label in tests/integration/CMakeLists.txt.

add_executable(sabercat_mesh_sortmodes_test main.cpp)
add_dependencies(sabercat_mesh_sortmodes_test sabercat_shaders)
# The CPU models link the sort study core (cpu_reference.h, and blue_noise.h from the renderer).
target_link_libraries(sabercat_mesh_sortmodes_test PRIVATE sabercat sabercat_sort_study_core)

target_compile_definitions(sabercat_mesh_sortmodes_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The reader and the spz path pull in a shared zlib, and the executable needs zlib.dll
# beside it to start (see the root CMakeLists.txt). Same step as examples/mesh_composite_test.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_mesh_sortmodes_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_mesh_sortmodes_test>)
endif()
