# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Hybrid sort benchmark: per-stage GPU times of the forward pass for one sort
# mode on one scene, from the stage timings the library already reports. A
# manual benchmark, not a CTest test.
add_executable(sabercat_hybrid_bench main.cpp)
add_dependencies(sabercat_hybrid_bench sabercat_shaders)
target_link_libraries(sabercat_hybrid_bench PRIVATE sabercat)

target_compile_definitions(sabercat_hybrid_bench PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)

# The spz reader pulls in a shared zlib, and the executable needs zlib.dll beside it
# to start (see the root CMakeLists.txt). Same step as tests/unit/CMakeLists.txt.
if(TARGET zlib)
    add_custom_command(TARGET sabercat_hybrid_bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:zlib> $<TARGET_FILE_DIR:sabercat_hybrid_bench>)
endif()
