# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Graphics-pipeline smoke test: one triangle through GraphicsPipelineDesc and
# dynamic rendering, read back and compared with a CPU coverage mask. The Slang
# source is compiled here, with the same slangc rule as examples/triangle, so the
# shared shader rules in shaders/CMakeLists.txt stay as they were.

find_program(SLANGC
    NAMES slangc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/triangle.slang)
set(VERT_SPV ${CMAKE_CURRENT_BINARY_DIR}/graphics_smoke.vert.spv)
set(FRAG_SPV ${CMAKE_CURRENT_BINARY_DIR}/graphics_smoke.frag.spv)

# -fvk-use-entrypoint-name keeps vsMain and fsMain as the SPIR-V entry names.
add_custom_command(
    OUTPUT ${VERT_SPV}
    COMMAND ${SLANGC} ${SHADER_SRC} -target spirv -fvk-use-entrypoint-name -stage vertex -entry vsMain -o ${VERT_SPV}
    DEPENDS ${SHADER_SRC}
    COMMENT "Compiling graphics smoke vertex shader (Slang -> SPIR-V)"
    VERBATIM
)

add_custom_command(
    OUTPUT ${FRAG_SPV}
    COMMAND ${SLANGC} ${SHADER_SRC} -target spirv -fvk-use-entrypoint-name -stage fragment -entry fsMain -o ${FRAG_SPV}
    DEPENDS ${SHADER_SRC}
    COMMENT "Compiling graphics smoke fragment shader (Slang -> SPIR-V)"
    VERBATIM
)

add_custom_target(sabercat_graphics_smoke_test_shaders DEPENDS ${VERT_SPV} ${FRAG_SPV})

add_executable(sabercat_graphics_smoke_test main.cpp)
add_dependencies(sabercat_graphics_smoke_test sabercat_graphics_smoke_test_shaders)
target_link_libraries(sabercat_graphics_smoke_test PRIVATE sabercat)

target_compile_definitions(sabercat_graphics_smoke_test PRIVATE
    SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

# The texture upload and sampler cache are internal to the renderer, as the unit
# tests' surface_format.h is, so the test includes them from src/renderer.
target_include_directories(sabercat_graphics_smoke_test PRIVATE ${PROJECT_SOURCE_DIR}/src/renderer)
