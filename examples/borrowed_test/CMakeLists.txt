# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Borrowed (application-owned) device: the program creates the Vulkan device and the
# canonical Gaussian buffers itself and Sabercat renders/differentiates them
# in place; plus every borrowed-device/buffer requirement being enforced.
add_executable(sabercat_borrowed_test main.cpp)
add_dependencies(sabercat_borrowed_test sabercat_shaders)
target_link_libraries(sabercat_borrowed_test PRIVATE sabercat)

# The two-queue present check (section 7) opens a hidden window: a GLFW window when GLFW is
# available. It prints [SKIP] instead when no display can be opened.
if(SABERCAT_HAVE_GLFW)
    target_link_libraries(sabercat_borrowed_test PRIVATE glfw)
    target_compile_definitions(sabercat_borrowed_test PRIVATE SABERCAT_BORROWED_TEST_GLFW=1)
endif()

target_compile_definitions(sabercat_borrowed_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)
