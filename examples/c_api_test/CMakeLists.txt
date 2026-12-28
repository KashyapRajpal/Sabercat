# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# C ABI round trip. Compiled as C (main.c) against the sabercat_c
# SHARED library, so it crosses the same binary boundary a ctypes/cffi binding
# would.
add_executable(sabercat_c_api_test main.c)
set_target_properties(sabercat_c_api_test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
add_dependencies(sabercat_c_api_test sabercat_shaders)
# GCC and Clang sanitizer builds: the C++ sanitizer runtime (vptr checks in the shared
# sabercat_c, and the ASan runtime) must be linked by the executable, so link it with
# the C++ driver. It still compiles as C99.
if(SABERCAT_SANITIZE AND NOT MSVC)
    set_target_properties(sabercat_c_api_test PROPERTIES LINKER_LANGUAGE CXX)
endif()
target_link_libraries(sabercat_c_api_test PRIVATE sabercat_c)
# main.c calls sqrtf. Windows has it in the C runtime; on Linux it is in libm, which
# a C-only link does not pull in (the C++ tests get it through libstdc++).
if(UNIX)
    target_link_libraries(sabercat_c_api_test PRIVATE m)
endif()

target_compile_definitions(sabercat_c_api_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
    SABERCAT_TEST_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
)

# The DLL must sit beside the executable (Windows has no rpath).
add_custom_command(TARGET sabercat_c_api_test POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:sabercat_c> $<TARGET_FILE_DIR:sabercat_c_api_test>
)
