# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Backward-gradient regression test: hashes every gradient buffer of backward_rasterize and
# backward_project per probe over fixed, seeded fixtures, and compares the hashes with stored
# constants (see main.cpp). --dump and --compare check two shader trees bit for bit.

add_executable(sabercat_backward_regression_test main.cpp)
add_dependencies(sabercat_backward_regression_test sabercat_shaders)
target_link_libraries(sabercat_backward_regression_test PRIVATE sabercat)

target_compile_definitions(sabercat_backward_regression_test PRIVATE
    SHADER_DIR="${SABERCAT_SHADER_DIR}"
)
