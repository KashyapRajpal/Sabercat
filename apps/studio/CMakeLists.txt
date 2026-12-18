# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Sabercat Studio -- the editing application (docs/studio-design.md). It owns the
# window (GLFW) and the Vulkan device and lends the device to the
# renderer. The imgui target and the shared app code (apps/common) are defined
# one level up.

# The document model (project, layers, app state): plain C++ over the renderer,
# with no window or ImGui, so the CPU unit tests link it too.
add_library(sabercat_studio_core STATIC
    studio_state.cpp
    studio_edit.cpp
    studio_edits.cpp
    edit_history.cpp
    transform_fields.cpp
    gizmo.cpp
    gizmo_targets.cpp
)
target_include_directories(sabercat_studio_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(sabercat_studio_core PUBLIC
    SABERCAT_STUDIO_INSTANCE_EDITING=$<IF:$<BOOL:${SABERCAT_STUDIO_INSTANCE_EDITING}>,1,0>)
target_link_libraries(sabercat_studio_core PUBLIC sabercat_app_core)
target_link_libraries(sabercat_studio_core PRIVATE nlohmann_json::nlohmann_json)

add_executable(sabercat_studio
    gizmo_draw.cpp
    main.cpp
    selftest.cpp
    selftest_mesh.cpp
    studio_ui.cpp
)
# The 1.2 fixture anchor (selftest_mesh.cpp) reads the frozen 1.1.0 fixture and its expected values.
# In a build the fixtures come from the source tree; when installed they come from share/sabercat/fixtures.
target_compile_definitions(sabercat_studio PRIVATE
    SABERCAT_STUDIO_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/examples/project_test/fixtures")
install(FILES ${PROJECT_SOURCE_DIR}/examples/project_test/fixtures/v1_1_0.sabercat
              ${PROJECT_SOURCE_DIR}/examples/project_test/fixtures/v1_1_0.expected.json
        DESTINATION ${CMAKE_INSTALL_DATADIR}/sabercat/fixtures)
add_dependencies(sabercat_studio sabercat_shaders)
sabercat_add_app_resources(sabercat_studio "Sabercat Studio")

# Like the viewer, the app injects its windowing bits; the library stays
# windowing-agnostic. nlohmann/json holds the app-state block of a project.
target_link_libraries(sabercat_studio PRIVATE
    sabercat
    sabercat_app_common
    sabercat_studio_core
    glfw
    imgui
    nlohmann_json::nlohmann_json
)

# bin/<Config>/, beside sabercat_viewer, so Debug and Release share a prefix and
# the Studio finds ../../share/sabercat/shaders at run time.
install(TARGETS sabercat_studio DESTINATION ${CMAKE_INSTALL_BINDIR}/$<CONFIG>)
