# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# Source scan of the read-only Viewer (docs/viewer.md, Projects). It fails when a Viewer
# source names a project write path or an editing control. Run as a CMake script:
#   cmake -DVIEWER_DIR=<apps/viewer> -P viewer_readonly_scan.cmake
# The match is case-insensitive. Each hit is printed with its file and the word.

if(NOT VIEWER_DIR)
    message(FATAL_ERROR "viewer_readonly_scan: pass -DVIEWER_DIR=<apps/viewer>")
endif()

file(GLOB viewer_sources "${VIEWER_DIR}/*.cpp")
list(LENGTH viewer_sources source_count)
if(source_count EQUAL 0)
    message(FATAL_ERROR "viewer_readonly_scan: no .cpp files in ${VIEWER_DIR}")
endif()

# The write path to a project (ProjectIO::save), the mesh edit calls, the edit pass and the
# selection, the gizmo, the removed --meshes option, and the Add buttons. The Viewer may call
# setMeshInstanceVisible (the Meshes checkboxes), which is not in this list.
set(forbidden
    "ProjectIO::save"
    "setMeshInstanceTransform"
    "updateMeshLayerPlacement"
    "editPass"
    "setSelectionHighlight"
    "gizmo"
    "--meshes"
    "Button(\"Add"
)

set(hits 0)
foreach(source IN LISTS viewer_sources)
    file(READ "${source}" text)
    string(TOLOWER "${text}" lower_text)
    foreach(word IN LISTS forbidden)
        string(TOLOWER "${word}" lower_word)
        string(FIND "${lower_text}" "${lower_word}" found)
        if(NOT found EQUAL -1)
            math(EXPR hits "${hits} + 1")
            message(STATUS "viewer_readonly_scan: ${source} names '${word}'")
        endif()
    endforeach()
endforeach()

if(hits GREATER 0)
    message(FATAL_ERROR "viewer_readonly_scan: ${hits} forbidden name(s) in the Viewer sources")
endif()
message(STATUS "viewer_readonly_scan: ${source_count} source file(s), no forbidden name")
