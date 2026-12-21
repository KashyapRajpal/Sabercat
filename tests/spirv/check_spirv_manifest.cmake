# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# SPIR-V manifest check (CTest: spirv_manifest_test, label cpu).
#
# Freezes the SHA-256 of every shipped .comp.spv kernel for one Vulkan SDK, so
# later 1.2 work can prove the 1.1.0 kernels are byte-identical. A kernel that
# changes, disappears, or appears without being listed fails the check.
#
# Per platform: manifest-sdk-<ver>.txt is the base, the Windows hashes. Linux
# shares it, since CI shows the Linux kernels are byte-identical to the Windows
# ones. A platform whose compiler output differs has an overlay,
# manifest-sdk-<ver>.<platform>.txt, that lists only the kernels whose hash differs
# on that platform. An overlay hash replaces the base hash (or the new-in-1.2.txt
# hash) of that kernel. Every other kernel is checked against the base. A platform
# with no overlay is checked against the base alone. See docs/building.md.
#
# Run as:
#   cmake -DSABERCAT_SHADER_DIR=<dir holding the *.spv files>
#         -DMANIFEST_DIR=<tests/spirv>
#         -DSLANGC=<path to slangc> -DPLATFORM=<platform> -P check_spirv_manifest.cmake
# Add -DRECORD=1 to rewrite manifest-sdk-<ver>.txt from the shader dir instead.
# Add -DRECORD_OVERLAY=1 (with -DPLATFORM) to write manifest-sdk-<ver>.<platform>.txt
# instead. RECORD_OVERLAY takes precedence over RECORD, and the base is never
# written in that mode.
#
# Inputs:
#   SABERCAT_SHADER_DIR  directory that holds the compiled *.spv (not recursive)
#   MANIFEST_DIR         this folder: manifest-sdk-<ver>.txt and new-in-1.2.txt
#   SLANGC               slangc path. The SDK version comes from its
#                        VulkanSDK/<ver>/ folder; slangc -v is the fallback.
#   RECORD               1 = write the base manifest and exit 0
#   RECORD_OVERLAY       1 = write the overlay for PLATFORM and exit 0. It lists only
#                        the kernels whose hash differs from the base (or new-in)
#                        hash. With no difference, no file is written.
#   PLATFORM             platform key: lowercase letters, digits or _, such as
#                        windows, linux or macos. It names the overlay file. Empty
#                        means no overlay. The unit test passes it (see
#                        tests/unit/CMakeLists.txt). RECORD_OVERLAY requires it.
#   SDK_VERSION          optional SDK version, for example 1.4.309.0. It overrides the
#                        detection from SLANGC (CI passes it, since its SLANGC path
#                        does not name the SDK, E40)
#   REQUIRE_MANIFEST     1 = an unknown SDK or a missing manifest fails the check
#                        instead of skipping it
#
# Manifest lines: "<sha256>  <name>", two spaces, sorted by name. A trailing
# "  optional" lets a file be missing (the compare-app kernels exist only when
# sabercat_compare is built). Lines starting with # and blank lines are skipped.
# Overlay lines use the same format. An overlay name must be in the base manifest or
# in new-in-1.2.txt, and its "optional" marker must match that entry (a kernel new in
# 1.2 is never optional).
#
# new-in-1.2.txt lines: "<name>  <sha256>  <reason>", or "<name>  <reason>" with no hash.
# The hash is optional. With one, the kernel's SHA-256 must match it; without one, the
# kernel only has to exist. The hash is the file(SHA256) value, as the manifest holds.

if(NOT DEFINED SABERCAT_SHADER_DIR OR SABERCAT_SHADER_DIR STREQUAL "")
    message(FATAL_ERROR "SABERCAT_SHADER_DIR is not set")
endif()
if(NOT DEFINED MANIFEST_DIR OR MANIFEST_DIR STREQUAL "")
    message(FATAL_ERROR "MANIFEST_DIR is not set")
endif()
if(NOT DEFINED RECORD)
    set(RECORD 0)
endif()
if(NOT DEFINED RECORD_OVERLAY)
    set(RECORD_OVERLAY 0)
endif()
if(NOT DEFINED REQUIRE_MANIFEST)
    set(REQUIRE_MANIFEST 0)
endif()
if(NOT DEFINED PLATFORM)
    set(PLATFORM "")
endif()

set(platformKey "")
if(NOT PLATFORM STREQUAL "")
    if(NOT PLATFORM MATCHES "^[a-z0-9_]+$")
        message(FATAL_ERROR "PLATFORM '${PLATFORM}' must be lowercase letters, digits or _, such as macos")
    endif()
    set(platformKey "${PLATFORM}")
endif()
if(RECORD_OVERLAY AND platformKey STREQUAL "")
    message(FATAL_ERROR "RECORD_OVERLAY needs PLATFORM, such as -DPLATFORM=macos")
endif()

# Compare-app kernels (apps/compare/shaders/CMakeLists.txt). Only RECORD uses
# this list, to write the optional marker. Keep it in sync with that file.
set(OPTIONAL_SHADER_NAMES
    compare_composite.comp.spv
    compare_nv12.comp.spv
    compare_reduce.comp.spv
    flip_feature_h.comp.spv
    flip_feature_v_final.comp.spv
    flip_hdr_accumulate.comp.spv
    flip_prepare.comp.spv
    flip_prepare_hdr.comp.spv
    flip_spatial_h.comp.spv
    flip_spatial_v_color.comp.spv
)

# Reads "<sha256>  <name>[  optional]" lines (a base manifest or an overlay). Returns
# parallel lists of names and lowercase hashes, the names marked optional, and the
# malformed lines. Comments and blank lines are skipped. The caller reads the file.
function(sabercat_read_hash_lines path label namesVar hashesVar optionalVar problemsVar)
    file(READ "${path}" text)
    string(REPLACE "\r" "" text "${text}")
    string(REPLACE "\n" ";" lines "${text}")
    set(names)
    set(hashes)
    set(optionalNames)
    set(problems)
    set(lineNo 0)
    foreach(line IN LISTS lines)
        math(EXPR lineNo "${lineNo} + 1")
        string(STRIP "${line}" line)
        if(line STREQUAL "" OR line MATCHES "^#")
            continue()
        endif()
        if(NOT line MATCHES "^([0-9a-fA-F]+)  ([^ ]+)(  optional)?$")
            list(APPEND problems "malformed ${label} line ${lineNo}: ${line}")
            continue()
        endif()
        set(hash "${CMAKE_MATCH_1}")
        set(name "${CMAKE_MATCH_2}")
        if(NOT "${CMAKE_MATCH_3}" STREQUAL "")
            list(APPEND optionalNames "${name}")
        endif()
        string(TOLOWER "${hash}" hash)
        list(APPEND names "${name}")
        list(APPEND hashes "${hash}")
    endforeach()
    set(${namesVar} "${names}" PARENT_SCOPE)
    set(${hashesVar} "${hashes}" PARENT_SCOPE)
    set(${optionalVar} "${optionalNames}" PARENT_SCOPE)
    set(${problemsVar} "${problems}" PARENT_SCOPE)
endfunction()

# Reads new-in-1.2.txt (a missing file gives empty lists). Returns parallel lists of
# names and hashes. A kernel without a recorded hash has "NONE" in the hash list.
function(sabercat_read_new_in path namesVar hashesVar)
    set(names)
    set(hashes)
    if(EXISTS "${path}")
        file(READ "${path}" text)
        string(REPLACE "\r" "" text "${text}")
        string(REPLACE "\n" ";" lines "${text}")
        foreach(line IN LISTS lines)
            string(STRIP "${line}" line)
            if(line STREQUAL "" OR line MATCHES "^#")
                continue()
            endif()
            string(REGEX MATCH "^[^ ]+" entryName "${line}")
            # The second field is a hash only when it is 64 hex digits; otherwise it is the reason.
            set(entryHash NONE)
            if(line MATCHES "^[^ ]+  ([0-9a-fA-F]+)(  .*)?$")
                string(LENGTH "${CMAKE_MATCH_1}" candidateLength)
                if(candidateLength EQUAL 64)
                    string(TOLOWER "${CMAKE_MATCH_1}" entryHash)
                endif()
            endif()
            list(APPEND names "${entryName}")
            list(APPEND hashes "${entryHash}")
        endforeach()
    endif()
    set(${namesVar} "${names}" PARENT_SCOPE)
    set(${hashesVar} "${hashes}" PARENT_SCOPE)
endfunction()

# SDK version: SDK_VERSION when given; else VulkanSDK/<ver>/ in the slangc path, else
# the first version-like token in slangc -v. The fallback is a compiler version, so it
# normally finds no manifest and the test skips.
set(sdkVersion "")
if(DEFINED SDK_VERSION AND NOT SDK_VERSION STREQUAL "")
    if(NOT SDK_VERSION MATCHES "^[0-9]+(\\.[0-9]+)+$")
        message(FATAL_ERROR "SDK_VERSION '${SDK_VERSION}' is not a version such as 1.4.309.0")
    endif()
    set(sdkVersion "${SDK_VERSION}")
elseif(DEFINED SLANGC AND NOT SLANGC STREQUAL "")
    execute_process(
        COMMAND "${SLANGC}" -v
        OUTPUT_VARIABLE slangcOut
        ERROR_VARIABLE slangcErr
        RESULT_VARIABLE slangcRes
    )
    if(SLANGC MATCHES "VulkanSDK[/\\\\]([0-9]+(\\.[0-9]+)+)[/\\\\]")
        set(sdkVersion "${CMAKE_MATCH_1}")
    endif()
    if(sdkVersion STREQUAL "")
        set(slangcText "${slangcOut}${slangcErr}")
        string(REGEX MATCH "[0-9]+(\\.[0-9]+)+" sdkVersion "${slangcText}")
    endif()
endif()

if(sdkVersion STREQUAL "")
    if(RECORD OR RECORD_OVERLAY)
        message(FATAL_ERROR "cannot determine the SDK version from SLANGC=${SLANGC}")
    endif()
    if(REQUIRE_MANIFEST)
        message(FATAL_ERROR "no SPIR-V manifest: cannot determine the SDK version (SLANGC=${SLANGC}); pass -DSDK_VERSION=<ver>")
    endif()
    message(STATUS "[SKIP] no SPIR-V manifest for SDK <unknown>")
    return()
endif()

set(manifestFile "${MANIFEST_DIR}/manifest-sdk-${sdkVersion}.txt")
set(newFile "${MANIFEST_DIR}/new-in-1.2.txt")
set(overlayFile "")
if(NOT platformKey STREQUAL "")
    set(overlayFile "${MANIFEST_DIR}/manifest-sdk-${sdkVersion}.${platformKey}.txt")
endif()

# Every .spv directly in the shader dir, sorted.
file(GLOB spvPaths RELATIVE "${SABERCAT_SHADER_DIR}" "${SABERCAT_SHADER_DIR}/*.spv")
list(SORT spvPaths)

if(RECORD_OVERLAY)
    if(spvPaths STREQUAL "")
        message(FATAL_ERROR "no .spv files in ${SABERCAT_SHADER_DIR}")
    endif()
    if(NOT EXISTS "${manifestFile}")
        message(FATAL_ERROR "RECORD_OVERLAY compares against the base manifest, and ${manifestFile} is missing")
    endif()
    sabercat_read_hash_lines("${manifestFile}" "manifest" baseNames baseHashes baseOptional baseProblems)
    sabercat_read_new_in("${newFile}" newNames newHashes)
    if(NOT "${baseProblems}" STREQUAL "")
        list(JOIN baseProblems "\n  " problemText)
        message(FATAL_ERROR "cannot record an overlay from ${manifestFile}:\n  ${problemText}")
    endif()

    set(problems)
    set(records)
    foreach(name IN LISTS spvPaths)
        file(SHA256 "${SABERCAT_SHADER_DIR}/${name}" actualHash)
        list(FIND baseNames "${name}" baseIndex)
        list(FIND newNames "${name}" newIndex)
        set(isOptional FALSE)
        if(NOT baseIndex EQUAL -1)
            list(GET baseHashes ${baseIndex} knownHash)
            list(FIND baseOptional "${name}" optionalIndex)
            if(NOT optionalIndex EQUAL -1)
                set(isOptional TRUE)
            endif()
        elseif(NOT newIndex EQUAL -1)
            list(GET newHashes ${newIndex} knownHash)
        else()
            list(APPEND problems "unlisted SPIR-V: ${name} (add it to ${manifestFile} or to new-in-1.2.txt)")
            continue()
        endif()
        if((NOT knownHash STREQUAL "NONE") AND (NOT knownHash STREQUAL actualHash))
            if(isOptional)
                list(APPEND records "${actualHash}  ${name}  optional")
            else()
                list(APPEND records "${actualHash}  ${name}")
            endif()
        endif()
    endforeach()
    foreach(name IN LISTS baseNames)
        if(NOT EXISTS "${SABERCAT_SHADER_DIR}/${name}")
            list(FIND baseOptional "${name}" optionalIndex)
            if(optionalIndex EQUAL -1)
                list(APPEND problems "missing SPIR-V: ${name}")
            endif()
        endif()
    endforeach()
    foreach(name IN LISTS newNames)
        if(NOT EXISTS "${SABERCAT_SHADER_DIR}/${name}")
            list(APPEND problems "missing new SPIR-V: ${name} (listed in new-in-1.2.txt)")
        endif()
    endforeach()
    if(NOT "${problems}" STREQUAL "")
        list(JOIN problems "\n  " problemText)
        message(FATAL_ERROR "RECORD_OVERLAY refused, the shader dir does not match the base (${platformKey}, SDK ${sdkVersion}):\n  ${problemText}")
    endif()

    list(LENGTH records recordCount)
    if(recordCount EQUAL 0)
        message(STATUS "no kernel differs from ${manifestFile} on ${platformKey}: no overlay written")
        if(EXISTS "${overlayFile}")
            message(STATUS "note: ${overlayFile} is left in place, but no kernel differs now, so delete it")
        endif()
        return()
    endif()

    set(text "# Copyright 2026 Kashyap Rajpal\n")
    string(APPEND text "# SPDX-License-Identifier: Apache-2.0\n")
    string(APPEND text "#\n")
    string(APPEND text "# SPIR-V manifest overlay for platform ${platformKey}, Vulkan SDK ${sdkVersion}. It lists\n")
    string(APPEND text "# only the kernels whose SHA-256 differs from manifest-sdk-${sdkVersion}.txt (or\n")
    string(APPEND text "# new-in-1.2.txt) on this platform. Every other kernel uses the base hash. Regenerate\n")
    string(APPEND text "# with -DRECORD_OVERLAY=1 -DPLATFORM=${platformKey}, as docs/building.md describes.\n")
    foreach(line IN LISTS records)
        string(APPEND text "${line}\n")
    endforeach()
    file(WRITE "${overlayFile}" "${text}")
    message(STATUS "wrote ${overlayFile}: ${recordCount} kernels differ from the base")
    return()
endif()

if(RECORD)
    if(spvPaths STREQUAL "")
        message(FATAL_ERROR "no .spv files in ${SABERCAT_SHADER_DIR}")
    endif()
    set(text "# Copyright 2026 Kashyap Rajpal\n")
    string(APPEND text "# SPDX-License-Identifier: Apache-2.0\n")
    string(APPEND text "#\n")
    string(APPEND text "# SPIR-V manifest for Vulkan SDK ${sdkVersion}: the SHA-256 of every shipped\n")
    string(APPEND text "# kernel. Regenerate only after an intentional kernel change, with\n")
    string(APPEND text "# -DRECORD=1 and the same -D arguments as the spirv_manifest_test ctest entry.\n")
    set(libraryCount 0)
    set(optionalCount 0)
    foreach(name IN LISTS spvPaths)
        file(SHA256 "${SABERCAT_SHADER_DIR}/${name}" hash)
        if(name IN_LIST OPTIONAL_SHADER_NAMES)
            string(APPEND text "${hash}  ${name}  optional\n")
            math(EXPR optionalCount "${optionalCount} + 1")
        else()
            string(APPEND text "${hash}  ${name}\n")
            math(EXPR libraryCount "${libraryCount} + 1")
        endif()
    endforeach()
    # file(WRITE) turns each LF into CRLF on Windows, which matches the repository.
    file(WRITE "${manifestFile}" "${text}")
    message(STATUS "wrote ${manifestFile}: ${libraryCount} library, ${optionalCount} optional")
    return()
endif()

if(NOT EXISTS "${manifestFile}")
    if(REQUIRE_MANIFEST)
        message(FATAL_ERROR "no SPIR-V manifest for SDK ${sdkVersion}: ${manifestFile} is missing")
    endif()
    message(STATUS "[SKIP] no SPIR-V manifest for SDK ${sdkVersion}")
    return()
endif()

set(failures)
set(notes)

# The base manifest. CRLF is stripped by the reader, so CRLF and LF files behave the same.
sabercat_read_hash_lines("${manifestFile}" "manifest" baseNames baseHashes baseOptional baseProblems)
if(NOT "${baseProblems}" STREQUAL "")
    list(APPEND failures ${baseProblems})
endif()

# The overlay, when this platform has one. A missing overlay means the base applies.
set(overlayNames)
set(overlayHashes)
set(overlayOptional)
set(overlayName "")
set(overlayCount 0)
if(NOT overlayFile STREQUAL "")
    if(EXISTS "${overlayFile}")
        get_filename_component(overlayName "${overlayFile}" NAME)
        sabercat_read_hash_lines("${overlayFile}" "overlay" overlayNames overlayHashes overlayOptional overlayProblems)
        if(NOT "${overlayProblems}" STREQUAL "")
            list(APPEND failures ${overlayProblems})
        endif()
        list(LENGTH overlayNames overlayCount)
    endif()
endif()

# New-in-1.2 kernels, with their recorded hashes.
sabercat_read_new_in("${newFile}" newNames newHashes)

# Every overlay line must name a known kernel, once, with an optional marker that
# matches the entry it replaces.
set(seenOverlay)
foreach(name IN LISTS overlayNames)
    list(FIND seenOverlay "${name}" seenIndex)
    if(NOT seenIndex EQUAL -1)
        list(APPEND failures "overlay lists ${name} more than once")
        continue()
    endif()
    list(APPEND seenOverlay "${name}")
    list(FIND overlayOptional "${name}" overlayOptionalIndex)
    set(overlayIsOptional FALSE)
    if(NOT overlayOptionalIndex EQUAL -1)
        set(overlayIsOptional TRUE)
    endif()
    list(FIND baseNames "${name}" baseIndex)
    list(FIND newNames "${name}" newIndex)
    if(NOT baseIndex EQUAL -1)
        list(FIND baseOptional "${name}" baseOptionalIndex)
        set(baseIsOptional FALSE)
        if(NOT baseOptionalIndex EQUAL -1)
            set(baseIsOptional TRUE)
        endif()
        if(NOT overlayIsOptional STREQUAL baseIsOptional)
            list(APPEND failures "overlay optional marker for ${name} disagrees with ${manifestFile}")
        endif()
    elseif(NOT newIndex EQUAL -1)
        if(overlayIsOptional)
            list(APPEND failures "overlay marks ${name} optional, but a kernel new in 1.2 is never optional")
        endif()
    else()
        list(APPEND failures "overlay names unknown kernel: ${name} (in neither ${manifestFile} nor new-in-1.2.txt)")
    endif()
endforeach()

# The base kernels. An overlay hash, when listed, replaces the base hash.
list(LENGTH baseNames baseCount)
set(entry 0)
while(entry LESS baseCount)
    list(GET baseNames ${entry} name)
    list(GET baseHashes ${entry} expectedHash)
    set(expectedSource "base manifest")
    list(FIND overlayNames "${name}" overlayIndex)
    if(NOT overlayIndex EQUAL -1)
        list(GET overlayHashes ${overlayIndex} expectedHash)
        set(expectedSource "overlay ${overlayName}")
    endif()
    list(FIND baseOptional "${name}" optionalIndex)
    set(isOptional FALSE)
    if(NOT optionalIndex EQUAL -1)
        set(isOptional TRUE)
    endif()

    set(path "${SABERCAT_SHADER_DIR}/${name}")
    if(NOT EXISTS "${path}")
        if(isOptional)
            list(APPEND notes "note: optional ${name} is not built, so it is not checked")
        else()
            list(APPEND failures "missing SPIR-V: ${name}")
        endif()
    else()
        file(SHA256 "${path}" actualHash)
        if(NOT actualHash STREQUAL expectedHash)
            list(APPEND failures "hash mismatch: ${name}\n    expected ${expectedHash} (${expectedSource})\n    actual   ${actualHash}")
        endif()
    endif()
    math(EXPR entry "${entry} + 1")
endwhile()

# The new-in-1.2 kernels: they must exist, and a hash (recorded or from the overlay) must match.
list(LENGTH newNames newCount)
set(entry 0)
while(entry LESS newCount)
    list(GET newNames ${entry} name)
    list(GET newHashes ${entry} expectedHash)
    set(expectedSource "new-in-1.2.txt")
    list(FIND overlayNames "${name}" overlayIndex)
    if(NOT overlayIndex EQUAL -1)
        list(GET overlayHashes ${overlayIndex} expectedHash)
        set(expectedSource "overlay ${overlayName}")
    endif()
    set(path "${SABERCAT_SHADER_DIR}/${name}")
    if(NOT EXISTS "${path}")
        list(APPEND failures "missing new SPIR-V: ${name} (listed in new-in-1.2.txt)")
    elseif(NOT expectedHash STREQUAL "NONE")
        file(SHA256 "${path}" actualHash)
        if(NOT actualHash STREQUAL expectedHash)
            list(APPEND failures "new SPIR-V hash mismatch: ${name}\n    expected ${expectedHash} (${expectedSource})\n    actual   ${actualHash}")
        endif()
    endif()
    math(EXPR entry "${entry} + 1")
endwhile()

# Files on disk that neither list names. Kernels new in 1.2 are accepted only when
# named in new-in-1.2.txt.
foreach(name IN LISTS spvPaths)
    list(FIND baseNames "${name}" listedIndex)
    list(FIND newNames "${name}" allowedIndex)
    if(listedIndex EQUAL -1 AND allowedIndex EQUAL -1)
        list(APPEND failures "unlisted SPIR-V: ${name} (add it to ${manifestFile} or to new-in-1.2.txt)")
    endif()
endforeach()

if(platformKey STREQUAL "")
    set(platformShown "none")
else()
    set(platformShown "${platformKey}")
endif()
if(overlayName STREQUAL "")
    set(overlayShown "no overlay")
else()
    set(overlayShown "overlay ${overlayName} (${overlayCount} kernels)")
endif()

foreach(note IN LISTS notes)
    message(STATUS "${note}")
endforeach()

list(LENGTH failures failureCount)
if(failureCount GREATER 0)
    list(JOIN failures "\n  " failureText)
    message(FATAL_ERROR "spirv manifest check failed (${failureCount} problems, SDK ${sdkVersion}, platform ${platformShown}):\n  ${failureText}")
endif()

message(STATUS "spirv manifest OK (${baseCount} files, SDK ${sdkVersion}, platform ${platformShown}, ${overlayShown})")
