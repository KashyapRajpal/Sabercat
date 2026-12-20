# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

# SPIR-V manifest check (CTest: spirv_manifest_test, label cpu).
#
# Freezes the SHA-256 of every shipped .comp.spv kernel for one Vulkan SDK, so
# later 1.2 work can prove the 1.1.0 kernels are byte-identical. A kernel that
# changes, disappears, or appears without being listed fails the check.
#
# Run as:
#   cmake -DSABERCAT_SHADER_DIR=<dir holding the *.spv files>
#         -DMANIFEST_DIR=<tests/spirv>
#         -DSLANGC=<path to slangc> -P check_spirv_manifest.cmake
# Add -DRECORD=1 to rewrite manifest-sdk-<ver>.txt from the shader dir instead.
#
# Inputs:
#   SABERCAT_SHADER_DIR  directory that holds the compiled *.spv (not recursive)
#   MANIFEST_DIR         this folder: manifest-sdk-<ver>.txt and new-in-1.2.txt
#   SLANGC               slangc path. The SDK version comes from its
#                        VulkanSDK/<ver>/ folder; slangc -v is the fallback.
#   RECORD               1 = write the manifest and exit 0
#   SDK_VERSION          optional SDK version, for example 1.4.309.0. It overrides the
#                        detection from SLANGC (CI passes it, since its SLANGC path
#                        does not name the SDK, E40)
#   REQUIRE_MANIFEST     1 = an unknown SDK or a missing manifest fails the check
#                        instead of skipping it
#
# Manifest lines: "<sha256>  <name>", two spaces, sorted by name. A trailing
# "  optional" lets a file be missing (the compare-app kernels exist only when
# sabercat_compare is built). Lines starting with # and blank lines are skipped.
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
if(NOT DEFINED REQUIRE_MANIFEST)
    set(REQUIRE_MANIFEST 0)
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
    if(RECORD)
        message(FATAL_ERROR "cannot determine the SDK version from SLANGC=${SLANGC}")
    endif()
    if(REQUIRE_MANIFEST)
        message(FATAL_ERROR "no SPIR-V manifest: cannot determine the SDK version (SLANGC=${SLANGC}); pass -DSDK_VERSION=<ver>")
    endif()
    message(STATUS "[SKIP] no SPIR-V manifest for SDK <unknown>")
    return()
endif()

set(manifestFile "${MANIFEST_DIR}/manifest-sdk-${sdkVersion}.txt")

# Every .spv directly in the shader dir, sorted.
file(GLOB spvPaths RELATIVE "${SABERCAT_SHADER_DIR}" "${SABERCAT_SHADER_DIR}/*.spv")
list(SORT spvPaths)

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

# Read the manifest. CRLF is stripped, so CRLF and LF files behave the same.
file(READ "${manifestFile}" manifestText)
string(REPLACE "\r" "" manifestText "${manifestText}")
string(REPLACE "\n" ";" manifestLines "${manifestText}")

set(listedNames)
set(lineNo 0)
foreach(line IN LISTS manifestLines)
    math(EXPR lineNo "${lineNo} + 1")
    string(STRIP "${line}" line)
    if(line STREQUAL "" OR line MATCHES "^#")
        continue()
    endif()
    if(NOT line MATCHES "^([0-9a-fA-F]+)  ([^ ]+)(  optional)?$")
        list(APPEND failures "malformed manifest line ${lineNo}: ${line}")
        continue()
    endif()
    set(expectedHash "${CMAKE_MATCH_1}")
    set(name "${CMAKE_MATCH_2}")
    set(isOptional FALSE)
    if(NOT "${CMAKE_MATCH_3}" STREQUAL "")
        set(isOptional TRUE)
    endif()
    string(TOLOWER "${expectedHash}" expectedHash)
    list(APPEND listedNames "${name}")

    set(path "${SABERCAT_SHADER_DIR}/${name}")
    if(NOT EXISTS "${path}")
        if(isOptional)
            list(APPEND notes "note: optional ${name} is not built, so it is not checked")
        else()
            list(APPEND failures "missing SPIR-V: ${name}")
        endif()
        continue()
    endif()

    file(SHA256 "${path}" actualHash)
    if(NOT actualHash STREQUAL expectedHash)
        list(APPEND failures "hash mismatch: ${name}\n    expected ${expectedHash}\n    actual   ${actualHash}")
    endif()
endforeach()

# Files on disk that the manifest does not list. Kernels that are new in 1.2
# are accepted only when named in new-in-1.2.txt (one name per line, optional
# reason after the name).
set(allowedNew)
set(newHashed)
set(newFile "${MANIFEST_DIR}/new-in-1.2.txt")
if(EXISTS "${newFile}")
    file(READ "${newFile}" newText)
    string(REPLACE "\r" "" newText "${newText}")
    string(REPLACE "\n" ";" newLines "${newText}")
    foreach(line IN LISTS newLines)
        string(STRIP "${line}" line)
        if(line STREQUAL "" OR line MATCHES "^#")
            continue()
        endif()
        string(REGEX MATCH "^[^ ]+" entryName "${line}")
        # The second field is a hash only when it is 64 hex digits; otherwise it is the reason.
        set(entryHash "")
        if(line MATCHES "^[^ ]+  ([0-9a-fA-F]+)(  .*)?$")
            string(LENGTH "${CMAKE_MATCH_1}" candidateLength)
            if(candidateLength EQUAL 64)
                set(entryHash "${CMAKE_MATCH_1}")
            endif()
        endif()
        list(APPEND allowedNew "${entryName}")
        if(NOT entryHash STREQUAL "")
            string(TOLOWER "${entryHash}" entryHash)
            list(APPEND newHashed "${entryName}=${entryHash}")
        endif()
    endforeach()
endif()

foreach(name IN LISTS spvPaths)
    list(FIND listedNames "${name}" listedIndex)
    list(FIND allowedNew "${name}" allowedIndex)
    if(listedIndex EQUAL -1 AND allowedIndex EQUAL -1)
        list(APPEND failures "unlisted SPIR-V: ${name} (add it to ${manifestFile} or to new-in-1.2.txt)")
    endif()
endforeach()

# Every kernel named in new-in-1.2.txt must exist. One that records a hash must also match it.
foreach(name IN LISTS allowedNew)
    if(NOT EXISTS "${SABERCAT_SHADER_DIR}/${name}")
        list(APPEND failures "missing new SPIR-V: ${name} (listed in new-in-1.2.txt)")
    endif()
endforeach()
foreach(pair IN LISTS newHashed)
    string(REPLACE "=" ";" pairParts "${pair}")
    list(GET pairParts 0 name)
    list(GET pairParts 1 expectedHash)
    set(path "${SABERCAT_SHADER_DIR}/${name}")
    if(EXISTS "${path}")
        file(SHA256 "${path}" actualHash)
        if(NOT actualHash STREQUAL expectedHash)
            list(APPEND failures "new SPIR-V hash mismatch: ${name}\n    expected ${expectedHash}\n    actual   ${actualHash}")
        endif()
    endif()
endforeach()

foreach(note IN LISTS notes)
    message(STATUS "${note}")
endforeach()

list(LENGTH failures failureCount)
if(failureCount GREATER 0)
    list(JOIN failures "\n  " failureText)
    message(FATAL_ERROR "spirv manifest check failed (${failureCount} problems, SDK ${sdkVersion}):\n  ${failureText}")
endif()

list(LENGTH listedNames listedCount)
message(STATUS "spirv manifest OK (${listedCount} files)")
