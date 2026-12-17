// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace sabercat
{

// Resolves a file reference found inside a scene file (an MTL name, an OBJ or glTF
// texture or buffer URI) against the scene's folder. Returns an empty path and sets
// error when the reference is rejected. percentDecode applies RFC 3986 decoding
// first, as glTF URIs need. Names are UTF-8.
//
// Rejected: absolute and rooted paths, drive letters, UNC and device or namespace
// prefixes, ':' anywhere (drive letters and alternate data streams), URL schemes,
// empty names or components, NUL bytes, and reserved device names (CON, PRN, AUX,
// NUL, COM1-9, LPT1-9) in any component. Unless allowOutsideBaseFolder is set, a
// reference that leaves baseFolder lexically, or that leaves it through a symlink
// or junction after weakly_canonical, is rejected too.
std::filesystem::path resolveAssetPath(const std::filesystem::path & baseFolder,
    std::string_view reference,
    bool allowOutsideBaseFolder,
    bool percentDecode,
    std::string & error);

// True for a "data:" URI (case-insensitive scheme), which is decoded in place rather
// than resolved as a file.
bool isDataUri(std::string_view reference);

} // namespace sabercat
