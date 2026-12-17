// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The single stb_image implementation for sabercat, vendored at a pinned commit
// (see CMakeLists.txt; license in THIRD_PARTY_NOTICES.md). The macros below must
// match src/renderer/image_decoder.cpp, which includes the declarations only.
// The vendored header builds without warnings at the project's levels, so no
// warning pragmas are needed here.
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MAX_DIMENSIONS 16384
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
