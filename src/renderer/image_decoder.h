// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sabercat/mesh.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sabercat
{

// A decoded image as straight-alpha 8-bit RGBA, row-major, top row first.
struct DecodedImage
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
};

// Decodes PNG, JPEG (stb_image) or WebP (libwebp), detected by magic bytes. The
// dimension and pixel caps in limits are checked before any pixel buffer is
// allocated. Returns false with a message in error on any failure, including
// malformed data, and never throws.
bool decodeImageRGBA8(const uint8_t * data, size_t size, const MeshReadOptions & limits,
    DecodedImage & out, std::string & error);

} // namespace sabercat
