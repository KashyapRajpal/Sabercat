// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "image_decoder.h"

// These macros must match src/renderer/stb_image_impl.cpp, which holds the one
// stb_image implementation. Only PNG and JPEG are compiled, with 8-bit output
// and no file or HDR paths.
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MAX_DIMENSIONS 16384
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include <stb_image.h>

#include <webp/decode.h>

#include <climits>
#include <cstring>
#include <exception>

namespace sabercat
{

namespace
{

bool isPng(const uint8_t * data, size_t size)
{
    static constexpr uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    return size >= sizeof(kSignature) && std::memcmp(data, kSignature, sizeof(kSignature)) == 0;
}

bool isJpeg(const uint8_t * data, size_t size)
{
    return size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
}

bool isWebP(const uint8_t * data, size_t size)
{
    return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

// Runs before any pixel buffer exists. Dimensions are unsigned here, so the caller
// rejects non-positive values first.
bool checkDimensions(uint32_t width, uint32_t height, const MeshReadOptions & limits, std::string & error)
{
    if (width == 0 || height == 0)
    {
        error = "image has zero width or height";
        return false;
    }
    if (width > limits.maxTextureDimension || height > limits.maxTextureDimension)
    {
        error = "image dimension exceeds maxTextureDimension";
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > limits.maxTexturePixels)
    {
        error = "image pixel count exceeds maxTexturePixels";
        return false;
    }
    return true;
}

bool decodeStb(const uint8_t * data, size_t size, const MeshReadOptions & limits,
    DecodedImage & out, std::string & error)
{
    if (size > static_cast<size_t>(INT_MAX))
    {
        error = "image is too large for the PNG/JPEG decoder";
        return false;
    }
    int width = 0;
    int height = 0;
    int components = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &width, &height, &components)
        || width <= 0 || height <= 0)
    {
        // stb also refuses any side above STBI_MAX_DIMENSIONS (16384) here, before
        // our own checks run, so the message names that case too.
        error = "PNG or JPEG header could not be read, or a side exceeds 16384 pixels";
        return false;
    }
    if (!checkDimensions(static_cast<uint32_t>(width), static_cast<uint32_t>(height), limits, error))
    {
        return false;
    }

    int decodedWidth = 0;
    int decodedHeight = 0;
    int decodedComponents = 0;
    stbi_uc * pixels = stbi_load_from_memory(data, static_cast<int>(size),
        &decodedWidth, &decodedHeight, &decodedComponents, 4);
    if (pixels == nullptr)
    {
        error = "PNG or JPEG data could not be decoded";
        return false;
    }
    if (decodedWidth != width || decodedHeight != height)
    {
        stbi_image_free(pixels);
        error = "PNG or JPEG decoded to a different size than its header";
        return false;
    }

    out.width = static_cast<uint32_t>(width);
    out.height = static_cast<uint32_t>(height);
    const size_t byteCount = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    out.rgba8.assign(pixels, pixels + byteCount);
    stbi_image_free(pixels);
    return true;
}

bool decodeWebP(const uint8_t * data, size_t size, const MeshReadOptions & limits,
    DecodedImage & out, std::string & error)
{
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(data, size, &features) != VP8_STATUS_OK)
    {
        error = "WebP header could not be read";
        return false;
    }
    if (features.has_animation)
    {
        error = "animated WebP is not supported; use a still image";
        return false;
    }
    if (features.width <= 0 || features.height <= 0)
    {
        error = "WebP header reports a zero width or height";
        return false;
    }
    const uint32_t width = static_cast<uint32_t>(features.width);
    const uint32_t height = static_cast<uint32_t>(features.height);
    if (!checkDimensions(width, height, limits, error))
    {
        return false;
    }

    int decodedWidth = 0;
    int decodedHeight = 0;
    uint8_t * pixels = WebPDecodeRGBA(data, size, &decodedWidth, &decodedHeight);
    if (pixels == nullptr)
    {
        error = "WebP data could not be decoded";
        return false;
    }
    if (decodedWidth != features.width || decodedHeight != features.height)
    {
        WebPFree(pixels);
        error = "WebP decoded to a different size than its header";
        return false;
    }

    out.width = width;
    out.height = height;
    const size_t byteCount = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    out.rgba8.assign(pixels, pixels + byteCount);
    WebPFree(pixels);
    return true;
}

} // namespace

bool decodeImageRGBA8(const uint8_t * data, size_t size, const MeshReadOptions & limits,
    DecodedImage & out, std::string & error)
{
    out.width = 0;
    out.height = 0;
    out.rgba8.clear();
    error.clear();

    if (data == nullptr || size == 0)
    {
        error = "image data is empty";
        return false;
    }

    try
    {
        if (isPng(data, size) || isJpeg(data, size))
        {
            return decodeStb(data, size, limits, out, error);
        }
        if (isWebP(data, size))
        {
            return decodeWebP(data, size, limits, out, error);
        }
        error = "image format is not PNG, JPEG or WebP";
        return false;
    }
    catch (const std::exception & e)
    {
        out = DecodedImage{};
        error = std::string("image decode failed: ") + e.what();
        return false;
    }
    catch (...)
    {
        out = DecodedImage{};
        error = "image decode failed";
        return false;
    }
}

} // namespace sabercat
