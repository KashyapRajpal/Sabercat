// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "asset_path.h"

#include <cctype>
#include <cstddef>
#include <system_error>
#include <vector>

namespace sabercat
{

namespace fs = std::filesystem;

namespace
{

bool isSeparator(char c)
{
    // Both separators are treated alike on every platform, so a name that is
    // rejected on Windows is also rejected on Linux.
    return c == '/' || c == '\\';
}

int hexValue(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

bool percentDecode(std::string_view in, std::string & out, std::string & error)
{
    out.clear();
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i)
    {
        if (in[i] != '%')
        {
            out.push_back(in[i]);
            continue;
        }
        if (i + 2 >= in.size())
        {
            error = "truncated percent-escape";
            return false;
        }
        const int hi = hexValue(in[i + 1]);
        const int lo = hexValue(in[i + 2]);
        if (hi < 0 || lo < 0)
        {
            error = "invalid percent-escape";
            return false;
        }
        out.push_back(static_cast<char>(hi * 16 + lo));
        i += 2;
    }
    return true;
}

// Windows strips trailing dots and spaces, and "CON.txt" names the console too,
// so the test looks at the text before the first dot with trailing spaces removed.
bool isReservedDeviceName(std::string_view component)
{
    std::string_view stem = component.substr(0, component.find('.'));
    while (!stem.empty() && stem.back() == ' ')
        stem.remove_suffix(1);

    std::string upper;
    upper.reserve(stem.size());
    for (char c : stem)
        upper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));

    if (upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL")
        return true;
    if (upper.size() == 4 && (upper.compare(0, 3, "COM") == 0 || upper.compare(0, 3, "LPT") == 0))
        return upper[3] >= '1' && upper[3] <= '9';
    return false;
}

fs::path pathFromUtf8(std::string_view text)
{
    // assign() rather than the (pointer, size) constructor: clang with libstdc++ 12 leaves
    // basic_string<char8_t>::_M_construct<const char8_t *> unresolved at link time.
    std::u8string utf8;
    utf8.assign(reinterpret_cast<const char8_t *>(text.data()), text.size());
    return fs::path(utf8);
}

// True when base is a leading run of elements of p. Both paths are canonical.
bool isUnderBase(fs::path p, fs::path base)
{
    if (!base.has_filename())
        base = base.parent_path();
    auto pi = p.begin();
    for (auto bi = base.begin(); bi != base.end(); ++bi, ++pi)
    {
        if (pi == p.end() || *pi != *bi)
            return false;
    }
    return true;
}

} // namespace

bool isDataUri(std::string_view reference)
{
    constexpr std::string_view kScheme = "data:";
    if (reference.size() < kScheme.size())
        return false;
    for (std::size_t i = 0; i < kScheme.size(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(reference[i])) != kScheme[i])
            return false;
    }
    return true;
}

fs::path resolveAssetPath(const fs::path & baseFolder,
    std::string_view reference,
    bool allowOutsideBaseFolder,
    bool percentDecodeReference,
    std::string & error)
{
    error.clear();
    auto reject = [&error](const char * message) {
        error = message;
        return fs::path();
    };

    if (reference.empty())
        return reject("empty asset name");

    std::string decodedStorage;
    if (percentDecodeReference)
    {
        if (!percentDecode(reference, decodedStorage, error))
            return fs::path();
    }
    else
    {
        decodedStorage.assign(reference);
    }
    const std::string_view name = decodedStorage;

    if (name.empty())
        return reject("empty asset name");
    if (name.find('\0') != std::string_view::npos)
        return reject("asset name contains a NUL byte");
    if (name.find("://") != std::string_view::npos)
        return reject("URL schemes are not allowed in asset names");
    if (name.size() >= 4 && isSeparator(name[0]) && isSeparator(name[1]) && (name[2] == '?' || name[2] == '.') && isSeparator(name[3]))
        return reject("device or namespace prefix (\\\\?\\ or \\\\.\\) is not allowed");
    if (name.size() >= 2 && isSeparator(name[0]) && isSeparator(name[1]))
        return reject("UNC paths are not allowed in asset names");
    if (name.find(':') != std::string_view::npos)
        return reject("':' is not allowed in asset names (drive letters and alternate data streams)");
    if (isSeparator(name[0]))
        return reject("absolute paths are not allowed in asset names");

    // Lexical normalization. Leading ".." components are kept only when
    // allowOutsideBaseFolder is set; otherwise they are an escape.
    std::vector<std::string_view> kept;
    std::size_t start = 0;
    while (start <= name.size())
    {
        std::size_t end = start;
        while (end < name.size() && !isSeparator(name[end]))
            ++end;
        const std::string_view part = name.substr(start, end - start);
        start = end + 1;

        if (part.empty())
            return reject("empty path component in asset name");
        if (part == ".")
            continue;
        if (part == "..")
        {
            if (!kept.empty() && kept.back() != "..")
                kept.pop_back();
            else
                kept.push_back(part);
            continue;
        }
        if (isReservedDeviceName(part))
            return reject("reserved device name in asset name");
        kept.push_back(part);
    }

    if (kept.empty())
        return reject("asset name resolves to no file");

    fs::path relative;
    bool escapes = false;
    for (std::string_view part : kept)
    {
        if (part == "..")
            escapes = true;
        relative /= pathFromUtf8(part);
    }
    if (escapes && !allowOutsideBaseFolder)
        return reject("asset path leaves the scene folder");

    fs::path result = baseFolder / relative;
    if (!allowOutsideBaseFolder)
    {
        // A symlink or junction inside the scene folder must not lead out of it.
        std::error_code ec;
        const fs::path canonicalBase = fs::weakly_canonical(baseFolder, ec);
        if (ec)
            return reject("cannot resolve the scene folder");
        const fs::path canonicalResult = fs::weakly_canonical(result, ec);
        if (ec)
            return reject("cannot resolve the asset path");
        if (!isUnderBase(canonicalResult, canonicalBase))
            return reject("asset path leaves the scene folder through a link");
    }
    return result;
}

} // namespace sabercat
