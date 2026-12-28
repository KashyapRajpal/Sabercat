// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "shader_dir.h"

#include "app_policy.h"
#include "log_files.h"

#include <filesystem>
#include <system_error>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h> // GetModuleFileNameW
#endif

namespace sabercat::app
{

namespace fs = std::filesystem;

std::string installedShaderDir(const fs::path & exeDir, bool & exists)
{
    exists = false;
    std::error_code ec;
    const fs::path candidate = exeDir / ".." / ".." / "share" / "sabercat" / "shaders";
    if (!fs::is_directory(candidate, ec))
    {
        return {};
    }
    exists = true;
    const fs::path canonical = fs::weakly_canonical(candidate, ec);
    const std::u8string text = (ec ? candidate : canonical).u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

std::string resolveShaderDir()
{
    const std::string env = environmentUtf8("SABERCAT_SHADER_DIR");
    std::string installed;
    bool installedExists = false;
#ifdef _WIN32
    std::wstring exePath(MAX_PATH, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, exePath.data(), static_cast<DWORD>(exePath.size()));
    if (length > 0 && length < exePath.size())
    {
        exePath.resize(length);
        installed = installedShaderDir(fs::path(exePath).parent_path(), installedExists);
    }
#endif
    return chooseShaderDir(env, installed, installedExists, SABERCAT_SHADER_DIR);
}

} // namespace sabercat::app
