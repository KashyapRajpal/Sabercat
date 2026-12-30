// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

// The variable's value as UTF-8. On Windows it is read as UTF-16 and converted,
// because std::getenv yields the ANSI code page there and mangles non-ASCII
// paths. Empty when the variable is unset or empty.
inline std::string utf8EnvShaderDir()
{
#ifdef _WIN32
    wchar_t * raw = nullptr;
    size_t length = 0;
    if (_wdupenv_s(&raw, &length, L"SABERCAT_SHADER_DIR") != 0 || raw == nullptr)
    {
        return std::string();
    }
    std::unique_ptr<wchar_t, void (*)(void *)> wide(raw, std::free);
    const auto u8 = std::filesystem::path(wide.get()).u8string();
    return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
#else
    const char * env = std::getenv("SABERCAT_SHADER_DIR");
    return env != nullptr ? std::string(env) : std::string();
#endif
}

// The compiled SPIR-V directory for a test: $SABERCAT_SHADER_DIR (read as UTF-8,
// see utf8EnvShaderDir) when set (the packaged self-test runs these exes away
// from the build tree and points it at <prefix>/share/sabercat/shaders), else
// the build tree's SHADER_DIR.
inline std::string testShaderDir()
{
    std::string env = utf8EnvShaderDir();
    return !env.empty() ? env : std::string(SHADER_DIR);
}
