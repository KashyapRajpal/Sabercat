// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// ShaderCompiler::loadSPIRV takes a UTF-8 path. This test puts a SPIR-V file
// under a directory whose name is non-ASCII and checks that it loads. On Windows
// a plain std::ifstream(std::string) reads the name in the ANSI code page and
// fails there. No Vulkan device is needed: the loader only reads the file.
#include "unit_test.h"

#include "sabercat/shader_compiler.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sabercat::unit
{

namespace
{

namespace fs = std::filesystem;

// Removes the directory on every exit path of the test.
struct DirectoryGuard
{
    fs::path path;

    ~DirectoryGuard()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// The path as UTF-8 bytes, the form the loader takes.
std::string utf8Text(const fs::path & path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

} // namespace

void testShaderLoadUtf8Path(Context & ctx)
{
    // "sabercat_t\u00e9st_\u65e5\u672c" written as explicit UTF-8 bytes, plus a
    // time stamp so that a leftover directory from an old run never collides.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string dirName = std::string("sabercat_t\xC3\xA9st_\xE6\x97\xA5\xE6\x9C\xAC_")
                                + std::to_string(stamp);
    const fs::path dir = fs::temp_directory_path() / fs::u8path(dirName);
    DirectoryGuard guard{dir};

    std::error_code ec;
    fs::create_directories(dir, ec);
    UNIT_CHECK(ctx, !ec && fs::is_directory(dir));
    if (ec || !fs::is_directory(dir))
    {
        return;
    }

    // A valid module with a single word after the SPIR-V magic (0x07230203,
    // little-endian): two words in all.
    const unsigned char bytes[8] = {0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x00, 0x00};
    const fs::path file = dir / "shader.comp.spv";
    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
    }
    UNIT_CHECK(ctx, fs::file_size(file, ec) == sizeof(bytes) && !ec);

    const std::string utf8Dir = utf8Text(dir);
    ShaderCompiler compiler(VK_NULL_HANDLE);
    std::vector<uint32_t> spirv;
    bool loaded = true;
    try
    {
        spirv = compiler.loadSPIRV(utf8Dir + "/shader.comp.spv");
    }
    catch (const std::exception & e)
    {
        loaded = false;
        std::cerr << "loadSPIRV threw for a UTF-8 path: " << e.what() << std::endl;
    }
    UNIT_CHECK(ctx, loaded);
    UNIT_CHECK(ctx, spirv.size() == 2);
    UNIT_CHECK(ctx, spirv.size() == 2 && spirv[0] == 0x07230203u);

    // A missing file under the same directory still fails, and the error keeps the
    // original UTF-8 path text.
    bool threwForMissing = false;
    bool messageKeepsPath = false;
    try
    {
        compiler.loadSPIRV(utf8Dir + "/missing.comp.spv");
    }
    catch (const std::runtime_error & e)
    {
        threwForMissing = true;
        messageKeepsPath = std::string(e.what()).find(utf8Dir) != std::string::npos;
    }
    UNIT_CHECK(ctx, threwForMissing);
    UNIT_CHECK(ctx, messageKeepsPath);
}

} // namespace sabercat::unit
