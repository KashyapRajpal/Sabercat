// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// CPU-only checks of the host mesh readers: the OBJ and MTL rules, the asset path
// helper, glTF triangle reading from GLBs built in memory, scene probing, a mutation
// loop and a 1M-triangle timing report. No Vulkan device is created, and no asset
// file is needed: every fixture is written into a per-run scratch folder.
#include "sabercat/gltf_reader.h"
#include "sabercat/mesh.h"
#include "sabercat/obj_reader.h"
#include "sabercat/scene_loader.h"

#include "asset_path.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace
{

using sabercat::AlphaMode;

using sabercat::MeshReadOptions;
using sabercat::MeshScene;
using sabercat::MeshVertex;
using sabercat::ObjFileLoader;
using sabercat::ObjReader;
using sabercat::GltfReader;

int g_passed = 0;
int g_failed = 0;
int g_skipped = 0;
fs::path g_scratch;

void check(bool ok, const std::string & name, const std::string & detail = std::string())
{
    if (ok)
    {
        ++g_passed;
        std::printf("  pass  %s\n", name.c_str());
    }
    else
    {
        ++g_failed;
        std::printf("  FAIL  %s%s%s\n", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    }
}

void skip(const std::string & name, const std::string & reason)
{
    ++g_skipped;
    std::printf("  [SKIP] %s: %s\n", name.c_str(), reason.c_str());
}

bool contains(const std::string & text, const std::string & needle)
{
    return text.find(needle) != std::string::npos;
}

int countWarnings(const MeshScene & scene, const std::string & needle)
{
    int count = 0;
    for (const std::string & warning : scene.warnings)
    {
        if (contains(warning, needle))
        {
            ++count;
        }
    }
    return count;
}

bool closeTo(float a, float b, float epsilon = 1e-4f)
{
    return std::fabs(a - b) <= epsilon;
}

bool nearPosition(const MeshVertex & v, float x, float y, float z)
{
    return closeTo(v.position[0], x) && closeTo(v.position[1], y) && closeTo(v.position[2], z);
}

bool nearNormal(const MeshVertex & v, float x, float y, float z)
{
    return closeTo(v.normal[0], x, 1e-3f) && closeTo(v.normal[1], y, 1e-3f) && closeTo(v.normal[2], z, 1e-3f);
}

// Element access that yields a zeroed value instead of reading past the end, so a
// wrong reader result fails its check instead of crashing the test.
MeshVertex vertexAt(const MeshScene & s, std::size_t i)
{
    return i < s.vertices.size() ? s.vertices[i] : MeshVertex{};
}

sabercat::Material materialAt(const MeshScene & s, std::size_t i)
{
    return i < s.materials.size() ? s.materials[i] : sabercat::Material{};
}

sabercat::Material materialOfPrimitive(const MeshScene & s, std::size_t primitive)
{
    return primitive < s.primitives.size() ? materialAt(s, s.primitives[primitive].material)
                                           : sabercat::Material{};
}

uint32_t flagsAt(const MeshScene & s, std::size_t i)
{
    return i < s.instances.size() ? s.instances[i].flags : 0u;
}

// The outcome of one read: a scene, or the message of the exception it threw.
struct Outcome
{
    bool threw = false;
    std::string error;
    std::shared_ptr<MeshScene> scene;
};

template <class F>
Outcome attempt(F && fn)
{
    Outcome outcome;
    try
    {
        outcome.scene = fn();
    }
    catch (const std::exception & e)
    {
        outcome.threw = true;
        outcome.error = e.what();
    }
    return outcome;
}

// A read that must succeed. Returns nullptr after a FAIL line when it threw.
const MeshScene * mustParse(const std::string & name, const Outcome & outcome)
{
    if (outcome.threw)
    {
        check(false, name, "threw: " + outcome.error);
        return nullptr;
    }
    return outcome.scene.get();
}

// A read that must throw a runtime error naming needle.
void expectThrow(const std::string & name, const Outcome & outcome, const std::string & needle)
{
    if (!outcome.threw)
    {
        check(false, name, "no exception");
        return;
    }
    check(contains(outcome.error, needle), name, "message: " + outcome.error);
}

std::vector<uint8_t> toBytes(const std::string & text)
{
    std::vector<uint8_t> bytes(text.size());
    for (std::size_t i = 0; i < text.size(); ++i)
    {
        bytes[i] = static_cast<uint8_t>(text[i]);
    }
    return bytes;
}

std::string toText(const std::vector<uint8_t> & bytes)
{
    std::string text(bytes.size(), '\0');
    for (std::size_t i = 0; i < bytes.size(); ++i)
    {
        text[i] = static_cast<char>(bytes[i]);
    }
    return text;
}

void writeFile(const fs::path & path, const std::vector<uint8_t> & bytes)
{
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void writeFile(const fs::path & path, const std::string & text)
{
    writeFile(path, toBytes(text));
}

// ---------------------------------------------------------------------------
// Fixture encoders: PNG (stored deflate blocks) and base64
// ---------------------------------------------------------------------------

uint32_t crc32Of(const std::vector<uint8_t> & data)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint8_t byte : data)
    {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit)
        {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

void appendBigEndian32(std::vector<uint8_t> & out, uint32_t value)
{
    out.push_back(static_cast<uint8_t>(value >> 24));
    out.push_back(static_cast<uint8_t>(value >> 16));
    out.push_back(static_cast<uint8_t>(value >> 8));
    out.push_back(static_cast<uint8_t>(value));
}

void appendPngChunk(std::vector<uint8_t> & out, const char (&type)[5], const std::vector<uint8_t> & data)
{
    appendBigEndian32(out, static_cast<uint32_t>(data.size()));
    std::vector<uint8_t> body;
    for (int i = 0; i < 4; ++i)
    {
        body.push_back(static_cast<uint8_t>(type[i]));
    }
    body.insert(body.end(), data.begin(), data.end());
    out.insert(out.end(), body.begin(), body.end());
    appendBigEndian32(out, crc32Of(body));
}

// An 8-bit RGBA PNG with unfiltered rows in stored (uncompressed) deflate blocks.
std::vector<uint8_t> makePng(uint32_t width, uint32_t height, const std::vector<uint8_t> & rgba)
{
    std::vector<uint8_t> raw;
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 4;
    for (uint32_t y = 0; y < height; ++y)
    {
        raw.push_back(0); // filter type None
        raw.insert(raw.end(), rgba.begin() + static_cast<std::ptrdiff_t>(y * rowBytes),
                   rgba.begin() + static_cast<std::ptrdiff_t>((y + 1) * rowBytes));
    }
    std::vector<uint8_t> zlib = {0x78, 0x01};
    std::size_t pos = 0;
    do
    {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - pos);
        const bool last = pos + n == raw.size();
        zlib.push_back(last ? 1 : 0);
        zlib.push_back(static_cast<uint8_t>(n));
        zlib.push_back(static_cast<uint8_t>(n >> 8));
        zlib.push_back(static_cast<uint8_t>(~n));
        zlib.push_back(static_cast<uint8_t>((~n) >> 8));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                    raw.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
    } while (pos < raw.size());
    uint32_t a = 1;
    uint32_t b = 0;
    for (uint8_t byte : raw)
    {
        a = (a + byte) % 65521u;
        b = (b + a) % 65521u;
    }
    appendBigEndian32(zlib, (b << 16) | a);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> header;
    appendBigEndian32(header, width);
    appendBigEndian32(header, height);
    header.insert(header.end(), {8, 6, 0, 0, 0}); // 8-bit, RGBA, deflate, adaptive, no interlace
    appendPngChunk(png, "IHDR", header);
    appendPngChunk(png, "IDAT", zlib);
    appendPngChunk(png, "IEND", {});
    return png;
}

// The 2x2 RGBA test image used wherever a texture must decode.
std::vector<uint8_t> makeTestPng()
{
    return makePng(2, 2,
                   {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 128});
}

std::string base64Of(const std::vector<uint8_t> & bytes)
{
    static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3)
    {
        const uint32_t v = (uint32_t{bytes[i]} << 16) | (uint32_t{bytes[i + 1]} << 8) | bytes[i + 2];
        out += kAlphabet[(v >> 18) & 63];
        out += kAlphabet[(v >> 12) & 63];
        out += kAlphabet[(v >> 6) & 63];
        out += kAlphabet[v & 63];
    }
    if (i < bytes.size())
    {
        const uint32_t v = (uint32_t{bytes[i]} << 16) | (i + 1 < bytes.size() ? uint32_t{bytes[i + 1]} << 8 : 0u);
        out += kAlphabet[(v >> 18) & 63];
        out += kAlphabet[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? kAlphabet[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

// ---------------------------------------------------------------------------
// GLB construction: a binary buffer, a JSON document, and the container
// ---------------------------------------------------------------------------

class Bin
{
  public:
    // Appends data at the next multiple of alignment and returns its byte offset.
    std::size_t add(const void * data, std::size_t size, std::size_t alignment = 4)
    {
        while (bytes.size() % alignment != 0)
        {
            bytes.push_back(0);
        }
        const std::size_t offset = bytes.size();
        const auto * p = static_cast<const uint8_t *>(data);
        bytes.insert(bytes.end(), p, p + size);
        return offset;
    }

    std::size_t floats(const std::vector<float> & values)
    {
        return add(values.data(), values.size() * sizeof(float));
    }

    std::vector<uint8_t> bytes;
};

std::string viewJson(std::size_t offset, std::size_t length, std::size_t stride = 0)
{
    std::string out = "{\"buffer\":0,\"byteOffset\":" + std::to_string(offset)
                      + ",\"byteLength\":" + std::to_string(length);
    if (stride != 0)
    {
        out += ",\"byteStride\":" + std::to_string(stride);
    }
    return out + "}";
}

std::string accessorJson(std::size_t view, int componentType, std::size_t count, const char * type)
{
    return "{\"bufferView\":" + std::to_string(view) + ",\"componentType\":"
           + std::to_string(componentType) + ",\"count\":" + std::to_string(count)
           + ",\"type\":\"" + type + "\"}";
}

std::string joinJson(const std::vector<std::string> & items)
{
    std::string out;
    for (const std::string & item : items)
    {
        out += (out.empty() ? "" : ",") + item;
    }
    return out;
}

constexpr int kFloat = 5126;
constexpr int kUnsignedByte = 5121;
constexpr int kUnsignedShort = 5123;
constexpr int kUnsignedInt = 5125;

// A glTF document with one scene. Each argument is the raw JSON text of one array's
// items, so a test can say exactly what it means.
std::string documentJson(const std::string & required, const std::string & views,
                         const std::string & accessors, const std::string & meshes,
                         const std::string & nodes, const std::string & sceneNodes,
                         std::size_t binBytes, const std::string & materials = {},
                         const std::string & textures = {}, const std::string & images = {})
{
    std::string json = "{\"asset\":{\"version\":\"2.0\"}";
    if (!required.empty())
    {
        json += ",\"extensionsRequired\":[" + required + "]";
    }
    json += ",\"scene\":0,\"scenes\":[{\"nodes\":[" + sceneNodes + "]}]";
    json += ",\"nodes\":[" + nodes + "],\"meshes\":[" + meshes + "],\"accessors\":[" + accessors
            + "],\"bufferViews\":[" + views + "],\"buffers\":[{\"byteLength\":" + std::to_string(binBytes) + "}]";
    if (!materials.empty())
    {
        json += ",\"materials\":[" + materials + "]";
    }
    if (!textures.empty())
    {
        json += ",\"textures\":[" + textures + "]";
    }
    if (!images.empty())
    {
        json += ",\"images\":[" + images + "]";
    }
    return json + "}";
}

std::vector<uint8_t> makeGlb(const std::string & json, const std::vector<uint8_t> & bin)
{
    std::string body = json;
    while (body.size() % 4 != 0)
    {
        body.push_back(' ');
    }
    std::vector<uint8_t> binPadded = bin;
    while (binPadded.size() % 4 != 0)
    {
        binPadded.push_back(0);
    }
    auto le32 = [](std::vector<uint8_t> & out, uint32_t v)
    {
        for (int i = 0; i < 4; ++i)
        {
            out.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
    };
    std::vector<uint8_t> glb = {'g', 'l', 'T', 'F'};
    le32(glb, 2);
    const uint32_t total = static_cast<uint32_t>(12 + 8 + body.size() + (binPadded.empty() ? 0 : 8 + binPadded.size()));
    le32(glb, total);
    le32(glb, static_cast<uint32_t>(body.size()));
    glb.insert(glb.end(), {'J', 'S', 'O', 'N'});
    glb.insert(glb.end(), body.begin(), body.end());
    if (!binPadded.empty())
    {
        le32(glb, static_cast<uint32_t>(binPadded.size()));
        glb.insert(glb.end(), {'B', 'I', 'N', 0});
        glb.insert(glb.end(), binPadded.begin(), binPadded.end());
    }
    return glb;
}

// One mesh with one primitive (or the raw primitives text), read from a GLB.
struct Single
{
    std::vector<float> positions;   // VEC3
    std::vector<float> normals;     // VEC3, optional
    std::vector<float> uvs;         // VEC2 as TEXCOORD_0, optional
    std::vector<uint32_t> indices;  // optional, written with indexType
    int indexType = kUnsignedInt;
    int mode = 4;
    bool indexed = false;
    std::string primitives;         // raw primitives array items; overrides the built one
    std::string primitiveExtra;     // raw members added to the built primitive
    std::string nodes = "{\"mesh\":0}";
    std::string sceneNodes = "0";
    std::string materials;
    std::string textures;
    std::string images;
    std::string required;
};

std::vector<uint8_t> encodeIndices(const std::vector<uint32_t> & indices, int type, std::size_t & componentSize)
{
    std::vector<uint8_t> out;
    if (type == kUnsignedByte)
    {
        componentSize = 1;
        for (uint32_t index : indices)
        {
            out.push_back(static_cast<uint8_t>(index));
        }
    }
    else if (type == kUnsignedShort)
    {
        componentSize = 2;
        for (uint32_t index : indices)
        {
            out.push_back(static_cast<uint8_t>(index));
            out.push_back(static_cast<uint8_t>(index >> 8));
        }
    }
    else
    {
        componentSize = 4;
        for (uint32_t index : indices)
        {
            for (int i = 0; i < 4; ++i)
            {
                out.push_back(static_cast<uint8_t>(index >> (8 * i)));
            }
        }
    }
    return out;
}

std::vector<uint8_t> singleGlb(const Single & s)
{
    Bin bin;
    std::vector<std::string> views;
    std::vector<std::string> accessors;
    std::string attributes = "\"POSITION\":0";

    views.push_back(viewJson(bin.floats(s.positions), s.positions.size() * 4));
    accessors.push_back(accessorJson(0, kFloat, s.positions.size() / 3, "VEC3"));
    if (!s.normals.empty())
    {
        views.push_back(viewJson(bin.floats(s.normals), s.normals.size() * 4));
        accessors.push_back(accessorJson(views.size() - 1, kFloat, s.normals.size() / 3, "VEC3"));
        attributes += ",\"NORMAL\":" + std::to_string(accessors.size() - 1);
    }
    if (!s.uvs.empty())
    {
        views.push_back(viewJson(bin.floats(s.uvs), s.uvs.size() * 4));
        accessors.push_back(accessorJson(views.size() - 1, kFloat, s.uvs.size() / 2, "VEC2"));
        attributes += ",\"TEXCOORD_0\":" + std::to_string(accessors.size() - 1);
    }
    std::string indexPart;
    if (s.indexed)
    {
        std::size_t componentSize = 4;
        const std::vector<uint8_t> encoded = encodeIndices(s.indices, s.indexType, componentSize);
        views.push_back(viewJson(bin.add(encoded.data(), encoded.size(), componentSize), encoded.size()));
        accessors.push_back(accessorJson(views.size() - 1, s.indexType, s.indices.size(), "SCALAR"));
        indexPart = ",\"indices\":" + std::to_string(accessors.size() - 1);
    }

    std::string primitives = s.primitives;
    if (primitives.empty())
    {
        primitives = "{\"attributes\":{" + attributes + "}" + indexPart + ",\"mode\":" + std::to_string(s.mode)
                     + s.primitiveExtra + "}";
    }
    const std::string meshes = "{\"primitives\":[" + primitives + "]}";
    const std::string json = documentJson(s.required, joinJson(views), joinJson(accessors), meshes, s.nodes,
                                          s.sceneNodes, bin.bytes.size(), s.materials, s.textures, s.images);
    return makeGlb(json, bin.bytes);
}

// Writes a GLB into the scratch folder and reads its meshes.
Outcome readGlb(const std::string & name, const std::vector<uint8_t> & glb, const MeshReadOptions & options = {})
{
    const fs::path path = g_scratch / (name + ".glb");
    writeFile(path, glb);
    return attempt([&] { return GltfReader::readMeshes(path.string(), options); });
}

std::string pngDataUri()
{
    return "\"data:image/png;base64," + base64Of(makeTestPng()) + "\"";
}

// ---------------------------------------------------------------------------
// OBJ helpers
// ---------------------------------------------------------------------------

using Files = std::map<std::string, std::string>;

// The loader only lives inside one parse call, while the caller's map is alive.
ObjFileLoader loaderFor(const Files & files)
{
    return [&files](const std::string & name, std::vector<uint8_t> & bytes) -> bool
    {
        const auto found = files.find(name);
        if (found == files.end())
        {
            return false;
        }
        bytes = toBytes(found->second);
        return true;
    };
}

Outcome parseObj(const std::string & text, const Files & files = {}, const MeshReadOptions & options = {})
{
    const ObjFileLoader loader = loaderFor(files);
    return attempt([&] { return ObjReader::readFromMemory(text, loader, options); });
}

const char * const kTriangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
const char * const kQuad = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n";

// ---------------------------------------------------------------------------
// OBJ rules (plan section 4)
// ---------------------------------------------------------------------------

void testObjBasics()
{
    const Outcome o = parseObj(std::string(kTriangle) + "f 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ triangle parses", o))
    {
        check(s->vertices.size() == 3 && s->indices.size() == 3, "OBJ triangle: 3 vertices, 3 indices");
        check(s->indices.size() == 3 && s->indices[0] == 0 && s->indices[1] == 1 && s->indices[2] == 2,
              "OBJ triangle: indices 0,1,2");
        check(s->vertices.size() == 3 && nearNormal(vertexAt(*s, 0), 0, 0, 1),
              "OBJ flat normal of a CCW triangle is +Z");
        check(s->meshes.size() == 1 && s->primitives.size() == 1 && s->instances.size() == 1,
              "OBJ triangle: one mesh, primitive and instance");
        check(s->instances.size() == 1 && flagsAt(*s, 0) == sabercat::kMeshInstanceVisible,
              "OBJ instance is visible, not flipped");
        check(countWarnings(*s, "without usemtl") == 1, "OBJ faces without usemtl warn once");
    }

    // BOM, CRLF, CR-only line ends and tabs all parse the same triangle.
    const Outcome bom = parseObj("\xEF\xBB\xBF" + std::string(kTriangle) + "f 1 2 3\n");
    check(!bom.threw && bom.scene && bom.scene->indices.size() == 3, "OBJ: UTF-8 BOM is skipped");
    const Outcome crlf = parseObj("v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nf 1 2 3\r\n");
    check(!crlf.threw && crlf.scene && crlf.scene->indices.size() == 3, "OBJ: CRLF line ends");
    const Outcome cr = parseObj("v 0 0 0\rv 1 0 0\rv 0 1 0\rf 1 2 3\r");
    check(!cr.threw && cr.scene && cr.scene->indices.size() == 3, "OBJ: CR-only line ends");
    const Outcome tabs = parseObj("v\t0\t0\t0\nv 1\t0 0\nv 0 1 0\nf\t1\t2 3\n");
    check(!tabs.threw && tabs.scene && tabs.scene->indices.size() == 3, "OBJ: tabs separate tokens");
    const Outcome comments = parseObj("# header\nv 0 0 0 # origin\nv 1 0 0\nv 0 1 0\nf 1 2 3 # tri\n");
    check(!comments.threw && comments.scene && comments.scene->indices.size() == 3, "OBJ: '#' comments");
    const Outcome continued = parseObj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 \\\n2 3\n");
    check(!continued.threw && continued.scene && continued.scene->indices.size() == 3,
          "OBJ: backslash line continuation joins a face");
    const Outcome nul = parseObj(std::string("v 0 0 0\0\n", 9));
    expectThrow("OBJ: a NUL byte is an error", nul, "NUL byte");
    const std::string longLine = "#" + std::string((1u << 20) + 8, 'x') + "\n";
    expectThrow("OBJ: a line over 1 MiB is an error", parseObj(longLine + kTriangle), "line longer than 1 MiB");
}

void testObjNumbers()
{
    struct Bad
    {
        const char * name;
        const char * text;
        const char * needle;
    };
    const Bad bad[] = {
        {"comma decimal", "v 1,5 0 0\n", "comma decimal separator"},
        {"hexadecimal float", "v 0x1p3 0 0\n", "hexadecimal float"},
        {"Fortran D exponent", "v 1D2 0 0\n", "Fortran 'D' exponent"},
        {"nan", "v nan 0 0\n", "nan and inf are not allowed"},
        {"inf", "v inf 0 0\n", "nan and inf are not allowed"},
        {"negative inf", "v -inf 0 0\n", "nan and inf are not allowed"},
        {"out of range", "v 1e400 0 0\n", "out of range"},
        {"two decimal points", "v 1.0.0 0 0\n", "trailing characters"},
        {"trailing letters", "v 1.5z 0 0\n", "trailing characters"},
        {"lone sign", "v - 0 0\n", "is not a number"},
        {"word", "v abc 0 0\n", "is not a number"},
    };
    for (const Bad & b : bad)
    {
        const Outcome o = parseObj(b.text);
        const std::string name = std::string("OBJ number rejected: ") + b.name;
        expectThrow(name, o, "ObjReader: line 1:");
        if (o.threw)
        {
            check(contains(o.error, b.needle), name + " names the rule", "message: " + o.error);
        }
    }
    const Outcome plus = parseObj("v +1.5 -2.25 3e1\nv 0 0 0\nv 1 0 0\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ leading '+' and exponent parse", plus))
    {
        check(nearPosition(vertexAt(*s, 0), 1.5f, -2.25f, 30.0f), "OBJ '+1.5 -2.25 3e1' parses to 1.5 -2.25 30");
    }
    expectThrow("OBJ v with 2 numbers", parseObj("v 1 2\n"), "needs 3, 4 or 6 numbers");
    expectThrow("OBJ v with 7 numbers", parseObj("v 1 2 3 4 5 6 7\n"), "more than 6 numbers");

    const Outcome wOnce = parseObj(std::string(kTriangle) + "v 0 0 0 2\nv 0 0 1 2\nf 1 2 3\n");
    check(!wOnce.threw && countWarnings(*wOnce.scene, "w values other than 1") == 1,
          "OBJ: w other than 1 warns once and is ignored");
    const Outcome colors = parseObj("v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nf 1 2 3\n");
    check(!colors.threw && countWarnings(*colors.scene, "vertex colors") == 1,
          "OBJ: v x y z r g b is ignored with one warning");
}

void testObjIndices()
{
    const Outcome negative = parseObj(std::string(kTriangle) + "f -1 -2 -3\nv 9 9 9\n");
    if (const MeshScene * s = mustParse("OBJ negative indices", negative))
    {
        // Flat normals give each corner its own vertex, so the positions show the indices.
        check(s->vertices.size() == 3 && nearPosition(vertexAt(*s, 0), 0, 1, 0)
                  && nearPosition(vertexAt(*s, 1), 1, 0, 0) && nearPosition(vertexAt(*s, 2), 0, 0, 0),
              "OBJ negative indices are relative to the count at their line");
    }
    const Outcome forward = parseObj("f 1 2 3\n" + std::string(kTriangle));
    if (const MeshScene * s = mustParse("OBJ forward reference", forward))
    {
        check(s->indices.size() == 3 && s->indices[2] == 2, "OBJ positive index may refer forward");
    }
    const Outcome plus = parseObj(std::string(kTriangle) + "f +1 +2 +3\n");
    check(!plus.threw && plus.scene && plus.scene->indices.size() == 3 && plus.scene->indices[0] == 0, "OBJ '+' on an index is accepted");

    const Outcome mixedInFace = parseObj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1 2//1 3/1/1\n");
    expectThrow("OBJ mixed forms inside one face", mixedInFace, "mixed vertex forms");
    const Outcome mixedAcross = parseObj(std::string(kTriangle) + "vt 0 0\nvn 0 0 1\n"
                                         "f 1/1 2/1 3/1\nf 1//1 3//1 2//1\n");
    if (const MeshScene * s = mustParse("OBJ mixed forms across faces", mixedAcross))
    {
        check(s->indices.size() == 6, "OBJ mixed forms across faces are allowed");
    }
    expectThrow("OBJ index 0", parseObj(std::string(kTriangle) + "f 0 1 2\n"), "index 0 is invalid");
    expectThrow("OBJ index out of range", parseObj(std::string(kTriangle) + "f 1 2 4\n"), "out of range");
    expectThrow("OBJ index magnitude 2^31",
                parseObj(std::string(kTriangle) + "f 2147483648 1 2\n"), "magnitude is 2^31 or more");
    expectThrow("OBJ negative index before the first definition",
                parseObj("v 0 0 0\nf -2 -1 -1\n"), "reaches before the first definition");
    expectThrow("OBJ texture index empty after '/'", parseObj(std::string(kTriangle) + "vt 0 0\nf 1/ 2 3\n"),
                "empty texture index");
    expectThrow("OBJ too many '/' in a corner", parseObj(std::string(kTriangle) + "vt 0 0\nvn 0 0 1\nf 1/1/1/1 2 3\n"),
                "too many '/'");
    expectThrow("OBJ empty vertex index", parseObj(std::string(kTriangle) + "f // 1 2\n"), "empty vertex index");
    expectThrow("OBJ integer with a fraction", parseObj(std::string(kTriangle) + "f 1.5 2 3\n"), "is not an integer");

    const Outcome tooFew = parseObj(std::string(kTriangle) + "f 1 2\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ face with two vertices", tooFew))
    {
        check(s->indices.size() == 3, "OBJ two-vertex face is skipped");
        check(countWarnings(*s, "fewer than 3 vertices were skipped") == 1, "OBJ skipped faces warn once");
    }
}

void testObjPolygons()
{
    const Outcome pentagon = parseObj("v 0 0 0\nv 1 0 0\nv 2 1 0\nv 1 2 0\nv 0 1 0\nf 1 2 3 4 5\n");
    if (const MeshScene * s = mustParse("OBJ convex pentagon", pentagon))
    {
        check(s->indices.size() == 9, "OBJ pentagon becomes 3 triangles");
    }

    // The shorter diagonal of the quad is 1-3 here, so it splits there.
    const Outcome skewed = parseObj("v 0 0 0\nv 1 0 0\nv 10 10 0\nv 0 1 0\nf 1 2 3 4\n");
    // Triangles (P0,P1,P3) and (P1,P2,P3), in corner order.
    if (const MeshScene * s = mustParse("OBJ quad split", skewed))
    {
        check(s->vertices.size() == 6 && nearPosition(vertexAt(*s, 0), 0, 0, 0)
                  && nearPosition(vertexAt(*s, 1), 1, 0, 0) && nearPosition(vertexAt(*s, 2), 0, 1, 0)
                  && nearPosition(vertexAt(*s, 3), 1, 0, 0) && nearPosition(vertexAt(*s, 4), 10, 10, 0)
                  && nearPosition(vertexAt(*s, 5), 0, 1, 0),
              "OBJ quad splits along the shorter diagonal (1-3)");
    }
    // A tie keeps the 0-2 diagonal.
    const Outcome square = parseObj(std::string(kQuad) + "f 1 2 3 4\n");
    // Triangles (P0,P1,P2) and (P0,P2,P3).
    if (const MeshScene * s = mustParse("OBJ square quad", square))
    {
        check(s->vertices.size() == 6 && nearPosition(vertexAt(*s, 2), 1, 1, 0)
                  && nearPosition(vertexAt(*s, 3), 0, 0, 0) && nearPosition(vertexAt(*s, 4), 1, 1, 0)
                  && nearPosition(vertexAt(*s, 5), 0, 1, 0),
              "OBJ quad tie splits along 0-2");
    }

    // Self-intersecting pentagon: ear clipping fails, so it falls back to a fan.
    const Outcome bowtie = parseObj("v 0 0 0\nv 2 2 0\nv 2 0 0\nv 0 2 0\nv 1 -1 0\nf 1 2 3 4 5\n");
    if (const MeshScene * s = mustParse("OBJ self-intersecting polygon", bowtie))
    {
        check(s->indices.size() == 9, "OBJ self-intersecting polygon still yields triangles");
        check(countWarnings(*s, "fell back to a fan") == 1, "OBJ polygon fan fallback is counted once");
    }

    const Outcome repeated = parseObj(std::string(kTriangle) + "f 1 1 2\n");
    if (const MeshScene * s = mustParse("OBJ repeated index", repeated))
    {
        check(s->indices.empty() && countWarnings(*s, "zero-area triangles were dropped") == 1,
              "OBJ repeated-index triangle is dropped and counted");
    }
    const Outcome collinear = parseObj("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ collinear triangle", collinear))
    {
        check(s->indices.empty() && countWarnings(*s, "zero-area triangles") == 1,
              "OBJ collinear triangle is dropped");
    }
    // The octagon limit: a 5-gon is refused when maxPolygonVertices is 4.
    MeshReadOptions small;
    small.maxPolygonVertices = 4;
    expectThrow("OBJ polygon over maxPolygonVertices",
                parseObj("v 0 0 0\nv 1 0 0\nv 2 1 0\nv 1 2 0\nv 0 1 0\nf 1 2 3 4 5\n", {}, small),
                "exceeds maxPolygonVertices");
}

void testObjNormals()
{
    const Outcome unit = parseObj(std::string(kTriangle) + "vn 0 0 5\nf 1//1 2//1 3//1\n");
    if (const MeshScene * s = mustParse("OBJ vn normalized", unit))
    {
        check(nearNormal(vertexAt(*s, 0), 0, 0, 1) && nearNormal(vertexAt(*s, 2), 0, 0, 1),
              "OBJ vn is normalized");
    }
    const Outcome zeroVn = parseObj(std::string(kTriangle) + "vn 0 0 0\nf 1//1 2//1 3//1\n");
    if (const MeshScene * s = mustParse("OBJ zero vn", zeroVn))
    {
        check(nearNormal(vertexAt(*s, 1), 0, 0, 1), "OBJ zero-length vn is replaced by the face normal");
    }

    // Two triangles folded at the origin. Triangle 1 has normal +Z, triangle 2 has -X.
    const std::string fold = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 -1\n";
    const Outcome smooth = parseObj(fold + "s 1\nf 1 2 3\nf 1 3 4\n");
    if (const MeshScene * s = mustParse("OBJ smoothing group", smooth))
    {
        const float r = 0.70710678f;
        check(s->indices.size() == 6 && s->indices[3] == s->indices[0],
              "OBJ smoothing shares the origin vertex across triangles");
        check(nearNormal(vertexAt(*s, 0), -r, 0, r), "OBJ smooth normal is area-weighted (origin)");
        check(nearNormal(vertexAt(*s, 2), -r, 0, r), "OBJ smooth normal is area-weighted (shared edge vertex)");
        check(nearNormal(vertexAt(*s, 3), -1, 0, 0), "OBJ smooth normal of a lone vertex");
    }
    const Outcome flat = parseObj(fold + "s off\nf 1 2 3\nf 1 3 4\n");
    if (const MeshScene * s = mustParse("OBJ s off", flat))
    {
        check(s->vertices.size() == 6 && nearNormal(vertexAt(*s, 0), 0, 0, 1) && nearNormal(vertexAt(*s, 3), -1, 0, 0),
              "OBJ 's off' gives flat normals and no sharing");
    }
    const Outcome zeroGroup = parseObj(fold + "s 0\nf 1 2 3\nf 1 3 4\n");
    if (const MeshScene * s = mustParse("OBJ s 0", zeroGroup))
    {
        check(s->vertices.size() == 6, "OBJ 's 0' is flat");
    }
    expectThrow("OBJ s without a group", parseObj(fold + "s\nf 1 2 3\n"), "s needs a smoothing group");
    expectThrow("OBJ smoothing group out of range", parseObj(fold + "s 4294967296\nf 1 2 3\n"),
                "smoothing group is out of range");
}

void testObjStructure()
{
    const Outcome twoObjects = parseObj(std::string(kTriangle) + "o A\nf 1 2 3\no B\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ two objects", twoObjects))
    {
        check(s->meshes.size() == 2 && s->meshes[0].name == "A" && s->meshes[1].name == "B",
              "OBJ each 'o' starts a named mesh");
        check(s->instances.size() == 2 && s->instances[1].mesh == 1,
              "OBJ one identity instance per mesh");
    }
    const Outcome groups = parseObj(std::string(kTriangle) + "f 1 2 3\ng a\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ g boundaries", groups))
    {
        check(s->primitives.size() == 2 && s->meshes.size() == 1,
              "OBJ 'g' splits primitives but not meshes");
    }
    const Files mtl = {{"m.mtl", "newmtl A\nKd 1 0 0\nnewmtl B\nKd 0 1 0\n"}};
    const Outcome usemtl = parseObj("mtllib m.mtl\n" + std::string(kTriangle)
                                        + "usemtl A\nf 1 2 3\nusemtl B\nf 1 2 3\n",
                                    mtl);
    if (const MeshScene * s = mustParse("OBJ usemtl", usemtl))
    {
        check(s->primitives.size() == 2, "OBJ each usemtl splits a primitive");
        check(s->primitives.size() == 2 && materialOfPrimitive(*s, 0).name == "A"
                  && materialOfPrimitive(*s, 1).name == "B",
              "OBJ usemtl primitives reference their materials");
    }
    const Outcome undefinedMaterial = parseObj(std::string(kTriangle) + "usemtl Nope\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ undefined usemtl", undefinedMaterial))
    {
        check(countWarnings(*s, "is not defined by any loaded MTL file") == 1,
              "OBJ usemtl of an undefined material warns and uses the default");
    }
    const Outcome emptyObject = parseObj(std::string(kTriangle) + "o\nf 1 2 3\n");
    check(!emptyObject.threw && emptyObject.scene && emptyObject.scene->meshes.size() == 1,
          "OBJ 'o' with no name is still a mesh");
}

void testObjStatements()
{
    const Outcome ignored = parseObj(std::string(kTriangle) + "f 1 2 3\nvp 0 0\nvp 1 1\nl 1 2\nl 2 3\n"
                                     "curv 0 1 1 2\nsurf 0 1 0 1 1 1 1\nmg 1 0.5\nzork 1\nzork 2\n");
    if (const MeshScene * s = mustParse("OBJ ignored and unknown statements", ignored))
    {
        check(countWarnings(*s, "statement 'vp' is not supported") == 1, "OBJ 'vp' warns once");
        check(countWarnings(*s, "statement 'l' is not supported") == 1, "OBJ 'l' warns once");
        check(countWarnings(*s, "statement 'curv' is not supported") == 1, "OBJ 'curv' warns once");
        check(countWarnings(*s, "statement 'surf' is not supported") == 1, "OBJ 'surf' warns once");
        check(countWarnings(*s, "statement 'mg' is not supported") == 1, "OBJ 'mg' warns once");
        check(countWarnings(*s, "unknown statement 'zork' is ignored") == 1, "OBJ unknown keyword warns once");
    }
}

void testObjLimits()
{
    MeshReadOptions vertices;
    vertices.maxVertices = 2;
    expectThrow("OBJ maxVertices", parseObj(kTriangle, {}, vertices), "vertex count exceeds maxVertices");

    MeshReadOptions triangles;
    triangles.maxTriangles = 1;
    expectThrow("OBJ maxTriangles", parseObj(std::string(kQuad) + "f 1 2 3\nf 1 3 4\n", {}, triangles),
                "triangle count exceeds maxTriangles");

    const Files twoMaterials = {{"m.mtl", "newmtl A\nnewmtl B\n"}};
    MeshReadOptions materials;
    materials.maxMaterials = 1;
    expectThrow("OBJ maxMaterials", parseObj("mtllib m.mtl\n", twoMaterials, materials),
                "material count exceeds maxMaterials");

    const Files textured = {{"m.mtl", "newmtl A\nmap_Kd t.png\n"}, {"t.png", toText(makeTestPng())}};
    MeshReadOptions noTextures;
    noTextures.maxTextures = 0;
    expectThrow("OBJ maxTextures", parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n",
                                            textured, noTextures),
                "texture count exceeds maxTextures");

    MeshReadOptions totalBytes;
    totalBytes.maxTotalTextureBytes = 15; // the 2x2 texture is 16 bytes
    expectThrow("OBJ maxTotalTextureBytes", parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n",
                                                     textured, totalBytes),
                "total texture bytes exceed maxTotalTextureBytes");

    MeshReadOptions dimension;
    dimension.maxTextureDimension = 1;
    const Outcome dimensionOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n",
                                              textured, dimension);
    if (const MeshScene * s = mustParse("OBJ texture over maxTextureDimension", dimensionOutcome))
    {
        check(countWarnings(*s, "failed to decode") == 1 && s->textures.empty(),
              "OBJ texture over maxTextureDimension falls back to the factor with a warning");
    }
    MeshReadOptions pixels;
    pixels.maxTexturePixels = 3; // the 2x2 texture has 4 pixels
    const Outcome pixelOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n",
                                          textured, pixels);
    if (const MeshScene * s = mustParse("OBJ texture over maxTexturePixels", pixelOutcome))
    {
        check(countWarnings(*s, "failed to decode") == 1 && s->textures.empty(),
              "OBJ texture over maxTexturePixels falls back with a warning");
    }

    const Files huge = {{"big.mtl", std::string((64u << 20) + 1, '\n')}};
    const Outcome hugeOutcome = parseObj("mtllib big.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", huge);
    if (const MeshScene * s = mustParse("OBJ MTL over 64 MiB", hugeOutcome))
    {
        check(countWarnings(*s, "exceeds 64 MiB and is skipped") == 1, "OBJ MTL over 64 MiB is skipped with a warning");
    }
}

void testMtl()
{
    const Files base = {{"m.mtl", "newmtl A\nKd 0.1 0.2 0.3\nd 0.5\n"}};
    const Outcome blend = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", base);
    if (const MeshScene * s = mustParse("MTL Kd and d", blend))
    {
        const sabercat::Material m = materialOfPrimitive(*s, 0);
        check(closeTo(m.baseColorFactor.x, 0.1f) && closeTo(m.baseColorFactor.y, 0.2f)
                  && closeTo(m.baseColorFactor.z, 0.3f) && closeTo(m.baseColorFactor.w, 0.5f),
              "MTL Kd gives the base color and d gives alpha");
        check(m.alphaMode == AlphaMode::Blend, "MTL d below 1 is BLEND");
    }
    const Files tr = {{"m.mtl", "newmtl A\nTr 0.25\n"}};
    const Outcome trOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", tr);
    if (const MeshScene * s = mustParse("MTL Tr", trOutcome))
    {
        const sabercat::Material m = materialOfPrimitive(*s, 0);
        check(closeTo(m.baseColorFactor.w, 0.75f) && m.alphaMode == AlphaMode::Blend,
              "MTL Tr = 0.25 gives alpha 0.75 (BLEND)");
    }
    const Files mapD = {{"m.mtl", "newmtl A\nd 1\nmap_d a.png\n"}, {"a.png", toText(makeTestPng())}};
    const Outcome mask = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", mapD);
    if (const MeshScene * s = mustParse("MTL map_d", mask))
    {
        const sabercat::Material m = materialOfPrimitive(*s, 0);
        check(m.alphaMode == AlphaMode::Mask && closeTo(m.alphaCutoff, 0.5f), "MTL map_d with d 1 is MASK at 0.5");
        check(s->textures.size() == 1 && m.baseColorTexture.texture == 0,
              "MTL map_d alone makes an alpha texture");
    }
    const Files both = {{"m.mtl", "newmtl A\nmap_Kd c.png\nmap_d a.png\n"},
                        {"c.png", toText(makeTestPng())},
                        {"a.png", toText(makeTestPng())}};
    const Outcome combined = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", both);
    if (const MeshScene * s = mustParse("MTL map_Kd with map_d", combined))
    {
        check(s->textures.size() == 1 && s->textures[0].width == 2 && s->textures[0].rgba8.size() == 16,
              "MTL map_Kd and map_d combine into one RGBA texture");
    }
    const Files spaced = {{"m.mtl", "newmtl A\nmap_Kd -o 0 0 0 -s 1 1 1 tex name.png\n"},
                          {"tex name.png", toText(makeTestPng())}};
    const Outcome spacedOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", spaced);
    if (const MeshScene * s = mustParse("MTL map_Kd with options and a spaced name", spacedOutcome))
    {
        check(s->textures.size() == 1, "MTL texture options are skipped and the name keeps its spaces");
    }
    const Files unknownOption = {{"m.mtl", "newmtl A\nmap_Kd -zz tex.png\n"}, {"tex.png", toText(makeTestPng())}};
    const Outcome unknownOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n",
                                            unknownOption);
    if (const MeshScene * s = mustParse("MTL unknown texture option", unknownOutcome))
    {
        check(countWarnings(*s, "texture option '-zz' is not known") == 1 && s->textures.size() == 1,
              "MTL unknown texture option warns and the name still resolves");
    }
    const Files unsupported = {{"m.mtl", "newmtl A\nKa 1 1 1\nKs 0 0 0\nillum 2\nmap_Ks s.png\n"}};
    const Outcome unsupportedOutcome = parseObj("mtllib m.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", unsupported);
    if (const MeshScene * s = mustParse("MTL unsupported keys", unsupportedOutcome))
    {
        check(countWarnings(*s, "MTL keys not supported in 1.2 are ignored: Ka, Ks, illum, map_Ks") == 1,
              "MTL unsupported keys warn once per file, listed");
    }
    const Files pbr = {{"m.mtl", "newmtl A\nPm 0.7\nPr 0.3\n"}};
    const Outcome pbrOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", pbr);
    if (const MeshScene * s = mustParse("MTL Pm and Pr", pbrOutcome))
    {
        const sabercat::Material m = materialOfPrimitive(*s, 0);
        check(closeTo(m.metallicFactor, 0.7f) && closeTo(m.roughnessFactor, 0.3f), "MTL Pm and Pr set metallic and roughness");
    }
    const Files shiny = {{"m.mtl", "newmtl A\nNs 30\n"}};
    const Outcome shinyOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", shiny);
    if (const MeshScene * s = mustParse("MTL Ns", shinyOutcome))
    {
        check(closeTo(materialOfPrimitive(*s, 0).roughnessFactor, 0.25f),
              "MTL Ns without Pr gives roughness sqrt(2/(Ns+2))");
    }
    const Files plain = {{"m.mtl", "newmtl A\n"}};
    const Outcome plainOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", plain);
    if (const MeshScene * s = mustParse("MTL defaults", plainOutcome))
    {
        const sabercat::Material m = materialOfPrimitive(*s, 0);
        check(closeTo(m.roughnessFactor, 1.0f) && closeTo(m.metallicFactor, 0.0f) && closeTo(m.baseColorFactor.x, 0.8f),
              "MTL with no color or PBR keys uses roughness 1, metallic 0, base 0.8");
    }
    const Files emissive = {{"m.mtl", "newmtl A\nKe 0.5 0.25 0\n"}};
    const Outcome emissiveOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", emissive);
    if (const MeshScene * s = mustParse("MTL Ke", emissiveOutcome))
    {
        const glm::vec3 e = materialOfPrimitive(*s, 0).emissiveFactor;
        check(closeTo(e.x, 0.5f) && closeTo(e.y, 0.25f) && closeTo(e.z, 0.0f), "MTL Ke gives emissive");
    }
    const Files spectral = {{"m.mtl", "newmtl A\nKd spectral s.rfl\n"}};
    const Outcome spectralOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", spectral);
    if (const MeshScene * s = mustParse("MTL spectral Kd", spectralOutcome))
    {
        check(countWarnings(*s, "spectral or xyz colors") == 1
                  && closeTo(materialOfPrimitive(*s, 0).baseColorFactor.x, 0.8f),
              "MTL spectral Kd warns and keeps the default color");
    }
    const Files dOnly = {{"m.mtl", "newmtl A\nd\n"}};
    expectThrow("MTL d without a value", parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", dOnly),
                "missing value");
    const Files kdShort = {{"m.mtl", "newmtl A\nKd 1 0\n"}};
    expectThrow("MTL Kd with two numbers", parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", kdShort),
                "color needs three numbers");
    expectThrow("MTL newmtl without a name", parseObj("mtllib m.mtl\n" + std::string(kTriangle) + "f 1 2 3\n",
                                                      {{"m.mtl", "newmtl\n"}}),
                "newmtl needs a name");
    const Files nulMtl = {{"m.mtl", std::string("newmtl A\0\n", 10)}};
    expectThrow("MTL with a NUL byte", parseObj("mtllib m.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", nulMtl),
                "NUL byte");
    const Files early = {{"m.mtl", "Kd 1 0 0\nnewmtl A\n"}};
    const Outcome earlyOutcome = parseObj("mtllib m.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", early);
    if (const MeshScene * s = mustParse("MTL statement before newmtl", earlyOutcome))
    {
        check(countWarnings(*s, "before the first newmtl") == 1, "MTL statements before newmtl warn once");
    }
    const Files noMap = {{"m.mtl", "newmtl A\nmap_Kd\nmap_d\n"}};
    const Outcome noMapOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", noMap);
    if (const MeshScene * s = mustParse("MTL map_Kd without a file", noMapOutcome))
    {
        check(countWarnings(*s, "map_Kd has no file name") == 1 && countWarnings(*s, "map_d has no file name") == 1,
              "MTL map_Kd and map_d without a file name warn");
    }

    const Outcome missing = parseObj("mtllib missing.mtl\n" + std::string(kTriangle) + "f 1 2 3\n");
    if (const MeshScene * s = mustParse("mtllib missing", missing))
    {
        check(countWarnings(*s, "missing or rejected; default materials apply") == 1,
              "mtllib of a missing file warns and uses the default materials");
    }
    const Files pair = {{"a.mtl", "newmtl A\n"}, {"b.mtl", "newmtl B\n"}};
    const Outcome split = parseObj("mtllib a.mtl b.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", pair);
    if (const MeshScene * s = mustParse("mtllib with two names", split))
    {
        bool hasA = false;
        bool hasB = false;
        for (const sabercat::Material & m : s->materials)
        {
            hasA = hasA || m.name == "A";
            hasB = hasB || m.name == "B";
        }
        check(hasA && hasB && countWarnings(*s, "missing or rejected") == 0,
              "mtllib of two names on one line loads both files");
    }
    const Files spacedName = {{"my lib.mtl", "newmtl L\n"}};
    const Outcome spacedOutcome2 = parseObj("mtllib my lib.mtl\n" + std::string(kTriangle) + "f 1 2 3\n", spacedName);
    if (const MeshScene * s = mustParse("mtllib with a spaced file name", spacedOutcome2))
    {
        bool hasL = false;
        for (const sabercat::Material & m : s->materials)
        {
            hasL = hasL || m.name == "L";
        }
        check(hasL, "mtllib takes the whole rest of the line when that file exists");
    }
}

void testObjTextures()
{
    // A textured material on faces without vt: the UVs are zero, with one warning.
    const Files textured = {{"m.mtl", "newmtl A\nmap_Kd t.png\n"}, {"t.png", toText(makeTestPng())}};
    const Outcome noUv = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", textured);
    if (const MeshScene * s = mustParse("OBJ textured faces without vt", noUv))
    {
        check(countWarnings(*s, "have no texture coordinates") == 1 && vertexAt(*s, 1).uv0[0] == 0.0f,
              "OBJ faces without vt on a textured material warn once and use UV (0,0)");
        check(s->textures.size() == 1 && s->textures[0].width == 2 && s->textures[0].height == 2,
              "OBJ texture decodes through the loader");
    }
    const Files broken = {{"m.mtl", "newmtl A\nmap_Kd t.png\n"}, {"t.png", "not an image"}};
    const Outcome brokenOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", broken);
    if (const MeshScene * s = mustParse("OBJ bad texture", brokenOutcome))
    {
        check(countWarnings(*s, "failed to decode") == 1 && s->textures.empty()
                  && materialOfPrimitive(*s, 0).baseColorTexture.texture == -1,
              "OBJ bad texture warns and the material uses its factor");
    }
    const Files gone = {{"m.mtl", "newmtl A\nmap_Kd missing.png\n"}};
    const Outcome goneOutcome = parseObj("mtllib m.mtl\nusemtl A\n" + std::string(kTriangle) + "f 1 2 3\n", gone);
    if (const MeshScene * s = mustParse("OBJ missing texture", goneOutcome))
    {
        check(countWarnings(*s, "is missing or rejected; the material uses its factor") == 1,
              "OBJ missing texture warns and uses the factor");
    }
}

// Writes an OBJ with its MTL and texture into the scratch folder and reads it by path.
void testObjFiles()
{
    const fs::path folder = g_scratch / "objfiles";
    writeFile(folder / "tex.png", makeTestPng());
    writeFile(folder / "mat.mtl", "newmtl m\nmap_Kd tex.png\n");
    writeFile(folder / "scene.obj", "mtllib mat.mtl\nusemtl m\n" + std::string(kTriangle) + "vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n");
    const auto loaded = attempt([&] { return ObjReader::read((folder / "scene.obj").string()); });
    if (const MeshScene * s = mustParse("OBJ read by path with MTL and texture", loaded))
    {
        check(s->textures.size() == 1 && materialOfPrimitive(*s, 0).baseColorTexture.texture == 0,
              "OBJ read resolves MTL and textures beside the file");
    }

    writeFile(g_scratch / "evil_outside.mtl", "newmtl evil\n");
    writeFile(folder / "escape.obj", "mtllib ../../evil_outside.mtl\n" + std::string(kTriangle) + "f 1 2 3\n");
    const auto escape = attempt([&] { return ObjReader::read((folder / "escape.obj").string()); });
    if (const MeshScene * s = mustParse("OBJ read with an escaping mtllib", escape))
    {
        bool hasEvil = false;
        for (const sabercat::Material & m : s->materials)
        {
            hasEvil = hasEvil || m.name == "evil";
        }
        check(!hasEvil && countWarnings(*s, "missing or rejected") == 1,
              "OBJ mtllib that escapes the scene folder is rejected with a warning");
    }

    MeshReadOptions tiny;
    tiny.maxFileBytes = 10;
    const auto big = attempt([&] { return ObjReader::read((folder / "scene.obj").string(), tiny); });
    expectThrow("OBJ read refuses a file over maxFileBytes", big, "exceeds maxFileBytes");
    const auto absent = attempt([&] { return ObjReader::read((folder / "none.obj").string()); });
    expectThrow("OBJ read names a missing file", absent, "cannot open file");
}

void testObjMutations()
{
    // Seeds are fixed, so a failure reproduces on every machine.
    const std::string seedObj =
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvn 0 0 1\nusemtl a\n"
        "f 1/1/1 2/2/1 3/1/1\ns 1\nf -3 -2 -1\no b\ng c\nl 1 2\n";
    const std::string seedMtl = "newmtl a\nKd 0.1 0.2 0.3\nd 0.5\nmap_Kd t.png\nNs 30\nPr 0.4\nKa 1 1 1\nTr 0.2\n";
    const Files withSeedMtl = {{"m.mtl", seedMtl}, {"t.png", toText(makeTestPng())}};
    check(!parseObj(seedObj, withSeedMtl).threw, "mutation seed OBJ parses before mutation");

    int crashes = 0;
    int outcomes = 0;
    auto run = [&](const std::string & text, const Files & files)
    {
        try
        {
            parseObj(text, files);
            ++outcomes;
        }
        catch (const std::exception &)
        {
            ++outcomes;
        }
        catch (...)
        {
            ++crashes;
        }
    };
    for (std::size_t n = 0; n <= seedObj.size(); ++n)
    {
        run(seedObj.substr(0, n), withSeedMtl);
    }
    std::mt19937 rng(20261130u);
    for (int i = 0; i < 1500; ++i)
    {
        std::string text = seedObj;
        const std::size_t at = rng() % text.size();
        text[at] = static_cast<char>(rng() & 0xFF);
        run(text, withSeedMtl);
    }
    check(crashes == 0, "OBJ mutation loop: every truncation and 1500 byte flips return or throw std::exception",
          std::to_string(crashes) + " non-std exceptions");

    // The MTL file itself: every truncation and seeded flips, read through an OBJ.
    crashes = 0;
    outcomes = 0;
    const std::string mtlObj = "mtllib m.mtl\nusemtl a\n" + std::string(kTriangle) + "f 1 2 3\n";
    auto runMtl = [&](const std::string & mtlText)
    {
        const Files files = {{"m.mtl", mtlText}, {"t.png", toText(makeTestPng())}};
        try
        {
            parseObj(mtlObj, files);
            ++outcomes;
        }
        catch (const std::exception &)
        {
            ++outcomes;
        }
        catch (...)
        {
            ++crashes;
        }
    };
    for (std::size_t n = 0; n <= seedMtl.size(); ++n)
    {
        runMtl(seedMtl.substr(0, n));
    }
    for (int i = 0; i < 1500; ++i)
    {
        std::string text = seedMtl;
        const std::size_t at = rng() % text.size();
        text[at] = static_cast<char>(rng() & 0xFF);
        runMtl(text);
    }
    check(crashes == 0, "MTL mutation loop: every truncation and 1500 byte flips return or throw std::exception",
          std::to_string(crashes) + " non-std exceptions");
}

// ---------------------------------------------------------------------------
// Limits and text rules that need no fixture folder
// ---------------------------------------------------------------------------

void testLocale()
{
    const char * saved = std::setlocale(LC_ALL, nullptr);
    const std::string savedName = saved != nullptr ? saved : "C";
    if (std::setlocale(LC_ALL, "de-DE") == nullptr)
    {
        skip("OBJ parses '1.5' under de-DE", "the de-DE locale is not installed on this machine");
        return;
    }
    const Outcome o = parseObj("v 0 0 0\nv 1.5 0 0\nv 0 2.5 0\nf 1 2 3\n");
    if (const MeshScene * s = mustParse("OBJ under de-DE", o))
    {
        check(closeTo(vertexAt(*s, 1).position[0], 1.5f, 0.0f) && closeTo(vertexAt(*s, 2).position[1], 2.5f, 0.0f),
              "OBJ parses '1.5' as 1.5 under de-DE");
    }
    expectThrow("OBJ under de-DE still refuses a comma decimal", parseObj("v 1,5 0 0\n"), "comma decimal separator");
    std::setlocale(LC_ALL, savedName.c_str());
}

// ---------------------------------------------------------------------------
// Asset path helper (src/renderer/asset_path.h)
// ---------------------------------------------------------------------------

bool makeDirectoryLink(const fs::path & link, const fs::path & target)
{
    std::error_code ec;
    fs::create_directory_symlink(target, link, ec);
    if (!ec)
    {
        return true;
    }
#ifdef _WIN32
    // A junction needs no privilege, so it is the fallback when symlinks are refused.
    const std::string command =
        "cmd /c mklink /J \"" + link.string() + "\" \"" + target.string() + "\" >nul 2>&1";
    return std::system(command.c_str()) == 0 && fs::exists(link, ec);
#else
    return false;
#endif
}

void testAssetPath()
{
    const fs::path base = g_scratch / "scene";
    fs::create_directories(base);
    auto accepted = [&](const std::string & name, const std::string & reference, bool percent, bool allowOutside)
    {
        std::string error;
        const fs::path result = sabercat::resolveAssetPath(base, reference, allowOutside, percent, error);
        check(!result.empty() && error.empty(), name, error);
    };
    auto rejected = [&](const std::string & name, const std::string & reference, bool percent, bool allowOutside)
    {
        std::string error;
        const fs::path result = sabercat::resolveAssetPath(base, reference, allowOutside, percent, error);
        check(result.empty() && !error.empty(), name, result.empty() ? "no error text" : "accepted");
    };

    accepted("asset path: a plain relative name is accepted", "tex/a.png", false, false);
    accepted("asset path: a leading ./ is accepted", "./a.png", false, false);
    accepted("asset path: a .. that stays inside is accepted", "a/../b.png", false, false);
    accepted("asset path: percent-decoded name is accepted", "%41.png", true, false);

    rejected("asset path: parent traversal", "../x.png", false, false);
    rejected("asset path: traversal after a folder", "a/../../x.png", false, false);
    rejected("asset path: percent-decoded traversal", "%2e%2e/x.png", true, false);
    rejected("asset path: percent-decoded traversal with a slash", "%2e%2e%2fx.png", true, false);
    rejected("asset path: truncated percent escape", "%2", true, false);
    rejected("asset path: invalid percent escape", "%zz.png", true, false);
    rejected("asset path: absolute POSIX-style path", "/etc/x.png", false, false);
    rejected("asset path: backslash root", "\\x.png", false, false);
    rejected("asset path: UNC path", "\\\\server\\share\\x.png", false, false);
    // Drive names are split across literals: they are rejection inputs, not local paths.
    rejected("asset path: drive-relative name", "C" ":x.png", false, false);
    rejected("asset path: drive-absolute name", "C" ":/x.png", false, false);
    rejected("asset path: alternate data stream", "tex.png:stream", false, false);
    rejected("asset path: \\\\?\\ prefix", "\\\\?\\" "C" ":\\x.png", false, false);
    rejected("asset path: \\\\.\\ device prefix", "\\\\.\\COM1", false, false);
    rejected("asset path: CON device name", "CON", false, false);
    rejected("asset path: AUX device name with extension", "aux.txt", false, false);
    rejected("asset path: COM1 device name", "com1.png", false, false);
    rejected("asset path: LPT9 in a folder", "lpt9/x.bin", false, false);
    rejected("asset path: NUL in a folder", "nul/x.png", false, false);
    rejected("asset path: http scheme", "http://example.com/x.png", false, false);
    rejected("asset path: file scheme", "file:///x.png", false, false);
    rejected("asset path: empty name", "", false, false);
    rejected("asset path: empty component", "a//b.png", false, false);
    rejected("asset path: trailing separator", "a/", false, false);
    rejected("asset path: embedded NUL", std::string("x\0y.png", 7), false, false);
    rejected("asset path: absolute stays rejected with allowOutside", "/etc/x.png", false, true);

    accepted("asset path: allowOutside admits a leading ..", "../x.png", false, true);
    rejected("asset path: allowOutside does not admit UNC", "\\\\server\\share\\x.png", false, true);

    // A directory link inside the scene folder that points outside it.
    const fs::path outside = g_scratch / "outside";
    writeFile(outside / "secret.png", "x");
    const fs::path link = base / "escape";
    if (!makeDirectoryLink(link, outside))
    {
        skip("asset path: a junction or symlink escape", "cannot create a directory link in the scratch folder");
        return;
    }
    rejected("asset path: a junction or symlink escape is rejected", "escape/secret.png", false, false);
    accepted("asset path: the same link is admitted with allowOutside", "escape/secret.png", false, true);
    std::error_code ec;
    fs::remove(link, ec); // the link only, never its target
}

// ---------------------------------------------------------------------------
// glTF triangle reading
// ---------------------------------------------------------------------------

void testGltfIndexTypes()
{
    Single s;
    s.positions = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
    s.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    s.indices = {0, 1, 2, 0, 2, 3};
    s.indexed = true;

    s.indexType = kUnsignedByte;
    const Outcome u8 = readGlb("u8", singleGlb(s));
    if (const MeshScene * m = mustParse("glTF TRIANGLES u8 indices", u8))
    {
        check(m->indices == s.indices && m->vertices.size() == 4 && m->primitives.size() == 1,
              "glTF TRIANGLES with u8 indices");
    }
    s.indexType = kUnsignedShort;
    const Outcome u16 = readGlb("u16", singleGlb(s));
    if (const MeshScene * m = mustParse("glTF TRIANGLES u16 indices", u16))
    {
        check(m->indices == s.indices, "glTF TRIANGLES with u16 indices");
    }
    s.indexType = kUnsignedInt;
    const Outcome u32 = readGlb("u32", singleGlb(s));
    if (const MeshScene * m = mustParse("glTF TRIANGLES u32 indices", u32))
    {
        check(m->indices == s.indices, "glTF TRIANGLES with u32 indices");
    }

    Single strip;
    strip.positions = s.positions;
    strip.normals = s.normals;
    strip.mode = 5;
    const Outcome stripOutcome = readGlb("strip", singleGlb(strip));
    if (const MeshScene * m = mustParse("glTF TRIANGLE_STRIP", stripOutcome))
    {
        const std::vector<uint32_t> expected = {0, 1, 2, 2, 1, 3};
        check(m->indices == expected, "glTF TRIANGLE_STRIP alternates the winding");
    }
    Single fan = strip;
    fan.mode = 6;
    const Outcome fanOutcome = readGlb("fan", singleGlb(fan));
    if (const MeshScene * m = mustParse("glTF TRIANGLE_FAN", fanOutcome))
    {
        const std::vector<uint32_t> expected = {0, 1, 2, 0, 2, 3};
        check(m->indices == expected, "glTF TRIANGLE_FAN");
    }
    Single plain;
    plain.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const Outcome flat = readGlb("flat", singleGlb(plain));
    if (const MeshScene * m = mustParse("glTF non-indexed TRIANGLES", flat))
    {
        check(m->vertices.size() == 3 && m->indices.size() == 3 && nearNormal(vertexAt(*m, 0), 0, 0, 1),
              "glTF non-indexed TRIANGLES with flat normals");
    }
    Single stripFlat;
    stripFlat.positions = s.positions;
    stripFlat.mode = 5;
    const Outcome stripFlatOutcome = readGlb("stripflat", singleGlb(stripFlat));
    if (const MeshScene * m = mustParse("glTF strip without normals", stripFlatOutcome))
    {
        // Corners of triangle 2 are source 2, 1, 3 in that order.
        check(m->vertices.size() == 6 && nearPosition(vertexAt(*m, 3), 1, 1, 0) && nearPosition(vertexAt(*m, 5), 0, 1, 0),
              "glTF strip without normals keeps its winding in the flat corners");
    }

    Single shortStrip;
    shortStrip.positions = {0, 0, 0, 1, 0, 0};
    shortStrip.mode = 5;
    const Outcome shortOutcome = readGlb("shortstrip", singleGlb(shortStrip));
    if (const MeshScene * m = mustParse("glTF strip with two vertices", shortOutcome))
    {
        check(m->primitives.empty() && countWarnings(*m, "fewer than 3 vertices") == 1,
              "glTF strip with fewer than 3 vertices has no triangles, with a warning");
    }

    Single outOfRange = s;
    outOfRange.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    outOfRange.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1};
    outOfRange.indices = {0, 1, 5};
    outOfRange.indexType = kUnsignedByte;
    expectThrow("glTF index out of range", readGlb("oob", singleGlb(outOfRange)), "outside the 3 vertices");
}

void testGltfQuantizedAndSparse()
{
    // KHR_mesh_quantization: POSITION as non-normalized SHORT values.
    Bin bin;
    const std::vector<int16_t> shorts = {0, 0, 0, 100, 0, 0, 0, 100, 0};
    const std::size_t offset = bin.add(shorts.data(), shorts.size() * sizeof(int16_t), 2);
    const std::string json = documentJson("\"KHR_mesh_quantization\"", viewJson(offset, shorts.size() * 2),
                                          accessorJson(0, 5122, 3, "VEC3"),
                                          "{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}",
                                          "{\"mesh\":0}", "0", bin.bytes.size());
    const Outcome quantized = readGlb("quantized", makeGlb(json, bin.bytes));
    if (const MeshScene * m = mustParse("glTF KHR_mesh_quantization", quantized))
    {
        check(m->vertices.size() == 3 && nearPosition(vertexAt(*m, 1), 100, 0, 0),
              "glTF KHR_mesh_quantization reads SHORT POSITION as plain values");
    }

    // Sparse: vertex 1 of a three-vertex base is replaced by (2, 2, 0).
    Bin sparse;
    const std::vector<float> base = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const std::size_t baseOffset = sparse.floats(base);
    const std::vector<uint8_t> index = {1};
    const std::size_t indexOffset = sparse.add(index.data(), index.size(), 1);
    const std::vector<float> value = {2, 2, 0};
    const std::size_t valueOffset = sparse.floats(value);
    const std::string sparseAccessor =
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"sparse\":{\"count\":1,"
        "\"indices\":{\"bufferView\":1,\"componentType\":5121},\"values\":{\"bufferView\":2}}}";
    const std::string views = viewJson(baseOffset, base.size() * 4) + "," + viewJson(indexOffset, 1) + ","
                              + viewJson(valueOffset, value.size() * 4);
    const std::string sparseJson = documentJson("", views, sparseAccessor,
                                                "{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}",
                                                "{\"mesh\":0}", "0", sparse.bytes.size());
    const Outcome sparseOutcome = readGlb("sparse", makeGlb(sparseJson, sparse.bytes));
    if (const MeshScene * m = mustParse("glTF sparse POSITION", sparseOutcome))
    {
        check(m->vertices.size() == 3 && nearPosition(vertexAt(*m, 1), 2, 2, 0),
              "glTF sparse accessor substitutes the listed element");
    }
}

void testGltfNormalsAndInstances()
{
    Single noNormals;
    noNormals.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const Outcome missing = readGlb("nonormal", singleGlb(noNormals));
    if (const MeshScene * m = mustParse("glTF missing NORMAL", missing))
    {
        check(nearNormal(vertexAt(*m, 2), 0, 0, 1), "glTF missing NORMAL gives flat face normals");
    }
    Single zeroNormals;
    zeroNormals.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    zeroNormals.normals = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    zeroNormals.indexed = false;
    const Outcome zero = readGlb("zeronormal", singleGlb(zeroNormals));
    if (const MeshScene * m = mustParse("glTF zero NORMAL", zero))
    {
        check(countWarnings(*m, "recomputed from the faces") == 1 && nearNormal(vertexAt(*m, 0), 0, 0, 1),
              "glTF zero-length NORMAL is repaired from the faces with one warning");
    }

    Single mirrored;
    mirrored.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    mirrored.nodes = "{\"mesh\":0,\"scale\":[-1,1,1]}";
    const Outcome flip = readGlb("mirrored", singleGlb(mirrored));
    if (const MeshScene * m = mustParse("glTF det<0 instance", flip))
    {
        check(m->instances.size() == 1 && (flagsAt(*m, 0) & sabercat::kMeshInstanceFlipWinding) != 0
                  && (flagsAt(*m, 0) & sabercat::kMeshInstanceVisible) != 0,
              "glTF det<0 instance is flagged for a flipped winding");
    }
    Single plainNode = mirrored;
    plainNode.nodes = "{\"mesh\":0}";
    const Outcome noFlip = readGlb("unmirrored", singleGlb(plainNode));
    if (const MeshScene * m = mustParse("glTF det>0 instance", noFlip))
    {
        check(m->instances.size() == 1 && (flagsAt(*m, 0) & sabercat::kMeshInstanceFlipWinding) == 0,
              "glTF det>0 instance is not flipped");
    }

    // 1000 nodes share one mesh: one copy of its data, 1000 instances.
    Single shared;
    shared.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::string nodes;
    std::string sceneNodes;
    for (int i = 0; i < 1000; ++i)
    {
        nodes += (i == 0 ? "" : ",");
        nodes += "{\"mesh\":0}";
        sceneNodes += (i == 0 ? "" : ",") + std::to_string(i);
    }
    shared.nodes = nodes;
    shared.sceneNodes = sceneNodes;
    const Outcome many = readGlb("shared", singleGlb(shared));
    if (const MeshScene * m = mustParse("glTF shared mesh", many))
    {
        check(m->instances.size() == 1000 && m->meshes.size() == 1 && m->vertices.size() == 3,
              "glTF mesh shared by 1000 nodes gives 1000 instances and one copy");
    }

    // Depth counts the root as 1: a 256-node chain is the limit, 257 is refused.
    const auto chain = [](int count)
    {
        std::string text;
        for (int i = 0; i < count; ++i)
        {
            text += (i == 0 ? "" : ",");
            text += i + 1 < count ? "{\"children\":[" + std::to_string(i + 1) + "]}" : "{\"mesh\":0}";
        }
        return text;
    };
    Single deep;
    deep.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    deep.nodes = chain(256);
    check(!readGlb("depth256", singleGlb(deep)).threw, "glTF node depth 256 is accepted");
    deep.nodes = chain(257);
    expectThrow("glTF node depth 257 is rejected", readGlb("depth257", singleGlb(deep)), "deeper than maxNodeDepth");
}

void testGltfRejections()
{
    Single nan;
    nan.positions = {0, 0, 0, 1, 0, 0, std::numeric_limits<float>::quiet_NaN(), 1, 0};
    expectThrow("glTF NaN POSITION", readGlb("nan", singleGlb(nan)), "is not finite");

    Single draco;
    draco.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    draco.required = "\"KHR_draco_mesh_compression\"";
    expectThrow("glTF unsupported extensionsRequired", readGlb("draco", singleGlb(draco)),
                "KHR_draco_mesh_compression");

    Single textured;
    textured.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
    textured.uvs = {0, 0, 1, 0, 0, 1, 1, 1};
    textured.materials = "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":1}}}";
    textured.textures = "{\"source\":0}";
    textured.images = "{\"uri\":" + pngDataUri() + "}";
    textured.primitiveExtra = ",\"material\":0";
    const Outcome tc1 = readGlb("texcoord1", singleGlb(textured));
    if (const MeshScene * m = mustParse("glTF TEXCOORD_1 reference", tc1))
    {
        check(countWarnings(*m, "TEXCOORD_1 is not read") == 1 && materialAt(*m, 0).baseColorTexture.texture == -1,
              "glTF TEXCOORD_1 warns and uses the factor");
    }

    Single pngTexture;
    pngTexture.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    pngTexture.uvs = {0, 0, 1, 0, 0, 1};
    pngTexture.materials = "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}}";
    pngTexture.textures = "{\"source\":0}";
    pngTexture.images = "{\"uri\":" + pngDataUri() + "}";
    pngTexture.primitiveExtra = ",\"material\":0";
    const Outcome png = readGlb("pngtex", singleGlb(pngTexture));
    if (const MeshScene * m = mustParse("glTF PNG data URI texture", png))
    {
        check(m->textures.size() == 1 && m->textures[0].width == 2 && m->textures[0].height == 2
                  && m->textures[0].rgba8.size() == 16 && materialAt(*m, 0).baseColorTexture.texture == 0,
              "glTF base texture from a PNG data URI decodes to 2x2 RGBA");
    }

    Single badImage = pngTexture;
    badImage.images = "{\"uri\":\"data:image/png;base64," + base64Of(toBytes("not an image")) + "\"}";
    const Outcome bad = readGlb("badimage", singleGlb(badImage));
    if (const MeshScene * m = mustParse("glTF bad image", bad))
    {
        check(countWarnings(*m, "failed to decode") == 1 && m->textures.empty()
                  && materialAt(*m, 0).baseColorTexture.texture == -1,
              "glTF bad image warns and falls back to the factor");
    }

    Single both;
    both.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    both.primitives = "{\"attributes\":{\"POSITION\":0},\"mode\":4},"
                      "{\"attributes\":{\"POSITION\":0},\"mode\":0,\"extensions\":{\"KHR_gaussian_splatting\":{}}}";
    const Outcome mixed = readGlb("mixed", singleGlb(both));
    if (const MeshScene * m = mustParse("glTF splats and meshes in one file", mixed))
    {
        check(m->primitives.size() == 1 && m->meshes.size() == 1,
              "glTF readMeshes takes the triangle primitives and skips the splats");
    }
    Single splatsOnly = both;
    splatsOnly.primitives = "{\"attributes\":{\"POSITION\":0},\"mode\":0,\"extensions\":{\"KHR_gaussian_splatting\":{}}}";
    const Outcome onlySplats = readGlb("splatsonly", singleGlb(splatsOnly));
    if (const MeshScene * m = mustParse("glTF splat-only file in readMeshes", onlySplats))
    {
        check(m->meshes.empty() && m->vertices.empty(), "glTF splat-only file reads as an empty mesh scene");
    }
    Single lines = both;
    lines.primitives = "{\"attributes\":{\"POSITION\":0},\"mode\":1}";
    const Outcome linesOutcome = readGlb("lines", singleGlb(lines));
    if (const MeshScene * m = mustParse("glTF LINES mode", linesOutcome))
    {
        check(countWarnings(*m, "primitive mode 1 is not a triangle mode") == 1 && m->meshes.empty(),
              "glTF LINES primitive is skipped with a warning");
    }

    Single tiny;
    tiny.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    MeshReadOptions vertices;
    vertices.maxVertices = 2;
    expectThrow("glTF maxVertices", readGlb("maxvert", singleGlb(tiny), vertices), "more than maxVertices");
    MeshReadOptions triangles;
    triangles.maxTriangles = 0;
    expectThrow("glTF maxTriangles", readGlb("maxtri", singleGlb(tiny), triangles), "more than maxTriangles");
    expectThrow("glTF missing file", attempt([&] { return GltfReader::readMeshes((g_scratch / "none.glb").string()); }),
                "failed to open");
}

void buildGrid(std::vector<float> & positions, std::vector<float> & normals, std::vector<uint32_t> & indices,
                           int width, int height)
{
    positions.clear();
    normals.clear();
    indices.clear();
    for (int y = 0; y <= height; ++y)
    {
        for (int x = 0; x <= width; ++x)
        {
            positions.push_back(static_cast<float>(x) * 0.001f);
            positions.push_back(static_cast<float>(y) * 0.001f);
            positions.push_back(0.0f);
            normals.insert(normals.end(), {0.0f, 0.0f, 1.0f});
        }
    }
    const uint32_t stride = static_cast<uint32_t>(width + 1);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const uint32_t a = static_cast<uint32_t>(y) * stride + static_cast<uint32_t>(x);
            const uint32_t b = a + 1;
            const uint32_t c = a + stride;
            const uint32_t d = c + 1;
            indices.insert(indices.end(), {a, b, d, a, d, c});
        }
    }
}

// ---------------------------------------------------------------------------
// Scene probing, extension dispatch
// ---------------------------------------------------------------------------

void testProbeAndDetect()
{
    Single triangles;
    triangles.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    writeFile(g_scratch / "probe_mesh.glb", singleGlb(triangles));
    const sabercat::SceneContents meshGlb = sabercat::probeSceneContents((g_scratch / "probe_mesh.glb").string());
    check(!meshGlb.splats && meshGlb.meshes, "probeSceneContents: triangle GLB holds meshes only");

    Single splats;
    splats.positions = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    splats.primitives = "{\"attributes\":{\"POSITION\":0},\"mode\":0,\"extensions\":{\"KHR_gaussian_splatting\":{}}}";
    writeFile(g_scratch / "probe_splats.glb", singleGlb(splats));
    const sabercat::SceneContents splatGlb = sabercat::probeSceneContents((g_scratch / "probe_splats.glb").string());
    check(splatGlb.splats && !splatGlb.meshes, "probeSceneContents: splat GLB holds splats only");

    Single both = splats;
    both.primitives = "{\"attributes\":{\"POSITION\":0},\"mode\":4},"
                      "{\"attributes\":{\"POSITION\":0},\"mode\":0,\"extensions\":{\"KHR_gaussian_splatting\":{}}}";
    writeFile(g_scratch / "probe_both.glb", singleGlb(both));
    const sabercat::SceneContents bothGlb = sabercat::probeSceneContents((g_scratch / "probe_both.glb").string());
    check(bothGlb.splats && bothGlb.meshes, "probeSceneContents: a GLB with both reports both");

    const sabercat::SceneContents obj = sabercat::probeSceneContents((g_scratch / "not_here.obj").string());
    check(!obj.splats && obj.meshes, "probeSceneContents: OBJ holds meshes, without parsing");

    writeFile(g_scratch / "probe.ply", "ply\nformat binary_little_endian 1.0\n");
    const sabercat::SceneContents ply = sabercat::probeSceneContents((g_scratch / "probe.ply").string());
    check(ply.splats && !ply.meshes, "probeSceneContents: PLY holds splats");

    for (const char * name : {"not_here.splat", "not_here.spz", "not_here.ksplat", "not_here.sog"})
    {
        const sabercat::SceneContents c = sabercat::probeSceneContents((g_scratch / name).string());
        check(c.splats && !c.meshes, std::string("probeSceneContents: ") + name + " is splats without parsing");
    }
    bool threw = false;
    try
    {
        sabercat::probeSceneContents((g_scratch / "unknown.xyz").string());
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    check(threw, "probeSceneContents: an unknown extension throws");

    check(sabercat::detectFormat("scene.obj") == sabercat::SceneFormat::OBJ, "detectFormat(\".obj\") is OBJ");
    check(sabercat::detectFormat("SCENE.OBJ") == sabercat::SceneFormat::OBJ, "detectFormat(\".OBJ\") is case-insensitive");
    bool unsupported = false;
    try
    {
        sabercat::detectFormat("scene.obj.txt");
    }
    catch (const std::runtime_error &)
    {
        unsupported = true;
    }
    check(unsupported, "detectFormat refuses a name that only contains .obj");
    // loadScene on an .obj needs a Device to call, so it is checked by scene_loader_test.
    skip("loadScene(.obj) refuses with 'holds meshes; use loadMeshes'",
         "needs a Vulkan Device; covered by the GPU test scene_loader_test");
}

// ---------------------------------------------------------------------------
// Mutation loop for the GLB reader
// ---------------------------------------------------------------------------

void testGlbMutations()
{
    Single seed;
    seed.positions = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
    seed.normals = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    seed.indices = {0, 1, 2, 0, 2, 3};
    seed.indexed = true;
    seed.indexType = kUnsignedByte;
    const std::vector<uint8_t> glb = singleGlb(seed);
    check(!readGlb("seed", glb).threw, "mutation seed GLB reads before mutation");

    int crashes = 0;
    int outcomes = 0;
    const fs::path path = g_scratch / "mutated.glb";
    auto run = [&](const std::vector<uint8_t> & bytes)
    {
        writeFile(path, bytes);
        try
        {
            GltfReader::readMeshes(path.string());
            ++outcomes;
        }
        catch (const std::exception &)
        {
            ++outcomes;
        }
        catch (...)
        {
            ++crashes;
        }
    };
    for (std::size_t n = 0; n <= glb.size(); ++n)
    {
        run(std::vector<uint8_t>(glb.begin(), glb.begin() + static_cast<std::ptrdiff_t>(n)));
    }
    std::mt19937 rng(20261130u);
    for (int i = 0; i < 1500; ++i)
    {
        std::vector<uint8_t> bytes = glb;
        bytes[rng() % bytes.size()] = static_cast<uint8_t>(rng() & 0xFF);
        run(bytes);
    }
    check(crashes == 0, "GLB mutation loop: every truncation and 1500 byte flips return or throw std::exception",
          std::to_string(crashes) + " non-std exceptions");
}

// ---------------------------------------------------------------------------
// The 1M-triangle timing report
// ---------------------------------------------------------------------------

double secondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void testTiming()
{
    constexpr int kWidth = 1000;
    constexpr int kHeight = 500; // 2 * 1000 * 500 = 1,000,000 triangles
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<uint32_t> indices;
    buildGrid(positions, normals, indices, kWidth, kHeight);

    // OBJ text with the same grid.
    const fs::path objPath = g_scratch / "million.obj";
    {
        std::string text;
        text.reserve(40u << 20);
        char line[96];
        for (std::size_t v = 0; v < positions.size(); v += 3)
        {
            const int n = std::snprintf(line, sizeof line, "v %.3f %.3f %.3f\n", positions[v], positions[v + 1], positions[v + 2]);
            text.append(line, static_cast<std::size_t>(n));
        }
        for (std::size_t t = 0; t < indices.size(); t += 3)
        {
            const int n = std::snprintf(line, sizeof line, "f %u %u %u\n", indices[t] + 1, indices[t + 1] + 1, indices[t + 2] + 1);
            text.append(line, static_cast<std::size_t>(n));
        }
        writeFile(objPath, toBytes(text));
    }
    const auto objStart = std::chrono::steady_clock::now();
    const auto objRead = attempt([&] { return ObjReader::read(objPath.string()); });
    const double objSeconds = secondsSince(objStart);
    if (const MeshScene * m = mustParse("OBJ 1M triangles reads", objRead))
    {
        check(m->indices.size() == 3u * 1000000u && m->primitives.size() == 1,
              "OBJ 1M triangles: 3,000,000 indices in one primitive");
    }

    // GLB with the same grid, 32-bit indices, POSITION and NORMAL.
    Single big;
    big.positions = positions;
    big.normals = normals;
    big.indices = indices;
    big.indexed = true;
    const std::vector<uint8_t> glb = singleGlb(big);
    const fs::path glbPath = g_scratch / "million.glb";
    writeFile(glbPath, glb);
    const auto glbStart = std::chrono::steady_clock::now();
    const auto glbRead = attempt([&] { return GltfReader::readMeshes(glbPath.string()); });
    const double glbSeconds = secondsSince(glbStart);
    if (const MeshScene * m = mustParse("GLB 1M triangles reads", glbRead))
    {
        check(m->indices.size() == 3u * 1000000u, "GLB 1M triangles: 3,000,000 indices");
    }

#ifdef NDEBUG
    const char * build = "Release";
#else
    const char * build = "Debug";
#endif
    std::printf("\n  timing (%s build, %d triangles):\n", build, 2 * kWidth * kHeight);
    std::printf("    OBJ read: %.3f s, file %.1f MB\n", objSeconds,
                static_cast<double>(fs::file_size(objPath)) / (1024.0 * 1024.0));
    std::printf("    GLB read: %.3f s, file %.1f MB\n", glbSeconds,
                static_cast<double>(glb.size()) / (1024.0 * 1024.0));
#ifdef NDEBUG
    std::printf("    target OBJ <= 1.5 s: %s (%.3f s)\n", objSeconds <= 1.5 ? "PASS" : "FAIL", objSeconds);
    std::printf("    target GLB <= 0.3 s: %s (%.3f s)\n", glbSeconds <= 0.3 ? "PASS" : "FAIL", glbSeconds);
#endif
#if defined(__SANITIZE_ADDRESS__)
    // AddressSanitizer slows these readers several times over, so the times above are
    // reported and not gated. The gates run in the plain Debug and Release builds.
    skip("OBJ 1M triangles time gate", "AddressSanitizer build: time reported, not gated");
    skip("GLB 1M triangles time gate", "AddressSanitizer build: time reported, not gated");
#elif defined(NDEBUG)
    check(objSeconds <= 6.0, "OBJ 1M triangles within the 6 s gate");
    check(glbSeconds <= 1.5, "GLB 1M triangles within the 1.5 s gate");
#else
    check(objSeconds <= 6.0, "OBJ 1M triangles within the 6 s Debug gate",
          std::to_string(objSeconds) + " s");
    check(glbSeconds <= 1.5, "GLB 1M triangles within the 1.5 s Debug gate",
          std::to_string(glbSeconds) + " s");
#endif
    fs::remove(objPath);
    fs::remove(glbPath);
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

long processId()
{
#ifdef _WIN32
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
}

void removeLinks()
{
    // A junction is removed as a link first, so remove_all never walks into its target.
    std::error_code ec;
    fs::remove(g_scratch / "scene" / "escape", ec);
}

} // namespace

int main()
{
    g_scratch = fs::temp_directory_path() / ("sabercat_mesh_io_test_" + std::to_string(processId()));
    std::error_code ec;
    fs::remove_all(g_scratch, ec);
    fs::create_directories(g_scratch);

    try
    {
        std::printf("OBJ rules\n");
        testObjBasics();
        testObjNumbers();
        testObjIndices();
        testObjPolygons();
        testObjNormals();
        testObjStructure();
        testObjStatements();
        testObjLimits();
        testMtl();
        testObjTextures();
        testObjFiles();
        testObjMutations();
        testLocale();

        std::printf("asset paths\n");
        testAssetPath();

        std::printf("glTF triangles\n");
        testGltfIndexTypes();
        testGltfQuantizedAndSparse();
        testGltfNormalsAndInstances();
        testGltfRejections();

        std::printf("probing and dispatch\n");
        testProbeAndDetect();

        std::printf("mutations\n");
        testGlbMutations();

        std::printf("timing\n");
        testTiming();
    }
    catch (const std::exception & e)
    {
        std::printf("  FAIL  unexpected exception: %s\n", e.what());
        ++g_failed;
    }

    removeLinks();
    fs::remove_all(g_scratch, ec);
    std::printf("\nmesh_io_test: %d passed, %d failed, %d skipped\n", g_passed, g_failed, g_skipped);
    return g_failed == 0 ? 0 : 1;
}
