// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// glTF plumbing shared by the splat reader (gltf_reader.cpp, GltfReader::read) and
// the mesh reader (GltfReader::readMeshes): the .glb container, file and buffer
// loading with path and size rules, accessor decoding, and node instancing. It
// knows nothing about splats or triangles. Internal to the library.

#include "sabercat/mesh.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <glm/glm.hpp>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sabercat::gltf
{

using Json = nlohmann::json;

// --- glTF 2.0 enums ---
constexpr int kComponentByte = 5120;
constexpr int kComponentUnsignedByte = 5121;
constexpr int kComponentShort = 5122;
constexpr int kComponentUnsignedShort = 5123;
constexpr int kComponentUnsignedInt = 5125;
constexpr int kComponentFloat = 5126;

constexpr int kModePoints = 0;
constexpr int kModeTriangles = 4;
constexpr int kModeTriangleStrip = 5;
constexpr int kModeTriangleFan = 6;

// --- .glb container ---
constexpr uint32_t kGlbMagic = 0x46546C67;     // "glTF"
constexpr uint32_t kGlbVersion = 2;
constexpr uint32_t kGlbChunkJson = 0x4E4F534A; // "JSON"
constexpr uint32_t kGlbChunkBin = 0x004E4942;  // "BIN\0"
constexpr size_t kGlbHeaderSize = 12;
constexpr size_t kGlbChunkHeaderSize = 8;

// bufferView.byteStride range from the glTF 2.0 schema.
constexpr int64_t kMinByteStride = 4;
constexpr int64_t kMaxByteStride = 252;

// An accessor's count is attacker-controlled and, for a sparse-only accessor
// (no bufferView), not bounded by any buffer -- cap it before allocating.
constexpr int64_t kMaxAccessorCount = int64_t{1} << 28;

// Throws std::runtime_error("GltfReader: <what>: <path>").
[[noreturn]] void fail(const std::string & path, const std::string & what);

uint32_t readU32(const uint8_t * bytes);

// Warnings go to the process logger and, when a sink is set, to the scene's
// warning list. warnOnce keys on a short string so one extension or feature
// produces one line per file.
class Warnings
{
  public:
    Warnings() = default;
    explicit Warnings(std::vector<std::string> * sink) : m_sink(sink) {}

    void warn(const std::string & message) const;
    void warnOnce(const std::string & key, const std::string & message) const;

  private:
    std::vector<std::string> * m_sink = nullptr;
    mutable std::set<std::string> m_seen;
};

// Reads a whole file. Throws when it is larger than maxBytes, before reading it.
std::vector<uint8_t> readWholeFile(const std::filesystem::path & file, const std::string & path,
                                   uint64_t maxBytes);

// A .glb is a 12-byte header then length-prefixed chunks: JSON first (required),
// BIN second (optional); unknown chunk types are skipped, per spec.
struct Container
{
    std::string jsonText;
    const uint8_t * bin = nullptr; // GLB BIN chunk, if any (points into the file bytes)
    size_t binSize = 0;
};

Container parseGlb(const std::vector<uint8_t> & file, const std::string & path);

// Decodes the base64 payload that follows `begin` in a data: URI. Returns false
// with a message on bad characters. Throws when the decoded size would exceed
// maxBytes, which is a limit, not a bad image.
bool decodeBase64(const std::string & text, size_t begin, const std::string & path,
                  uint64_t maxBytes, std::vector<uint8_t> & out, std::string & error);

struct BufferData
{
    const uint8_t * data = nullptr;
    size_t size = 0; // the buffer's declared byteLength (validated <= what was read)
};

struct Document
{
    Json root;
    std::vector<std::vector<uint8_t>> ownedBuffers; // decoded data URIs / external files
    std::vector<BufferData> buffers;
    std::string path;
    MeshReadOptions limits;
    Warnings warnings;
};

// Decodes every buffer. Data URIs are decoded, external files are read through
// resolveAssetPath (absolute, UNC, device, ADS and scheme references are errors;
// a ".." that leaves the scene folder works, with a warning, per Q12).
void loadBuffers(Document & doc, const Container & container,
                 const std::filesystem::path & baseDir);

const Json & arrayElement(const Document & doc, const char * arrayName, int64_t index,
                          const std::string & referrer);

size_t componentSize(int componentType);
std::string componentName(int componentType, bool normalized);

// The glTF 2.0 normalized-integer decode (f = max(c / 127.0, -1.0) etc.): signed
// types are clamped so -128/-32768 map to -1, not below it.
float decodeComponent(const uint8_t * bytes, int componentType, bool normalized);

int componentsForType(const std::string & type);

struct AllowedFormat
{
    int componentType;
    bool normalized;
};

// Header-level facts about an accessor, checked before any data is decoded.
struct AccessorInfo
{
    int64_t index = -1;
    int64_t count = 0;
    int componentType = 0;
    int components = 0;
    bool normalized = false;
};

// Checks the accessor's type, component format (against `allowed`, named after
// `rule` in the error) and count. Throws with a named error on any mismatch.
AccessorInfo inspectAccessor(const Document & doc, int64_t index, const char * expectedType,
                             std::span<const AllowedFormat> allowed, const std::string & semantic,
                             const char * rule);

// A bufferView resolved against its buffer, with the bounds already checked.
struct ViewBytes
{
    const uint8_t * data = nullptr;
    uint64_t length = 0;
    int64_t byteStride = 0; // 0 = not specified (tightly packed)
};

ViewBytes resolveView(const Document & doc, int64_t viewIndex, const std::string & where);

// Decodes a whole accessor to floats (count * components), applying the
// normalized-integer rule, byteStride and sparse substitution. Every byte range
// is bounds-checked before it is read.
std::vector<float> decodeAccessor(const Document & doc, const AccessorInfo & info,
                                  const std::string & semantic);

// Same as decodeAccessor for an unsigned integer accessor (index data). Values
// are exact for every unsigned component type, unlike the float path above 2^24.
std::vector<uint32_t> decodeUnsignedAccessor(const Document & doc, const AccessorInfo & info,
                                             const std::string & semantic);

// A node's local transform from its matrix or TRS properties (column-major).
glm::dmat4 nodeLocalMatrix(const Json & node);

// One node carrying a mesh, with its global transform. Several instances may share
// one mesh index.
struct Instance
{
    glm::dmat4 global;
    int64_t mesh;
    int64_t node; // -1: a mesh with no node at all
};

// The scene glTF says to show, walked in traversal order. Throws when a node is
// reached twice (cycle or shared child) or the hierarchy is deeper than
// doc.limits.maxNodeDepth (the root is depth 1).
std::vector<Instance> instantiateScene(const Document & doc);

// Throws naming the first extensionsRequired entry not in `supported`.
void checkRequiredExtensions(const Document & doc, std::span<const std::string_view> supported);

// Reads a .gltf or .glb file (size-capped by doc.limits.maxFileBytes) into `file`
// and parses its JSON into doc.root. For a .glb, container.bin points into `file`,
// so the caller keeps `file` alive while the document is used. Throws on a file
// that is not JSON or not a glTF 2.x asset.
void openDocument(Document & doc, const std::filesystem::path & filePath,
                  std::vector<uint8_t> & file, Container & container);

} // namespace sabercat::gltf
