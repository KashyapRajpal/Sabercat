// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "gltf_common.h"

#include "asset_path.h"
#include "sh_rotation.h"
#include "sabercat/logger.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>

// glTF buffers are little-endian by definition, and accessors are decoded with
// memcpy straight from them.
static_assert(std::endian::native == std::endian::little,
              "GltfReader assumes a little-endian host (glTF data is little-endian)");

namespace sabercat::gltf
{

namespace fs = std::filesystem;

void fail(const std::string & path, const std::string & what)
{
    throw std::runtime_error("GltfReader: " + what + ": " + path);
}

uint32_t readU32(const uint8_t * bytes)
{
    uint32_t value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

void Warnings::warn(const std::string & message) const
{
    Logger::warning(message);
    if (m_sink)
    {
        m_sink->push_back(message);
    }
}

void Warnings::warnOnce(const std::string & key, const std::string & message) const
{
    if (m_seen.insert(key).second)
    {
        warn(message);
    }
}

// ---------------------------------------------------------------------------
// File + container
// ---------------------------------------------------------------------------

std::vector<uint8_t> readWholeFile(const fs::path & file, const std::string & path,
                                   uint64_t maxBytes)
{
    std::error_code ec;
    const uintmax_t onDisk = fs::file_size(file, ec);
    if (!ec && static_cast<uint64_t>(onDisk) > maxBytes)
    {
        fail(path,
             "'" + file.string() + "' is " + std::to_string(onDisk)
                 + " bytes, over the maxFileBytes limit of " + std::to_string(maxBytes));
    }
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream.is_open())
    {
        fail(path, "failed to open '" + file.string() + "'");
    }
    const std::streamsize size = stream.tellg();
    if (size < 0 || static_cast<uint64_t>(size) > maxBytes)
    {
        fail(path,
             "'" + file.string() + "' is over the maxFileBytes limit of "
                 + std::to_string(maxBytes));
    }
    stream.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (size > 0 && !stream.read(reinterpret_cast<char *>(bytes.data()), size))
    {
        fail(path, "truncated read of '" + file.string() + "'");
    }
    return bytes;
}

Container parseGlb(const std::vector<uint8_t> & file, const std::string & path)
{
    Container container;
    if (file.size() < kGlbHeaderSize + kGlbChunkHeaderSize)
    {
        fail(path, "file is too small to be a .glb (" + std::to_string(file.size()) + " bytes)");
    }
    const uint32_t version = readU32(file.data() + 4);
    const uint32_t length = readU32(file.data() + 8);
    if (version != kGlbVersion)
    {
        fail(path,
             "unsupported .glb container version " + std::to_string(version)
                 + " (only 2 is defined)");
    }
    if (length != file.size())
    {
        fail(path,
             ".glb header length " + std::to_string(length) + " does not match the file size "
                 + std::to_string(file.size()));
    }

    size_t offset = kGlbHeaderSize;
    bool first = true;
    while (offset + kGlbChunkHeaderSize <= file.size())
    {
        const uint64_t chunkLength = readU32(file.data() + offset);
        const uint32_t chunkType = readU32(file.data() + offset + 4);
        const size_t dataOffset = offset + kGlbChunkHeaderSize;
        if (dataOffset + chunkLength > file.size())
        {
            fail(path,
                 ".glb chunk at byte " + std::to_string(offset) + " claims "
                     + std::to_string(chunkLength) + " bytes, past the end of the file");
        }
        if (first)
        {
            if (chunkType != kGlbChunkJson)
            {
                fail(path, "the first .glb chunk must be JSON");
            }
            container.jsonText.assign(reinterpret_cast<const char *>(file.data() + dataOffset),
                                      static_cast<size_t>(chunkLength));
            first = false;
        }
        else if (chunkType == kGlbChunkBin && container.bin == nullptr)
        {
            container.bin = file.data() + dataOffset;
            container.binSize = static_cast<size_t>(chunkLength);
        }
        offset = dataOffset + static_cast<size_t>(chunkLength);
    }
    if (first)
    {
        fail(path, ".glb has no JSON chunk");
    }
    return container;
}

void openDocument(Document & doc, const fs::path & filePath, std::vector<uint8_t> & file,
                  Container & container)
{
    file = readWholeFile(filePath, doc.path, doc.limits.maxFileBytes);
    if (file.empty())
    {
        fail(doc.path, "file is empty");
    }
    const bool binary = file.size() >= 4 && readU32(file.data()) == kGlbMagic;
    if (binary)
    {
        container = parseGlb(file, doc.path);
    }
    else
    {
        container.jsonText.assign(reinterpret_cast<const char *>(file.data()), file.size());
    }

    try
    {
        doc.root = Json::parse(container.jsonText);
        if (!doc.root.is_object() || !doc.root.contains("asset"))
        {
            fail(doc.path, "not a glTF document (no 'asset' object)");
        }
        const std::string version = doc.root.at("asset").at("version").get<std::string>();
        if (version.rfind("2.", 0) != 0)
        {
            fail(doc.path, "unsupported glTF asset version '" + version + "' (expected 2.x)");
        }
    }
    catch (const Json::exception & e)
    {
        // Wrong JSON types or missing required members surface here; name the
        // file rather than leaking a bare nlohmann message.
        fail(doc.path, std::string("malformed glTF JSON: ") + e.what());
    }
}

void checkRequiredExtensions(const Document & doc, std::span<const std::string_view> supported)
{
    if (!doc.root.contains("extensionsRequired"))
    {
        return;
    }
    for (const Json & required : doc.root.at("extensionsRequired"))
    {
        const std::string name = required.get<std::string>();
        const bool known = std::any_of(supported.begin(),
                                       supported.end(),
                                       [&](std::string_view s) { return name == s; });
        if (!known)
        {
            std::string list;
            for (std::string_view s : supported)
            {
                list += (list.empty() ? "" : ", ") + std::string(s);
            }
            fail(doc.path,
                 "file requires extension '" + name
                     + "', which Sabercat does not implement (supported: " + list + ")");
        }
    }
}

// ---------------------------------------------------------------------------
// Buffers (GLB BIN chunk, data: URIs, external files)
// ---------------------------------------------------------------------------

namespace
{

bool base64Value(char c, uint8_t & value)
{
    if (c >= 'A' && c <= 'Z')
        value = static_cast<uint8_t>(c - 'A');
    else if (c >= 'a' && c <= 'z')
        value = static_cast<uint8_t>(c - 'a' + 26);
    else if (c >= '0' && c <= '9')
        value = static_cast<uint8_t>(c - '0' + 52);
    else if (c == '+')
        value = 62;
    else if (c == '/')
        value = 63;
    else
        return false;
    return true;
}

// True when the file lies outside baseDir after lexical normalization. Used only
// for warnings: glTF buffers may still reach outside the folder.
bool leavesFolder(const fs::path & baseDir, const fs::path & file)
{
    const fs::path relative = file.lexically_relative(baseDir);
    return relative.empty() || relative.begin()->string() == "..";
}

} // namespace

bool decodeBase64(const std::string & text, size_t begin, const std::string & path,
                  uint64_t maxBytes, std::vector<uint8_t> & out, std::string & error)
{
    const size_t available = text.size() > begin ? text.size() - begin : 0;
    if (static_cast<uint64_t>(available) / 4 * 3 > maxBytes)
    {
        fail(path,
             "a base64 data URI decodes to more than the maxFileBytes limit of "
                 + std::to_string(maxBytes) + " bytes");
    }
    out.clear();
    out.reserve(available / 4 * 3);
    uint32_t accumulator = 0;
    int bits = 0;
    for (size_t i = begin; i < text.size(); ++i)
    {
        const char c = text[i];
        if (c == '=')
        {
            break; // padding ends the payload
        }
        uint8_t value = 0;
        if (!base64Value(c, value))
        {
            error = "invalid character in a base64 data URI";
            return false;
        }
        accumulator = (accumulator << 6) | value;
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accumulator >> bits) & 0xFF));
        }
    }
    return true;
}

void loadBuffers(Document & doc, const Container & container, const fs::path & baseDir)
{
    if (!doc.root.contains("buffers"))
    {
        return;
    }
    const Json & buffers = doc.root.at("buffers");
    doc.ownedBuffers.resize(buffers.size());
    doc.buffers.resize(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i)
    {
        const Json & buffer = buffers.at(i);
        const std::string where = "buffer " + std::to_string(i);
        const int64_t byteLength = buffer.at("byteLength").get<int64_t>();
        if (byteLength < 1)
        {
            fail(doc.path, where + " has byteLength " + std::to_string(byteLength));
        }

        const uint8_t * data = nullptr;
        size_t available = 0;
        if (!buffer.contains("uri") || buffer.at("uri").is_null())
        {
            // Only the first buffer of a .glb may omit its uri: it IS the BIN chunk.
            if (i != 0 || container.bin == nullptr)
            {
                fail(doc.path, where + " has no uri and there is no .glb BIN chunk for it");
            }
            data = container.bin;
            available = container.binSize;
        }
        else
        {
            const std::string uri = buffer.at("uri").get<std::string>();
            if (uri.rfind("data:", 0) == 0)
            {
                const size_t marker = uri.find(";base64,");
                if (marker == std::string::npos)
                {
                    fail(doc.path, where + " has a data: URI that is not base64");
                }
                std::string error;
                if (!decodeBase64(uri, marker + 8, doc.path, doc.limits.maxFileBytes,
                                  doc.ownedBuffers[i], error))
                {
                    fail(doc.path, where + " has a bad data: URI: " + error);
                }
            }
            else if (uri.find("://") != std::string::npos)
            {
                fail(doc.path,
                     where + " references a remote URI ('" + uri
                         + "'); only data: URIs and local files are read");
            }
            else
            {
                // Q12: absolute, UNC, device, alternate-stream and scheme references are
                // errors. ".." that leaves the folder still resolves, with a warning.
                std::string error;
                const fs::path file = resolveAssetPath(baseDir, uri, true, true, error);
                if (file.empty())
                {
                    fail(doc.path, where + " has an unsafe uri '" + uri + "': " + error);
                }
                if (leavesFolder(baseDir, file))
                {
                    doc.warnings.warn("GltfReader: " + where + " uri '" + uri
                                      + "' leaves the scene folder; it is read anyway");
                }
                doc.ownedBuffers[i] = readWholeFile(file, doc.path, doc.limits.maxFileBytes);
            }
            data = doc.ownedBuffers[i].data();
            available = doc.ownedBuffers[i].size();
        }

        if (static_cast<uint64_t>(byteLength) > available)
        {
            fail(doc.path,
                 where + " declares byteLength " + std::to_string(byteLength) + " but only "
                     + std::to_string(available) + " bytes are present");
        }
        doc.buffers[i] = {data, static_cast<size_t>(byteLength)};
    }
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

const Json & arrayElement(const Document & doc, const char * arrayName, int64_t index,
                          const std::string & referrer)
{
    if (!doc.root.contains(arrayName) || index < 0
        || static_cast<uint64_t>(index) >= doc.root.at(arrayName).size())
    {
        fail(doc.path,
             referrer + " references " + arrayName + "[" + std::to_string(index)
                 + "], which does not exist");
    }
    return doc.root.at(arrayName).at(static_cast<size_t>(index));
}

size_t componentSize(int componentType)
{
    switch (componentType)
    {
    case kComponentByte:
    case kComponentUnsignedByte:
        return 1;
    case kComponentShort:
    case kComponentUnsignedShort:
        return 2;
    case kComponentUnsignedInt:
    case kComponentFloat:
        return 4;
    default:
        return 0;
    }
}

std::string componentName(int componentType, bool normalized)
{
    std::string name;
    switch (componentType)
    {
    case kComponentByte:
        name = "signed byte";
        break;
    case kComponentUnsignedByte:
        name = "unsigned byte";
        break;
    case kComponentShort:
        name = "signed short";
        break;
    case kComponentUnsignedShort:
        name = "unsigned short";
        break;
    case kComponentUnsignedInt:
        name = "unsigned int";
        break;
    case kComponentFloat:
        name = "float";
        break;
    default:
        name = "component type " + std::to_string(componentType);
        break;
    }
    return normalized ? name + " normalized" : name;
}

float decodeComponent(const uint8_t * bytes, int componentType, bool normalized)
{
    switch (componentType)
    {
    case kComponentFloat:
    {
        float value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    case kComponentByte:
    {
        const int8_t value = static_cast<int8_t>(bytes[0]);
        return normalized ? std::max(static_cast<float>(value) / 127.0f, -1.0f)
                          : static_cast<float>(value);
    }
    case kComponentUnsignedByte:
        return normalized ? static_cast<float>(bytes[0]) / 255.0f : static_cast<float>(bytes[0]);
    case kComponentShort:
    {
        int16_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return normalized ? std::max(static_cast<float>(value) / 32767.0f, -1.0f)
                          : static_cast<float>(value);
    }
    case kComponentUnsignedShort:
    {
        uint16_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return normalized ? static_cast<float>(value) / 65535.0f : static_cast<float>(value);
    }
    default:
    {
        uint32_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return static_cast<float>(value);
    }
    }
}

namespace
{

uint32_t decodeUnsignedComponent(const uint8_t * bytes, int componentType)
{
    switch (componentType)
    {
    case kComponentUnsignedByte:
        return bytes[0];
    case kComponentUnsignedShort:
    {
        uint16_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    default:
    {
        uint32_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    }
}

} // namespace

int componentsForType(const std::string & type)
{
    if (type == "SCALAR")
        return 1;
    if (type == "VEC2")
        return 2;
    if (type == "VEC3")
        return 3;
    if (type == "VEC4")
        return 4;
    return 0;
}

AccessorInfo inspectAccessor(const Document & doc, int64_t index, const char * expectedType,
                             std::span<const AllowedFormat> allowed, const std::string & semantic,
                             const char * rule)
{
    const std::string where = "attribute '" + semantic + "'";
    const Json & accessor = arrayElement(doc, "accessors", index, where);

    AccessorInfo info;
    info.index = index;
    info.componentType = accessor.at("componentType").get<int>();
    info.normalized = accessor.value("normalized", false);
    info.count = accessor.at("count").get<int64_t>();
    const std::string type = accessor.at("type").get<std::string>();
    info.components = componentsForType(type);

    if (type != expectedType)
    {
        fail(doc.path,
             where + " must be a " + expectedType + " accessor, but accessor "
                 + std::to_string(index) + " is " + type);
    }
    const bool formatAllowed = std::any_of(
        allowed.begin(),
        allowed.end(),
        [&](const AllowedFormat & f)
        { return f.componentType == info.componentType && f.normalized == info.normalized; });
    if (!formatAllowed)
    {
        std::string list;
        for (const AllowedFormat & f : allowed)
        {
            list += (list.empty() ? "" : ", ") + componentName(f.componentType, f.normalized);
        }
        fail(doc.path,
             where + " uses " + componentName(info.componentType, info.normalized) + ", which "
                 + rule + " does not allow (allowed: " + list + ")");
    }
    if (info.count < 1 || info.count > kMaxAccessorCount)
    {
        fail(doc.path,
             where + ": accessor " + std::to_string(index) + " has count "
                 + std::to_string(info.count));
    }
    return info;
}

ViewBytes resolveView(const Document & doc, int64_t viewIndex, const std::string & where)
{
    const Json & view = arrayElement(doc, "bufferViews", viewIndex, where);
    const std::string viewWhere = "bufferView " + std::to_string(viewIndex);
    const int64_t bufferIndex = view.at("buffer").get<int64_t>();
    if (bufferIndex < 0 || static_cast<uint64_t>(bufferIndex) >= doc.buffers.size())
    {
        fail(doc.path,
             viewWhere + " references buffer " + std::to_string(bufferIndex)
                 + ", which does not exist");
    }
    const BufferData & buffer = doc.buffers[static_cast<size_t>(bufferIndex)];
    const int64_t byteOffset = view.value("byteOffset", int64_t{0});
    const int64_t byteLength = view.at("byteLength").get<int64_t>();
    if (byteOffset < 0 || byteLength < 1
        || static_cast<uint64_t>(byteOffset) + static_cast<uint64_t>(byteLength) > buffer.size)
    {
        fail(doc.path,
             viewWhere + " (offset " + std::to_string(byteOffset) + ", length "
                 + std::to_string(byteLength) + ") is out of bounds of buffer "
                 + std::to_string(bufferIndex) + " (" + std::to_string(buffer.size) + " bytes)");
    }
    ViewBytes bytes;
    bytes.data = buffer.data + byteOffset;
    bytes.length = static_cast<uint64_t>(byteLength);
    bytes.byteStride = view.value("byteStride", int64_t{0});
    if (view.contains("byteStride")
        && (bytes.byteStride < kMinByteStride || bytes.byteStride > kMaxByteStride
            || bytes.byteStride % 4 != 0))
    {
        fail(doc.path,
             viewWhere + " has byteStride " + std::to_string(bytes.byteStride)
                 + " (must be a multiple of 4 in [4, 252])");
    }
    return bytes;
}

namespace
{

// The shared accessor walk: dense elements (with byteStride), then sparse
// substitution. `convert` turns one component's bytes into T.
template <typename T, typename Convert>
std::vector<T> decodeAccessorValues(const Document & doc, const AccessorInfo & info,
                                    const std::string & semantic, Convert convert)
{
    const std::string where =
        "attribute '" + semantic + "' (accessor " + std::to_string(info.index) + ")";
    const Json & accessor = doc.root.at("accessors").at(static_cast<size_t>(info.index));
    const size_t components = static_cast<size_t>(info.components);
    const size_t count = static_cast<size_t>(info.count);
    const size_t elementSize = components * componentSize(info.componentType);
    const size_t step = componentSize(info.componentType);

    // No bufferView: the spec says the accessor is all zeros (then sparse).
    std::vector<T> values(count * components, T{});

    if (accessor.contains("bufferView"))
    {
        const ViewBytes view = resolveView(doc, accessor.at("bufferView").get<int64_t>(), where);
        const int64_t byteOffset = accessor.value("byteOffset", int64_t{0});
        const uint64_t stride =
            view.byteStride != 0 ? static_cast<uint64_t>(view.byteStride) : elementSize;
        if (stride < elementSize)
        {
            fail(doc.path,
                 where + ": byteStride " + std::to_string(stride)
                     + " is smaller than the element size " + std::to_string(elementSize));
        }
        // count <= 2^28 and stride <= 252, so this cannot overflow.
        if (byteOffset < 0
            || static_cast<uint64_t>(byteOffset) + stride * (count - 1) + elementSize > view.length)
        {
            fail(doc.path,
                 where + " reads past the end of its bufferView (offset "
                     + std::to_string(byteOffset) + ", " + std::to_string(count)
                     + " elements, stride " + std::to_string(stride) + ", view length "
                     + std::to_string(view.length) + ")");
        }
        const uint8_t * base = view.data + byteOffset;
        for (size_t i = 0; i < count; ++i)
        {
            const uint8_t * element = base + i * stride;
            for (size_t c = 0; c < components; ++c)
            {
                values[i * components + c] = convert(element + c * step);
            }
        }
    }

    if (accessor.contains("sparse"))
    {
        const Json & sparse = accessor.at("sparse");
        const int64_t sparseCount = sparse.at("count").get<int64_t>();
        if (sparseCount < 1 || sparseCount > info.count)
        {
            fail(doc.path,
                 where + ": sparse count " + std::to_string(sparseCount) + " is outside [1, "
                     + std::to_string(info.count) + "]");
        }
        const Json & indices = sparse.at("indices");
        const Json & sparseValues = sparse.at("values");
        const int indexType = indices.at("componentType").get<int>();
        if (indexType != kComponentUnsignedByte && indexType != kComponentUnsignedShort
            && indexType != kComponentUnsignedInt)
        {
            fail(doc.path, where + ": sparse indices must be unsigned byte/short/int");
        }
        const size_t indexSize = componentSize(indexType);
        const ViewBytes indexView =
            resolveView(doc, indices.at("bufferView").get<int64_t>(), where + " sparse indices");
        const ViewBytes valueView = resolveView(
            doc, sparseValues.at("bufferView").get<int64_t>(), where + " sparse values");
        const int64_t indexOffset = indices.value("byteOffset", int64_t{0});
        const int64_t valueOffset = sparseValues.value("byteOffset", int64_t{0});
        const uint64_t n = static_cast<uint64_t>(sparseCount);
        if (indexOffset < 0
            || static_cast<uint64_t>(indexOffset) + n * indexSize > indexView.length)
        {
            fail(doc.path, where + ": sparse indices read past the end of their bufferView");
        }
        if (valueOffset < 0
            || static_cast<uint64_t>(valueOffset) + n * elementSize > valueView.length)
        {
            fail(doc.path, where + ": sparse values read past the end of their bufferView");
        }

        // Sparse indices and values are tightly packed (the spec forbids a
        // byteStride on their views).
        int64_t previous = -1;
        for (uint64_t s = 0; s < n; ++s)
        {
            const int64_t target = static_cast<int64_t>(
                decodeComponent(indexView.data + indexOffset + s * indexSize, indexType, false));
            if (target <= previous || target >= info.count)
            {
                fail(doc.path,
                     where + ": sparse index " + std::to_string(target) + " at position "
                         + std::to_string(s) + " is out of range or not strictly increasing");
            }
            previous = target;
            const uint8_t * element = valueView.data + valueOffset + s * elementSize;
            for (size_t c = 0; c < components; ++c)
            {
                values[static_cast<size_t>(target) * components + c] =
                    convert(element + c * step);
            }
        }
    }
    return values;
}

} // namespace

std::vector<float> decodeAccessor(const Document & doc, const AccessorInfo & info,
                                  const std::string & semantic)
{
    return decodeAccessorValues<float>(
        doc,
        info,
        semantic,
        [&info](const uint8_t * bytes)
        { return decodeComponent(bytes, info.componentType, info.normalized); });
}

std::vector<uint32_t> decodeUnsignedAccessor(const Document & doc, const AccessorInfo & info,
                                             const std::string & semantic)
{
    return decodeAccessorValues<uint32_t>(
        doc,
        info,
        semantic,
        [&info](const uint8_t * bytes)
        { return decodeUnsignedComponent(bytes, info.componentType); });
}

// ---------------------------------------------------------------------------
// Node transforms and instancing
// ---------------------------------------------------------------------------

glm::dmat4 nodeLocalMatrix(const Json & node)
{
    if (node.contains("matrix"))
    {
        const std::vector<double> m = node.at("matrix").get<std::vector<double>>();
        if (m.size() != 16)
        {
            throw std::runtime_error("node matrix must have 16 elements");
        }
        glm::dmat4 matrix;
        for (int c = 0; c < 4; ++c)
        {
            for (int r = 0; r < 4; ++r)
            {
                matrix[c][r] = m[static_cast<size_t>(c * 4 + r)]; // glTF is column-major too
            }
        }
        return matrix;
    }
    const std::vector<double> t = node.value("translation", std::vector<double>{0.0, 0.0, 0.0});
    const std::vector<double> q = node.value("rotation", std::vector<double>{0.0, 0.0, 0.0, 1.0});
    const std::vector<double> s = node.value("scale", std::vector<double>{1.0, 1.0, 1.0});
    if (t.size() != 3 || q.size() != 4 || s.size() != 3)
    {
        throw std::runtime_error("node translation/rotation/scale has the wrong element count");
    }
    // glTF composes T * R * S; node rotations are unit xyzw quaternions.
    const sh_rotation::Mat3 r = sh_rotation::quaternionToMatrix(q[0], q[1], q[2], q[3]);
    glm::dmat4 matrix(1.0);
    for (int c = 0; c < 3; ++c)
    {
        for (int row = 0; row < 3; ++row)
        {
            matrix[c][row] = r[row][c] * s[static_cast<size_t>(c)];
        }
        matrix[3][c] = t[static_cast<size_t>(c)];
    }
    return matrix;
}

namespace
{

void collectInstances(const Document & doc, int64_t nodeIndex, const glm::dmat4 & parent,
                      uint32_t depth, std::vector<bool> & visited, std::vector<Instance> & out)
{
    if (depth > doc.limits.maxNodeDepth)
    {
        fail(doc.path,
             "node " + std::to_string(nodeIndex) + " is deeper than maxNodeDepth ("
                 + std::to_string(doc.limits.maxNodeDepth) + ")");
    }
    const Json & node = arrayElement(doc, "nodes", nodeIndex, "the node hierarchy");
    if (visited[static_cast<size_t>(nodeIndex)])
    {
        fail(doc.path,
             "node " + std::to_string(nodeIndex)
                 + " is reached twice (a cycle or a shared child) -- glTF requires a tree");
    }
    visited[static_cast<size_t>(nodeIndex)] = true;

    glm::dmat4 local;
    try
    {
        local = nodeLocalMatrix(node);
    }
    catch (const std::runtime_error & e)
    {
        fail(doc.path, "node " + std::to_string(nodeIndex) + ": " + e.what());
    }
    const glm::dmat4 global = parent * local;
    if (node.contains("mesh"))
    {
        if (node.contains("skin"))
        {
            doc.warnings.warn("GltfReader: node " + std::to_string(nodeIndex)
                              + " is skinned; the skin is ignored (rest pose only)");
        }
        out.push_back({global, node.at("mesh").get<int64_t>(), nodeIndex});
    }
    if (node.contains("children"))
    {
        for (const Json & child : node.at("children"))
        {
            collectInstances(doc, child.get<int64_t>(), global, depth + 1, visited, out);
        }
    }
}

} // namespace

std::vector<Instance> instantiateScene(const Document & doc)
{
    std::vector<Instance> instances;
    const size_t nodeCount = doc.root.contains("nodes") ? doc.root.at("nodes").size() : 0;
    std::vector<bool> visited(nodeCount, false);

    if (doc.root.contains("scenes") && !doc.root.at("scenes").empty())
    {
        const int64_t sceneIndex = doc.root.value("scene", int64_t{0});
        const Json & scene = arrayElement(doc, "scenes", sceneIndex, "the default scene");
        if (scene.contains("nodes"))
        {
            for (const Json & root : scene.at("nodes"))
            {
                collectInstances(
                    doc, root.get<int64_t>(), glm::dmat4(1.0), 1, visited, instances);
            }
        }
    }
    else if (nodeCount > 0)
    {
        std::vector<bool> isChild(nodeCount, false);
        for (const Json & node : doc.root.at("nodes"))
        {
            if (node.contains("children"))
            {
                for (const Json & child : node.at("children"))
                {
                    const int64_t c = child.get<int64_t>();
                    if (c >= 0 && static_cast<size_t>(c) < nodeCount)
                    {
                        isChild[static_cast<size_t>(c)] = true;
                    }
                }
            }
        }
        for (size_t n = 0; n < nodeCount; ++n)
        {
            if (!isChild[n])
            {
                collectInstances(
                    doc, static_cast<int64_t>(n), glm::dmat4(1.0), 1, visited, instances);
            }
        }
    }
    else if (doc.root.contains("meshes"))
    {
        for (size_t m = 0; m < doc.root.at("meshes").size(); ++m)
        {
            instances.push_back({glm::dmat4(1.0), static_cast<int64_t>(m), -1});
        }
    }
    return instances;
}

} // namespace sabercat::gltf
