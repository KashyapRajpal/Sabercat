// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/project.h"

#include <glm/gtc/quaternion.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "sabercat/cloud_v1_reader.h"
#include "sabercat/cloud_v1_writer.h"
#include "sabercat/file_map.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/logger.h"
#include "sabercat/scene_loader.h"
#include "sabercat/version.h"
#include "unit_quaternion.h"
#include "zip_archive.h"

// Stored zip archives are readable by any tool; this file defines only the
// project.json layout and the per-layer folder convention on top of them.

namespace sabercat
{

namespace
{

constexpr const char * kFormat = "sabercat.project";
// The version this build writes. Version 1 (no mesh layers) is still read.
constexpr int64_t kFormatVersion = 2;
// An absent formatVersion means version 1.
constexpr int64_t kAbsentFormatVersion = 1;
constexpr const char * kProjectEntry = "project.json";
constexpr const char * kLayersFolder = "layers/";
constexpr const char * kRelightFolder = "relight/";
constexpr const char * kManifestName = "manifest.json";
constexpr size_t kMaxIdLength = 64;

constexpr const char * kKindSplats = "splats";
constexpr const char * kKindMesh = "mesh";
constexpr const char * kSourceFile = "file";

using Json = nlohmann::ordered_json;
using Bytes = std::vector<uint8_t>;

[[noreturn]] void fail(const std::string & message)
{
    throw std::runtime_error("ProjectIO: " + message);
}

bool validId(const std::string & id)
{
    if (id.empty() || id.size() > kMaxIdLength)
    {
        return false;
    }
    for (const char c : id)
    {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                        || c == '_' || c == '-';
        if (!ok)
        {
            return false;
        }
    }
    return true;
}

// Rejects a transform that cannot be baked: non-finite values, a scale that is
// not positive, or a rotation that is not unit length.
void validateTransform(const LayerTransform & transform, const std::string & where)
{
    const glm::quat & q = transform.rotation;
    const float values[] = {q.w,
                            q.x,
                            q.y,
                            q.z,
                            transform.translation.x,
                            transform.translation.y,
                            transform.translation.z,
                            transform.scale};
    for (const float value : values)
    {
        if (!std::isfinite(value))
        {
            fail(where + ": transform has a non-finite value");
        }
    }
    if (!(transform.scale > 0.0f))
    {
        fail(where + ": transform scale must be > 0");
    }
    if (!isUnitLength(q.w, q.x, q.y, q.z))
    {
        fail(where + ": transform rotation is not unit length");
    }
}

// The mesh placement rules: finite values, a unit rotation, a scale above zero on each axis.
void validatePlacement(const MeshLayerPlacement & placement, const std::string & where)
{
    const glm::quat & q = placement.rotation;
    const float values[] = {q.w,
                            q.x,
                            q.y,
                            q.z,
                            placement.translation.x,
                            placement.translation.y,
                            placement.translation.z,
                            placement.scale.x,
                            placement.scale.y,
                            placement.scale.z};
    for (const float value : values)
    {
        if (!std::isfinite(value))
        {
            fail(where + ": placement has a non-finite value");
        }
    }
    if (!(placement.scale.x > 0.0f && placement.scale.y > 0.0f && placement.scale.z > 0.0f))
    {
        fail(where + ": placement scale must be > 0");
    }
    if (!isUnitLength(q.w, q.x, q.y, q.z))
    {
        fail(where + ": placement rotation is not unit length");
    }
}

Json transformToJson(const LayerTransform & transform)
{
    Json translation = Json::array();
    translation.push_back(static_cast<double>(transform.translation.x));
    translation.push_back(static_cast<double>(transform.translation.y));
    translation.push_back(static_cast<double>(transform.translation.z));

    Json rotation = Json::array();
    rotation.push_back(static_cast<double>(transform.rotation.x));
    rotation.push_back(static_cast<double>(transform.rotation.y));
    rotation.push_back(static_cast<double>(transform.rotation.z));
    rotation.push_back(static_cast<double>(transform.rotation.w));

    Json json = Json::object();
    json["translation"] = translation;
    json["rotation"] = rotation;
    json["scale"] = static_cast<double>(transform.scale);
    return json;
}

Json placementToJson(const MeshLayerPlacement & placement)
{
    Json translation = Json::array();
    translation.push_back(static_cast<double>(placement.translation.x));
    translation.push_back(static_cast<double>(placement.translation.y));
    translation.push_back(static_cast<double>(placement.translation.z));

    Json rotation = Json::array();
    rotation.push_back(static_cast<double>(placement.rotation.x));
    rotation.push_back(static_cast<double>(placement.rotation.y));
    rotation.push_back(static_cast<double>(placement.rotation.z));
    rotation.push_back(static_cast<double>(placement.rotation.w));

    Json scale = Json::array();
    scale.push_back(static_cast<double>(placement.scale.x));
    scale.push_back(static_cast<double>(placement.scale.y));
    scale.push_back(static_cast<double>(placement.scale.z));

    Json json = Json::object();
    json["translation"] = translation;
    json["rotation"] = rotation;
    json["scale"] = scale;
    return json;
}

// Member lookup that names what is missing.
const Json & member(const Json & object, const char * key, const std::string & where)
{
    if (!object.is_object() || !object.contains(key))
    {
        fail(where + ": missing \"" + key + "\"");
    }
    return object.at(key);
}

std::string asString(const Json & value, const std::string & where)
{
    if (!value.is_string())
    {
        fail(where + " must be a string");
    }
    return value.get<std::string>();
}

bool asBool(const Json & value, const std::string & where)
{
    if (!value.is_boolean())
    {
        fail(where + " must be true or false");
    }
    return value.get<bool>();
}

float asFloat(const Json & value, const std::string & where)
{
    if (!value.is_number())
    {
        fail(where + " must be a number");
    }
    return static_cast<float>(value.get<double>());
}

// An array of exactly `count` numbers, as floats.
std::vector<float> asFloats(const Json & value, size_t count, const std::string & where)
{
    if (!value.is_array() || value.size() != count)
    {
        fail(where + " must be an array of " + std::to_string(count) + " numbers");
    }
    std::vector<float> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        out.push_back(asFloat(value[i], where));
    }
    return out;
}

// A non-negative integer as uint64.
uint64_t asUint64(const Json & value, const std::string & where)
{
    if (value.is_number_unsigned())
    {
        return value.get<uint64_t>();
    }
    if (value.is_number_integer() && value.get<int64_t>() >= 0)
    {
        return static_cast<uint64_t>(value.get<int64_t>());
    }
    fail(where + " must be a non-negative integer");
}

uint32_t asUint32(const Json & value, const std::string & where)
{
    const uint64_t number = asUint64(value, where);
    if (number > std::numeric_limits<uint32_t>::max())
    {
        fail(where + " is out of range");
    }
    return static_cast<uint32_t>(number);
}

LayerTransform transformFromJson(const Json & json, const std::string & where)
{
    if (!json.is_object())
    {
        fail(where + " transform must be an object");
    }
    const std::vector<float> t = asFloats(member(json, "translation", where), 3, where + " translation");
    const std::vector<float> r = asFloats(member(json, "rotation", where), 4, where + " rotation");

    LayerTransform transform;
    transform.translation = glm::vec3(t[0], t[1], t[2]);
    transform.rotation = glm::quat(r[3], r[0], r[1], r[2]); // glm (w, x, y, z)
    transform.scale = asFloat(member(json, "scale", where), where + " scale");
    validateTransform(transform, where);
    return transform;
}

MeshLayerPlacement placementFromJson(const Json & json, const std::string & where)
{
    if (!json.is_object())
    {
        fail(where + " placement must be an object");
    }
    const std::vector<float> t = asFloats(member(json, "translation", where), 3, where + " placement translation");
    const std::vector<float> r = asFloats(member(json, "rotation", where), 4, where + " placement rotation");
    const std::vector<float> s = asFloats(member(json, "scale", where), 3, where + " placement scale");

    MeshLayerPlacement placement;
    placement.translation = glm::vec3(t[0], t[1], t[2]);
    placement.rotation = glm::quat(r[3], r[0], r[1], r[2]); // glm (w, x, y, z)
    placement.scale = glm::vec3(s[0], s[1], s[2]);
    validatePlacement(placement, where);
    return placement;
}

// The "instances" array: sorted by index, unique, each with an objectToLayer, a hidden flag, or both.
std::vector<MeshInstanceOverride> overridesFromJson(const Json & json, const std::string & where)
{
    if (!json.is_array())
    {
        fail(where + " instances must be an array");
    }
    std::vector<MeshInstanceOverride> out;
    out.reserve(json.size());
    for (size_t i = 0; i < json.size(); ++i)
    {
        const Json & entry = json[i];
        const std::string at = where + " instance " + std::to_string(i);
        if (!entry.is_object())
        {
            fail(at + " must be an object");
        }
        MeshInstanceOverride edit;
        edit.instance = asUint32(member(entry, "index", at), at + " index");
        if (!out.empty() && edit.instance <= out.back().instance)
        {
            fail(where + ": instances must be sorted by index and unique");
        }
        if (entry.contains("objectToLayer"))
        {
            const std::vector<float> m = asFloats(entry.at("objectToLayer"), 16, at + " objectToLayer");
            for (const float value : m)
            {
                if (!std::isfinite(value))
                {
                    fail(at + " objectToLayer has a non-finite value");
                }
            }
            for (int c = 0; c < 4; ++c)
            {
                for (int r = 0; r < 4; ++r)
                {
                    edit.objectToLayer[c][r] = m[static_cast<size_t>(c * 4 + r)]; // column-major
                }
            }
            edit.flags |= kMeshOverrideTransform;
        }
        if (entry.contains("hidden") && asBool(entry.at("hidden"), at + " hidden"))
        {
            edit.flags |= kMeshOverrideHidden;
        }
        out.push_back(edit);
    }
    return out;
}

// The "instances" array to write: entries with neither flag are skipped. Sorted
// and unique indices are required of every override, written or not.
Json overridesToJson(const ProjectMeshLayer & mesh, const std::string & where)
{
    Json out = Json::array();
    bool first = true;
    uint32_t previous = 0;
    for (const MeshInstanceOverride & edit : mesh.overrides)
    {
        if (!first && edit.instance <= previous)
        {
            fail(where + ": instance overrides must be sorted by index and unique");
        }
        first = false;
        previous = edit.instance;

        const uint32_t bits = edit.flags & (kMeshOverrideTransform | kMeshOverrideHidden);
        if (bits == 0)
        {
            continue;
        }
        Json entry = Json::object();
        entry["index"] = edit.instance;
        if ((bits & kMeshOverrideTransform) != 0)
        {
            Json matrix = Json::array();
            for (int c = 0; c < 4; ++c)
            {
                for (int r = 0; r < 4; ++r)
                {
                    const float value = edit.objectToLayer[c][r];
                    if (!std::isfinite(value))
                    {
                        fail(where + ": instance override matrix has a non-finite value");
                    }
                    matrix.push_back(static_cast<double>(value));
                }
            }
            entry["objectToLayer"] = matrix;
        }
        if ((bits & kMeshOverrideHidden) != 0)
        {
            entry["hidden"] = true;
        }
        out.push_back(entry);
    }
    return out;
}

std::string bytesToString(const Bytes & bytes)
{
    return std::string(bytes.begin(), bytes.end());
}

// A std::filesystem path from the UTF-8 text the project file holds.
std::filesystem::path pathFromUtf8(const std::string & text)
{
    // assign() rather than the (pointer, size) constructor: clang with libstdc++ 12 leaves
    // basic_string<char8_t>::_M_construct<const char8_t *> unresolved at link time.
    std::u8string utf8;
    utf8.assign(reinterpret_cast<const char8_t *>(text.data()), text.size());
    return std::filesystem::path(utf8);
}

// The UTF-8 text of a path, with its native separators.
std::string utf8Text(const std::filesystem::path & path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

// The UTF-8 text of a path, with '/' separators as project.json stores them.
std::string utf8GenericText(const std::filesystem::path & path)
{
    const std::u8string text = path.generic_u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

bool isSeparator(char c)
{
    return c == '\\' || c == '/';
}

bool isAsciiLetter(char c)
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

// Why a stored source path must not be opened, or "" when it may be. The project
// may come from anywhere, so UNC and device paths (which can leak credentials),
// URL schemes and alternate data streams are refused. Relative paths (including
// "..") and local absolute drive paths are accepted.
std::string unsafePathReason(const std::string & text)
{
    if (text.empty())
    {
        return "empty path";
    }
    if (isSeparator(text[0]))
    {
        if (text.size() >= 2 && isSeparator(text[1]))
        {
            return "UNC or device path";
        }
        return "rooted path without a drive";
    }
    const size_t colon = text.find(':');
    if (colon == std::string::npos)
    {
        return "";
    }
    if (colon == 1 && isAsciiLetter(text[0]) && text.find(':', 2) == std::string::npos)
    {
        // A drive designator: a letter, a colon and then a separator. "C:name" is
        // drive-relative and is refused; a single letter before "://" and a server name is a UNC path in disguise.
        if (text.size() < 3 || !isSeparator(text[2]))
        {
            return "drive-relative path";
        }
        if (text.size() >= 4 && isSeparator(text[3]))
        {
            return "UNC or device path";
        }
        return "";
    }
    // Letters, then a colon and a slash, is a URL scheme; anything else is an
    // NTFS alternate data stream.
    bool scheme = colon >= 2 && colon + 1 < text.size() && isSeparator(text[colon + 1]);
    for (size_t i = 0; scheme && i < colon; ++i)
    {
        scheme = isAsciiLetter(text[i]);
    }
    return scheme ? "URL scheme" : "alternate data stream";
}

// The source path to write: relative to the folder of the destination file when
// one exists, otherwise absolute (a different drive). Both with '/' separators.
std::string storedSourcePath(const std::string & sourcePath, const std::filesystem::path & destFolder)
{
    const std::filesystem::path source = pathFromUtf8(sourcePath);
    std::error_code ec;
    const std::filesystem::path canonicalSource = std::filesystem::weakly_canonical(source, ec);
    if (ec)
    {
        return utf8GenericText(source);
    }
    const std::filesystem::path canonicalFolder = std::filesystem::weakly_canonical(destFolder, ec);
    if (ec)
    {
        return utf8GenericText(canonicalSource);
    }
    const std::filesystem::path relative = std::filesystem::relative(canonicalSource, canonicalFolder, ec);
    if (!ec && !relative.empty())
    {
        return utf8GenericText(relative);
    }
    return utf8GenericText(canonicalSource);
}

// The source JSON object of a mesh layer record.
Json sourceToJson(const ProjectMeshLayer & mesh, const std::filesystem::path & destFolder,
                  const std::string & where)
{
    if (!mesh.rawSourceJson.empty())
    {
        try
        {
            return Json::parse(mesh.rawSourceJson);
        }
        catch (const Json::exception & error)
        {
            fail(where + ": stored source is not valid JSON (" + error.what() + ")");
        }
    }
    if (mesh.scene && mesh.sourcePath.empty())
    {
        fail(where + ": mesh layer has no source path");
    }
    // A source that was unsafe on load has no resolved path; its stored text is written back.
    const std::string path = mesh.sourcePath.empty() ? mesh.storedPath : storedSourcePath(mesh.sourcePath, destFolder);
    const uint32_t instanceCount = mesh.scene ? static_cast<uint32_t>(mesh.scene->instances.size())
                                              : mesh.instanceCount;
    Json source = Json::object();
    source["type"] = kSourceFile;
    source["path"] = path;
    source["bytes"] = mesh.sourceBytes;
    source["instanceCount"] = instanceCount;
    return source;
}

Json meshLayerToJson(const ProjectLayer & layer, const std::filesystem::path & destFolder,
                     const std::string & where)
{
    const ProjectMeshLayer & mesh = *layer.mesh;
    validatePlacement(mesh.placement, where);

    Json entry = Json::object();
    entry["id"] = layer.id;
    entry["kind"] = kKindMesh;
    entry["name"] = layer.name;
    entry["visible"] = layer.visible;
    entry["locked"] = layer.locked;
    entry["placement"] = placementToJson(mesh.placement);
    entry["source"] = sourceToJson(mesh, destFolder, where);
    Json instances = overridesToJson(mesh, where);
    if (!instances.empty())
    {
        entry["instances"] = instances;
    }
    return entry;
}

// The mesh part of a layer record that has kind "mesh". Only the source type
// "file" is read; another type keeps its record for a re-save.
ProjectMeshLayer meshFromJson(const Json & entry, const std::string & where)
{
    ProjectMeshLayer mesh;
    mesh.placement = placementFromJson(member(entry, "placement", where), where);

    const Json & source = member(entry, "source", where);
    if (!source.is_object())
    {
        fail(where + " source must be an object");
    }
    const std::string sourceWhere = where + " source";
    const std::string type = asString(member(source, "type", sourceWhere), sourceWhere + " type");
    if (type == kSourceFile)
    {
        mesh.storedPath = asString(member(source, "path", sourceWhere), sourceWhere + " path");
        mesh.sourceBytes = asUint64(member(source, "bytes", sourceWhere), sourceWhere + " bytes");
        mesh.instanceCount = asUint32(member(source, "instanceCount", sourceWhere), sourceWhere + " instanceCount");
    }
    else
    {
        mesh.rawSourceJson = source.dump();
        mesh.problem = "source type '" + type + "' needs a newer Sabercat";
    }

    if (entry.contains("instances"))
    {
        mesh.overrides = overridesFromJson(entry.at("instances"), where);
    }
    return mesh;
}

// Reads a mesh layer's source file. A missing, unsafe or unreadable source leaves
// the layer unavailable (scene null, problem set); it never fails the load.
void loadMeshSource(ProjectMeshLayer & mesh, const std::filesystem::path & baseFolder)
{
    const std::string reason = unsafePathReason(mesh.storedPath);
    if (!reason.empty())
    {
        mesh.problem = "unsafe path (" + reason + ")";
        return;
    }
    const std::filesystem::path stored = pathFromUtf8(mesh.storedPath);
    const std::filesystem::path resolved =
        (stored.is_absolute() ? stored : baseFolder / stored).lexically_normal();
    mesh.sourcePath = utf8Text(resolved);

    std::error_code ec;
    if (!std::filesystem::exists(resolved, ec) || ec)
    {
        mesh.problem = "file not found: " + mesh.sourcePath;
        return;
    }
    const uint64_t size = static_cast<uint64_t>(std::filesystem::file_size(resolved, ec));
    if (ec)
    {
        mesh.problem = "cannot read the size of " + mesh.sourcePath;
        return;
    }
    try
    {
        const std::shared_ptr<MeshScene> scene = readMeshes(mesh.sourcePath);
        mesh.warnings = scene->warnings;
        if (size != mesh.sourceBytes)
        {
            mesh.warnings.push_back("source file size changed since the project was saved");
        }
        const uint32_t count = static_cast<uint32_t>(scene->instances.size());
        if (count != mesh.instanceCount)
        {
            mesh.warnings.push_back("source instance count changed since the project was saved");
        }
        mesh.scene = scene;
        mesh.sourceBytes = size;
        mesh.instanceCount = count;
        mesh.problem.clear();
    }
    catch (const std::exception & error)
    {
        mesh.problem = error.what();
    }
}

} // namespace

void ProjectIO::save(const Project & project, const std::string & path)
{
    // Everything is built and checked in memory first, so an invalid project
    // throws before any file is created.
    const std::filesystem::path destFolder = std::filesystem::absolute(pathFromUtf8(path)).parent_path();

    FileMap files;
    Json layers = Json::array();
    std::set<std::string> ids;
    for (const ProjectLayer & layer : project.layers)
    {
        const std::string where = "save: layer '" + layer.id + "'";
        if (!validId(layer.id))
        {
            fail(where + ": id must be 1 to 64 characters of [A-Za-z0-9_-]");
        }
        if (!ids.insert(layer.id).second)
        {
            fail(where + ": duplicate layer id");
        }
        if (layer.isMesh())
        {
            if (layer.cloud)
            {
                fail(where + ": has both a cloud and a mesh");
            }
            layers.push_back(meshLayerToJson(layer, destFolder, where));
            continue;
        }
        if (!layer.cloud)
        {
            fail(where + ": null cloud");
        }
        validateTransform(layer.transform, where);

        try
        {
            const FileMap cloudFiles = CloudV1Writer::encode(*layer.cloud);
            for (const auto & [name, bytes] : cloudFiles)
            {
                files["layers/" + layer.id + "/" + name] = bytes;
            }
            const FileMap relightFiles = RelightSidecar::encode(*layer.cloud);
            for (const auto & [name, bytes] : relightFiles)
            {
                files["layers/" + layer.id + "/" + kRelightFolder + name] = bytes;
            }
        }
        catch (const std::runtime_error & error)
        {
            fail(where + ": " + error.what());
        }

        Json entry = Json::object();
        entry["id"] = layer.id;
        entry["name"] = layer.name;
        entry["visible"] = layer.visible;
        entry["locked"] = layer.locked;
        entry["antialiased"] = layer.cloud->antialiased();
        entry["transform"] = transformToJson(layer.transform);
        layers.push_back(entry);
    }

    Json app;
    try
    {
        app = Json::parse(project.appStateJson);
    }
    catch (const Json::exception & error)
    {
        fail(std::string("save: app state is not valid JSON: ") + error.what());
    }
    if (!app.is_object())
    {
        fail("save: app state must be a JSON object");
    }

    std::string text;
    try
    {
        Json root = Json::object();
        root["format"] = kFormat;
        root["formatVersion"] = kFormatVersion;
        Json savedWith = Json::object();
        savedWith["sabercat"] = sabercat::kVersionString;
        root["savedWith"] = savedWith;
        root["layers"] = layers;
        root["app"] = app;
        text = root.dump(2) + "\n";
    }
    catch (const Json::exception & error)
    {
        fail(std::string("save: project.json cannot be written (") + error.what() + ")");
    }
    files[kProjectEntry] = Bytes(text.begin(), text.end());

    // Write beside the destination, then rename over it: a failure at any point
    // leaves the existing file as it was.
    const std::string tempPath = path + ".tmp";
    try
    {
        zip::writeStoredZip(tempPath, files);
        std::filesystem::rename(std::filesystem::u8path(tempPath), std::filesystem::u8path(path));
    }
    catch (...)
    {
        std::error_code ignored;
        std::filesystem::remove(std::filesystem::u8path(tempPath), ignored);
        throw;
    }
}

Project ProjectIO::load(Device & device, const std::string & path)
{
    FileMap files = zip::readZip(path, "ProjectIO::load");

    const auto projectIt = files.find(kProjectEntry);
    if (projectIt == files.end())
    {
        fail("load: " + path + " has no project.json");
    }
    Json root;
    try
    {
        root = Json::parse(bytesToString(projectIt->second));
    }
    catch (const Json::exception & error)
    {
        fail(std::string("load: project.json is not valid JSON: ") + error.what());
    }
    if (!root.is_object())
    {
        fail("load: project.json must be a JSON object");
    }

    const std::string format = asString(member(root, "format", "load"), "load: format");
    if (format != kFormat)
    {
        fail("load: not a Sabercat project (format \"" + format + "\")");
    }
    int64_t formatVersion = kAbsentFormatVersion;
    if (root.contains("formatVersion"))
    {
        const Json & versionJson = root.at("formatVersion");
        if (!versionJson.is_number_integer())
        {
            fail("load: formatVersion must be an integer");
        }
        formatVersion = versionJson.get<int64_t>();
    }
    if (formatVersion > kFormatVersion)
    {
        fail("load: project format version " + std::to_string(formatVersion)
             + " is newer than this Sabercat reads (" + std::to_string(kFormatVersion)
             + "); update Sabercat");
    }
    if (formatVersion < 1)
    {
        fail("load: formatVersion " + std::to_string(formatVersion) + " is invalid");
    }

    Project project;
    project.loadedFormatVersion = formatVersion;
    project.savedWithVersion = asString(
        member(member(root, "savedWith", "load"), "sabercat", "load: savedWith"),
        "load: savedWith.sabercat");

    const Json & layersJson = member(root, "layers", "load");
    if (!layersJson.is_array())
    {
        fail("load: layers must be an array");
    }

    // Layer metadata first, so the archive entries can be matched to layers.
    std::map<std::string, size_t> indexById;
    std::vector<bool> antialiasedFlags; // by layer index; false for a mesh layer
    for (size_t i = 0; i < layersJson.size(); ++i)
    {
        const Json & entry = layersJson[i];
        const std::string id = asString(member(entry, "id", "load: layer " + std::to_string(i)),
                                        "load: layer " + std::to_string(i) + " id");
        const std::string where = "load: layer '" + id + "'";
        if (!validId(id))
        {
            fail(where + ": id must be 1 to 64 characters of [A-Za-z0-9_-]");
        }
        if (!indexById.emplace(id, i).second)
        {
            fail(where + ": duplicate layer id");
        }

        std::string kind = kKindSplats;
        if (entry.contains("kind"))
        {
            if (formatVersion < 2)
            {
                fail(where + " has a kind, which needs formatVersion 2");
            }
            kind = asString(entry.at("kind"), where + " kind");
        }

        ProjectLayer layer;
        layer.id = id;
        layer.name = asString(member(entry, "name", where), where + " name");
        layer.visible = asBool(member(entry, "visible", where), where + " visible");
        layer.locked = asBool(member(entry, "locked", where), where + " locked");
        if (kind == kKindSplats)
        {
            antialiasedFlags.push_back(asBool(member(entry, "antialiased", where), where + " antialiased"));
            layer.transform = transformFromJson(member(entry, "transform", where), where);
        }
        else if (kind == kKindMesh)
        {
            antialiasedFlags.push_back(false);
            layer.mesh = meshFromJson(entry, where);
        }
        else
        {
            fail(where + " has kind '" + kind + "', which needs a newer Sabercat");
        }
        project.layers.push_back(std::move(layer));
    }

    // Split the archive entries by layer. Anything the format does not name is
    // skipped, so a newer writer's extra entries do not break this reader.
    std::vector<FileMap> cloudFiles(project.layers.size());
    std::vector<FileMap> relightFiles(project.layers.size());
    std::vector<std::string> unknown;
    const std::string layersPrefix = kLayersFolder;
    const std::string relightPrefix = kRelightFolder;
    for (auto & [name, bytes] : files)
    {
        if (name == kProjectEntry)
        {
            continue;
        }
        const size_t slash = name.find('/', layersPrefix.size());
        if (name.compare(0, layersPrefix.size(), layersPrefix) != 0 || slash == std::string::npos)
        {
            unknown.push_back(name);
            continue;
        }
        const std::string id = name.substr(layersPrefix.size(), slash - layersPrefix.size());
        const std::string inside = name.substr(slash + 1);
        const auto found = indexById.find(id);
        if (found == indexById.end() || inside.empty() || project.layers[found->second].isMesh())
        {
            unknown.push_back(name);
            continue;
        }
        if (inside.compare(0, relightPrefix.size(), relightPrefix) == 0)
        {
            relightFiles[found->second][inside.substr(relightPrefix.size())] = std::move(bytes);
        }
        else
        {
            cloudFiles[found->second][inside] = std::move(bytes);
        }
    }
    if (!unknown.empty())
    {
        Logger::warning("ProjectIO::load: ignoring " + std::to_string(unknown.size())
                        + " entr" + (unknown.size() == 1 ? "y" : "ies")
                        + " the project does not name, e.g. \"" + unknown.front() + "\"");
    }

    // The clouds, in layer order.
    for (size_t i = 0; i < project.layers.size(); ++i)
    {
        ProjectLayer & layer = project.layers[i];
        if (layer.isMesh())
        {
            continue;
        }
        const std::string where = "load: layer '" + layer.id + "'";
        if (cloudFiles[i].find(kManifestName) == cloudFiles[i].end())
        {
            fail(where + ": its files are missing (no " + kManifestName + " under " + kLayersFolder
                 + layer.id + "/)");
        }
        const std::string label = std::string(kLayersFolder) + layer.id;
        layer.cloud = CloudV1Reader::read(device, cloudFiles[i], label);
        if (!relightFiles[i].empty())
        {
            RelightSidecar::decode(relightFiles[i], *layer.cloud, label + "/" + kRelightFolder);
        }
        layer.cloud->setAntialiased(antialiasedFlags[i]);
        layer.cloud->computeBounds();
    }

    // The mesh sources, relative to the folder of this project file.
    const std::filesystem::path baseFolder = std::filesystem::absolute(pathFromUtf8(path)).parent_path();
    for (ProjectLayer & layer : project.layers)
    {
        if (layer.isMesh() && layer.mesh->rawSourceJson.empty())
        {
            loadMeshSource(*layer.mesh, baseFolder);
        }
    }

    const Json & app = member(root, "app", "load");
    if (!app.is_object())
    {
        fail("load: app must be a JSON object");
    }
    project.appStateJson = app.dump();
    return project;
}

namespace
{

// The placement in double, before the one rounding to float.
glm::dmat4 placementInDouble(const MeshLayerPlacement & placement)
{
    glm::dmat4 translate(1.0);
    translate[3] = glm::dvec4(glm::dvec3(placement.translation), 1.0);

    const glm::quat & q = placement.rotation;
    const glm::dquat rotationQuat(static_cast<double>(q.w), static_cast<double>(q.x),
                                  static_cast<double>(q.y), static_cast<double>(q.z));
    const glm::dmat4 rotate = glm::mat4_cast(rotationQuat);

    glm::dmat4 scale(1.0);
    scale[0][0] = static_cast<double>(placement.scale.x);
    scale[1][1] = static_cast<double>(placement.scale.y);
    scale[2][2] = static_cast<double>(placement.scale.z);

    return translate * rotate * scale;
}

// The edit for `instance`, or null. overrides are sorted by instance and unique.
const MeshInstanceOverride * findOverride(const ProjectMeshLayer & layer, uint32_t instance)
{
    const auto end = layer.overrides.end();
    const auto it = std::lower_bound(layer.overrides.begin(), end, instance,
                                     [](const MeshInstanceOverride & entry, uint32_t value)
                                     { return entry.instance < value; });
    return (it != end && it->instance == instance) ? &*it : nullptr;
}

} // namespace

glm::mat4 MeshLayerPlacement::matrix() const
{
    return glm::mat4(placementInDouble(*this));
}

bool MeshLayerPlacement::isIdentity() const
{
    return rotation.w == 1.0f && rotation.x == 0.0f && rotation.y == 0.0f && rotation.z == 0.0f
           && translation == glm::vec3(0.0f) && scale == glm::vec3(1.0f);
}

glm::mat4 meshInstanceToLayer(const ProjectMeshLayer & layer, uint32_t instance)
{
    if (!layer.scene || instance >= layer.scene->instances.size())
    {
        throw std::out_of_range("meshInstanceToLayer: instance " + std::to_string(instance)
                                + " is not an instance of the mesh source");
    }
    const MeshInstanceOverride * edit = findOverride(layer, instance);
    if (edit && (edit->flags & kMeshOverrideTransform) != 0)
    {
        return edit->objectToLayer;
    }
    return layer.scene->instances[instance].objectToWorld;
}

glm::mat4 meshInstanceToWorld(const ProjectMeshLayer & layer, uint32_t instance)
{
    const glm::dmat4 toLayer(meshInstanceToLayer(layer, instance));
    return glm::mat4(placementInDouble(layer.placement) * toLayer);
}

bool meshInstanceVisible(const ProjectLayer & layer, uint32_t instance)
{
    if (!layer.mesh || !layer.visible || !layer.mesh->scene
        || instance >= layer.mesh->scene->instances.size())
    {
        return false;
    }
    const MeshInstanceOverride * edit = findOverride(*layer.mesh, instance);
    if (edit && (edit->flags & kMeshOverrideHidden) != 0)
    {
        return false;
    }
    return (layer.mesh->scene->instances[instance].flags & kMeshInstanceVisible) != 0;
}

} // namespace sabercat
