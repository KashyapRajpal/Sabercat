// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// ProjectIO checks for format version 2, mesh layers and the frozen 1.1.0 fixture
// (docs/plans/1.2.0-studio-mesh-gizmo.md, sections 8.2 and 8.3):
//  (a) v2 round trips, bit-exact: ids, names, flags, kinds, placement and override
//      floats (memcmp), override indices, flags and matrices, bytes, instanceCount
//      and the relative source path. A mixed, a mesh-only, a splat-only and an empty
//      project each save as "formatVersion": 2.
//  (b) The v1_1_0 fixture loads as version 1, and every layer's flags, name, transform
//      bit patterns, stream digests (FNV-1a 64) and the app block equal
//      v1_1_0.expected.json. The same file without its formatVersion key loads alike.
//  (c) Conversion: the fixture, saved by this build, reads back as version 2 with the
//      same layer data. Its layer objects and layers/ entries are byte-identical, and
//      only formatVersion and savedWith differ at the top level.
//  (d) Refusals: formatVersion 0, negative and non-integer values; a kind key in a
//      formatVersion 1 file; an unknown kind, named with its layer id; unsorted or
//      duplicate override indices on load and on save; invalid mesh layers on save.
//  (e) A source of another type loads unavailable and re-saves its record unchanged.
//  (f) Unsafe paths (UNC, device, URL scheme, alternate stream, empty), a missing file
//      and corrupt files load unavailable, with the splat layers intact, and re-save
//      with their source and placement records unchanged.
//  (g) Save As to a sibling folder rewrites the relative source path, and the reload
//      reads the same source. Size and instance-count changes warn, and overrides past
//      the instance count are kept.
// The mesh sources are a unit cube written as OBJ into a scratch folder. The render
// hash is not checked here.

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sabercat/device.h"
#include "sabercat/file_map.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/mesh.h"
#include "sabercat/project.h"
#include "sabercat/render_config.h"
#include "sabercat/scene_loader.h"
#include "zip_archive.h"

#ifndef SABERCAT_PROJECT_FIXTURE_DIR
#error "SABERCAT_PROJECT_FIXTURE_DIR must name examples/project_test/fixtures"
#endif

using namespace sabercat;
namespace fs = std::filesystem;

// main.cpp: runs these checks in a scratch folder and returns the failure count.
int runV2Checks(Device & device, const fs::path & dir, const Project & splatProject);

namespace
{

using Bytes = std::vector<uint8_t>;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string & what)
{
    ++g_checks;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
    {
        ++g_failures;
    }
}

// Runs one case. An exception fails that case by name, and the other cases still run.
template <typename Action> void runCase(const std::string & name, Action action)
{
    try
    {
        action();
    }
    catch (const std::exception & error)
    {
        check(false, name + " threw: " + error.what());
    }
}

Bytes readBytes(const fs::path & file)
{
    std::ifstream in(file, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void writeBytes(const fs::path & file, const Bytes & bytes)
{
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

Bytes bytesOfText(const std::string & text)
{
    return Bytes(text.begin(), text.end());
}

std::string textOf(const Bytes & bytes)
{
    return std::string(bytes.begin(), bytes.end());
}

// The UTF-8 form of a path, for ProjectIO's UTF-8 string arguments.
std::string utf8String(const fs::path & path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

// Bitwise equality: -0.0 differs from 0.0.
bool sameFloat(float a, float b)
{
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

template <typename T> bool sameBits(const std::vector<T> & a, const std::vector<T> & b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool sameTransform(const LayerTransform & a, const LayerTransform & b)
{
    return sameFloat(a.rotation.w, b.rotation.w) && sameFloat(a.rotation.x, b.rotation.x)
           && sameFloat(a.rotation.y, b.rotation.y) && sameFloat(a.rotation.z, b.rotation.z)
           && sameFloat(a.translation.x, b.translation.x) && sameFloat(a.translation.y, b.translation.y)
           && sameFloat(a.translation.z, b.translation.z) && sameFloat(a.scale, b.scale);
}

// A float's bit pattern as 0x and eight lowercase hex digits.
std::string hexFloat(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    char text[16];
    std::snprintf(text, sizeof text, "0x%08x", static_cast<unsigned int>(bits));
    return text;
}

// A digest as sixteen lowercase hex digits.
std::string hexDigest(uint64_t value)
{
    char text[24];
    std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
    return text;
}

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

// FNV-1a 64 over `bytes` raw bytes at `data`, continuing from `hash`.
uint64_t fnv1a(uint64_t hash, const void * data, size_t bytes)
{
    const auto * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i)
    {
        hash ^= p[i];
        hash *= kFnvPrime;
    }
    return hash;
}

// FNV-1a 64 over the raw bytes of a host vector, in order.
template <typename T> uint64_t digestOf(const std::vector<T> & values)
{
    return fnv1a(kFnvOffsetBasis, values.data(), values.size() * sizeof(T));
}

// The digest of every host stream the cloud holds, under the keys of
// v1_1_0.expected.json. shCoefficients.dc is lane 0 of each Gaussian's vec4 block and
// shCoefficients.rest is lanes 1 to kShCoefficientsPerGaussian - 1, each hashed in
// Gaussian order. The rest stream exists only above degree 0; relight streams exist
// only when the cloud holds them.
std::map<std::string, std::string> streamDigests(const GaussianCloud & cloud)
{
    std::map<std::string, std::string> out;
    out["positions"] = hexDigest(digestOf(cloud.positions()));
    out["scales"] = hexDigest(digestOf(cloud.scales()));
    out["rotations"] = hexDigest(digestOf(cloud.rotations()));
    out["opacities"] = hexDigest(digestOf(cloud.opacities()));

    const size_t lanes = static_cast<size_t>(kShCoefficientsPerGaussian);
    const std::vector<glm::vec4> & sh = cloud.shCoefficients();
    const size_t gaussians = cloud.count();
    uint64_t dc = kFnvOffsetBasis;
    for (size_t i = 0; i < gaussians; ++i)
    {
        dc = fnv1a(dc, &sh[i * lanes], sizeof(glm::vec4));
    }
    out["shCoefficients.dc"] = hexDigest(dc);
    if (cloud.shDegree() > 0)
    {
        uint64_t rest = kFnvOffsetBasis;
        for (size_t i = 0; i < gaussians; ++i)
        {
            for (size_t k = 1; k < lanes; ++k)
            {
                rest = fnv1a(rest, &sh[i * lanes + k], sizeof(glm::vec4));
            }
        }
        out["shCoefficients.rest"] = hexDigest(rest);
    }
    if (!cloud.normals().empty())
    {
        out["normals"] = hexDigest(digestOf(cloud.normals()));
    }
    if (!cloud.baseColorRoughness().empty())
    {
        out["baseColorRoughness"] = hexDigest(digestOf(cloud.baseColorRoughness()));
    }
    if (!cloud.metallic().empty())
    {
        out["metallic"] = hexDigest(digestOf(cloud.metallic()));
    }
    if (!cloud.visibility().empty())
    {
        out["visibility"] = hexDigest(digestOf(cloud.visibility()));
    }
    return out;
}

// Names the first stream that differs between two clouds, or returns "" when they match.
std::string firstStreamDifference(const GaussianCloud & a, const GaussianCloud & b)
{
    if (a.count() != b.count())
        return "count";
    if (a.shDegree() != b.shDegree())
        return "shDegree";
    if (a.antialiased() != b.antialiased())
        return "antialiased";
    if (!sameBits(a.positions(), b.positions()))
        return "positions";
    if (!sameBits(a.scales(), b.scales()))
        return "scales";
    if (!sameBits(a.rotations(), b.rotations()))
        return "rotations";
    if (!sameBits(a.opacities(), b.opacities()))
        return "opacities";
    if (!sameBits(a.shCoefficients(), b.shCoefficients()))
        return "shCoefficients";
    if (!sameBits(a.normals(), b.normals()))
        return "normals";
    if (!sameBits(a.baseColorRoughness(), b.baseColorRoughness()))
        return "baseColorRoughness";
    if (!sameBits(a.metallic(), b.metallic()))
        return "metallic";
    if (!sameBits(a.visibility(), b.visibility()))
        return "visibility";
    return "";
}

// A transform's floats as bit patterns: translation xyz, rotation xyzw, scale.
std::vector<std::string> transformBits(const LayerTransform & t)
{
    return {hexFloat(t.translation.x), hexFloat(t.translation.y), hexFloat(t.translation.z),
            hexFloat(t.rotation.x),    hexFloat(t.rotation.y),    hexFloat(t.rotation.z),
            hexFloat(t.rotation.w),    hexFloat(t.scale)};
}

// The same floats from a transform object of v1_1_0.expected.json.
std::vector<std::string> expectedTransformBits(const nlohmann::json & transform)
{
    std::vector<std::string> out;
    for (const nlohmann::json & value : transform.at("translation"))
    {
        out.push_back(value.get<std::string>());
    }
    for (const nlohmann::json & value : transform.at("rotationXyzw"))
    {
        out.push_back(value.get<std::string>());
    }
    out.push_back(transform.at("scale").get<std::string>());
    return out;
}

std::string joined(const std::vector<std::string> & values)
{
    std::string out;
    for (const std::string & value : values)
    {
        if (!out.empty())
        {
            out += ' ';
        }
        out += value;
    }
    return out;
}

// The project.json text of a saved archive, or "" when it has none.
std::string projectText(const fs::path & file)
{
    const FileMap files = zip::readZip(utf8String(file), "v2_checks");
    const auto found = files.find("project.json");
    return found == files.end() ? std::string() : textOf(found->second);
}

// Parses JSON text. A null value when the text does not parse, so the checks on it fail.
nlohmann::json parseJson(const std::string & text)
{
    try
    {
        return nlohmann::json::parse(text);
    }
    catch (const nlohmann::json::exception &)
    {
        return nlohmann::json();
    }
}

// The integer formatVersion of a parsed project.json, or -1 when it is absent or not an integer.
int64_t formatVersionOf(const nlohmann::json & root)
{
    if (!root.is_object() || !root.contains("formatVersion") || !root.at("formatVersion").is_number_integer())
    {
        return -1;
    }
    return root.at("formatVersion").get<int64_t>();
}

// The text of each object in the top-level "layers" array of a project.json, exactly as
// written. Found by bracket depth; string contents are skipped.
std::vector<std::string> layerObjectTexts(const std::string & text)
{
    std::vector<std::string> out;
    const size_t key = text.find("\"layers\": [");
    if (key == std::string::npos)
    {
        return out;
    }
    int depth = 0;
    size_t start = 0;
    bool inString = false;
    bool escaped = false;
    for (size_t p = text.find('[', key); p < text.size(); ++p)
    {
        const char c = text[p];
        if (inString)
        {
            if (escaped)
            {
                escaped = false;
            }
            else if (c == '\\')
            {
                escaped = true;
            }
            else if (c == '"')
            {
                inString = false;
            }
            continue;
        }
        if (c == '"')
        {
            inString = true;
        }
        else if (c == '[' || c == '{')
        {
            if (c == '{' && depth == 1)
            {
                start = p;
            }
            ++depth;
        }
        else if (c == ']' || c == '}')
        {
            --depth;
            if (c == '}' && depth == 1)
            {
                out.push_back(text.substr(start, p - start + 1));
            }
            if (depth == 0)
            {
                break;
            }
        }
    }
    return out;
}

// A cube as Wavefront OBJ: eight corners, twelve triangles, unit edge.
const char * const kCubeObj = "# Unit cube for the project format checks.\n"
                              "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n"
                              "v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\n"
                              "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
                              "f 4 7 3\nf 4 8 7\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf 2 7 6\n";

// A splat layer's placement is the identity. A mesh placement uses values that are not
// exact in binary, so the JSON round trip has to be exact on its own terms.
MeshLayerPlacement placedCube()
{
    MeshLayerPlacement placement;
    placement.rotation = glm::normalize(glm::quat(0.6f, 0.3f, -0.7f, 0.2f));
    placement.translation = glm::vec3(0.1f, -1.0e-7f, 12345.678f);
    placement.scale = glm::vec3(1.0f, 2.0f, 0.25f);
    return placement;
}

// Overrides sorted by index: a transform, a hidden flag past the end of a one-instance
// source (kept, not applied), and both flags at a higher index.
std::vector<MeshInstanceOverride> cubeOverrides()
{
    MeshInstanceOverride moved;
    moved.instance = 0;
    moved.flags = kMeshOverrideTransform;
    moved.objectToLayer[0][0] = 1.5f;
    moved.objectToLayer[1][1] = 0.75f;
    moved.objectToLayer[2][1] = 1.0f / 3.0f;
    moved.objectToLayer[3] = glm::vec4(0.2f, -0.1f, 0.3f, 1.0f);

    MeshInstanceOverride hidden;
    hidden.instance = 1;
    hidden.flags = kMeshOverrideHidden;

    MeshInstanceOverride both;
    both.instance = 4;
    both.flags = kMeshOverrideTransform | kMeshOverrideHidden;
    both.objectToLayer[3] = glm::vec4(-2.5f, 0.0f, 1.0e-3f, 1.0f);

    return {moved, hidden, both};
}

// A mesh layer whose source is read from `source`, as the Studio would hold it.
ProjectLayer makeMeshLayer(const std::string & id, const std::string & name, const fs::path & source,
                           const MeshLayerPlacement & placement, std::vector<MeshInstanceOverride> overrides,
                           bool visible, bool locked)
{
    ProjectMeshLayer mesh;
    mesh.scene = readMeshes(utf8String(source));
    mesh.sourcePath = utf8String(fs::absolute(source).lexically_normal());
    mesh.sourceBytes = static_cast<uint64_t>(fs::file_size(source));
    mesh.instanceCount = static_cast<uint32_t>(mesh.scene->instances.size());
    mesh.warnings = mesh.scene->warnings;
    mesh.placement = placement;
    mesh.overrides = std::move(overrides);

    ProjectLayer layer;
    layer.id = id;
    layer.name = name;
    layer.visible = visible;
    layer.locked = locked;
    layer.mesh = std::move(mesh);
    return layer;
}

// Saves `project` to `file`, checks that its project.json holds an integer formatVersion 2,
// and loads it back, which must report loadedFormatVersion 2.
Project saveAndLoadV2(Device & device, const Project & project, const fs::path & file, const std::string & label)
{
    ProjectIO::save(project, utf8String(file));
    check(formatVersionOf(parseJson(projectText(file))) == 2, label + ": every save writes formatVersion 2");
    Project loaded = ProjectIO::load(device, utf8String(file));
    check(loaded.loadedFormatVersion == 2, label + ": loads with loadedFormatVersion 2");
    return loaded;
}

// Mesh layers compared field by field: the placement and the overrides bit for bit, and
// the source record (path, bytes, instance count, reader warnings) as loaded.
void compareMesh(const ProjectMeshLayer & a, const ProjectMeshLayer & b, const std::string & where)
{
    check(std::memcmp(&a.placement, &b.placement, sizeof(MeshLayerPlacement)) == 0,
          where + ": placement bit-exact (memcmp)");
    check(a.sourcePath == b.sourcePath, where + ": source path (" + b.sourcePath + ")");
    check(a.sourceBytes == b.sourceBytes, where + ": bytes");
    check(a.instanceCount == b.instanceCount, where + ": instanceCount");
    check(b.scene != nullptr && b.problem.empty(), where + ": source loads with no problem");
    check(a.warnings == b.warnings, where + ": reader warnings");

    bool same = a.overrides.size() == b.overrides.size();
    for (size_t i = 0; same && i < a.overrides.size(); ++i)
    {
        const MeshInstanceOverride & p = a.overrides[i];
        const MeshInstanceOverride & q = b.overrides[i];
        same = p.instance == q.instance && p.flags == q.flags
               && std::memcmp(&p.objectToLayer, &q.objectToLayer, sizeof(glm::mat4)) == 0;
    }
    check(same, where + ": overrides (index, flags, matrix bit-exact; " + std::to_string(b.overrides.size())
                    + " entries)");
}

// Compares two projects layer by layer: ids, names, flags and kinds; for a splat layer the
// transform bits and every cloud stream; for a mesh layer the compareMesh fields.
void compareLayers(const Project & a, const Project & b, const std::string & label)
{
    check(a.layers.size() == b.layers.size(), label + ": layer count");
    for (size_t i = 0; i < a.layers.size() && i < b.layers.size(); ++i)
    {
        const ProjectLayer & x = a.layers[i];
        const ProjectLayer & y = b.layers[i];
        const std::string where = label + " layer '" + x.id + "'";
        check(x.id == y.id, where + ": id");
        check(x.name == y.name, where + ": name");
        check(x.visible == y.visible, where + ": visible");
        check(x.locked == y.locked, where + ": locked");
        check(x.isMesh() == y.isMesh(), where + ": kind");
        if (x.isMesh() && y.isMesh())
        {
            compareMesh(*x.mesh, *y.mesh, where);
        }
        else if (!x.isMesh() && !y.isMesh())
        {
            check(sameTransform(x.transform, y.transform), where + ": transform bits");
            const std::string diff = firstStreamDifference(*x.cloud, *y.cloud);
            check(diff.empty(), where + ": cloud bit-exact" + (diff.empty() ? "" : " (differs: " + diff + ")"));
        }
    }
}

// Checks the layer records of a saved v2 project.json: a splat record has no "kind" key;
// a mesh record has kind "mesh", a source of type "file" with the path relative to the
// project folder (assets/cube.obj), the bytes and instance count the layer holds, and one
// instance record per override.
void checkRecords(const fs::path & file, const Project & project, const std::string & label)
{
    const nlohmann::json root = parseJson(projectText(file));
    const bool isArray = root.is_object() && root.contains("layers") && root.at("layers").is_array();
    check(isArray && root.at("layers").size() == project.layers.size(),
          label + ": project.json holds one record per layer");
    if (!isArray)
    {
        return;
    }
    const nlohmann::json & records = root.at("layers");
    for (size_t i = 0; i < project.layers.size() && i < records.size(); ++i)
    {
        const ProjectLayer & layer = project.layers[i];
        const nlohmann::json & record = records[i];
        const std::string where = label + " record '" + layer.id + "'";
        if (!layer.isMesh())
        {
            check(!record.contains("kind"), where + ": a splat record has no kind key");
            continue;
        }
        const ProjectMeshLayer & mesh = *layer.mesh;
        const nlohmann::json source = record.value("source", nlohmann::json::object());
        check(record.value("kind", std::string()) == "mesh", where + ": kind is mesh");
        check(source.value("type", std::string()) == "file", where + ": source type is file");
        check(source.value("path", std::string()) == "assets/cube.obj",
              where + ": source path is relative to the project folder");
        check(source.value("bytes", uint64_t{0}) == mesh.sourceBytes, where + ": source bytes");
        check(source.value("instanceCount", uint64_t{0}) == static_cast<uint64_t>(mesh.instanceCount),
              where + ": source instanceCount");
        check(record.value("instances", nlohmann::json::array()).size() == mesh.overrides.size(),
              where + ": one instance record per override");
    }
}

// A mixed project: the splat layers of the given project, then one mesh layer.
void testMixedProject(Device & device, const Project & splats, const fs::path & cube, const fs::path & work)
{
    Project mixed = splats;
    mixed.layers.push_back(makeMeshLayer("cube-1", "Cube", cube, placedCube(), cubeOverrides(), true, false));
    check(mixed.layers.back().mesh->instanceCount == 1, "v2 mixed: the cube source has one instance");

    const fs::path file = work / "mixed.sabercat";
    const Project loaded = saveAndLoadV2(device, mixed, file, "v2 mixed");
    check(!loaded.layers.empty() && loaded.layers.size() == mixed.layers.size() && loaded.layers.back().isMesh(),
          "v2 mixed: the mesh layer loads after the splat layers");
    checkRecords(file, mixed, "v2 mixed");
    compareLayers(mixed, loaded, "v2 mixed");
}

// A mesh-only project: a placed cube with overrides, and an identity cube with no overrides.
void testMeshOnlyProject(Device & device, const fs::path & cube, const fs::path & work)
{
    Project project;
    project.layers.push_back(makeMeshLayer("cube-1", "Placed", cube, placedCube(), cubeOverrides(), true, false));
    project.layers.push_back(makeMeshLayer("cube-2", "Identity", cube, MeshLayerPlacement{}, {}, false, true));

    const fs::path file = work / "mesh_only.sabercat";
    const Project loaded = saveAndLoadV2(device, project, file, "v2 mesh-only");
    check(loaded.layers.size() == 2 && loaded.layers[1].isMesh() && loaded.layers[1].mesh->placement.isIdentity(),
          "v2 mesh-only: the identity placement loads as identity");
    checkRecords(file, project, "v2 mesh-only");
    compareLayers(project, loaded, "v2 mesh-only");
}

// A splat-only project, the splat layers of the given project.
void testSplatOnlyProject(Device & device, const Project & splats, const fs::path & work)
{
    const fs::path file = work / "splat_only.sabercat";
    const Project loaded = saveAndLoadV2(device, splats, file, "v2 splat-only");
    checkRecords(file, splats, "v2 splat-only");
    compareLayers(splats, loaded, "v2 splat-only");
}

// An empty project: formatVersion 2 with no layers.
void testEmptyProject(Device & device, const fs::path & work)
{
    const Project empty{};
    const fs::path file = work / "empty.sabercat";
    const Project loaded = saveAndLoadV2(device, empty, file, "v2 empty");
    check(loaded.layers.empty(), "v2 empty: zero layers");
    checkRecords(file, empty, "v2 empty");
}

// Checks a loaded project against v1_1_0.expected.json: every layer's id, name, flags, count,
// shDegree, transform bit patterns and stream digests, and the app block as JSON.
void checkAgainstExpected(const Project & loaded, const nlohmann::json & expected, const std::string & label)
{
    const nlohmann::json & records = expected.at("layers");
    check(loaded.layers.size() == records.size(), label + ": layer count");
    for (size_t i = 0; i < loaded.layers.size() && i < records.size(); ++i)
    {
        const ProjectLayer & layer = loaded.layers[i];
        const nlohmann::json & record = records[i];
        const std::string where = label + " layer '" + layer.id + "'";
        check(!layer.isMesh() && layer.cloud != nullptr, where + ": is a splat layer");
        if (layer.isMesh() || layer.cloud == nullptr)
        {
            continue;
        }
        const GaussianCloud & cloud = *layer.cloud;
        check(layer.id == record.at("id").get<std::string>(), where + ": id");
        check(layer.name == record.at("name").get<std::string>(), where + ": name");
        check(layer.visible == record.at("visible").get<bool>(), where + ": visible");
        check(layer.locked == record.at("locked").get<bool>(), where + ": locked");
        check(cloud.antialiased() == record.at("antialiased").get<bool>(), where + ": antialiased");
        check(static_cast<uint64_t>(cloud.count()) == record.at("count").get<uint64_t>(), where + ": count");
        check(static_cast<uint64_t>(cloud.shDegree()) == record.at("shDegree").get<uint64_t>(),
              where + ": shDegree");

        const std::vector<std::string> bits = transformBits(layer.transform);
        const std::vector<std::string> wanted = expectedTransformBits(record.at("transform"));
        check(bits == wanted, where + ": transform bit patterns (" + joined(bits) + " | expected " + joined(wanted)
                                  + ")");

        const std::map<std::string, std::string> actual = streamDigests(cloud);
        const nlohmann::json & streams = record.at("streams");
        check(actual.size() == streams.size(), where + ": stream set (" + std::to_string(actual.size())
                                                   + " streams, expected " + std::to_string(streams.size()) + ")");
        for (const auto & item : streams.items())
        {
            const std::string key = item.key();
            const std::string want = item.value().get<std::string>();
            const auto found = actual.find(key);
            const std::string got = found == actual.end() ? std::string("missing") : found->second;
            check(got == want, where + ": digest " + key + " " + got
                                   + (got == want ? std::string() : " (expected " + want + ")"));
        }
    }
    check(nlohmann::json::parse(loaded.appStateJson) == expected.at("app"), label + ": app block equal as JSON");
}

// The frozen fixture as written by 1.1.0 (formatVersion 1).
void testFixture(Device & device, const fs::path & fixtureFile, const nlohmann::json & expected)
{
    const Project loaded = ProjectIO::load(device, utf8String(fixtureFile));
    check(loaded.loadedFormatVersion == 1, "fixture: loadedFormatVersion is 1");
    check(loaded.savedWithVersion == expected.at("savedWith").get<std::string>(), "fixture: savedWith is 1.1.0");
    checkAgainstExpected(loaded, expected, "fixture");
}

// The same fixture with the formatVersion key removed from project.json (rebuilt with the
// repo's ZIP writer). An absent key reads as version 1 with the same values.
void testAbsentFormatVersion(Device & device, const fs::path & fixtureFile, const fs::path & work,
                             const nlohmann::json & expected)
{
    FileMap files = zip::readZip(utf8String(fixtureFile), "v2_checks");
    nlohmann::json root = parseJson(textOf(files.at("project.json")));
    check(formatVersionOf(root) == 1, "absent formatVersion: fixture holds formatVersion 1 before the copy");
    root.erase("formatVersion");
    files["project.json"] = bytesOfText(root.dump(2) + "\n");

    const fs::path copy = work / "no_format_version.sabercat";
    zip::writeStoredZip(utf8String(copy), files);
    const Project loaded = ProjectIO::load(device, utf8String(copy));
    check(loaded.loadedFormatVersion == 1, "absent formatVersion: loads as version 1");
    checkAgainstExpected(loaded, expected, "absent formatVersion");
}

// Loads the fixture, saves it with this build, and reads the copy back.
void testConversion(Device & device, const fs::path & fixtureFile, const fs::path & work,
                    const nlohmann::json & expected)
{
    const Project fixture = ProjectIO::load(device, utf8String(fixtureFile));
    const fs::path file = work / "converted.sabercat";
    const Project converted = saveAndLoadV2(device, fixture, file, "conversion");
    checkAgainstExpected(converted, expected, "conversion");
    compareLayers(fixture, converted, "conversion");

    // Every layer object in project.json is byte-identical to the fixture's.
    const std::vector<std::string> fixtureLayers = layerObjectTexts(projectText(fixtureFile));
    const std::vector<std::string> convertedLayers = layerObjectTexts(projectText(file));
    check(fixtureLayers.size() == expected.at("layers").size() && convertedLayers == fixtureLayers,
          "conversion: every layer object in project.json is byte-identical to the fixture's ("
              + std::to_string(fixtureLayers.size()) + " objects)");

    // Every layers/ archive entry is byte-identical to the fixture's.
    const FileMap before = zip::readZip(utf8String(fixtureFile), "v2_checks");
    const FileMap after = zip::readZip(utf8String(file), "v2_checks");
    FileMap beforeLayers;
    FileMap afterLayers;
    for (const auto & [name, bytes] : before)
    {
        if (name.compare(0, 7, "layers/") == 0)
        {
            beforeLayers.emplace(name, bytes);
        }
    }
    for (const auto & [name, bytes] : after)
    {
        if (name.compare(0, 7, "layers/") == 0)
        {
            afterLayers.emplace(name, bytes);
        }
    }
    check(!beforeLayers.empty() && beforeLayers == afterLayers,
          "conversion: every layers/ archive entry is byte-identical (" + std::to_string(beforeLayers.size())
              + " entries)");

    // Only formatVersion and savedWith differ at the top level.
    const nlohmann::json oldRoot = parseJson(projectText(fixtureFile));
    const nlohmann::json newRoot = parseJson(projectText(file));
    bool sameKeys = oldRoot.size() == newRoot.size();
    bool othersEqual = true;
    for (const auto & item : oldRoot.items())
    {
        if (!newRoot.contains(item.key()))
        {
            sameKeys = false;
            continue;
        }
        if (item.key() == "formatVersion" || item.key() == "savedWith")
        {
            continue;
        }
        if (newRoot.at(item.key()) != item.value())
        {
            othersEqual = false;
        }
    }
    check(sameKeys, "conversion: the top-level keys are the same");
    check(othersEqual, "conversion: only formatVersion and savedWith differ at the top level");
    check(formatVersionOf(oldRoot) == 1 && formatVersionOf(newRoot) == 2, "conversion: formatVersion 1 becomes 2");
    std::printf("savedWith: %s -> %s\n", oldRoot.at("savedWith").dump().c_str(),
                newRoot.at("savedWith").dump().c_str());
}

// ---------------------------------------------------------------------------
// Refusals, unavailable sources, Save As, warnings and invalid saves (8.2).
// ---------------------------------------------------------------------------

// Writes an archive holding only project.json, with `text` as its content.
void writeProjectOnly(const fs::path & file, const std::string & text)
{
    FileMap files;
    files["project.json"] = bytesOfText(text);
    zip::writeStoredZip(utf8String(file), files);
}

// A project.json text with the given formatVersion and layers, both as JSON literals.
std::string projectWith(const std::string & version, const std::string & layers)
{
    return R"({"format":"sabercat.project","formatVersion":)" + version + R"(,"savedWith":{"sabercat":"x"},"layers":)"
           + layers + R"(,"app":{}})";
}

// Rewrites the archive `from` as `to`, with project.json replaced by `edit` applied to its
// parsed value. Every other entry is copied as it is.
template <typename Edit> void editProjectJson(const fs::path & from, const fs::path & to, Edit edit)
{
    FileMap files = zip::readZip(utf8String(from), "v2_checks");
    nlohmann::json root = parseJson(textOf(files.at("project.json")));
    edit(root);
    files["project.json"] = bytesOfText(root.dump(2) + "\n");
    zip::writeStoredZip(utf8String(to), files);
}

// The record of layer `id` in a parsed project.json. The record must exist.
nlohmann::json & recordOf(nlohmann::json & root, const std::string & id)
{
    for (nlohmann::json & record : root.at("layers"))
    {
        if (record.value("id", std::string()) == id)
        {
            return record;
        }
    }
    throw std::runtime_error("v2_checks: no layer record '" + id + "'");
}

// The record of layer `id` in a saved project.json, as JSON.
nlohmann::json recordIn(const fs::path & file, const std::string & id)
{
    nlohmann::json root = parseJson(projectText(file));
    return recordOf(root, id);
}

// Whether any warning contains `needle`.
bool hasWarning(const std::vector<std::string> & warnings, const std::string & needle)
{
    for (const std::string & warning : warnings)
    {
        if (warning.find(needle) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

// Overrides equal field by field: index, flags and matrix bits.
bool sameOverrideList(const std::vector<MeshInstanceOverride> & a, const std::vector<MeshInstanceOverride> & b)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (a[i].instance != b[i].instance || a[i].flags != b[i].flags
            || std::memcmp(&a[i].objectToLayer, &b[i].objectToLayer, sizeof(glm::mat4)) != 0)
        {
            return false;
        }
    }
    return true;
}

// The non-mesh layers of `project`, as a project of their own.
Project splatLayersOf(const Project & project)
{
    Project out;
    for (const ProjectLayer & layer : project.layers)
    {
        if (!layer.isMesh())
        {
            out.layers.push_back(layer);
        }
    }
    return out;
}

// The splat layers of `splats` followed by the placed cube with its overrides.
Project mixedWithCube(const Project & splats, const fs::path & cube)
{
    Project mixed = splats;
    mixed.layers.push_back(makeMeshLayer("cube-1", "Cube", cube, placedCube(), cubeOverrides(), true, false));
    return mixed;
}

// Loads `file`, which must be refused with a message that contains `needle`.
void expectLoadRefused(Device & device, const fs::path & file, const std::string & what, const std::string & needle)
{
    try
    {
        ProjectIO::load(device, utf8String(file));
    }
    catch (const std::exception & error)
    {
        const std::string message = error.what();
        check(message.find(needle) != std::string::npos, what + " (" + message + ")");
        return;
    }
    check(false, what + " (loaded without an error)");
}

// Saves `project`, which must be refused with a message that contains `needle`. A refused
// save creates no file.
void expectSaveRefused(const Project & project, const fs::path & file, const std::string & what,
                       const std::string & needle)
{
    fs::remove(file);
    try
    {
        ProjectIO::save(project, utf8String(file));
    }
    catch (const std::exception & error)
    {
        const std::string message = error.what();
        check(message.find(needle) != std::string::npos, what + " (" + message + ")");
        check(!fs::exists(file), what + ": no file is created");
        return;
    }
    check(false, what + " (saved without an error)");
}

// formatVersion 0, a negative version and a string version are refused.
void testVersionRefusals(Device & device, const fs::path & work)
{
    const fs::path file = work / "refused_version.sabercat";
    writeProjectOnly(file, projectWith("0", "[]"));
    expectLoadRefused(device, file, "formatVersion 0 is refused", "formatVersion 0 is invalid");
    writeProjectOnly(file, projectWith("-1", "[]"));
    expectLoadRefused(device, file, "a negative formatVersion is refused", "formatVersion -1 is invalid");
    writeProjectOnly(file, projectWith(R"("2")", "[]"));
    expectLoadRefused(device, file, "a string formatVersion is refused", "formatVersion must be an integer");
}

// A kind key in a formatVersion 1 file is refused; an unknown kind is refused by name and layer id.
void testKindRefusals(Device & device, const fs::path & work)
{
    const fs::path file = work / "refused_kind.sabercat";
    writeProjectOnly(file, projectWith("1", R"([{"id":"m","kind":"mesh","name":"m","visible":true,"locked":false}])"));
    expectLoadRefused(device, file, "a kind key in a formatVersion 1 file is refused",
                      "has a kind, which needs formatVersion 2");
    writeProjectOnly(file,
                     projectWith("2", R"([{"id":"vol-1","kind":"volume","name":"v","visible":true,"locked":false}])"));
    expectLoadRefused(device, file, "an unknown kind is refused by name and layer id",
                      "layer 'vol-1' has kind 'volume'");
}

// A mesh record whose source type is not "file" loads unavailable, and re-saves its
// source record, placement and overrides unchanged.
void testOtherSourceType(Device & device, const Project & splatProject, const fs::path & work)
{
    const fs::path file = work / "source_type_uri.sabercat";
    editProjectJson(work / "base.sabercat", file, [](nlohmann::json & root)
                    {
                        recordOf(root, "cube-1")["source"] = nlohmann::json{
                            {"type", "uri"}, {"location", "cube-remote"}, {"bytes", 77}, {"instanceCount", 2}};
                    });
    const nlohmann::json original = recordIn(file, "cube-1");
    const nlohmann::json source = original.at("source");

    const Project loaded = ProjectIO::load(device, utf8String(file));
    check(loaded.layers.size() == splatProject.layers.size() + 1 && loaded.layers.back().isMesh(),
          "source type uri: loads with the mesh layer last");
    if (loaded.layers.empty() || !loaded.layers.back().isMesh())
    {
        return;
    }
    const ProjectMeshLayer & mesh = *loaded.layers.back().mesh;
    const MeshLayerPlacement expected = placedCube();
    check(mesh.scene == nullptr, "source type uri: scene is null");
    check(mesh.problem.find("'uri'") != std::string::npos,
          "source type uri: the problem names the type (" + mesh.problem + ")");
    check(std::memcmp(&mesh.placement, &expected, sizeof(MeshLayerPlacement)) == 0,
          "source type uri: placement bit-exact (memcmp)");
    check(sameOverrideList(mesh.overrides, cubeOverrides()), "source type uri: overrides kept");
    compareLayers(splatProject, splatLayersOf(loaded), "source type uri splats");

    const fs::path resaved = work / "source_type_uri_resaved.sabercat";
    ProjectIO::save(loaded, utf8String(resaved));
    const nlohmann::json again = recordIn(resaved, "cube-1");
    check(again.at("source") == source, "source type uri: re-save writes the source record unchanged ("
                                            + again.at("source").dump() + ")");
    check(again.at("placement") == original.at("placement"), "source type uri: re-save keeps the placement");
    check(again.at("instances") == original.at("instances"), "source type uri: re-save keeps the instances");
}

// One unavailable-source case: the base project's mesh record with source.path set to
// `storedPath`. It must load, with the mesh layer unavailable and the splat layers intact,
// and must re-save with its source and placement records unchanged.
void testUnavailableSource(Device & device, const Project & splatProject, const fs::path & work,
                           const std::string & label, const std::string & storedPath, const std::string & needle)
{
    const std::string where = "unavailable source " + label;
    const fs::path file = work / ("unavailable_" + label + ".sabercat");
    editProjectJson(work / "base.sabercat", file,
                    [&storedPath](nlohmann::json & root) { recordOf(root, "cube-1")["source"]["path"] = storedPath; });
    const nlohmann::json original = recordIn(file, "cube-1");

    const Project loaded = ProjectIO::load(device, utf8String(file));
    check(loaded.layers.size() == splatProject.layers.size() + 1 && loaded.layers.back().isMesh(),
          where + ": loads with the mesh layer last");
    if (loaded.layers.empty() || !loaded.layers.back().isMesh())
    {
        return;
    }
    const ProjectMeshLayer & mesh = *loaded.layers.back().mesh;
    const MeshLayerPlacement expected = placedCube();
    check(mesh.scene == nullptr, where + ": scene is null");
    check(!mesh.problem.empty() && mesh.problem.find(needle) != std::string::npos,
          where + ": problem set (" + mesh.problem + ")");
    check(std::memcmp(&mesh.placement, &expected, sizeof(MeshLayerPlacement)) == 0,
          where + ": placement bit-exact (memcmp)");
    check(sameOverrideList(mesh.overrides, cubeOverrides()), where + ": overrides kept");
    compareLayers(splatProject, splatLayersOf(loaded), where + " splats");

    const fs::path resaved = work / ("resaved_" + label + ".sabercat");
    ProjectIO::save(loaded, utf8String(resaved));
    const nlohmann::json again = recordIn(resaved, "cube-1");
    check(again.at("source") == original.at("source"),
          where + ": re-save keeps the source record (" + again.at("source").dump() + ")");
    check(again.at("placement") == original.at("placement"), where + ": re-save keeps the placement");
    check(again.at("instances") == original.at("instances"), where + ": re-save keeps the instances");
    check(loaded.layers.size() == splatProject.layers.size() + 1,
          where + ": the layer count is unchanged after the re-save");
}

// The unsafe, missing and corrupt source cases, each as its own check.
void testUnavailableSources(Device & device, const Project & splatProject, const fs::path & work)
{
    const auto run = [&](const std::string & label, const std::string & storedPath, const std::string & needle)
    {
        runCase("unavailable source " + label,
                [&] { testUnavailableSource(device, splatProject, work, label, storedPath, needle); });
    };
    // Refused before any file is opened, so these files need not exist.
    run("unc", R"(\\server\share\a.obj)", "unsafe path");
    run("unc_slash", "//server/share/a.obj", "unsafe path");
    run("device_question", std::string(R"(\\?\)") + "C" + R"(:\a.obj)", "unsafe path");
    run("device_dot", R"(\\.\pipe\x)", "unsafe path");
    run("scheme_file", "file:///a.obj", "unsafe path");
    run("scheme_http", "http://x/a.obj", "unsafe path");
    run("stream", "a.obj:stream", "unsafe path");
    run("empty", "", "unsafe path");

    // Missing: the path is safe and the file is not there.
    run("missing", "assets/missing.obj", "file not found");

    // Corrupt: the file exists, holds garbage, and fails to read.
    writeBytes(work / "assets" / "corrupt.obj", bytesOfText("v 0.0 zero 1.0\n"));
    run("corrupt_obj", "assets/corrupt.obj", "");
    writeBytes(work / "assets" / "corrupt.glb", bytesOfText("this is not a binary glTF file"));
    run("corrupt_glb", "assets/corrupt.glb", "");
}

// Save As to a sibling folder: the source path is rewritten relative to the new folder and
// the reload reads the same source.
void testSaveAs(Device & device, const fs::path & work)
{
    const fs::path one = work / "one";
    const fs::path two = work / "two";
    fs::create_directories(one);
    fs::create_directories(two);
    const fs::path source = one / "cube.obj";
    writeBytes(source, bytesOfText(kCubeObj));

    Project project;
    project.layers.push_back(makeMeshLayer("cube-1", "Cube", source, placedCube(), cubeOverrides(), true, false));
    ProjectIO::save(project, utf8String(one / "project.sabercat"));
    const Project first = ProjectIO::load(device, utf8String(one / "project.sabercat"));
    check(first.layers.size() == 1 && first.layers[0].isMesh() && first.layers[0].mesh->scene != nullptr,
          "save as: the source loads in its own folder");
    if (first.layers.size() != 1 || !first.layers[0].isMesh())
    {
        return;
    }

    ProjectIO::save(first, utf8String(two / "project.sabercat"));
    check(recordIn(two / "project.sabercat", "cube-1").at("source").at("path").get<std::string>() == "../one/cube.obj",
          "save as: source.path is rewritten relative to the new folder (../one/cube.obj)");
    const Project second = ProjectIO::load(device, utf8String(two / "project.sabercat"));
    compareLayers(first, second, "save as");
    check(second.layers.size() == 1 && second.layers[0].isMesh() && second.layers[0].mesh->scene != nullptr
              && second.layers[0].mesh->problem.empty(),
          "save as: the reload in the new folder reads the source");
}

// A source that changed size after the save, and one whose instance count changed.
void testWarnings(Device & device, const fs::path & work)
{
    const fs::path folder = work / "warnings";
    fs::create_directories(folder);

    // The source gains a comment line: a size warning. The overrides are kept.
    const fs::path sized = folder / "sized.obj";
    writeBytes(sized, bytesOfText(kCubeObj));
    Project project;
    project.layers.push_back(makeMeshLayer("cube-1", "Cube", sized, placedCube(), cubeOverrides(), true, false));
    ProjectIO::save(project, utf8String(folder / "sized.sabercat"));
    const nlohmann::json original = recordIn(folder / "sized.sabercat", "cube-1");
    writeBytes(sized, bytesOfText(std::string(kCubeObj) + "# A comment added after the save.\n"));

    const Project loaded = ProjectIO::load(device, utf8String(folder / "sized.sabercat"));
    check(loaded.layers.size() == 1 && loaded.layers[0].isMesh(), "size warning: the mesh layer loads");
    if (loaded.layers.size() == 1 && loaded.layers[0].isMesh())
    {
        const ProjectMeshLayer & mesh = *loaded.layers[0].mesh;
        check(mesh.scene != nullptr && mesh.problem.empty(), "size warning: the changed source still loads");
        check(hasWarning(mesh.warnings, "size changed"),
              "size warning: ProjectMeshLayer::warnings names the size change");
        check(sameOverrideList(mesh.overrides, cubeOverrides()), "size warning: overrides kept after load");
        ProjectIO::save(loaded, utf8String(folder / "sized_resaved.sabercat"));
        check(recordIn(folder / "sized_resaved.sabercat", "cube-1").at("instances") == original.at("instances"),
              "size warning: re-save keeps the overrides");
    }

    // The project says three instances; the source has one. Overrides past the count are kept.
    const fs::path counted = folder / "counted.obj";
    writeBytes(counted, bytesOfText(kCubeObj));
    Project countedProject;
    countedProject.layers.push_back(makeMeshLayer("cube-1", "Cube", counted, placedCube(), cubeOverrides(), true, false));
    ProjectIO::save(countedProject, utf8String(folder / "counted.sabercat"));
    editProjectJson(folder / "counted.sabercat", folder / "counted_mismatch.sabercat",
                    [](nlohmann::json & root) { recordOf(root, "cube-1").at("source")["instanceCount"] = 3; });

    const Project counts = ProjectIO::load(device, utf8String(folder / "counted_mismatch.sabercat"));
    check(counts.layers.size() == 1 && counts.layers[0].isMesh(), "instance count warning: the mesh layer loads");
    if (counts.layers.size() == 1 && counts.layers[0].isMesh())
    {
        const ProjectMeshLayer & mesh = *counts.layers[0].mesh;
        check(mesh.scene != nullptr && mesh.problem.empty(), "instance count warning: the source still loads");
        check(hasWarning(mesh.warnings, "instance count changed"),
              "instance count warning: ProjectMeshLayer::warnings names the count change");
        check(!hasWarning(mesh.warnings, "size changed"), "instance count warning: no size warning for an unchanged file");
        check(sameOverrideList(mesh.overrides, cubeOverrides()),
              "instance count warning: the override past the count is kept");
    }
}

// Hand-written instance lists that are unsorted or repeat an index are refused on load.
void testOverrideOrderOnLoad(Device & device, const fs::path & work)
{
    const fs::path file = work / "override_order.sabercat";
    editProjectJson(work / "base.sabercat", file, [](nlohmann::json & root)
                    {
                        recordOf(root, "cube-1")["instances"] =
                            nlohmann::json::parse(R"([{"index":4,"hidden":true},{"index":1,"hidden":true}])");
                    });
    expectLoadRefused(device, file, "unsorted instance indices are refused on load", "sorted by index and unique");

    editProjectJson(work / "base.sabercat", file, [](nlohmann::json & root)
                    {
                        recordOf(root, "cube-1")["instances"] =
                            nlohmann::json::parse(R"([{"index":1,"hidden":true},{"index":1,"hidden":true}])");
                    });
    expectLoadRefused(device, file, "duplicate instance indices are refused on load", "sorted by index and unique");
}

// Invalid mesh layers are refused on save, and no file is created.
void testSaveRefusals(const Project & splatProject, const fs::path & cube, const fs::path & work)
{
    const fs::path file = work / "refused_save.sabercat";
    const std::vector<MeshInstanceOverride> overrides = cubeOverrides();
    const std::vector<MeshInstanceOverride> reversed(overrides.rbegin(), overrides.rend());
    const std::vector<MeshInstanceOverride> duplicated = {overrides[0], overrides[0]};

    Project project;
    project.layers.push_back(makeMeshLayer("cube-1", "Cube", cube, placedCube(), reversed, true, false));
    expectSaveRefused(project, file, "save: unsorted overrides", "sorted by index and unique");

    project.layers[0] = makeMeshLayer("cube-1", "Cube", cube, placedCube(), duplicated, true, false);
    expectSaveRefused(project, file, "save: duplicate override indices", "sorted by index and unique");

    MeshLayerPlacement zeroScale = placedCube();
    zeroScale.scale.y = 0.0f;
    project.layers[0] = makeMeshLayer("cube-1", "Cube", cube, zeroScale, {}, true, false);
    expectSaveRefused(project, file, "save: zero placement scale", "placement scale must be > 0");

    MeshLayerPlacement negativeScale = placedCube();
    negativeScale.scale.z = -1.0f;
    project.layers[0] = makeMeshLayer("cube-1", "Cube", cube, negativeScale, {}, true, false);
    expectSaveRefused(project, file, "save: negative placement scale", "placement scale must be > 0");

    MeshLayerPlacement stretched = placedCube();
    stretched.rotation = glm::quat(2.0f, 0.0f, 0.0f, 0.0f);
    project.layers[0] = makeMeshLayer("cube-1", "Cube", cube, stretched, {}, true, false);
    expectSaveRefused(project, file, "save: non-unit placement rotation", "placement rotation is not unit length");

    std::vector<MeshInstanceOverride> nonFinite = overrides;
    nonFinite[0].objectToLayer[1][2] = std::numeric_limits<float>::quiet_NaN();
    project.layers[0] = makeMeshLayer("cube-1", "Cube", cube, placedCube(), nonFinite, true, false);
    expectSaveRefused(project, file, "save: non-finite override matrix", "non-finite");

    check(!splatProject.layers.empty(), "save refusals: the splat project has a splat layer");
    if (!splatProject.layers.empty())
    {
        ProjectLayer both = makeMeshLayer("cube-1", "Cube", cube, placedCube(), {}, true, false);
        both.cloud = splatProject.layers.front().cloud;
        project.layers[0] = both;
        expectSaveRefused(project, file, "save: a layer with both a cloud and a mesh", "has both a cloud and a mesh");
    }

    ProjectLayer neither;
    neither.id = "empty-1";
    project.layers[0] = neither;
    expectSaveRefused(project, file, "save: a layer with neither a cloud nor a mesh", "null cloud");
}

} // namespace

int runV2Checks(Device & device, const fs::path & dir, const Project & splatProject)
{
    g_checks = 0;
    g_failures = 0;
    const fs::path work = dir / "v2";
    fs::remove_all(work);
    fs::create_directories(work / "assets");
    const fs::path cube = work / "assets" / "cube.obj";
    writeBytes(cube, bytesOfText(kCubeObj));

    const fs::path fixtureFile = fs::path(SABERCAT_PROJECT_FIXTURE_DIR) / "v1_1_0.sabercat";
    const fs::path expectedFile = fs::path(SABERCAT_PROJECT_FIXTURE_DIR) / "v1_1_0.expected.json";
    const nlohmann::json expected = parseJson(textOf(readBytes(expectedFile)));

    runCase("v2 mixed project", [&] { testMixedProject(device, splatProject, cube, work); });
    runCase("v2 mesh-only project", [&] { testMeshOnlyProject(device, cube, work); });
    runCase("v2 splat-only project", [&] { testSplatOnlyProject(device, splatProject, work); });
    runCase("v2 empty project", [&] { testEmptyProject(device, work); });
    runCase("fixture v1_1_0", [&] { testFixture(device, fixtureFile, expected); });
    runCase("absent formatVersion", [&] { testAbsentFormatVersion(device, fixtureFile, work, expected); });
    runCase("conversion", [&] { testConversion(device, fixtureFile, work, expected); });

    // The base project for the refusal cases: the splat layers and the placed cube, with its
    // source at assets/cube.obj beside it. Each case edits a copy of it.
    runCase("refusal base project",
            [&] { ProjectIO::save(mixedWithCube(splatProject, cube), utf8String(work / "base.sabercat")); });
    runCase("formatVersion refusals", [&] { testVersionRefusals(device, work); });
    runCase("kind refusals", [&] { testKindRefusals(device, work); });
    runCase("source type other than file", [&] { testOtherSourceType(device, splatProject, work); });
    testUnavailableSources(device, splatProject, work);
    runCase("save as to a sibling folder", [&] { testSaveAs(device, work); });
    runCase("source size and instance count warnings", [&] { testWarnings(device, work); });
    runCase("override order on load", [&] { testOverrideOrderOnLoad(device, work); });
    runCase("invalid mesh layers refused on save", [&] { testSaveRefusals(splatProject, cube, work); });

    fs::remove_all(work);
    std::printf("project v2 checks: %s (%d of %d passed)\n", g_failures == 0 ? "OK" : "FAILED",
                g_checks - g_failures, g_checks);
    return g_failures;
}
