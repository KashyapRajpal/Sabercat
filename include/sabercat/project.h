// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sabercat/layer_transform.h"
#include "sabercat/mesh.h"

namespace sabercat
{

class Device;
class GaussianCloud;

// MeshInstanceOverride::flags: objectToLayer replaces the source's matrix for the instance.
constexpr uint32_t kMeshOverrideTransform = 1u;
// MeshInstanceOverride::flags: the instance is hidden.
constexpr uint32_t kMeshOverrideHidden = 2u;

// A per-instance edit of a mesh layer. 72 B: 64 + 4 + 4, no padding.
struct MeshInstanceOverride
{
    glm::mat4 objectToLayer{1.0f}; // used when flags has kMeshOverrideTransform
    uint32_t instance = 0;         // index into the source's MeshScene::instances
    uint32_t flags = 0;            // kMeshOverrideTransform | kMeshOverrideHidden
};
static_assert(sizeof(MeshInstanceOverride) == 72, "MeshInstanceOverride must be 72 B");

// A mesh layer's placement: T * R * S with a per-axis scale. 40 B: quat 16, vec3 12, vec3 12.
struct MeshLayerPlacement
{
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f}; // glm (w, x, y, z) constructor; unit length
    glm::vec3 translation{0.0f};
    glm::vec3 scale{1.0f};                       // each > 0

    // T * R * S, computed in double and rounded to float once.
    glm::mat4 matrix() const;
    // Exactly identity: rotation (1, 0, 0, 0), translation zero, scale (1, 1, 1).
    bool isIdentity() const;
};
static_assert(sizeof(MeshLayerPlacement) == 40, "MeshLayerPlacement must be 40 B");

// The mesh part of a mesh layer (a ProjectLayer with no cloud). The project stores a
// reference to the source file; the triangles live in `scene`, read from that file.
// A null scene means the source could not be read, and `problem` says why.
struct ProjectMeshLayer
{
    std::shared_ptr<const MeshScene> scene; // null when the source could not be read
    std::string sourcePath;   // absolute, UTF-8; authoritative in memory
    std::string storedPath;   // the path as project.json held it (load only; for messages)
    std::string problem;      // why scene is null; empty when it loaded
    std::vector<std::string> warnings; // reader warnings, size or count mismatch
    std::vector<MeshInstanceOverride> overrides; // sorted by instance, unique
    uint64_t sourceBytes = 0;
    uint32_t instanceCount = 0;
    MeshLayerPlacement placement;
    // The "source" JSON object of a record whose source type this build does not read
    // (kept and written back verbatim). Empty for source type "file".
    std::string rawSourceJson;
};

// One layer of a Studio project (docs/studio-design.md section 4): a Gaussian
// cloud held in its OWN (asset) space, or a mesh layer (`mesh`), plus how it is
// placed in the scene. `cloud` carries the payload through its host vectors --
// count(), shDegree(), antialiased(), the canonical streams and whichever relight
// streams exist.
struct ProjectLayer
{
    std::shared_ptr<GaussianCloud> cloud; // a splat layer; null for a mesh layer
    std::optional<ProjectMeshLayer> mesh; // a mesh layer; empty for a splat layer
    // Unique within a project; becomes the archive folder layers/<id>/, so
    // only [A-Za-z0-9_-], 1..64 characters.
    std::string id;
    std::string name; // UTF-8, shown in the UI; any text
    LayerTransform transform; // splat layers only; ignored for a mesh layer
    bool visible = true;
    bool locked = false;

    bool isMesh() const { return mesh.has_value(); }
};

// Everything a .sabercat file holds that the library understands, plus an
// opaque block the application owns.
struct Project
{
    std::vector<ProjectLayer> layers;
    // Application state (camera, render and light settings, ...) as a JSON
    // object in UTF-8 text. Stored verbatim in project.json under "app" and
    // returned as the same JSON value (re-serialized, so whitespace may
    // differ). Must parse as a JSON object; "{}" when the app has none.
    std::string appStateJson = "{}";
    // Filled in by ProjectIO::load(): the Sabercat version that saved it.
    // Ignored by save(), which always writes the running version.
    std::string savedWithVersion;
    // Filled in by ProjectIO::load(): the formatVersion the file held (1 when the
    // key is absent). Ignored by save(), which always writes its own version.
    int64_t loadedFormatVersion = 2;
};

// The instance's objectToLayer: the override's matrix when it sets kMeshOverrideTransform,
// otherwise the source's MeshScene::instances[instance].objectToWorld. Throws
// std::out_of_range when the layer has no scene or `instance` is not one of its instances.
glm::mat4 meshInstanceToLayer(const ProjectMeshLayer & layer, uint32_t instance);

// placement.matrix() times meshInstanceToLayer(), multiplied in double and rounded to
// float once. An identity placement gives the same matrix as meshInstanceToLayer().
glm::mat4 meshInstanceToWorld(const ProjectMeshLayer & layer, uint32_t instance);

// True when `layer` is a mesh layer that is visible, the instance is not hidden by an
// override, and the source marks the instance kMeshInstanceVisible. False for a splat
// layer, a null scene or an instance out of range.
bool meshInstanceVisible(const ProjectLayer & layer, uint32_t instance);

// The .sabercat file: a ZIP of STORED entries --
//   project.json                 format, version, layers, app state, provenance
//   layers/<id>/                 the layer as a sabercat-cloud-v1 directory
//   layers/<id>/relight/         its relight streams (sabercat.relight-v1), if any
// so an external tool can read a layer's cloud-v1 directory as it is.
// Mesh layers have no archive entries: their record references the source file.
class ProjectIO
{
  public:
    // Writes `project` to `path` atomically: to a temporary file beside it,
    // renamed over `path` only once complete, so a failed save leaves any
    // existing file untouched. Always writes formatVersion 2. Throws
    // std::runtime_error (naming the layer) on invalid input: a null cloud, a
    // bad or duplicate id, host vectors not sized to count(), a non-unit rotation
    // or a scale <= 0, a mesh layer with a bad placement or overrides, or app
    // state that is not a JSON object.
    static void save(const Project & project, const std::string & path);

    // Reads a project back. The clouds come back as host data only (not
    // uploaded). Round trip is bit-exact: every host stream, shDegree,
    // antialiased, the transform's floats, flags, ids and names. Reads formatVersion
    // 1 and 2. Throws std::runtime_error naming the problem for a corrupt archive,
    // an unknown format or newer format version, or an invalid layer. A mesh layer
    // whose source is missing, unsafe or unreadable loads unavailable instead.
    static Project load(Device & device, const std::string & path);
};

} // namespace sabercat
