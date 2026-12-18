// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The mesh and gizmo rows of the Studio self-test. Every row starts from the same base project:
// the 1.1.0 fixture (splat layers "ground", "hero" and "detail") with one triangle mesh layer
// added and selected, under a camera that looks down -Z, so the Z ring of a gizmo is face on.
// Undo, redo and cancel are compared bit for bit: the placement, the instance overrides, the splat
// transform and streams, the layer list, the history cursor, and the image the frame draws.
#include "selftest_mesh.h"

#include "borrowed_vulkan_host.h"
#include "gizmo.h"
#include "gizmo_targets.h"
#include "project_scene.h"
#include "shader_dir.h"
#include "studio_edit.h"
#include "studio_edits.h"
#include "studio_state.h"
#include "transform_fields.h"

#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/project.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_loader.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <nlohmann/json.hpp>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h> // GetModuleFileNameW
#endif

#ifndef SABERCAT_STUDIO_FIXTURE_DIR
#define SABERCAT_STUDIO_FIXTURE_DIR "."
#endif

namespace sabercat::studio
{

namespace
{

namespace fs = std::filesystem;

void require(bool condition, const std::string & what)
{
    if (!condition)
    {
        throw std::runtime_error(what);
    }
}

// The bytes of two objects are equal. Only for objects with no padding (the callers say so).
bool sameBytes(const void * a, const void * b, size_t bytes)
{
    return bytes == 0 || std::memcmp(a, b, bytes) == 0;
}

template <typename T>
bool sameVector(const std::vector<T> & a, const std::vector<T> & b)
{
    return a.size() == b.size() && sameBytes(a.data(), b.data(), a.size() * sizeof(T));
}

bool sameVec3(const glm::vec3 & a, const glm::vec3 & b)
{
    return sameBytes(&a, &b, sizeof a);
}

bool sameTransform(const LayerTransform & a, const LayerTransform & b)
{
    return sameBytes(&a.rotation, &b.rotation, sizeof a.rotation) && sameVec3(a.translation, b.translation)
           && a.scale == b.scale;
}

bool sameOverrides(const std::vector<MeshInstanceOverride> & a, const std::vector<MeshInstanceOverride> & b)
{
    return a.size() == b.size() && sameBytes(a.data(), b.data(), a.size() * sizeof(MeshInstanceOverride));
}

bool allFinite(const std::vector<float> & values)
{
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

// FNV-1a 64 over the bytes of the floats, least significant byte first (the image digest).
uint64_t fnv1aFloats(const std::vector<float> & values)
{
    uint64_t hash = 0xcbf29ce484222325ull;
    for (const float value : values)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        for (int shift = 0; shift < 32; shift += 8)
        {
            hash ^= (bits >> shift) & 0xffu;
            hash *= 0x100000001b3ull;
        }
    }
    return hash;
}

// FNV-1a 64 over raw bytes.
uint64_t fnv1aBytes(const std::string & bytes)
{
    uint64_t hash = 0xcbf29ce484222325ull;
    for (const unsigned char byte : bytes)
    {
        hash ^= byte;
        hash *= 0x100000001b3ull;
    }
    return hash;
}

std::string hex64(uint64_t value)
{
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << value;
    return out.str();
}

void appendU32(std::string & out, uint32_t value)
{
    for (int shift = 0; shift < 32; shift += 8)
    {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

// Writes `text` to `path` (binary). Throws when it cannot.
void writeText(const std::string & path, const std::string & text)
{
    std::ofstream out(fs::u8path(path), std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    require(out.good(), "could not write " + path);
}

// A file path in a folder, as UTF-8 text.
std::string joinPath(const std::string & dir, const std::string & name)
{
    return (fs::u8path(dir) / fs::u8path(name)).string();
}

// The project.json entry of a .sabercat file. ProjectIO writes STORED entries only, so the entry's
// bytes sit in the file as they are.
std::string projectJsonBytes(const std::string & path)
{
    std::ifstream in(fs::u8path(path), std::ios::binary);
    require(in.good(), "cannot open " + path);
    const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u16 = [&file](size_t at) {
        return static_cast<size_t>(static_cast<unsigned char>(file[at])
                                   | (static_cast<unsigned char>(file[at + 1]) << 8));
    };
    auto u32 = [&file](size_t at) {
        size_t value = 0;
        for (size_t i = 4; i-- > 0;)
        {
            value = (value << 8) | static_cast<unsigned char>(file[at + i]);
        }
        return value;
    };
    size_t at = 0;
    while (at + 30 <= file.size() && file.compare(at, 4, "PK\x03\x04") == 0)
    {
        require(u16(at + 8) == 0, path + ": an archive entry is compressed");
        const size_t size = u32(at + 18);
        const size_t nameLength = u16(at + 26);
        const size_t extraLength = u16(at + 28);
        const std::string name = file.substr(at + 30, nameLength);
        const size_t data = at + 30 + nameLength + extraLength;
        if (name == "project.json")
        {
            return file.substr(data, size);
        }
        at = data + size;
    }
    throw std::runtime_error(path + ": no project.json entry");
}

nlohmann::json projectJson(const std::string & path)
{
    return nlohmann::json::parse(projectJsonBytes(path));
}

// A binary glTF of one triangle (positions (0,0,0), (1,0,0), (0,1,0)) and no splats. `nodes` is
// the JSON array of the scene's nodes; each node names mesh 0, so each node is one instance.
void writeTriangleGlb(const std::string & path, const std::string & nodes)
{
    const size_t count = static_cast<size_t>(std::count(nodes.begin(), nodes.end(), '{'));
    std::string nodeIndices = "[";
    for (size_t i = 0; i < count; ++i)
    {
        nodeIndices += (i == 0 ? "" : ",") + std::to_string(i);
    }
    nodeIndices += "]";
    const std::string json =
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":)" + nodeIndices + R"(}],"nodes":)" + nodes
        + R"(,"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
          R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
          R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],)"
          R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)"
          R"("buffers":[{"byteLength":42}]})";
    std::string bin;
    const float corners[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (const float value : corners)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        appendU32(bin, bits);
    }
    bin += std::string("\0\0\1\0\2\0", 6); // indices 0, 1, 2 as uint16
    std::string jsonChunk = json;
    while (jsonChunk.size() % 4 != 0)
    {
        jsonChunk.push_back(' ');
    }
    while (bin.size() % 4 != 0)
    {
        bin.push_back('\0');
    }
    std::string file = "glTF";
    appendU32(file, 2);
    appendU32(file, static_cast<uint32_t>(12 + 8 + jsonChunk.size() + 8 + bin.size()));
    appendU32(file, static_cast<uint32_t>(jsonChunk.size()));
    appendU32(file, 0x4E4F534Au); // "JSON"
    file += jsonChunk;
    appendU32(file, static_cast<uint32_t>(bin.size()));
    appendU32(file, 0x004E4942u); // "BIN"
    file += bin;
    writeText(path, file);
}

// --- The state and the image ----------------------------------------------

// The renderer brought up to date as main.cpp does before a frame: the meshes when the layer list
// changed, then the placements that moved.
void rebuildMeshes(StudioState & state, Renderer & renderer)
{
    if (state.meshesDirty)
    {
        app::applyMeshLayers(renderer, state.project.layers, state.meshRanges);
        state.meshesDirty = false;
        state.meshPlacementDirty = false;
    }
    if (state.meshPlacementDirty)
    {
        for (const ProjectLayer & layer : state.project.layers)
        {
            const auto range = state.meshRanges.find(layer.id);
            if (layer.isMesh() && range != state.meshRanges.end())
            {
                app::updateMeshLayerPlacement(renderer, layer, range->second);
            }
        }
        state.meshPlacementDirty = false;
    }
}

// One frame of the project, read back. The order is main.cpp's: rebuild, camera, forward.
std::vector<float> renderFrame(StudioState & state, Renderer & renderer)
{
    if (state.sceneDirty)
    {
        rebuildScene(state, renderer);
    }
    rebuildMeshes(state, renderer);
    renderer.setCamera(state.camera.toCamera(renderer.width(), renderer.height()));
    renderer.setMaxSHDegree(static_cast<uint32_t>(state.shDegree));
    renderer.forward();
    return renderer.readImage();
}

// Host streams of one splat layer, copied bit for bit (a GaussianCloud cannot be copied).
struct Streams
{
    size_t count = 0;
    std::vector<glm::vec4> positions;
    std::vector<glm::vec4> scales;
    std::vector<glm::vec4> rotations;
    std::vector<glm::vec4> shCoefficients;
    std::vector<float> opacities;
};

Streams copyStreams(const GaussianCloud & cloud)
{
    Streams out;
    out.count = cloud.count();
    out.positions = cloud.positions();
    out.scales = cloud.scales();
    out.rotations = cloud.rotations();
    out.shCoefficients = cloud.shCoefficients();
    out.opacities = cloud.opacities();
    return out;
}

// Everything a row can change, read after a frame: the layer list, the target layer's fields or
// streams, the selection count, the history cursor and the image.
struct Snap
{
    std::vector<float> image;
    size_t cursor = 0;
    bool dirty = false;
    std::vector<std::string> ids;
    bool hasTarget = false;
    bool targetIsMesh = false;
    bool meshAvailable = false;
    MeshLayerPlacement placement;
    std::vector<MeshInstanceOverride> overrides;
    LayerTransform transform;
    bool hasStreams = false;
    Streams streams;
    uint32_t selectedCount = 0;
};

Snap capture(StudioState & state, Renderer & renderer, const std::string & id)
{
    Snap snap;
    snap.image = renderFrame(state, renderer);
    snap.cursor = state.edit.history.cursor();
    snap.dirty = state.dirty;
    for (const ProjectLayer & layer : state.project.layers)
    {
        snap.ids.push_back(layer.id);
    }
    ProjectLayer * layer = findLayerById(state, id);
    if (layer != nullptr)
    {
        snap.hasTarget = true;
        if (layer->isMesh())
        {
            snap.targetIsMesh = true;
            snap.meshAvailable = layer->mesh->scene != nullptr;
            snap.placement = layer->mesh->placement;
            snap.overrides = layer->mesh->overrides;
        }
        else
        {
            snap.transform = layer->transform;
            if (layer->cloud)
            {
                syncLayerToHost(state, *layer); // the host vectors catch up with the GPU copy
                snap.streams = copyStreams(*layer->cloud);
                snap.hasStreams = true;
            }
        }
    }
    const auto edit = state.edit.layers.find(id);
    snap.selectedCount = edit == state.edit.layers.end() ? 0 : edit->second.selectedCount;
    return snap;
}

// Names what differs between `want` and `got`, or "" when they match bit for bit. The dirty flag
// is compared only when `withDirty` is set (a cancel restores it; an undo need not).
std::string differenceOf(const Snap & want, const Snap & got, bool withDirty)
{
    if (!sameVector(want.image, got.image))
    {
        return "the image bytes";
    }
    if (want.cursor != got.cursor)
    {
        return "the history cursor";
    }
    if (withDirty && want.dirty != got.dirty)
    {
        return "the dirty flag";
    }
    if (want.ids != got.ids)
    {
        return "the layer list";
    }
    if (want.hasTarget != got.hasTarget || want.targetIsMesh != got.targetIsMesh)
    {
        return "the target layer's kind";
    }
    if (want.targetIsMesh)
    {
        if (want.meshAvailable != got.meshAvailable)
        {
            return "the mesh source availability";
        }
        if (!sameBytes(&want.placement, &got.placement, sizeof want.placement))
        {
            return "the placement";
        }
        if (!sameOverrides(want.overrides, got.overrides))
        {
            return "the instance overrides";
        }
    }
    else if (want.hasTarget)
    {
        if (!sameTransform(want.transform, got.transform))
        {
            return "the splat layer transform";
        }
        if (want.hasStreams != got.hasStreams)
        {
            return "the splat streams";
        }
        if (want.hasStreams
            && (want.streams.count != got.streams.count || !sameVector(want.streams.positions, got.streams.positions)
                || !sameVector(want.streams.scales, got.streams.scales)
                || !sameVector(want.streams.rotations, got.streams.rotations)
                || !sameVector(want.streams.shCoefficients, got.streams.shCoefficients)
                || !sameVector(want.streams.opacities, got.streams.opacities)))
        {
            return "the splat streams";
        }
    }
    if (want.selectedCount != got.selectedCount)
    {
        return "the selection count";
    }
    return {};
}

void requireSame(const Snap & want, const Snap & got, const std::string & label, bool withDirty = false)
{
    const std::string difference = differenceOf(want, got, withDirty);
    require(difference.empty(), label + ": " + difference + " differ from the state before the edit");
}

// --- Cameras, frames and drags ----------------------------------------------

// The gizmo camera of the state's orbit camera, at the frame's size (renderFrame's camera).
GizmoCamera cameraOf(StudioState & state, Renderer & renderer)
{
    return makeGizmoCamera(state.camera.toCamera(renderer.width(), renderer.height()), 1.0);
}

GizmoFrame frameFor(StudioState & state, Renderer & renderer, const GizmoTarget & target, GizmoSpace space,
                    PivotMode pivot)
{
    const GizmoBuild build = buildGizmoFrame(state, renderer, target, space, pivot, nullptr);
    require(build.available, "the gizmo is unavailable: " + build.reason);
    return build.frame;
}

// The shape of `handle` in `mode`, from the layout of `frame`. `worldRadius` is the layout's.
bool shapeOf(const GizmoFrame & frame, GizmoMode mode, const GizmoCamera & camera, GizmoHandle handle,
             GizmoShape & shape, double & worldRadius)
{
    GizmoLayout layout;
    require(buildGizmoLayout(frame, mode, camera, layout), "the gizmo pivot is not visible");
    worldRadius = layout.worldRadius;
    for (uint8_t i = 0; i < layout.count; ++i)
    {
        if (layout.shapes[i].handle == handle)
        {
            shape = layout.shapes[i];
            return true;
        }
    }
    return false;
}

// The motions the rows drive: a move along X, a 37 degree turn about Z, a uniform scale by 2.
enum class Motion
{
    MoveX,
    RotateZ37,
    ScaleUniform2,
};

// Where the mouse goes for a motion, in framebuffer pixels, from the layout of a frame.
struct Stroke
{
    GizmoMode mode = GizmoMode::Move;
    GizmoHandle handle = GizmoHandle::None;
    glm::dvec2 from{0.0};
    glm::dvec2 to{0.0};
};

Stroke strokeFor(Motion motion, const GizmoFrame & frame, const GizmoCamera & camera)
{
    Stroke stroke;
    GizmoShape shape;
    double radius = 0.0;
    switch (motion)
    {
    case Motion::MoveX:
    {
        stroke.mode = GizmoMode::Move;
        stroke.handle = GizmoHandle::MoveAxisX;
        require(shapeOf(frame, stroke.mode, camera, stroke.handle, shape, radius), "the X axis is not shown");
        // Grab the X arrow near its tip (clear of the center disc) and drag a tenth of its length.
        const glm::dvec2 along = shape.points[1] - shape.points[0];
        stroke.from = shape.points[0] + 0.8 * along;
        stroke.to = stroke.from + 0.1 * along;
        break;
    }
    case Motion::RotateZ37:
    {
        stroke.mode = GizmoMode::Rotate;
        stroke.handle = GizmoHandle::RotateRingZ;
        require(shapeOf(frame, stroke.mode, camera, stroke.handle, shape, radius), "the Z ring is not shown");
        // Points on the ring of the layout's radius, from 30 to 67 degrees from frame X toward frame Y.
        // The mouse ray through a projected point hits the ring plane at that point. The start is
        // off the X and Y rings: their points on the Z ring sit on the X axis and the Y axis, and
        // those two rings are edge-on (lines through the pivot) when the Z ring is face on.
        const glm::dvec3 x = frame.axes[0];
        const glm::dvec3 y = frame.axes[1];
        auto at = [&](double degrees) {
            const double angle = glm::radians(degrees);
            return frame.pivot + radius * (std::cos(angle) * x + std::sin(angle) * y);
        };
        glm::dvec2 pixel{0.0};
        double depth = 0.0;
        require(gizmoProject(camera, at(30.0), pixel, depth), "the ring start does not project");
        stroke.from = pixel;
        require(gizmoProject(camera, at(67.0), pixel, depth), "the ring end does not project");
        stroke.to = pixel;
        break;
    }
    case Motion::ScaleUniform2:
    {
        stroke.mode = GizmoMode::Scale;
        stroke.handle = GizmoHandle::ScaleCenter;
        require(shapeOf(frame, stroke.mode, camera, stroke.handle, shape, radius), "the center disc is not shown");
        // The factor is exp(ln 2 / 100 * d) for d px along the grab direction: 100 px gives 2.
        stroke.from = shape.points[0];
        stroke.to = stroke.from + glm::dvec2(100.0, 0.0);
        break;
    }
    }
    return stroke;
}

// A pixel position, for messages.
std::string pixelText(glm::dvec2 pixel)
{
    std::ostringstream out;
    out << "(" << pixel.x << ", " << pixel.y << ") px";
    return out.str();
}

struct DragOutcome
{
    GizmoDelta delta;
    GizmoFrame frame;
    bool pushed = false;
};

// One drag, driven as the UI drives it: hit test, beginDrag, session begin, two updates (the
// midpoint, then the end), then commit or cancel (cancelGizmoDrag's order: session, then the drag).
DragOutcome drive(StudioState & state, Renderer & renderer, GizmoSession & session, const GizmoTarget & target,
                  GizmoSpace space, PivotMode pivotMode, Motion motion, bool commit)
{
    DragOutcome outcome;
    outcome.frame = frameFor(state, renderer, target, space, pivotMode);
    const GizmoCamera camera = cameraOf(state, renderer);
    const Stroke stroke = strokeFor(motion, outcome.frame, camera);
    const GizmoHandle hit = hitTest(outcome.frame, stroke.mode, camera, stroke.from);
    require(hit == stroke.handle, "the handle " + std::to_string(static_cast<int>(stroke.handle))
                                      + " is not under the mouse at " + pixelText(stroke.from) + " (hit "
                                      + std::to_string(static_cast<int>(hit)) + ")");
    GizmoDrag drag;
    require(beginDrag(drag, outcome.frame, stroke.handle, stroke.from, camera), "beginDrag refused the handle at "
                                                                                    + pixelText(stroke.from));
    require(session.begin(state, target, outcome.frame), "the session refused the drag");
    GizmoSnap snap;
    for (const double t : {0.5, 1.0})
    {
        const glm::dvec2 mouse = stroke.from + t * (stroke.to - stroke.from);
        require(updateDrag(drag, mouse, snap, outcome.delta), "updateDrag refused a mouse position");
        session.update(state, renderer, outcome.delta);
    }
    if (commit)
    {
        commitDrag(drag);
        outcome.pushed = session.commit(state, renderer);
    }
    else
    {
        session.cancel(state, renderer);
        cancelDrag(drag);
    }
    return outcome;
}

GizmoTarget targetOf(GizmoTargetKind kind, const std::string & id, int instance = -1)
{
    GizmoTarget target;
    target.kind = kind;
    target.layerId = id;
    target.instance = instance;
    return target;
}

#ifdef _WIN32
// The running exe's path, or an empty path when Windows gives none. The buffer doubles until the
// path fits, up to the 32768 wide characters Windows allows.
fs::path exePath()
{
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;)
    {
        SetLastError(ERROR_SUCCESS);
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0)
        {
            return {};
        }
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        {
            buffer.resize(length);
            return fs::path(buffer);
        }
        if (buffer.size() >= 32768)
        {
            return {};
        }
        buffer.assign(std::min<size_t>(buffer.size() * 2, 32768), L'\0');
    }
}
#endif

// The folder of the v1.1.0 fixture and its expected values, as UTF-8 text. An installed Studio
// (bin/<Config>/sabercat_studio.exe in the package) finds share/sabercat/fixtures two levels up; the
// shader folder is the marker of that layout, and an installed choice has no fallback. In a build,
// and on every other platform, the compiled-in source tree folder is used. `installed` says which.
std::string fixtureDir(bool & installed)
{
    installed = false;
#ifdef _WIN32
    const fs::path exe = exePath();
    if (!exe.empty())
    {
        std::error_code ec;
        const fs::path share = exe.parent_path() / ".." / ".." / "share" / "sabercat";
        if (fs::is_directory(share / "shaders", ec))
        {
            installed = true;
            const std::u8string text = (share / "fixtures").lexically_normal().u8string();
            return std::string(reinterpret_cast<const char *>(text.data()), text.size());
        }
    }
#endif
    return SABERCAT_STUDIO_FIXTURE_DIR;
}

// --- Rows -------------------------------------------------------------------

// Paths of the scratch folder and the source files the rows use.
struct Paths
{
    std::string dir;
    std::string fixture;      // the frozen 1.1.0 fixture
    std::string expected;     // its expected values (v1_1_0.expected.json)
    std::string obj;          // one triangle, one instance
    std::string relinkObj;    // another triangle, for relink
    std::string glb;          // one triangle, one instance (GLB)
    std::string zeroScaleGlb; // one instance with a zero node scale
    std::string twoInstGlb;   // two instances of the triangle (the digest)
    std::string mixed;        // the mixed glTF (splats and triangles), empty when the checkout lacks it
};

// The base project of every row: the fixture, the triangle OBJ as a selected mesh layer, and the
// camera looking down -Z at the triangle. Returns the mesh layer's index.
size_t openBase(StudioState & state, Renderer & renderer, Device & device, const Paths & paths)
{
    openProject(state, renderer, paths.fixture);
    state.camera.orientation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    state.camera.pivot = glm::vec3(0.33f, 0.33f, 0.0f);
    state.camera.distance = 3.0f;
    addLayerFromFile(state, device, paths.obj);
    const size_t index = state.project.layers.size() - 1;
    state.selectedLayer = static_cast<int>(index);
    require(state.project.layers[index].isMesh(), "the base mesh layer was not added");
    return index;
}

// One edit: it pushes exactly one undo step (`edit` returns true when it did), undo restores the
// before state bit for bit (the image included), and redo restores the after state the same way.
void requireUndoRedo(StudioState & state, Renderer & renderer, const std::string & id,
                     const std::function<bool(StudioState &, Renderer &)> & edit, const std::string & label)
{
    const Snap before = capture(state, renderer, id);
    require(edit(state, renderer), label + ": the edit was refused or recorded no step");
    const Snap after = capture(state, renderer, id);
    require(after.cursor == before.cursor + 1, label + ": the edit is not exactly one undo step");
    require(undo(state, renderer), label + ": undo refused");
    requireSame(before, capture(state, renderer, id), label + ", undo");
    require(redo(state, renderer), label + ": redo refused");
    requireSame(after, capture(state, renderer, id), label + ", redo");
}

// A drag that is cancelled: the state, the image, the history and the dirty flag are unchanged.
void requireCancel(StudioState & state, Renderer & renderer, const std::string & id,
                   const std::function<void(StudioState &, Renderer &)> & drag, const std::string & label)
{
    const Snap before = capture(state, renderer, id);
    drag(state, renderer);
    requireSame(before, capture(state, renderer, id), label + ", cancel", true);
}

void printRow(const std::string & label, const std::string & detail)
{
    std::cout << "[selftest mesh] " << label << ": " << detail << std::endl;
}

// Runs one row. A failure is printed and counted, and the rows after it still run.
void runRow(int & failures, const std::string & label, const std::function<std::string()> & row)
{
    try
    {
        printRow(label, "ok (" + row() + ")");
    }
    catch (const std::exception & e)
    {
        ++failures;
        printRow(label, std::string("FAILED: ") + e.what());
    }
}

// Preflight row: both fixture files must be regular files. A missing one is printed and counted;
// the rows still run (they fail on it too), and the run fails.
void checkFixtures(int & failures, const Paths & paths)
{
    bool ok = true;
    for (const std::string & file : {paths.fixture, paths.expected})
    {
        std::error_code ec;
        if (!fs::is_regular_file(fs::u8path(file), ec))
        {
            ++failures;
            ok = false;
            printRow("fixtures", "FAILED: missing " + file);
        }
    }
    if (ok)
    {
        printRow("fixtures", "ok (v1_1_0.sabercat and v1_1_0.expected.json present)");
    }
}

// Mesh placement (8.4): the field edit, and the Move (World), Rotate 37 degrees (Local) and
// uniform Scale (Local) drags, each one step with undo and redo bit-exact; and a cancelled drag.
std::string rowPlacement(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState local;
    const size_t index = openBase(local, renderer, device, paths);
    const std::string id = local.project.layers[index].id;

    requireUndoRedo(local, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        MeshLayerPlacement moved;
                        moved.rotation = glm::normalize(glm::angleAxis(0.5f, glm::vec3(0.0f, 0.0f, 1.0f)));
                        moved.translation = glm::vec3(0.25f, -0.125f, 0.0f);
                        moved.scale = glm::vec3(1.5f);
                        const MeshLayerPlacement before = findLayerById(s, id)->mesh->placement;
                        return setMeshPlacement(s, id, moved) && commitMeshPlacementEdit(s, id, before);
                    },
                    "placement field edit");
    requireUndoRedo(local, renderer, id,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::World,
                                     PivotMode::LayerOrigin, Motion::MoveX, true)
                            .pushed;
                    },
                    "placement gizmo move");
    requireUndoRedo(local, renderer, id,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::Local,
                                     PivotMode::LayerOrigin, Motion::RotateZ37, true)
                            .pushed;
                    },
                    "placement gizmo rotate 37 degrees (Local)");
    requireUndoRedo(local, renderer, id,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::Local,
                                     PivotMode::LayerOrigin, Motion::ScaleUniform2, true)
                            .pushed;
                    },
                    "placement gizmo uniform scale");
    requireCancel(local, renderer, id,
                  [&](StudioState & s, Renderer & r) {
                      GizmoSession session;
                      drive(s, r, session, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::World,
                            PivotMode::LayerOrigin, Motion::MoveX, false);
                  },
                  "placement gizmo move");
    return "field edit, move, rotate, scale: one step each, undo and redo bit-exact; cancel clean";
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// Instance rows (8.4): the field edit, the gizmo move, the visibility, and Reset to file.
std::string rowInstances(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;

    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        MeshInstanceOverride ov;
                        ov.objectToLayer = glm::mat4(1.0f);
                        ov.objectToLayer[3] = glm::vec4(0.5f, 0.0f, 0.0f, 1.0f);
                        ov.instance = 0;
                        ov.flags = kMeshOverrideTransform;
                        const std::optional<MeshInstanceOverride> before =
                            meshOverrideOf(findLayerById(s, id)->mesh->overrides, 0);
                        return setMeshInstanceOverride(s, id, 0, ov) && commitMeshInstanceEdit(s, id, 0, before);
                    },
                    "instance field edit");
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::MeshInstance, id, 0), GizmoSpace::World,
                                     PivotMode::SelectionCentroid, Motion::MoveX, true)
                            .pushed;
                    },
                    "instance gizmo move");
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        MeshInstanceOverride hidden;
                        hidden.instance = 0;
                        hidden.flags = kMeshOverrideHidden;
                        const std::optional<MeshInstanceOverride> before =
                            meshOverrideOf(findLayerById(s, id)->mesh->overrides, 0);
                        return setMeshInstanceOverride(s, id, 0, hidden) && commitMeshInstanceEdit(s, id, 0, before);
                    },
                    "instance visibility");
    requireCancel(state, renderer, id,
                  [&](StudioState & s, Renderer & r) {
                      GizmoSession session;
                      drive(s, r, session, targetOf(GizmoTargetKind::MeshInstance, id, 0), GizmoSpace::World,
                            PivotMode::SelectionCentroid, Motion::MoveX, false);
                  },
                  "instance gizmo move");

    // Reset to file: an override is set first (a step of the base), then removed as one step.
    {
        MeshInstanceOverride shifted;
        shifted.objectToLayer = glm::mat4(1.0f);
        shifted.objectToLayer[3] = glm::vec4(0.25f, 0.0f, 0.0f, 1.0f);
        shifted.instance = 0;
        shifted.flags = kMeshOverrideTransform;
        require(setMeshInstanceOverride(state, id, 0, shifted) && commitMeshInstanceEdit(state, id, 0, std::nullopt),
                "the base override was refused");
    }
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        const std::optional<MeshInstanceOverride> before =
                            meshOverrideOf(findLayerById(s, id)->mesh->overrides, 0);
                        require(before.has_value(), "reset: there is no override to reset");
                        return setMeshInstanceOverride(s, id, 0, std::nullopt) && commitMeshInstanceEdit(s, id, 0, before);
                    },
                    "reset to file");
    return "field edit, gizmo move, visibility, reset: one step each, undo and redo bit-exact; cancel clean";
}
#endif

// Splat layer gizmo move and selection gizmo move (8.4): one step each; undo and redo bit-exact,
// the streams included; cancel clean.
std::string rowSplatAndSelection(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    openBase(state, renderer, device, paths);
    const size_t hero = 1; // "hero" of the fixture: a visible, unlocked splat layer
    require(state.project.layers[hero].id == "hero" && state.project.layers[hero].cloud,
            "the fixture's hero splat layer is missing");
    const std::string heroId = state.project.layers[hero].id;
    // The hero sits far down the fixture's +Z axis, so the camera looks at its origin.
    state.camera.pivot = state.project.layers[hero].transform.translation;

    state.selectedLayer = static_cast<int>(hero);
    requireUndoRedo(state, renderer, heroId,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::SplatLayer, heroId), GizmoSpace::World,
                                     PivotMode::LayerOrigin, Motion::MoveX, true)
                            .pushed;
                    },
                    "splat layer gizmo move");
    requireCancel(state, renderer, heroId,
                  [&](StudioState & s, Renderer & r) {
                      GizmoSession session;
                      drive(s, r, session, targetOf(GizmoTargetKind::SplatLayer, heroId), GizmoSpace::World,
                            PivotMode::LayerOrigin, Motion::MoveX, false);
                  },
                  "splat layer gizmo move");

    // Selection: every Gaussian of the hero is selected first (a step of the base), then moved.
    state.selectedLayer = static_cast<int>(hero);
    selectAllGaussians(state, renderer);
    require(selectedCountOfActiveLayer(state) == state.project.layers[hero].cloud->count(),
            "selecting all did not select every Gaussian");
    requireUndoRedo(state, renderer, heroId,
                    [&](StudioState & s, Renderer & r) {
                        GizmoSession session;
                        return drive(s, r, session, targetOf(GizmoTargetKind::Selection, heroId), GizmoSpace::World,
                                     PivotMode::SelectionCentroid, Motion::MoveX, true)
                            .pushed;
                    },
                    "selection gizmo move");
    requireCancel(state, renderer, heroId,
                  [&](StudioState & s, Renderer & r) {
                      GizmoSession session;
                      drive(s, r, session, targetOf(GizmoTargetKind::Selection, heroId), GizmoSpace::World,
                            PivotMode::SelectionCentroid, Motion::MoveX, false);
                  },
                  "selection gizmo move");
    return "splat move and selection move: one step each, undo and redo bit-exact; cancel clean";
}

// The position of the layer `id` in the list, or the list's size when it is absent.
size_t positionOf(const StudioState & state, const std::string & id)
{
    for (size_t i = 0; i < state.project.layers.size(); ++i)
    {
        if (state.project.layers[i].id == id)
        {
            return i;
        }
    }
    return state.project.layers.size();
}

// Hide (E13), reorder, relink and remove (E13, deleted), one step each, undo and redo bit-exact.
// Each step finds its layer by id, because the redo of the step before leaves the list changed.
std::string rowListEdits(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    openBase(state, renderer, device, paths);
    const std::string id = state.project.layers.back().id;

    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) { return setLayerVisible(s, static_cast<int>(positionOf(s, id)), false); },
                    "mesh layer hidden");
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        s.selectedLayer = static_cast<int>(positionOf(s, id));
                        if (!moveSelectedLayer(s, -1))
                        {
                            throw std::runtime_error("moveSelectedLayer refused the mesh layer");
                        }
                        return true;
                    },
                    "mesh layer reordered");
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) { return relinkMeshLayer(s, id, paths.relinkObj); },
                    "mesh layer relinked");
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        s.selectedLayer = static_cast<int>(positionOf(s, id));
                        return removeSelectedLayer(s);
                    },
                    "mesh layer removed (E13)");
    return "hide, reorder, relink, remove: one step each, undo and redo bit-exact";
}

// E3: a mixed glTF adds two layers in one step; one undo removes both; redo restores both.
std::string rowMixed(Renderer & renderer, Device & device, const Paths & paths)
{
    if (paths.mixed.empty())
    {
        return "skipped: assets/gltf/khr-test-scenes/MeshInSplats.glb is not in this checkout";
    }
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const size_t layersBefore = state.project.layers.size();
    const std::string id = state.project.layers[index].id;
    requireUndoRedo(state, renderer, id,
                    [&](StudioState & s, Renderer &) {
                        addLayerFromFile(s, device, paths.mixed);
                        return s.project.layers.size() == layersBefore + 2;
                    },
                    "mixed glTF add");
    return "two layers in one undo step; undo removes both, redo restores both, bit-exact";
}

// E7: the focus-loss path (cancel of the session, then of the drag) on a placement drag restores
// the state, the image and the dirty flag.
std::string rowFocusLoss(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;
    state.dirty = true; // a dirty project: the cancel must restore the flag as well
    const Snap before = capture(state, renderer, id);
    GizmoSession session;
    drive(state, renderer, session, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::World,
          PivotMode::LayerOrigin, Motion::MoveX, false);
    requireSame(before, capture(state, renderer, id), "focus loss", true);
    return "cancel restores the placement, the image, the history and the dirty flag";
}

// E8: undo after a save, redo, then a second save: the same project.json bytes as the first save.
std::string rowSaveUndoRedo(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;
    MeshLayerPlacement moved;
    moved.translation = glm::vec3(0.5f, 0.25f, 0.0f);
    const MeshLayerPlacement before = state.project.layers[index].mesh->placement;
    require(setMeshPlacement(state, id, moved) && commitMeshPlacementEdit(state, id, before),
            "the placement edit was refused");

    const std::string first = joinPath(paths.dir, "e8_first.sabercat");
    const std::string second = joinPath(paths.dir, "e8_second.sabercat");
    saveProject(state, first);
    const std::string firstJson = projectJsonBytes(first);
    require(undo(state, renderer), "undo after the save was refused");
    require(state.dirty, "undo after the save did not mark the project dirty");
    require(redo(state, renderer), "redo after the save was refused");
    saveProject(state, second);
    require(projectJsonBytes(second) == firstJson, "the project.json after undo and redo differs from the first save");
    return "undo after save, redo, save: the same project.json bytes";
}

// E10: a missing or corrupt mesh file loads with the layer unavailable and no image; the saved
// record is unchanged; relink is one step and renders; undo puts the unavailable state back.
std::string rowMissingAndCorrupt(Renderer & renderer, Device & device, const Paths & paths)
{
    const std::string missingObj = joinPath(paths.dir, "e10_missing.obj");
    writeText(missingObj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    const std::string missingProject = joinPath(paths.dir, "e10_missing.sabercat");
    {
        StudioState authored; // the fixture's splat layers keep the frame drawable
        openProject(authored, renderer, paths.fixture);
        addLayerFromFile(authored, device, missingObj);
        saveProject(authored, missingProject);
    }
    fs::remove(fs::u8path(missingObj));

    {
        StudioState reopened;
        openProject(reopened, renderer, missingProject);
        require(reopened.project.layers.back().isMesh(), "the project with a missing source did not load its mesh layer");
        const ProjectLayer & layer = reopened.project.layers.back();
        require(!layer.mesh->scene && !layer.mesh->problem.empty(), "a missing source loaded as available");
        const std::string id = layer.id;
        const Snap unavailable = capture(reopened, renderer, id);
        const std::string resaved = joinPath(paths.dir, "e10_missing_resaved.sabercat");
        saveProject(reopened, resaved);
        require(projectJson(missingProject)["layers"] == projectJson(resaved)["layers"],
                "the unavailable layer's record changed on the save back");
        requireUndoRedo(reopened, renderer, id,
                        [&](StudioState & s, Renderer &) { return relinkMeshLayer(s, id, paths.obj); },
                        "relink of a missing source");
        const Snap relinked = capture(reopened, renderer, id);
        require(relinked.meshAvailable, "the relinked layer is still unavailable");
        require(!sameVector(unavailable.image, relinked.image), "the relinked layer draws nothing");
    }

    // Corrupt: a GLB that loads, then is overwritten with bytes that are not glTF.
    const std::string corruptGlb = joinPath(paths.dir, "e10_corrupt.glb");
    writeTriangleGlb(corruptGlb, R"([{"mesh":0}])");
    const std::string corruptProject = joinPath(paths.dir, "e10_corrupt.sabercat");
    {
        StudioState authored;
        openProject(authored, renderer, paths.fixture);
        addLayerFromFile(authored, device, corruptGlb);
        saveProject(authored, corruptProject);
    }
    writeText(corruptGlb, "this is not a glTF file");
    {
        StudioState reopened;
        openProject(reopened, renderer, corruptProject);
        require(reopened.project.layers.back().isMesh() && !reopened.project.layers.back().mesh->scene
                    && !reopened.project.layers.back().mesh->problem.empty(),
                "a corrupt source did not load unavailable with its problem");
    }
    return "missing and corrupt sources load unavailable; record unchanged; relink one step and renders";
}

// E14: a light and a mesh layer each keep their own gizmo target while the mesh layer is selected.
std::string rowLightTarget(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;
    Light light;
    light.type = LightType::Point;
    light.position = glm::vec3(0.5f, 0.5f, 2.0f);
    state.relight.lights.push_back(light);
    state.relight.aimAtCenter.push_back(1);
    state.selectedLayer = static_cast<int>(index); // the mesh layer is selected ...
    const GizmoBuild lightBuild = buildGizmoFrame(state, renderer, targetOf(GizmoTargetKind::Light, "", 0),
                                                  GizmoSpace::World, PivotMode::LayerOrigin, nullptr);
    require(lightBuild.available && lightBuild.frame.pivot == glm::dvec3(light.position),
            "the light target does not build the light's frame");
    const GizmoBuild meshBuild = buildGizmoFrame(state, renderer, targetOf(GizmoTargetKind::MeshLayer, id), GizmoSpace::World,
                                                 PivotMode::LayerOrigin, nullptr);
    require(meshBuild.available, "the mesh target does not build while a light is the target");
    return "the light and the mesh layer each build their own frame";
}

// E17: a structural change during a drag. The pattern cancels the drag first; the add then sees
// the state from before the drag and records one step, and its undo gives that state back.
std::string rowStructureDuringDrag(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;
    const Snap before = capture(state, renderer, id);

    const GizmoTarget target = targetOf(GizmoTargetKind::MeshLayer, id);
    GizmoSession session;
    const GizmoFrame frame = frameFor(state, renderer, target, GizmoSpace::World, PivotMode::LayerOrigin);
    const GizmoCamera camera = cameraOf(state, renderer);
    const Stroke stroke = strokeFor(Motion::MoveX, frame, camera);
    GizmoDrag drag;
    require(beginDrag(drag, frame, stroke.handle, stroke.from, camera), "beginDrag refused");
    require(session.begin(state, target, frame), "the session refused the drag");
    GizmoDelta delta;
    require(updateDrag(drag, stroke.to, GizmoSnap{}, delta), "updateDrag refused");
    session.update(state, renderer, delta);

    // The structural change, as cancelGizmoDrag runs first.
    session.cancel(state, renderer);
    cancelDrag(drag);
    requireSame(before, capture(state, renderer, id), "the cancel before the add");
    addLayerFromFile(state, device, paths.glb);
    require(state.edit.history.cursor() == before.cursor + 1, "the add during a drag is not one step");
    require(undo(state, renderer), "undo of the add was refused");
    requireSame(before, capture(state, renderer, id), "undo of the add after a cancelled drag");
    return "cancel first, then add: one step; its undo gives the pre-drag state";
}

// E20: the same file in two layers: two layers and two renderer ranges; a placement change on
// one leaves the other. A zero-scale instance renders finite output.
std::string rowSameFileTwice(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t first = openBase(state, renderer, device, paths);
    addLayerFromFile(state, device, paths.obj);
    const size_t second = state.project.layers.size() - 1;
    const std::string firstId = state.project.layers[first].id;
    const std::string secondId = state.project.layers[second].id;
    require(firstId != secondId, "the two layers share an id");
    const std::vector<float> both = renderFrame(state, renderer);
    const auto firstRange = state.meshRanges.find(firstId);
    const auto secondRange = state.meshRanges.find(secondId);
    require(firstRange != state.meshRanges.end() && secondRange != state.meshRanges.end(),
            "a layer has no renderer range");
    require(firstRange->second.count == 1 && secondRange->second.count == 1
                && firstRange->second.first != secondRange->second.first,
            "the two layers do not have two renderer ranges");

    const MeshLayerPlacement firstBefore = state.project.layers[first].mesh->placement;
    const MeshLayerPlacement secondBefore = state.project.layers[second].mesh->placement;
    MeshLayerPlacement moved;
    moved.translation = glm::vec3(0.75f, 0.0f, 0.0f);
    require(setMeshPlacement(state, secondId, moved) && commitMeshPlacementEdit(state, secondId, secondBefore),
            "the second layer's placement edit was refused");
    require(sameBytes(&firstBefore, &state.project.layers[first].mesh->placement, sizeof firstBefore),
            "moving the second layer moved the first");
    require(!sameVector(both, renderFrame(state, renderer)), "moving the second layer did not change the image");

    StudioState zero;
    openBase(zero, renderer, device, paths);
    addLayerFromFile(zero, device, paths.zeroScaleGlb);
    require(allFinite(renderFrame(zero, renderer)), "a zero-scale instance renders non-finite values");
    return "two layers, two ranges, independent placements; zero-scale instance renders finite output";
}

// 8.5: the fields and the frame agree with the stored state, bit for bit where the plan says so.
std::string rowNumericAgreement(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    const size_t index = openBase(state, renderer, device, paths);
    const std::string id = state.project.layers[index].id;

    GizmoSession session;
    const DragOutcome outcome = drive(state, renderer, session, targetOf(GizmoTargetKind::MeshLayer, id),
                                      GizmoSpace::Local, PivotMode::LayerOrigin, Motion::RotateZ37, true);
    require(outcome.pushed, "the rotate drag pushed no step");
    const MeshLayerPlacement & placement = state.project.layers[index].mesh->placement;

    // The displayed Euler triple, read back, rebuilds the stored rotation within 2e-6 per element.
    const glm::dmat3 fromEuler = glm::mat3_cast(quatFromEulerXYZ(eulerXYZFromQuat(glm::dquat(placement.rotation))));
    const glm::dmat3 stored = glm::mat3_cast(glm::normalize(glm::dquat(placement.rotation)));
    for (int c = 0; c < 3; ++c)
    {
        for (int r = 0; r < 3; ++r)
        {
            require(std::abs(fromEuler[c][r] - stored[c][r]) <= 2e-6,
                    "the displayed Euler triple does not rebuild the stored rotation");
        }
    }
    // The drag's result: translation = pivot + delta.translation, rounded once to float (placementFor).
    const glm::vec3 expectedTranslation(outcome.frame.pivot + outcome.delta.translation);
    require(sameVec3(placement.translation, expectedTranslation), "the translation field differs from the drag result");

    // After a field edit, the frame equals the one computed from the stored state, bit for bit.
    MeshLayerPlacement typed = placement;
    typed.translation = glm::vec3(0.125f, -0.5f, 0.25f);
    const MeshLayerPlacement before = placement;
    require(setMeshPlacement(state, id, typed) && commitMeshPlacementEdit(state, id, before),
            "the field edit was refused");
    for (const GizmoSpace space : {GizmoSpace::World, GizmoSpace::Local})
    {
        const GizmoBuild build = buildGizmoFrame(state, renderer, targetOf(GizmoTargetKind::MeshLayer, id), space,
                                                 PivotMode::LayerOrigin, nullptr);
        require(build.available, "the gizmo is unavailable after a field edit");
        const MeshLayerPlacement & now = state.project.layers[index].mesh->placement;
        const glm::dvec3 pivot(now.translation);
        const glm::dmat3 axes = space == GizmoSpace::Local
                                    ? glm::dmat3(glm::mat3_cast(glm::normalize(glm::dquat(now.rotation))))
                                    : glm::dmat3(1.0);
        require(sameBytes(&build.frame.pivot, &pivot, sizeof pivot), "the frame pivot differs from the stored translation");
        require(sameBytes(&build.frame.axes, &axes, sizeof axes), "the frame axes differ from the stored rotation");
    }

    // An identity placement with no overrides draws the same bytes as Renderer::loadMeshes.
    StudioState plain;
    openBase(plain, renderer, device, paths);
    const std::vector<float> viaState = renderFrame(plain, renderer);
    renderer.clearMeshes();
    renderer.loadMeshes(paths.obj);
    renderer.setCamera(plain.camera.toCamera(renderer.width(), renderer.height()));
    renderer.setMaxSHDegree(static_cast<uint32_t>(plain.shDegree));
    renderer.forward();
    const std::vector<float> direct = renderer.readImage();
    renderer.clearMeshes();
    require(sameVector(viaState, direct), "an identity mesh layer differs from Renderer::loadMeshes of the same file");
    return "fields and frame equal the stored state bit for bit; identity layer equals loadMeshes";
}

// E2: a mesh-only project refuses selection with the mesh message, has valid union bounds, and its
// export says there are no visible splat layers.
std::string rowMeshOnly(Renderer & renderer, Device & device, const Paths & paths)
{
    StudioState state;
    newProject(state);
    addLayerFromFile(state, device, paths.obj);
    rebuildScene(state, renderer);
    rebuildMeshes(state, renderer);
    require(std::string(whyNotEditable(state)) == "Selection tools work on splat layers",
            "a mesh-only project does not refuse selection with the mesh message");
    require(currentUnionBounds(state, renderer).valid, "the union bounds of a mesh-only project are not valid");
    const std::string ply = joinPath(paths.dir, "e2_mesh_only.ply");
    std::string message;
    try
    {
        exportPly(state, device, ply);
    }
    catch (const std::runtime_error & e)
    {
        message = e.what();
    }
    require(message == "No visible splat layers to export",
            "the export of a mesh-only project did not say \"No visible splat layers to export\" (got \"" + message + "\")");
    require(!fs::exists(fs::u8path(ply)), "a refused export left a file");
    return "selection refused with the mesh message; union bounds valid; export says no visible splat layers";
}

// E1: an empty project saves formatVersion 2.
std::string rowEmpty(const Paths & paths)
{
    StudioState state;
    newProject(state);
    const std::string path = joinPath(paths.dir, "e1_empty.sabercat");
    saveProject(state, path);
    const nlohmann::json json = projectJson(path);
    require(json.contains("formatVersion") && json["formatVersion"].is_number_integer() && json["formatVersion"] == 2,
            "an empty project does not save formatVersion 2");
    return "an empty project saves formatVersion 2";
}

// 8.6a's digest, built with the library: the fixture's splat layers and a two-instance mesh layer
// with a transform override on instance 0 and a hidden instance 1. Studio opens it, draws it and
// saves it. The line prints the same in the ON and OFF builds (the verifier compares them).
std::string digestLine(Renderer & renderer, Device & device, const Paths & paths)
{
    Project project = ProjectIO::load(device, paths.fixture);
    ProjectLayer layer;
    layer.id = nextLayerId(project);
    layer.name = "digest two instances";
    ProjectMeshLayer record;
    record.scene = readMeshes(paths.twoInstGlb);
    record.sourcePath = paths.twoInstGlb;
    record.instanceCount = static_cast<uint32_t>(record.scene->instances.size());
    record.sourceBytes = static_cast<uint64_t>(fs::file_size(fs::u8path(paths.twoInstGlb)));
    MeshInstanceOverride shifted;
    shifted.objectToLayer = glm::mat4(1.0f);
    shifted.objectToLayer[3] = glm::vec4(0.5f, 0.25f, 0.0f, 1.0f);
    shifted.instance = 0;
    shifted.flags = kMeshOverrideTransform;
    MeshInstanceOverride hidden;
    hidden.instance = 1;
    hidden.flags = kMeshOverrideHidden;
    record.overrides = {shifted, hidden};
    layer.mesh = record;
    project.layers.push_back(std::move(layer));
    const std::string source = joinPath(paths.dir, "digest_source.sabercat");
    ProjectIO::save(project, source);

    StudioState state;
    openProject(state, renderer, source);
    const std::vector<float> image = renderFrame(state, renderer);
    const std::string saved = joinPath(paths.dir, "digest_saved.sabercat");
    saveProject(state, saved);
    return "ONOFF-DIGEST image=" + hex64(fnv1aFloats(image)) + " projectjson=" + hex64(fnv1aBytes(projectJsonBytes(saved)));
}

// 8.3 anchor: the frame of the fixed camera, after the Studio path (rebuildScene, then forward).
// Throws when the frame is blank: more than 1% of the pixels must differ from the first one.
std::string anchorHash(StudioState & state, Renderer & renderer)
{
    Camera camera;
    camera.width = 640;
    camera.height = 360;
    camera.fx = 500.0f;
    camera.fy = 500.0f;
    camera.cx = 320.0f;
    camera.cy = 180.0f;
    camera.cameraToWorld =
        glm::inverse(glm::lookAt(glm::vec3(0.0f, 1.0f, 9.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    rebuildScene(state, renderer);
    renderer.setCamera(camera);
    renderer.setMaxSHDegree(static_cast<uint32_t>(state.shDegree));
    renderer.forward();
    const std::vector<float> image = renderer.readImage();
    require(image.size() == 640u * 360u * 4u, "the fixture frame is not 640x360 RGBA");

    size_t differing = 0;
    for (size_t p = 1; p < 640u * 360u; ++p)
    {
        for (size_t k = 0; k < 4; ++k)
        {
            if (image[p * 4 + k] != image[k])
            {
                ++differing;
                break;
            }
        }
    }
    require(differing > 640u * 360u / 100u, "the fixture frame is blank (" + std::to_string(differing) + " pixels differ)");
    return hex64(fnv1aFloats(image));
}

// The fixture anchor: the hash equals renderHash of v1_1_0.expected.json on the reference device
// (skipped with its hash printed on another device), and the v2 copy saved to scratch reloads to
// the same hash.
void runFixtureAnchor(Renderer & fixtureRenderer, const Paths & paths, int & failures)
{
    const std::string & expectedPath = paths.expected;
    std::ifstream in(fs::u8path(expectedPath), std::ios::binary);
    require(in.good(), "cannot read " + expectedPath);
    const nlohmann::json expected =
        nlohmann::json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(fixtureRenderer.physicalDevice(), &properties);
    const std::string device = properties.deviceName;
    const std::string referenceDevice = expected["device"].get<std::string>();
    const std::string referenceHash = expected["renderHash"].get<std::string>();

    StudioState state;
    openProject(state, fixtureRenderer, paths.fixture);
    const std::string hash = anchorHash(state, fixtureRenderer);
    if (device == referenceDevice)
    {
        if (referenceHash != "0x" + hash)
        {
            ++failures;
            printRow("8.3 fixture anchor", "FAILED: renderHash 0x" + hash + ", expected " + referenceHash);
        }
        else
        {
            printRow("8.3 fixture anchor", "ok (renderHash 0x" + hash + " equals v1_1_0.expected.json)");
        }
    }
    else
    {
        printRow("8.3 fixture anchor", "[SKIP] device \"" + device + "\" is not the reference \"" + referenceDevice
                                           + "\"; renderHash 0x" + hash);
    }

    const std::string v2 = joinPath(paths.dir, "fixture_v2.sabercat");
    saveProject(state, v2);
    StudioState reloaded;
    openProject(reloaded, fixtureRenderer, v2);
    const std::string reloadedHash = anchorHash(reloaded, fixtureRenderer);
    if (reloadedHash != hash)
    {
        ++failures;
        printRow("8.3 fixture v2 copy", "FAILED: the v2 copy renders 0x" + reloadedHash + ", the v1 file 0x" + hash);
    }
    else
    {
        printRow("8.3 fixture v2 copy", "ok (saved as v2 to scratch, reloaded, same renderHash)");
    }
    reloaded.edit.reset();
    state.edit.reset();
}

// The mixed glTF in this checkout, if there is one.
std::string mixedGlbPath()
{
    const std::string shaderDir = app::resolveShaderDir();
    // The fixture folder is <root>/examples/project_test/fixtures, so three levels up is the root.
    const fs::path candidates[] = {
        fs::path(SABERCAT_STUDIO_FIXTURE_DIR) / ".." / ".." / ".." / "assets/gltf/khr-test-scenes/MeshInSplats.glb",
        fs::path("assets/gltf/khr-test-scenes/MeshInSplats.glb"),
        fs::path(shaderDir).parent_path() / "assets/gltf/khr-test-scenes/MeshInSplats.glb",
    };
    std::error_code ec;
    for (const fs::path & candidate : candidates)
    {
        if (fs::is_regular_file(candidate, ec))
        {
            return candidate.string();
        }
    }
    return std::string();
}

} // namespace

void runMeshGizmoChecks(Renderer & renderer, app::BorrowedVulkanHost & host, const std::string & outDir)
{
    if (!renderer.meshesSupported())
    {
        std::cout << "[SKIP] mesh gizmo checks: this device cannot render meshes" << std::endl;
        return;
    }
    Paths paths;
    paths.dir = joinPath(outDir, "gizmo_mesh");
    fs::create_directories(fs::u8path(paths.dir));
    bool installed = false;
    const std::string fixtures = fixtureDir(installed);
    paths.fixture = joinPath(fixtures, "v1_1_0.sabercat");
    paths.expected = joinPath(fixtures, "v1_1_0.expected.json");
    paths.obj = joinPath(paths.dir, "gizmo_tri.obj");
    paths.relinkObj = joinPath(paths.dir, "gizmo_relink.obj");
    paths.glb = joinPath(paths.dir, "gizmo_tri.glb");
    paths.zeroScaleGlb = joinPath(paths.dir, "gizmo_zero_scale.glb");
    paths.twoInstGlb = joinPath(paths.dir, "gizmo_two_instances.glb");
    paths.mixed = mixedGlbPath();
    writeText(paths.obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    writeText(paths.relinkObj, "v 0 0 0\nv 0.5 0 0\nv 0 0.5 0\nf 1 2 3\n");
    writeTriangleGlb(paths.glb, R"([{"mesh":0}])");
    writeTriangleGlb(paths.zeroScaleGlb, R"([{"mesh":0,"scale":[0,0,0]}])");
    writeTriangleGlb(paths.twoInstGlb, R"([{"mesh":0},{"mesh":0,"translation":[1,0,0]}])");

    Device & device = renderer.sabercatDevice();
    printRow("fixtures", fixtures + (installed ? " (installed layout)" : " (build tree)"));
    int failures = 0;
    checkFixtures(failures, paths);
    runRow(failures, "E1 empty project", [&] { return rowEmpty(paths); });
    runRow(failures, "E2 mesh-only project", [&] { return rowMeshOnly(renderer, device, paths); });
    runRow(failures, "8.4 placement", [&] { return rowPlacement(renderer, device, paths); });
#if SABERCAT_STUDIO_INSTANCE_EDITING
    runRow(failures, "8.4 instances", [&] { return rowInstances(renderer, device, paths); });
#else
    printRow("8.4 instances", "skipped (instance editing not built)");
#endif
    runRow(failures, "8.4 splat and selection", [&] { return rowSplatAndSelection(renderer, device, paths); });
    runRow(failures, "8.4 layer list (E13)", [&] { return rowListEdits(renderer, device, paths); });
    runRow(failures, "E3 mixed glTF", [&] { return rowMixed(renderer, device, paths); });
    runRow(failures, "E7 focus loss", [&] { return rowFocusLoss(renderer, device, paths); });
    runRow(failures, "E8 save, undo, redo, save", [&] { return rowSaveUndoRedo(renderer, device, paths); });
    runRow(failures, "E10 missing and corrupt", [&] { return rowMissingAndCorrupt(renderer, device, paths); });
    runRow(failures, "E14 light and mesh target", [&] { return rowLightTarget(renderer, device, paths); });
    runRow(failures, "E17 structure during a drag", [&] { return rowStructureDuringDrag(renderer, device, paths); });
    runRow(failures, "E20 same file twice, zero scale", [&] { return rowSameFileTwice(renderer, device, paths); });
    runRow(failures, "8.5 numeric agreement", [&] { return rowNumericAgreement(renderer, device, paths); });
    runRow(failures, "8.6a digest", [&] { return digestLine(renderer, device, paths); });

    // The fixture anchor draws at 640x360, so it has its own renderer on the same device.
    try
    {
        Renderer fixtureRenderer(640, 360);
        fixtureRenderer.initializeBorrowed(host.context(), host.enabled, app::resolveShaderDir());
        try
        {
            runFixtureAnchor(fixtureRenderer, paths, failures);
        }
        catch (const std::exception & e)
        {
            ++failures;
            printRow("8.3 fixture anchor", std::string("FAILED: ") + e.what());
        }
        fixtureRenderer.shutdown();
    }
    catch (const std::exception & e)
    {
        ++failures;
        printRow("8.3 fixture anchor", std::string("FAILED: could not start a 640x360 renderer: ") + e.what());
    }

    renderer.clearMeshes();
    require(failures == 0, std::to_string(failures) + " mesh gizmo row(s) failed");
}

} // namespace sabercat::studio
