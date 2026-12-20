// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "studio_state.h"

#include "app_state.h"
#include "app_util.h"
#include "studio_edits.h"

#include "sabercat/device.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/gltf_writer.h"
#include "sabercat/logger.h"
#include "sabercat/ply_writer.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_loader.h"
#include "sabercat/spz_writer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

namespace sabercat::studio
{

namespace
{

namespace fs = std::filesystem;
using json = nlohmann::json;

// Layer names are UTF-8 (ProjectLayer::name); fs::path::stem() gives the
// native encoding, so convert back explicitly.
std::string utf8(const fs::path & path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

// Host arrays of a cloud at the canonical strides, as setGaussians() takes them.
GaussianHostInput hostInputFor(const GaussianCloud & cloud)
{
    GaussianHostInput input;
    input.count = static_cast<uint32_t>(cloud.count());
    input.means = reinterpret_cast<const float *>(cloud.positions().data());
    input.scales = reinterpret_cast<const float *>(cloud.scales().data());
    input.rotations = reinterpret_cast<const float *>(cloud.rotations().data());
    input.opacities = cloud.opacities().data();
    input.shCoefficients = reinterpret_cast<const float *>(cloud.shCoefficients().data());
    input.shDegree = cloud.shDegree();
    input.antialiased = cloud.antialiased();
    if (!cloud.normals().empty())
    {
        input.normals = reinterpret_cast<const float *>(cloud.normals().data());
    }
    if (!cloud.baseColorRoughness().empty())
    {
        input.baseColorRoughness = reinterpret_cast<const float *>(cloud.baseColorRoughness().data());
    }
    if (!cloud.metallic().empty())
    {
        input.metallic = cloud.metallic().data();
    }
    if (!cloud.visibility().empty())
    {
        input.visibility = cloud.visibility().data();
    }
    return input;
}

// True when every component of the two transforms has the same bits. A drag that
// returns a value to its start, or moves it by a bit, is a change; -0 and +0 differ.
bool sameTransform(const LayerTransform & a, const LayerTransform & b)
{
    const float fa[8] = {a.rotation.w, a.rotation.x, a.rotation.y, a.rotation.z,
                         a.translation.x, a.translation.y, a.translation.z, a.scale};
    const float fb[8] = {b.rotation.w, b.rotation.x, b.rotation.y, b.rotation.z,
                         b.translation.x, b.translation.y, b.translation.z, b.scale};
    return std::memcmp(fa, fb, sizeof fa) == 0;
}

// A UTF-8 string as a path (the names and paths of the layers are UTF-8).
fs::path utf8Path(const std::string & text)
{
    // assign() rather than the (pointer, size) constructor: clang with libstdc++ 12 leaves
    // basic_string<char8_t>::_M_construct<const char8_t *> unresolved at link time.
    std::u8string utf8;
    utf8.assign(reinterpret_cast<const char8_t *>(text.data()), text.size());
    return fs::path(utf8);
}

// The absolute form of `path`, as UTF-8 (a mesh record's sourcePath is absolute).
std::string absoluteUtf8(const std::string & path)
{
    std::error_code ec;
    const fs::path absolute = fs::absolute(utf8Path(path), ec);
    return utf8(ec ? utf8Path(path) : absolute);
}

// Why the device cannot render meshes (Device::requireMeshRendering names the unmet
// requirement), or empty when it can.
std::string meshProblem(Device & device)
{
    if (device.meshRenderingSupported())
    {
        return {};
    }
    try
    {
        device.requireMeshRendering();
    }
    catch (const std::exception & e)
    {
        return e.what();
    }
    return "Meshes are not supported on this device.";
}

// Appends a layer to the list and returns its index. Selects nothing.
int appendLayer(StudioState & state, ProjectLayer layer)
{
    state.project.layers.push_back(std::move(layer));
    state.selectedInstance = -1;
    return static_cast<int>(state.project.layers.size()) - 1;
}

// Records an add command for the layer at `index` (pushed after the add ran).
void recordAdd(StudioState & state, int index, int selectedBefore, int selectedAfter)
{
    state.edit.history.push(std::make_unique<AddLayerCommand>(state, state.project.layers[static_cast<size_t>(index)],
                                                              index, selectedBefore, selectedAfter));
}

// Logs once that the splat exports leave the mesh layers out, when the project has any.
void noteMeshesNotExported(const StudioState & state)
{
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.isMesh())
        {
            Logger::warning("Studio: mesh layers are not exported");
            return;
        }
    }
}

// The source of a mesh layer that references `path`, read now. Throws, changing nothing,
// when the file cannot be read.
MeshSourceState readSource(const std::string & path)
{
    MeshSourceState source;
    source.scene = readMeshes(path);
    source.sourcePath = absoluteUtf8(path);
    source.warnings = source.scene->warnings;
    source.instanceCount = static_cast<uint32_t>(source.scene->instances.size());
    std::error_code ec;
    const auto size = fs::file_size(utf8Path(path), ec);
    source.sourceBytes = ec ? 0 : static_cast<uint64_t>(size);
    return source;
}

// A mesh layer that references `path`, with the scene read by readSource().
ProjectLayer makeMeshLayer(const std::string & id, const std::string & name, MeshSourceState source)
{
    ProjectLayer layer;
    layer.id = id;
    layer.name = name;
    ProjectMeshLayer & mesh = layer.mesh.emplace();
    mesh.scene = std::move(source.scene);
    mesh.sourcePath = std::move(source.sourcePath);
    mesh.warnings = std::move(source.warnings);
    mesh.sourceBytes = source.sourceBytes;
    mesh.instanceCount = source.instanceCount;
    return layer;
}

// Puts a source into a mesh record (the same fields as the layer's record).
void applySource(ProjectMeshLayer & mesh, const MeshSourceState & source)
{
    mesh.scene = source.scene;
    mesh.sourcePath = source.sourcePath;
    mesh.problem = source.problem;
    mesh.warnings = source.warnings;
    mesh.sourceBytes = source.sourceBytes;
    mesh.instanceCount = source.instanceCount;
}

// Throws std::invalid_argument for a placement the project cannot hold: a non-finite value,
// a scale that is not positive, or a rotation that is not unit length.
void requirePlacement(const MeshLayerPlacement & placement)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!std::isfinite(placement.translation[axis]) || !std::isfinite(placement.scale[axis])
            || !(placement.scale[axis] > 0.0f))
        {
            throw std::invalid_argument("Studio: a mesh placement needs finite translation and positive scales");
        }
    }
    const glm::quat & q = placement.rotation;
    const float length = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (!std::isfinite(length) || std::fabs(length - 1.0f) > 1e-5f)
    {
        throw std::invalid_argument("Studio: a mesh placement needs a unit rotation");
    }
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// True when every element of the matrix is finite.
bool allFinite(const glm::mat4 & m)
{
    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row)
        {
            if (!std::isfinite(m[column][row]))
            {
                return false;
            }
        }
    }
    return true;
}
#endif

} // namespace

std::string nextLayerId(const Project & project)
{
    // Only plain decimal ids count: "-1" or "7abc" would otherwise parse as
    // numbers. A non-numeric id cannot collide with the numeric ids handed out.
    std::set<uint64_t> used;
    for (const ProjectLayer & layer : project.layers)
    {
        const bool digitsOnly = !layer.id.empty()
                                && std::all_of(layer.id.begin(), layer.id.end(),
                                               [](unsigned char c) { return std::isdigit(c) != 0; });
        if (!digitsOnly)
        {
            continue;
        }
        try
        {
            used.insert(std::stoull(layer.id));
        }
        catch (const std::out_of_range &)
        {
            // Too large for 64 bits: no id we hand out can equal it.
        }
    }
    if (used.empty())
    {
        return "0";
    }
    if (*used.rbegin() < std::numeric_limits<uint64_t>::max())
    {
        return std::to_string(*used.rbegin() + 1);
    }
    // The largest id is at the top of the range, so "one more" overflows. Take
    // the smallest id not in use instead.
    uint64_t candidate = 0;
    for (const uint64_t id : used)
    {
        if (id == candidate)
        {
            ++candidate;
        }
        else if (id > candidate)
        {
            break;
        }
    }
    return std::to_string(candidate);
}

void addLayerFromFile(StudioState & state, Device & device, const std::string & path)
{
    // Everything that can fail is done before the project changes: the probe, the mesh read
    // and the splat load. Then the layers are appended and recorded.
    const SceneContents contents = probeSceneContents(path);
    const std::string stem = utf8(utf8Path(path).stem());
    const int selectedBefore = state.selectedLayer;

    if (contents.meshes && !contents.splats)
    {
        // A mesh-only file: one mesh layer that references the file.
        const std::string problem = meshProblem(device);
        if (!problem.empty())
        {
            throw std::runtime_error(problem);
        }
        ProjectLayer layer = makeMeshLayer(nextLayerId(state.project), stem, readSource(path));
        const int index = appendLayer(state, std::move(layer));
        state.selectedLayer = index;
        state.dirty = true;
        state.meshesDirty = true;
        if (!state.edit.replaying)
        {
            recordAdd(state, index, selectedBefore, index);
        }
        Logger::info("Studio: added mesh layer " + state.project.layers.back().id + " from " + path + " ("
                     + std::to_string(state.project.layers.back().mesh->instanceCount) + " instances)");
        return;
    }

    // Splats (and, for a mixed glTF, the triangles when the device can render them).
    std::optional<MeshSourceState> meshSource;
    if (contents.meshes)
    {
        const std::string problem = meshProblem(device);
        if (problem.empty())
        {
            meshSource = readSource(path);
        }
        else
        {
            Logger::warning("Studio: " + utf8(utf8Path(path).filename()) + " has meshes; they are not added: "
                            + problem);
        }
    }
    std::shared_ptr<GaussianCloud> cloud = sabercat::loadScene(device, path);

    ProjectLayer splat;
    splat.cloud = std::move(cloud);
    splat.id = nextLayerId(state.project);
    splat.name = stem;
    const int first = appendLayer(state, std::move(splat));
    state.selectedLayer = first;
    state.dirty = true;
    state.sceneDirty = true;

    if (!meshSource)
    {
        if (!state.edit.replaying)
        {
            recordAdd(state, first, selectedBefore, first);
        }
        Logger::info("Studio: added layer " + state.project.layers.back().id + " from " + path);
        return;
    }

    // A mixed glTF: the mesh layer follows the splat layer, and the two are one undo step.
    ProjectLayer meshes = makeMeshLayer(nextLayerId(state.project), stem + " (meshes)", std::move(*meshSource));
    const int second = appendLayer(state, std::move(meshes));
    state.meshesDirty = true;
    if (!state.edit.replaying)
    {
        std::vector<std::unique_ptr<EditCommand>> children;
        children.push_back(std::make_unique<AddLayerCommand>(state, state.project.layers[static_cast<size_t>(first)],
                                                             first, selectedBefore, first));
        children.push_back(std::make_unique<AddLayerCommand>(state, state.project.layers[static_cast<size_t>(second)],
                                                             second, first, first));
        state.edit.history.push(std::make_unique<CompoundCommand>("Add " + stem + " (splats and meshes)",
                                                                  std::move(children)));
    }
    Logger::info("Studio: added layers " + state.project.layers[static_cast<size_t>(first)].id + " (splats) and "
                 + state.project.layers[static_cast<size_t>(second)].id + " (meshes) from " + path);
}

bool removeSelectedLayer(StudioState & state)
{
    if (state.selectedLayer < 0 || state.selectedLayer >= static_cast<int>(state.project.layers.size()))
    {
        return false;
    }
    if (state.project.layers[state.selectedLayer].locked)
    {
        return false;
    }
    const int index = state.selectedLayer;
    const std::string removedId = state.project.layers[index].id;
    const bool removedIsMesh = state.project.layers[index].isMesh();
    // A preview on this layer is restored before the layer leaves. Its data (the GPU copy)
    // goes with the layer, and the removal's undo brings the layer back: it must hold the
    // committed values, not the previewed ones.
    if (state.edit.preview.active && state.edit.preview.layerId == removedId)
    {
        cancelTransformPreview(state);
    }
    // The edit state (the selection mask) moves into the command, so undo gets it back.
    LayerEditNode node = state.edit.layers.extract(removedId);
    ProjectLayer removed = std::move(state.project.layers[index]);
    state.project.layers.erase(state.project.layers.begin() + index);
    const int remaining = static_cast<int>(state.project.layers.size());
    state.selectedLayer = std::min(index, remaining - 1);
    state.selectedInstance = -1;
    state.dirty = true;
    if (removedIsMesh)
    {
        state.meshesDirty = true;
    }
    else
    {
        state.sceneDirty = true;
    }
    if (!state.edit.replaying)
    {
        state.edit.history.push(std::make_unique<RemoveLayerCommand>(state, std::move(removed), std::move(node),
                                                                      index, index, state.selectedLayer));
    }
    return true;
}

bool moveSelectedLayer(StudioState & state, int delta)
{
    const int count = static_cast<int>(state.project.layers.size());
    const int from = state.selectedLayer;
    const int to = from + delta;
    if (delta != -1 && delta != 1)
    {
        return false;
    }
    if (from < 0 || from >= count || to < 0 || to >= count)
    {
        return false;
    }
    // A swap moves both layers, so a locked layer on either side blocks it.
    if (state.project.layers[from].locked || state.project.layers[to].locked)
    {
        return false;
    }
    const std::string movedId = state.project.layers[from].id;
    const bool movedIsMesh = state.project.layers[from].isMesh();
    std::swap(state.project.layers[from], state.project.layers[to]);
    state.selectedLayer = to;
    state.selectedInstance = -1;
    state.dirty = true;
    // The moved layer's kind decides the flags: a mesh moves the mesh draw order, a splat the
    // splat merge order (the swap partner's order is unchanged by one adjacent swap).
    if (movedIsMesh)
    {
        state.meshesDirty = true;
    }
    else
    {
        state.sceneDirty = true;
    }
    // Edit state is keyed by id, so the swap leaves it as it is.
    if (!state.edit.replaying)
    {
        state.edit.history.push(std::make_unique<MoveLayerCommand>(state, movedId, from, to, from, to));
    }
    return true;
}

namespace
{

// The layer at `index`, or nullptr when the index is out of range.
ProjectLayer * layerAt(StudioState & state, int index)
{
    if (index < 0 || index >= static_cast<int>(state.project.layers.size()))
    {
        return nullptr;
    }
    return &state.project.layers[index];
}

} // namespace

ProjectLayer * findLayerById(StudioState & state, const std::string & id)
{
    for (ProjectLayer & layer : state.project.layers)
    {
        if (layer.id == id)
        {
            return &layer;
        }
    }
    return nullptr;
}

const ProjectLayer * findLayerById(const StudioState & state, const std::string & id)
{
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.id == id)
        {
            return &layer;
        }
    }
    return nullptr;
}

bool setLayerVisible(StudioState & state, int index, bool visible)
{
    ProjectLayer * layer = layerAt(state, index);
    if (layer == nullptr)
    {
        return false;
    }
    if (layer->visible != visible)
    {
        const bool before = layer->visible;
        layer->visible = visible;
        state.dirty = true;
        // A mesh layer's visibility is an instance visibility (the placement sync), not a splat merge.
        if (layer->isMesh())
        {
            state.meshPlacementDirty = true;
        }
        else
        {
            state.sceneDirty = true;
        }
        if (!state.edit.replaying)
        {
            state.edit.history.push(std::make_unique<LayerVisibilityCommand>(state, layer->id, before, visible));
        }
    }
    return true;
}

bool setLayerLocked(StudioState & state, int index, bool locked)
{
    ProjectLayer * layer = layerAt(state, index);
    if (layer == nullptr)
    {
        return false;
    }
    if (layer->locked != locked)
    {
        layer->locked = locked;
        state.dirty = true;
    }
    return true;
}

bool renameLayer(StudioState & state, int index, const std::string & name)
{
    ProjectLayer * layer = layerAt(state, index);
    if (layer == nullptr || layer->locked)
    {
        return false;
    }
    // Only a change is an edit: the rename popup applies its text whether or not it changed.
    if (layer->name != name)
    {
        const std::string before = layer->name;
        layer->name = name;
        state.dirty = true;
        if (!state.edit.replaying)
        {
            state.edit.history.push(std::make_unique<RenameLayerCommand>(state, layer->id, before, name));
        }
    }
    return true;
}

bool setLayerTransform(StudioState & state, int index, const LayerTransform & transform)
{
    // Not recorded: the Inspector calls this every frame of a drag. commitLayerTransformEdit()
    // records the finished drag.
    ProjectLayer * layer = layerAt(state, index);
    // A mesh layer's placement is edited with setMeshPlacement; its transform field is unused.
    if (layer == nullptr || layer->locked || layer->isMesh())
    {
        return false;
    }
    layer->transform = transform;
    state.dirty = true;
    state.sceneDirty = true;
    return true;
}

bool commitLayerTransformEdit(StudioState & state, int index, const LayerTransform & before)
{
    const ProjectLayer * layer = layerAt(state, index);
    if (layer == nullptr || layer->isMesh() || state.edit.replaying || sameTransform(layer->transform, before))
    {
        return false;
    }
    state.edit.history.push(std::make_unique<LayerTransformCommand>(state, layer->id, before, layer->transform));
    return true;
}

std::vector<std::pair<const GaussianCloud *, LayerTransform>> visibleLayers(const StudioState & state)
{
    std::vector<std::pair<const GaussianCloud *, LayerTransform>> visible;
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.visible && layer.cloud)
        {
            visible.emplace_back(layer.cloud.get(), layer.transform);
        }
    }
    return visible;
}

void rebuildScene(StudioState & state, Renderer & renderer)
{
    // Cleared first: a failing rebuild is reported once, not retried each frame.
    state.sceneDirty = false;
    const auto start = std::chrono::steady_clock::now();

    // The GPU merge reads each visible layer's GPU copy, so every visible layer is
    // made GPU resident first.
    for (ProjectLayer & layer : state.project.layers)
    {
        if (layer.visible && layer.cloud)
        {
            ensureLayerGpu(state, renderer, layer);
        }
    }

    const auto visible = visibleLayers(state);
    if (visible.empty())
    {
        // Nothing visible: an empty viewport. Also a no-op before any scene.
        renderer.clearScene();
        state.edit.boundsExact = false;
    }
    else
    {
        bool merged = false;
        if (!state.edit.gpuMergeFailed)
        {
            try
            {
                renderer.mergeLayersOnGpu(visible);
                merged = true;
            }
            catch (const std::exception & e)
            {
                // Once per session: gpuMergeFailed keeps later rebuilds on the host path.
                state.edit.gpuMergeFailed = true;
                Logger::warning(std::string("Studio: GPU layer merge failed (") + e.what()
                                + "); using the host merge");
            }
        }
        if (merged)
        {
            renderer.setSceneBounds(currentSceneBounds(state));
        }
        else
        {
            // The host merge reads the host vectors, so stale layers are synced first.
            syncAllToHost(state);
            const std::shared_ptr<GaussianCloud> host = mergeLayers(renderer.sabercatDevice(), visible);
            renderer.setGaussians(hostInputFor(*host));
            // The host path keeps the bounds setGaussians computed.
            state.edit.boundsExact = false;
        }
    }

    const auto end = std::chrono::steady_clock::now();
    state.lastRebuildMs = std::chrono::duration<double, std::milli>(end - start).count();
    // A scene rebuild disables the renderer's highlight, so it is set again here.
    refreshHighlight(state, renderer);
}

void newProject(StudioState & state)
{
    // Drops the masks and the history; the layers they belong to are replaced below.
    state.edit.reset();
    state.project = Project{};
    state.projectPath.clear();
    state.selectedLayer = -1;
    state.dirty = false;
    state.sceneDirty = true;
    state.meshesDirty = true; // the renderer's meshes belong to the old project
    state.selectedInstance = -1;
    state.camera = app::OrbitCamera{};
    state.shDegree = 3;
    state.debugViewIndex = 0;
    state.relight = app::RelightPanelState(false);
}

void openProject(StudioState & state, Renderer & renderer, const std::string & path)
{
    Project loaded = ProjectIO::load(renderer.sabercatDevice(), path);
    // The old layers are replaced: a preview on one of them is restored first, then
    // every edit of the old project (its masks and history) is dropped.
    cancelTransformPreview(state, renderer);
    state.edit.reset();
    state.project = std::move(loaded);
    state.projectPath = path;
    state.selectedLayer = state.project.layers.empty() ? -1 : 0;
    state.dirty = false;
    state.sceneDirty = true;
    state.meshesDirty = true;
    state.meshPlacementDirty = false;
    state.selectedInstance = -1;
    applyAppStateJson(state, state.project.appStateJson);
    resetRelightForNewScene(state);
    Logger::info("Studio: opened " + path + " (" + std::to_string(state.project.layers.size())
                 + " layers)");
}

void saveProject(StudioState & state, const std::string & path)
{
    // First: a file never holds previewed values. The preview is restored before the sync.
    cancelTransformPreview(state);
    syncAllToHost(state);
    state.project.appStateJson = buildAppStateJson(state);
    ProjectIO::save(state.project, path);
    state.projectPath = path;
    state.dirty = false;
    Logger::info("Studio: saved " + path);
}

void exportPly(StudioState & state, Device & device, const std::string & path)
{
    // First: an export never holds previewed values (see saveProject).
    cancelTransformPreview(state);
    const auto visible = visibleLayers(state);
    if (visible.empty())
    {
        throw std::runtime_error("No visible splat layers to export");
    }
    noteMeshesNotExported(state);
    // The layers' pointers and transforms stay valid across the sync.
    syncAllToHost(state);
    const std::shared_ptr<GaussianCloud> merged = mergeLayers(device, visible);
    PLYWriter::write(*merged, path);
    Logger::info("Studio: exported PLY " + path);
}

void exportSpz(StudioState & state, Device & device, const std::string & path)
{
    // First: an export never holds previewed values (see saveProject).
    cancelTransformPreview(state);
    const auto visible = visibleLayers(state);
    if (visible.empty())
    {
        throw std::runtime_error("No visible splat layers to export");
    }
    noteMeshesNotExported(state);
    syncAllToHost(state);
    const std::shared_ptr<GaussianCloud> merged = mergeLayers(device, visible);
    SPZWriter::write(*merged, path);
    Logger::info("Studio: exported SPZ " + path);
}

void exportGlb(StudioState & state, const std::string & path)
{
    // First: an export never holds previewed values (see saveProject).
    cancelTransformPreview(state);
    std::vector<GLTFExportLayer> layers;
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.visible && layer.cloud)
        {
            layers.push_back(GLTFExportLayer{layer.cloud.get(), layer.transform, layer.name});
        }
    }
    if (layers.empty())
    {
        throw std::runtime_error("No visible splat layers to export");
    }
    noteMeshesNotExported(state);
    syncAllToHost(state);
    GLTFWriter::writeGLB(layers, path);
    Logger::info("Studio: exported GLB " + path);
}

std::string buildAppStateJson(const StudioState & state)
{
    const app::OrbitCamera & cam = state.camera;
    const app::RelightPanelState & rl = state.relight;

    json camera;
    camera["pivot"] = json::array({cam.pivot.x, cam.pivot.y, cam.pivot.z});
    camera["distance"] = cam.distance;
    camera["orientation"] = json::array(
        {cam.orientation.w, cam.orientation.x, cam.orientation.y, cam.orientation.z});

    json relight;
    relight["enabled"] = rl.enabled;
    relight["output"] = rl.output;
    relight["exposure"] = rl.exposure;
    relight["environmentPreset"] = rl.environmentPreset;
    relight["environmentIntensity"] = rl.environmentIntensity;
    relight["shadowMode"] = rl.shadowMode;
    relight["shadowMapResolution"] = rl.shadowMapResolution;
    relight["raySamples"] = rl.raySamples;
    relight["rtQuality"] = rl.rtQuality;
    relight["progressiveShadows"] = rl.progressiveShadows;

    json root;
    root["version"] = app::kAppStateVersion;
    root["camera"] = camera;
    root["shDegree"] = state.shDegree;
    root["debugView"] = state.debugViewIndex;
    root["relight"] = relight;
    return root.dump();
}

void applyAppStateJson(StudioState & state, const std::string & text)
{
    // Parsing is shared with the Viewer (apps/common/app_state); this applies the result.
    const app::AppStateResult result = app::parseAppState(text, "Studio");
    state.camera = result.camera;
    state.shDegree = result.shDegree;
    state.debugViewIndex = result.debugViewIndex;

    const app::AppRelightSettings & rl = result.relight;
    state.relight.enabled = rl.enabled;
    state.relight.output = rl.output;
    state.relight.exposure = rl.exposure;
    state.relight.environmentPreset = rl.environmentPreset;
    state.relight.environmentIntensity = rl.environmentIntensity;
    state.relight.shadowMode = rl.shadowMode;
    state.relight.shadowMapResolution = rl.shadowMapResolution;
    state.relight.raySamples = rl.raySamples;
    state.relight.rtQuality = rl.rtQuality;
    state.relight.progressiveShadows = rl.progressiveShadows;
}

void resetRelightForNewScene(StudioState & state)
{
    state.relight.lights.clear();
    state.relight.placed = false;
    state.relight.bakedGeneration = UINT64_MAX;
    state.relight.bakeStatus.clear();
}

// --- Mesh layers -------------------------------------------------------------

namespace
{

// Points the mesh layer at the file `path`. The file is read first, so a file that cannot be
// read throws with nothing changed. The old source is kept in the step, so undo restores it
// without reading the file again. `reload` picks the label only.
void replaceMeshSource(StudioState & state, ProjectLayer & layer, const std::string & path, bool reload)
{
    const MeshSourceState after = readSource(path);
    MeshSourceState before = sourceOf(*layer.mesh);
    applySource(*layer.mesh, after);
    state.dirty = true;
    state.meshesDirty = true;
    if (!state.edit.replaying)
    {
        state.edit.history.push(std::make_unique<RelinkMeshLayerCommand>(
            state, layer.id, (reload ? "Reload " : "Relink ") + layer.name, std::move(before), after));
    }
    Logger::info(std::string("Studio: ") + (reload ? "reloaded" : "relinked") + " mesh layer " + layer.id + " from "
                 + layer.mesh->sourcePath);
}

} // namespace

bool setMeshPlacement(StudioState & state, const std::string & id, const MeshLayerPlacement & placement)
{
    ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || layer->locked)
    {
        return false;
    }
    requirePlacement(placement);
    // Not recorded: the Inspector and the gizmo call this on every frame of a drag.
    layer->mesh->placement = placement;
    state.dirty = true;
    state.meshPlacementDirty = true;
    return true;
}

bool commitMeshPlacementEdit(StudioState & state, const std::string & id, const MeshLayerPlacement & before)
{
    const ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || state.edit.replaying
        || sameMeshPlacement(layer->mesh->placement, before))
    {
        return false;
    }
    state.edit.history.push(std::make_unique<MeshPlacementCommand>(state, id, before, layer->mesh->placement));
    return true;
}

bool relinkMeshLayer(StudioState & state, const std::string & id, const std::string & path)
{
    ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || layer->locked)
    {
        return false;
    }
    replaceMeshSource(state, *layer, path, false);
    return true;
}

bool reloadMeshLayer(StudioState & state, const std::string & id)
{
    ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || layer->locked)
    {
        return false;
    }
    replaceMeshSource(state, *layer, layer->mesh->sourcePath, true);
    return true;
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
bool setMeshInstanceOverride(StudioState & state, const std::string & id, uint32_t instance,
                             const std::optional<MeshInstanceOverride> & override)
{
    ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || layer->locked)
    {
        return false;
    }
    ProjectMeshLayer & mesh = *layer->mesh;
    if (mesh.scene && instance >= mesh.scene->instances.size())
    {
        throw std::out_of_range("Studio: mesh layer " + id + " has no instance " + std::to_string(instance));
    }
    if (override && !allFinite(override->objectToLayer))
    {
        throw std::invalid_argument("Studio: an instance transform must be finite");
    }
    // Not recorded: the gizmo and the fields call this on every frame of a drag.
    setMeshOverrideOf(mesh.overrides, instance, override);
    state.dirty = true;
    state.meshPlacementDirty = true;
    return true;
}

bool commitMeshInstanceEdit(StudioState & state, const std::string & id, uint32_t instance,
                            const std::optional<MeshInstanceOverride> & before)
{
    const ProjectLayer * layer = findLayerById(state, id);
    if (layer == nullptr || !layer->isMesh() || state.edit.replaying)
    {
        return false;
    }
    const std::optional<MeshInstanceOverride> after = meshOverrideOf(layer->mesh->overrides, instance);
    if (sameMeshOverride(after, before))
    {
        return false;
    }
    state.edit.history.push(std::make_unique<MeshInstanceCommand>(state, id, instance, before, after));
    return true;
}
#endif

SceneBounds currentUnionBounds(StudioState & state, const Renderer & renderer)
{
    // The splat part is currentSceneBounds (world space); the mesh part is the renderer's
    // meshBounds (cached by its mesh generation, world space).
    return app::unionBounds(currentSceneBounds(state), renderer.meshBounds());
}

} // namespace sabercat::studio
