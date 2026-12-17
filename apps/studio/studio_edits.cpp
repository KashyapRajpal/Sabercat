// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "studio_edits.h"

#include "studio_edit.h"
#include "studio_state.h"

#include "sabercat/gaussian_cloud.h"
#include "sabercat/renderer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sabercat::studio
{

namespace
{

// What every undo or redo of a Gaussian edit leaves behind: the layer's GPU copy is
// ahead of its host vectors, the project and the scene are dirty, and the cached
// selection count matches the mask again.
void markEditedOnGpu(StudioState & state, Renderer & renderer, ProjectLayer & layer, LayerEditState & es)
{
    es.hostStale = true;
    es.selectedCount = renderer.editPass().countSelected(*es.mask, static_cast<uint32_t>(layer.cloud->count()));
    state.dirty = true;
    state.sceneDirty = true;
}

} // namespace

// --- LayerEditCommand -------------------------------------------------------

LayerEditCommand::LayerEditCommand(StudioState & stateRef, Renderer & rendererRef, std::string id)
    : state(&stateRef), renderer(&rendererRef), layerId(std::move(id))
{
}

ProjectLayer & LayerEditCommand::layer() const
{
    for (ProjectLayer & candidate : state->project.layers)
    {
        if (candidate.id == layerId)
        {
            if (!candidate.cloud)
            {
                throw std::runtime_error("Studio: the edit's layer " + layerId + " has no Gaussians");
            }
            return candidate;
        }
    }
    throw std::runtime_error("Studio: cannot undo or redo an edit of layer " + layerId
                             + ": the layer is no longer in the project");
}

// --- SelectionCommand -------------------------------------------------------

SelectionCommand::SelectionCommand(StudioState & stateRef, Renderer & rendererRef, std::string id,
                                   std::vector<uint32_t> before, std::vector<uint32_t> after)
    : LayerEditCommand(stateRef, rendererRef, std::move(id)), m_before(std::move(before)), m_after(std::move(after))
{
}

void SelectionCommand::undo()
{
    restore(m_before);
}

void SelectionCommand::redo()
{
    restore(m_after);
}

std::string SelectionCommand::label() const
{
    return "Select";
}

std::size_t SelectionCommand::bytes() const
{
    return (m_before.size() + m_after.size()) * sizeof(uint32_t);
}

void SelectionCommand::restore(const std::vector<uint32_t> & words)
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    es.mask->upload(words);
    es.selectedCount = renderer->editPass().countSelected(*es.mask, static_cast<uint32_t>(target.cloud->count()));
    // Selections are not saved in the project, so they do not mark it dirty.
    refreshHighlight(*state, *renderer);
}

// --- TransformCommand -------------------------------------------------------

TransformCommand::TransformCommand(StudioState & stateRef, Renderer & rendererRef, std::string id,
                                   std::vector<uint32_t> maskWords, SparseSnapshot snapshot,
                                   const LayerTransform & layerSpace)
    : LayerEditCommand(stateRef, rendererRef, std::move(id)),
      m_maskWords(std::move(maskWords)),
      m_snapshot(std::move(snapshot)),
      m_layerSpace(layerSpace)
{
}

void TransformCommand::undo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    es.mask->upload(m_maskWords);
    renderer->editPass().scatterSnapshot(*target.cloud, m_snapshot);
    // Conservative: never shrink while stale.
    es.localBounds = widenedBounds(es.localBounds, m_layerSpace);
    markEditedOnGpu(*state, *renderer, target, es);
}

void TransformCommand::redo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    es.mask->upload(m_maskWords);
    renderer->editPass().transformSelected(*target.cloud, *es.mask, m_layerSpace);
    es.localBounds = widenedBounds(es.localBounds, m_layerSpace);
    markEditedOnGpu(*state, *renderer, target, es);
}

std::string TransformCommand::label() const
{
    return "Transform";
}

std::size_t TransformCommand::bytes() const
{
    return m_snapshot.bytes() + m_maskWords.size() * sizeof(uint32_t);
}

// --- DeleteCommand ----------------------------------------------------------

DeleteCommand::DeleteCommand(StudioState & stateRef, Renderer & rendererRef, std::string id, DeleteRecord record)
    : LayerEditCommand(stateRef, rendererRef, std::move(id)), m_record(std::move(record))
{
}

void DeleteCommand::undo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    renderer->editPass().undoDelete(*target.cloud, *es.mask, m_record);
    markEditedOnGpu(*state, *renderer, target, es);
}

void DeleteCommand::redo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    es.mask->upload(m_record.selectionWords);
    // The same deletion again; its record replaces this one, so the next undo matches the GPU.
    m_record = renderer->editPass().deleteSelected(*target.cloud, *es.mask);
    markEditedOnGpu(*state, *renderer, target, es);
}

std::string DeleteCommand::label() const
{
    return "Delete " + std::to_string(m_record.deleted.count());
}

std::size_t DeleteCommand::bytes() const
{
    return m_record.deleted.bytes() + m_record.selectionWords.size() * sizeof(uint32_t);
}

// --- DuplicateCommand -------------------------------------------------------

DuplicateCommand::DuplicateCommand(StudioState & stateRef, Renderer & rendererRef, std::string id,
                                   DuplicateRecord record)
    : LayerEditCommand(stateRef, rendererRef, std::move(id)), m_record(std::move(record))
{
}

void DuplicateCommand::undo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    renderer->editPass().undoDuplicate(*target.cloud, *es.mask, m_record);
    markEditedOnGpu(*state, *renderer, target, es);
}

void DuplicateCommand::redo()
{
    ProjectLayer & target = layer();
    ensureLayerGpu(*state, *renderer, target);
    LayerEditState & es = editStateOf(*state, target);
    es.mask->upload(m_record.selectionWords);
    // The same duplication again; the new record replaces this one.
    m_record = renderer->editPass().duplicateSelected(*target.cloud, *es.mask);
    markEditedOnGpu(*state, *renderer, target, es);
}

std::string DuplicateCommand::label() const
{
    return "Duplicate " + std::to_string(m_record.added);
}

std::size_t DuplicateCommand::bytes() const
{
    return m_record.selectionWords.size() * sizeof(uint32_t);
}

// --- Layer list and layer properties ----------------------------------------

namespace
{

// The host footprint of a layer's cloud: what a layer-list command holds while its layer
// is out of the project. 0 for a layer without a cloud. The core streams take 308 bytes
// per Gaussian at SH degree 3; each relight stream adds its bytes per Gaussian only when
// its host vector is non-empty (normals 16, base color and roughness 16, metallic 4,
// visibility 64).
std::size_t cloudBytes(const ProjectLayer & layer)
{
    if (!layer.cloud)
        return 0;
    const GaussianCloud & cloud = *layer.cloud;
    std::size_t perGaussian = 308;
    if (!cloud.normals().empty())
        perGaussian += 16;
    if (!cloud.baseColorRoughness().empty())
        perGaussian += 16;
    if (!cloud.metallic().empty())
        perGaussian += 4;
    if (!cloud.visibility().empty())
        perGaussian += 64;
    return cloud.count() * perGaussian;
}

// The host footprint of a layer's content, as the budget counts it: a cloud's (cloudBytes),
// or a mesh layer's scene (vertices, indices and texture pixels). 0 when the layer has neither.
std::size_t layerBytes(const ProjectLayer & layer)
{
    if (layer.cloud)
        return cloudBytes(layer);
    if (layer.mesh)
        return meshSceneBytes(layer.mesh->scene.get());
    return 0;
}

// True when the layer `id` is a mesh layer. False when the project has no such layer.
bool isMeshLayer(const StudioState & state, const std::string & id)
{
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.id == id)
        {
            return layer.isMesh();
        }
    }
    return false;
}

// The error for a layer-list or layer-property command whose layer is not in the project.
std::runtime_error missingLayer(const std::string & id)
{
    return std::runtime_error("Studio: cannot undo or redo a layer change: layer " + id
                              + " is not in the project");
}

// The index of the layer `id` in the project, or -1.
int indexOfLayer(const StudioState & state, const std::string & id)
{
    const std::vector<ProjectLayer> & layers = state.project.layers;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        if (layers[i].id == id)
        {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// The name of the layer `id`, for a label. Throws if the project has no such layer.
std::string nameOfLayer(const StudioState & state, const std::string & id)
{
    const int index = indexOfLayer(state, id);
    if (index < 0)
    {
        throw missingLayer(id);
    }
    return state.project.layers[static_cast<size_t>(index)].name;
}

// Takes the layer `id` out of the project and its edit state out of the edit map (into
// `node`, empty when it had none). The layer must be at `index`, the position the command
// recorded. Throws, changing nothing, when it is not there.
ProjectLayer takeLayer(StudioState & state, const std::string & id, int index, LayerEditNode & node)
{
    const int found = indexOfLayer(state, id);
    if (found < 0)
    {
        throw missingLayer(id);
    }
    if (found != index)
    {
        throw std::runtime_error("Studio: cannot undo or redo a layer change: layer " + id + " is at index "
                                 + std::to_string(found) + ", not " + std::to_string(index));
    }
    std::vector<ProjectLayer> & layers = state.project.layers;
    ProjectLayer taken = std::move(layers[static_cast<size_t>(index)]);
    layers.erase(layers.begin() + index);
    node = state.edit.layers.extract(id);
    return taken;
}

// Puts `layer` back at `index`, with its edit state `node` (moved in when it is not empty).
// Every check runs before anything changes: it throws when the id is already in the project,
// the index is outside the list, or the edit map already has the id.
void restoreLayer(StudioState & state, const ProjectLayer & layer, int index, LayerEditNode & node)
{
    std::vector<ProjectLayer> & layers = state.project.layers;
    if (indexOfLayer(state, layer.id) >= 0)
    {
        throw std::runtime_error("Studio: cannot undo or redo a layer change: layer " + layer.id
                                 + " is already in the project");
    }
    if (index < 0 || static_cast<size_t>(index) > layers.size())
    {
        throw std::runtime_error("Studio: cannot undo or redo a layer change: index " + std::to_string(index)
                                 + " is outside the layer list");
    }
    if (!node.empty() && state.edit.layers.count(node.key()) != 0)
    {
        throw std::runtime_error("Studio: cannot undo or redo a layer change: layer " + layer.id
                                 + " already has an edit state");
    }
    layers.insert(layers.begin() + index, layer);
    if (!node.empty())
    {
        state.edit.layers.insert(std::move(node));
    }
}

} // namespace

// --- LayerOpCommand ---------------------------------------------------------

LayerOpCommand::LayerOpCommand(StudioState & stateRef, std::string id, std::string text, std::size_t byteCount,
                               bool mesh)
    : state(&stateRef), layerId(std::move(id)), m_label(std::move(text)), m_bytes(byteCount), m_mesh(mesh)
{
}

std::string LayerOpCommand::label() const
{
    return m_label;
}

std::size_t LayerOpCommand::bytes() const
{
    return m_bytes;
}

ProjectLayer & LayerOpCommand::layer()
{
    const int index = indexOfLayer(*state, layerId);
    if (index < 0)
    {
        throw missingLayer(layerId);
    }
    return state->project.layers[static_cast<size_t>(index)];
}

void LayerOpCommand::markChanged(LayerChange kind)
{
    state->dirty = true;
    if (!m_mesh)
    {
        // A splat layer: every change is a splat merge, as before the mesh layers.
        state->sceneDirty = true;
        return;
    }
    if (kind == LayerChange::Structure)
    {
        state->meshesDirty = true;
    }
    else if (kind == LayerChange::Placement)
    {
        state->meshPlacementDirty = true;
    }
}

void LayerOpCommand::setSelection(int index)
{
    const int count = static_cast<int>(state->project.layers.size());
    state->selectedLayer = std::clamp(index, -1, count - 1);
    state->selectedInstance = -1;
}

// --- AddLayerCommand --------------------------------------------------------

AddLayerCommand::AddLayerCommand(StudioState & stateRef, const ProjectLayer & added, int index,
                                 int selectedBefore, int selectedAfter)
    : LayerOpCommand(stateRef, added.id, "Add layer " + added.name, layerBytes(added), added.isMesh()),
      m_index(index),
      m_selectedBefore(selectedBefore),
      m_selectedAfter(selectedAfter)
{
    const std::vector<ProjectLayer> & layers = stateRef.project.layers;
    if (index < 0 || static_cast<size_t>(index) >= layers.size() || layers[static_cast<size_t>(index)].id != added.id)
    {
        throw std::invalid_argument("Studio: the added layer " + added.id + " is not at index "
                                    + std::to_string(index));
    }
}

void AddLayerCommand::undo()
{
    ReplayGuard replay(state->edit);
    m_held = takeLayer(*state, layerId, m_index, m_node);
    setSelection(m_selectedBefore);
    markChanged(LayerChange::Structure);
}

void AddLayerCommand::redo()
{
    ReplayGuard replay(state->edit);
    if (!m_held)
    {
        throw std::runtime_error("Studio: cannot redo the add of layer " + layerId + ": it is not undone");
    }
    restoreLayer(*state, *m_held, m_index, m_node);
    m_held.reset();
    setSelection(m_selectedAfter);
    markChanged(LayerChange::Structure);
}

// --- RemoveLayerCommand -----------------------------------------------------

RemoveLayerCommand::RemoveLayerCommand(StudioState & stateRef, ProjectLayer removed, LayerEditNode node,
                                       int index, int selectedBefore, int selectedAfter)
    : LayerOpCommand(stateRef, removed.id, "Remove layer " + removed.name, layerBytes(removed), removed.isMesh()),
      m_index(index),
      m_selectedBefore(selectedBefore),
      m_selectedAfter(selectedAfter),
      m_held(std::move(removed)),
      m_node(std::move(node))
{
}

void RemoveLayerCommand::undo()
{
    ReplayGuard replay(state->edit);
    if (!m_held)
    {
        throw std::runtime_error("Studio: cannot undo the removal of layer " + layerId + ": it is not removed");
    }
    restoreLayer(*state, *m_held, m_index, m_node);
    m_held.reset();
    setSelection(m_selectedBefore);
    markChanged(LayerChange::Structure);
}

void RemoveLayerCommand::redo()
{
    ReplayGuard replay(state->edit);
    m_held = takeLayer(*state, layerId, m_index, m_node);
    setSelection(m_selectedAfter);
    markChanged(LayerChange::Structure);
}

// --- MoveLayerCommand -------------------------------------------------------

MoveLayerCommand::MoveLayerCommand(StudioState & stateRef, std::string id, int fromIndex, int toIndex,
                                   int selectedBefore, int selectedAfter)
    : LayerOpCommand(stateRef, id, "Move layer " + nameOfLayer(stateRef, id), 0, isMeshLayer(stateRef, id)),
      m_fromIndex(fromIndex),
      m_toIndex(toIndex),
      m_selectedBefore(selectedBefore),
      m_selectedAfter(selectedAfter)
{
}

void MoveLayerCommand::undo()
{
    ReplayGuard replay(state->edit);
    moveTo(m_fromIndex);
    setSelection(m_selectedBefore);
    markChanged(LayerChange::Structure);
}

void MoveLayerCommand::redo()
{
    ReplayGuard replay(state->edit);
    moveTo(m_toIndex);
    setSelection(m_selectedAfter);
    markChanged(LayerChange::Structure);
}

void MoveLayerCommand::moveTo(int index)
{
    std::vector<ProjectLayer> & layers = state->project.layers;
    const int from = indexOfLayer(*state, layerId);
    if (from < 0)
    {
        throw missingLayer(layerId);
    }
    if (index < 0 || static_cast<size_t>(index) >= layers.size())
    {
        throw std::runtime_error("Studio: cannot move layer " + layerId + " to index " + std::to_string(index)
                                 + ": outside the layer list");
    }
    if (from == index)
    {
        return;
    }
    ProjectLayer moved = std::move(layers[static_cast<size_t>(from)]);
    layers.erase(layers.begin() + from);
    layers.insert(layers.begin() + index, std::move(moved));
}

// --- RenameLayerCommand -----------------------------------------------------

RenameLayerCommand::RenameLayerCommand(StudioState & stateRef, std::string id, std::string before,
                                       std::string after)
    : LayerOpCommand(stateRef, id, "Rename layer", before.size() + after.size(), false),
      m_before(std::move(before)),
      m_after(std::move(after))
{
}

void RenameLayerCommand::undo()
{
    ReplayGuard replay(state->edit);
    layer().name = m_before;
    markChanged(LayerChange::Metadata);
}

void RenameLayerCommand::redo()
{
    ReplayGuard replay(state->edit);
    layer().name = m_after;
    markChanged(LayerChange::Metadata);
}

// --- LayerVisibilityCommand -------------------------------------------------

LayerVisibilityCommand::LayerVisibilityCommand(StudioState & stateRef, std::string id, bool before, bool after)
    : LayerOpCommand(stateRef, id, (after ? "Show layer " : "Hide layer ") + nameOfLayer(stateRef, id), 0, isMeshLayer(stateRef, id)),
      m_before(before),
      m_after(after)
{
}

void LayerVisibilityCommand::undo()
{
    ReplayGuard replay(state->edit);
    layer().visible = m_before;
    markChanged(LayerChange::Placement);
}

void LayerVisibilityCommand::redo()
{
    ReplayGuard replay(state->edit);
    layer().visible = m_after;
    markChanged(LayerChange::Placement);
}

// --- LayerTransformCommand --------------------------------------------------

LayerTransformCommand::LayerTransformCommand(StudioState & stateRef, std::string id, const LayerTransform & before,
                                             const LayerTransform & after)
    : LayerOpCommand(stateRef, id, "Layer transform " + nameOfLayer(stateRef, id), 0, isMeshLayer(stateRef, id)),
      m_before(before),
      m_after(after)
{
}

void LayerTransformCommand::undo()
{
    ReplayGuard replay(state->edit);
    layer().transform = m_before;
    markChanged(LayerChange::Placement);
}

void LayerTransformCommand::redo()
{
    ReplayGuard replay(state->edit);
    layer().transform = m_after;
    markChanged(LayerChange::Placement);
}

// --- Mesh layers and grouped steps ------------------------------------------

namespace
{

// The mesh record of `layer`, which must be a mesh layer. Throws std::runtime_error otherwise.
ProjectMeshLayer & meshOf(ProjectLayer & layer)
{
    if (!layer.mesh)
    {
        throw std::runtime_error("Studio: layer " + layer.id + " is not a mesh layer");
    }
    return *layer.mesh;
}

// Puts a source state into a mesh record (the scene is shared, the path is absolute).
void applySource(ProjectMeshLayer & mesh, const MeshSourceState & source)
{
    mesh.scene = source.scene;
    mesh.sourcePath = source.sourcePath;
    mesh.problem = source.problem;
    mesh.warnings = source.warnings;
    mesh.sourceBytes = source.sourceBytes;
    mesh.instanceCount = source.instanceCount;
}

} // namespace

MeshSourceState sourceOf(const ProjectMeshLayer & mesh)
{
    MeshSourceState source;
    source.scene = mesh.scene;
    source.sourcePath = mesh.sourcePath;
    source.problem = mesh.problem;
    source.warnings = mesh.warnings;
    source.sourceBytes = mesh.sourceBytes;
    source.instanceCount = mesh.instanceCount;
    return source;
}

std::size_t meshSceneBytes(const MeshScene * scene)
{
    if (scene == nullptr)
    {
        return 0;
    }
    std::size_t bytes = scene->vertices.size() * sizeof(MeshVertex) + scene->indices.size() * sizeof(uint32_t);
    for (const MeshTexture & texture : scene->textures)
    {
        bytes += texture.rgba8.size();
    }
    return bytes;
}

bool sameMeshPlacement(const MeshLayerPlacement & a, const MeshLayerPlacement & b)
{
    // MeshLayerPlacement has no padding (a static_assert in project.h), so the bytes are the value.
    return std::memcmp(&a, &b, sizeof a) == 0;
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
bool sameMeshOverride(const std::optional<MeshInstanceOverride> & a, const std::optional<MeshInstanceOverride> & b)
{
    if (a.has_value() != b.has_value())
    {
        return false;
    }
    return !a.has_value() || std::memcmp(&*a, &*b, sizeof(MeshInstanceOverride)) == 0;
}

std::optional<MeshInstanceOverride> meshOverrideOf(const std::vector<MeshInstanceOverride> & overrides,
                                                   uint32_t instance)
{
    const auto it = std::lower_bound(overrides.begin(), overrides.end(), instance,
                                     [](const MeshInstanceOverride & o, uint32_t i) { return o.instance < i; });
    if (it != overrides.end() && it->instance == instance)
    {
        return *it;
    }
    return std::nullopt;
}

void setMeshOverrideOf(std::vector<MeshInstanceOverride> & overrides, uint32_t instance,
                       const std::optional<MeshInstanceOverride> & value)
{
    const auto it = std::lower_bound(overrides.begin(), overrides.end(), instance,
                                     [](const MeshInstanceOverride & o, uint32_t i) { return o.instance < i; });
    const bool present = it != overrides.end() && it->instance == instance;
    if (!value)
    {
        if (present)
        {
            overrides.erase(it);
        }
        return;
    }
    MeshInstanceOverride stored = *value;
    stored.instance = instance;
    if (present)
    {
        *it = stored;
    }
    else
    {
        overrides.insert(it, stored);
    }
}
#endif

// --- CompoundCommand --------------------------------------------------------

CompoundCommand::CompoundCommand(std::string text, std::vector<std::unique_ptr<EditCommand>> children)
    : m_label(std::move(text)), m_children(std::move(children)), m_bytes(0)
{
    for (const std::unique_ptr<EditCommand> & child : m_children)
    {
        if (!child)
        {
            throw std::invalid_argument("Studio: a grouped step has no command");
        }
        m_bytes += child->bytes();
    }
}

void CompoundCommand::undo()
{
    for (auto it = m_children.rbegin(); it != m_children.rend(); ++it)
    {
        (*it)->undo();
    }
}

void CompoundCommand::redo()
{
    for (const std::unique_ptr<EditCommand> & child : m_children)
    {
        child->redo();
    }
}

std::string CompoundCommand::label() const
{
    return m_label;
}

std::size_t CompoundCommand::bytes() const
{
    return m_bytes;
}

// --- MeshPlacementCommand ---------------------------------------------------

MeshPlacementCommand::MeshPlacementCommand(StudioState & stateRef, std::string id, const MeshLayerPlacement & before,
                                           const MeshLayerPlacement & after)
    : LayerOpCommand(stateRef, id, "Mesh placement " + nameOfLayer(stateRef, id), 0, true),
      m_before(before),
      m_after(after)
{
}

void MeshPlacementCommand::undo()
{
    ReplayGuard replay(state->edit);
    meshOf(layer()).placement = m_before;
    markChanged(LayerChange::Placement);
}

void MeshPlacementCommand::redo()
{
    ReplayGuard replay(state->edit);
    meshOf(layer()).placement = m_after;
    markChanged(LayerChange::Placement);
}

// --- RelinkMeshLayerCommand -------------------------------------------------

RelinkMeshLayerCommand::RelinkMeshLayerCommand(StudioState & stateRef, std::string id, std::string text,
                                               MeshSourceState before, MeshSourceState after)
    : LayerOpCommand(stateRef, id, std::move(text),
                     meshSceneBytes(before.scene.get()) + meshSceneBytes(after.scene.get()), true),
      m_before(std::move(before)),
      m_after(std::move(after))
{
}

void RelinkMeshLayerCommand::undo()
{
    ReplayGuard replay(state->edit);
    applySource(meshOf(layer()), m_before);
    markChanged(LayerChange::Structure);
}

void RelinkMeshLayerCommand::redo()
{
    ReplayGuard replay(state->edit);
    applySource(meshOf(layer()), m_after);
    markChanged(LayerChange::Structure);
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// --- MeshInstanceCommand ----------------------------------------------------

MeshInstanceCommand::MeshInstanceCommand(StudioState & stateRef, std::string id, uint32_t instance,
                                         std::optional<MeshInstanceOverride> before,
                                         std::optional<MeshInstanceOverride> after)
    : LayerOpCommand(stateRef, id, "Mesh instance " + nameOfLayer(stateRef, id) + " " + std::to_string(instance),
                     2 * sizeof(MeshInstanceOverride), true),
      m_instance(instance),
      m_before(before),
      m_after(after)
{
}

void MeshInstanceCommand::undo()
{
    ReplayGuard replay(state->edit);
    put(m_before);
    markChanged(LayerChange::Placement);
}

void MeshInstanceCommand::redo()
{
    ReplayGuard replay(state->edit);
    put(m_after);
    markChanged(LayerChange::Placement);
}

void MeshInstanceCommand::put(const std::optional<MeshInstanceOverride> & value)
{
    setMeshOverrideOf(meshOf(layer()).overrides, m_instance, value);
}
#endif

} // namespace sabercat::studio
