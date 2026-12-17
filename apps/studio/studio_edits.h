// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The Studio's undoable edits (studio_edit.h): one EditCommand per kind of change to a
// layer's Gaussians. Each command is pushed after its change has run. undo() and redo()
// put the layer back in the state it had, or applies it again, on the GPU.
//
// A command holds a pointer to the StudioState and to the Renderer (both stable for the
// session) and the id of its layer. It looks the layer up by id each time it runs: when
// the layer is gone it throws std::runtime_error.
//
// The layer-list and layer-property commands (LayerOpCommand and below) need no Renderer:
// they look their layer up by id in the project, set the layer's own fields, and never
// touch the GPU. Their undo() and redo() run under a ReplayGuard.
//
// Invariant (LIFO): the history undoes the newest command first. So a Gaussian edit of a
// layer never runs while the layer is out of the project: its RemoveLayerCommand is undone
// (the layer comes back with its edit state) before any earlier edit of that layer runs,
// and a later edit is undone before the removal. The edit state moves with the layer:
// AddLayerCommand and RemoveLayerCommand hold the layer's LayerEditState (its selection
// mask) while the layer is out, so the masks survive a round trip.
//
// Budget: a layer-list command's bytes() is the host memory of the cloud it holds (the
// layer is held only while it is out of the project). Eviction removes the oldest
// command, so when a layer-list command has been evicted, nothing older exists.
#pragma once

#include "edit_history.h"
#include "studio_edit.h"

#include "sabercat/edit_pass.h"
#include "sabercat/layer_transform.h"
#include "sabercat/project.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// The same default as studio_state.h (apps/studio/CMakeLists.txt sets the value).
#ifndef SABERCAT_STUDIO_INSTANCE_EDITING
#define SABERCAT_STUDIO_INSTANCE_EDITING 1
#endif

namespace sabercat
{
class Renderer;
} // namespace sabercat

namespace sabercat::studio
{

struct StudioState;

// The part every command shares: the state, the renderer, and the layer's id.
class LayerEditCommand : public EditCommand
{
  public:
    LayerEditCommand(StudioState & state, Renderer & renderer, std::string layerId);

  protected:
    // The command's layer. Throws std::runtime_error if the project no longer has it.
    ProjectLayer & layer() const;

    StudioState * state;
    Renderer * renderer;
    std::string layerId;
};

// A selection change: the mask words before and after the change (one bit per Gaussian).
// Undo uploads `before`, redo uploads `after`. Label "Select".
class SelectionCommand final : public LayerEditCommand
{
  public:
    SelectionCommand(StudioState & state, Renderer & renderer, std::string layerId,
                     std::vector<uint32_t> before, std::vector<uint32_t> after);

    void undo() override;
    void redo() override;
    std::string label() const override;
    std::size_t bytes() const override;

  private:
    // Puts the mask back to `words` and refreshes what depends on it.
    void restore(const std::vector<uint32_t> & words);

    std::vector<uint32_t> m_before;
    std::vector<uint32_t> m_after;
};

// A committed transform of the selection. The snapshot holds the Transform-scope values
// from before the transform; undo restores them, redo applies the layer-space transform
// again to the same selection. Label "Transform".
class TransformCommand final : public LayerEditCommand
{
  public:
    TransformCommand(StudioState & state, Renderer & renderer, std::string layerId,
                     std::vector<uint32_t> maskWords, SparseSnapshot snapshot,
                     const LayerTransform & layerSpace);

    void undo() override;
    void redo() override;
    std::string label() const override;
    std::size_t bytes() const override;

  private:
    std::vector<uint32_t> m_maskWords;
    SparseSnapshot m_snapshot;
    LayerTransform m_layerSpace;
};

// A deletion of the selected Gaussians, with the record that undoes it. Label "Delete N",
// N being the number of Gaussians removed.
class DeleteCommand final : public LayerEditCommand
{
  public:
    DeleteCommand(StudioState & state, Renderer & renderer, std::string layerId, DeleteRecord record);

    void undo() override;
    void redo() override;
    std::string label() const override;
    std::size_t bytes() const override;

  private:
    DeleteRecord m_record;
};

// A duplication of the selected Gaussians, with the record that undoes it. Label
// "Duplicate N", N being the number of Gaussians appended.
class DuplicateCommand final : public LayerEditCommand
{
  public:
    DuplicateCommand(StudioState & state, Renderer & renderer, std::string layerId,
                     DuplicateRecord record);

    void undo() override;
    void redo() override;
    std::string label() const override;
    std::size_t bytes() const override;

  private:
    DuplicateRecord m_record;
};

// --- Layer list and layer properties ----------------------------------------
//
// Commands for the project's layer list and for a layer's own fields. Each is pushed
// after its change has run, and each undo() and redo() sets the project and the scene
// dirty and keeps state->selectedLayer valid (clamped to the layer list). Each looks its
// layer up by id and throws std::runtime_error when it is missing.
//
// Not undoable, by design: the lock flag (setLayerLocked). A lock is a guard the user
// sets, not an edit, so undoing an edit never unlocks or relocks a layer.

// What a layer-list or layer-property change touched, for the dirty flags. A splat layer
// always sets sceneDirty (the splat merge), whatever the kind. A mesh layer sets
// meshesDirty for Structure and meshPlacementDirty for Placement; Metadata (a rename)
// sets nothing but the project's dirty flag.
enum class LayerChange
{
    Structure, // the layer list changed: add, remove, move, relink, reload
    Placement, // the layer's transform, placement, instance or visibility changed
    Metadata,  // the name changed
};

// The part the layer-list and layer-property commands share: the state, the layer's id,
// the label and budget bytes fixed at construction (while the command is pushed), and
// whether the layer is a mesh layer, also fixed at construction so a command whose layer is
// out of the project still routes its dirty flags.
class LayerOpCommand : public EditCommand
{
  public:
    LayerOpCommand(StudioState & stateRef, std::string id, std::string text, std::size_t byteCount, bool mesh);

    std::string label() const override;
    std::size_t bytes() const override;

  protected:
    // The command's layer. Throws std::runtime_error if the project no longer has it.
    ProjectLayer & layer();
    // Marks the project dirty and routes the scene flags by the layer kind (see LayerChange),
    // after an undo or redo.
    void markChanged(LayerChange kind);
    // Sets the selection to `index`, clamped to the layer list (-1 when it is empty). Resets
    // the selected instance, which belongs to the previous selection.
    void setSelection(int index);

    StudioState * state;
    std::string layerId;

  private:
    std::string m_label;
    std::size_t m_bytes;
    bool m_mesh;
};

// The addition of a layer, pushed after the layer was appended at `index`. The layer
// selected before the add and the one selected after it are stored. Undo takes the layer
// out of the project (keeping it and its edit state for redo); redo puts it back.
// Label "Add layer <name>". bytes() is the cloud's host footprint (0 without a cloud),
// which the command holds while the layer is out.
class AddLayerCommand final : public LayerOpCommand
{
  public:
    AddLayerCommand(StudioState & stateRef, const ProjectLayer & added, int index, int selectedBefore,
                    int selectedAfter);

    void undo() override;
    void redo() override;

  private:
    int m_index;
    int m_selectedBefore;
    int m_selectedAfter;
    std::optional<ProjectLayer> m_held; // the layer while it is out of the project
    LayerEditNode m_node;               // its edit state while it is out
};

// The removal of a layer, pushed after the layer was removed from `index`. The command
// holds the layer and its edit state (possibly empty) from then on. Undo puts them back at
// `index`; redo takes them out again. Label "Remove layer <name>". bytes() is the cloud's
// host footprint (0 without a cloud).
class RemoveLayerCommand final : public LayerOpCommand
{
  public:
    RemoveLayerCommand(StudioState & stateRef, ProjectLayer removed, LayerEditNode node, int index,
                       int selectedBefore, int selectedAfter);

    void undo() override;
    void redo() override;

  private:
    int m_index;
    int m_selectedBefore;
    int m_selectedAfter;
    std::optional<ProjectLayer> m_held; // the layer while it is out of the project
    LayerEditNode m_node;               // its edit state while it is out
};

// A move of a layer from `fromIndex` to `toIndex` (the list's other layers keep their order).
// Undo moves it back, redo moves it again. Label "Move layer <name>".
class MoveLayerCommand final : public LayerOpCommand
{
  public:
    MoveLayerCommand(StudioState & stateRef, std::string layerId, int fromIndex, int toIndex,
                     int selectedBefore, int selectedAfter);

    void undo() override;
    void redo() override;

  private:
    // Moves the layer to `index` in the list.
    void moveTo(int index);

    int m_fromIndex;
    int m_toIndex;
    int m_selectedBefore;
    int m_selectedAfter;
};

// A rename: undo restores the name before, redo sets the name after. Label "Rename layer".
// Applied directly, so a locked layer can be restored.
class RenameLayerCommand final : public LayerOpCommand
{
  public:
    RenameLayerCommand(StudioState & stateRef, std::string layerId, std::string before, std::string after);

    void undo() override;
    void redo() override;

  private:
    std::string m_before;
    std::string m_after;
};

// A visibility change. Label "Show layer <name>" when `after` is true, else "Hide layer <name>".
// Applied directly, so a locked layer can be restored.
class LayerVisibilityCommand final : public LayerOpCommand
{
  public:
    LayerVisibilityCommand(StudioState & stateRef, std::string layerId, bool before, bool after);

    void undo() override;
    void redo() override;

  private:
    bool m_before;
    bool m_after;
};

// A committed transform of a layer (the Inspector's edit, from `before` to `after`).
// Label "Layer transform <name>". Applied directly, so a locked layer can be restored.
class LayerTransformCommand final : public LayerOpCommand
{
  public:
    LayerTransformCommand(StudioState & stateRef, std::string layerId, const LayerTransform & before,
                          const LayerTransform & after);

    void undo() override;
    void redo() override;

  private:
    LayerTransform m_before;
    LayerTransform m_after;
};

// --- Mesh layers and grouped steps ------------------------------------------

// The source of a mesh layer, as a relink or a reload replaces it. The scene is shared with
// the layer (and with any command that holds it), so it is never copied.
struct MeshSourceState
{
    std::shared_ptr<const MeshScene> scene; // null when the source is unavailable
    std::string sourcePath;
    std::string problem;
    std::vector<std::string> warnings;
    uint64_t sourceBytes = 0;
    uint32_t instanceCount = 0;
};

// The source state of a mesh layer's record.
MeshSourceState sourceOf(const ProjectMeshLayer & mesh);

// The host bytes of a mesh scene: vertices, indices and texture pixels. 0 for null.
std::size_t meshSceneBytes(const MeshScene * scene);

// True when the two placements hold the same bits (the drag's "changed" test).
bool sameMeshPlacement(const MeshLayerPlacement & a, const MeshLayerPlacement & b);

#if SABERCAT_STUDIO_INSTANCE_EDITING
// True when the two optional overrides hold the same bits (both empty counts as the same).
bool sameMeshOverride(const std::optional<MeshInstanceOverride> & a, const std::optional<MeshInstanceOverride> & b);
// The override of `instance` in a list kept sorted by instance and unique, or nullopt.
std::optional<MeshInstanceOverride> meshOverrideOf(const std::vector<MeshInstanceOverride> & overrides,
                                                   uint32_t instance);
// Sets the override of `instance` in such a list (replaces it, or removes it with nullopt),
// keeping the list sorted and unique. The override's own instance field is set to `instance`.
void setMeshOverrideOf(std::vector<MeshInstanceOverride> & overrides, uint32_t instance,
                       const std::optional<MeshInstanceOverride> & value);
#endif

// Several executed commands recorded as one step. undo() undoes the children in reverse
// order, redo() redoes them in order. Label and bytes (the sum of the children's) are fixed
// at construction. Used for a mixed glTF add (two AddLayerCommand children).
class CompoundCommand final : public EditCommand
{
  public:
    CompoundCommand(std::string text, std::vector<std::unique_ptr<EditCommand>> children);

    void undo() override;
    void redo() override;
    std::string label() const override;
    std::size_t bytes() const override;

  private:
    std::string m_label;
    std::vector<std::unique_ptr<EditCommand>> m_children;
    std::size_t m_bytes;
};

// A mesh layer's placement, from `before` to `after` (MeshLayerPlacement, bit for bit).
// Label "Mesh placement <name>". Applied directly, so a locked layer can be restored.
class MeshPlacementCommand final : public LayerOpCommand
{
  public:
    MeshPlacementCommand(StudioState & stateRef, std::string layerId, const MeshLayerPlacement & before,
                         const MeshLayerPlacement & after);

    void undo() override;
    void redo() override;

  private:
    MeshLayerPlacement m_before;
    MeshLayerPlacement m_after;
};

// A relink or reload of a mesh layer's source: undo restores `before` (the old scene is
// shared, not read again), redo applies `after`. Label given by the caller ("Relink <name>",
// "Reload <name>"). bytes() counts both scenes.
class RelinkMeshLayerCommand final : public LayerOpCommand
{
  public:
    RelinkMeshLayerCommand(StudioState & stateRef, std::string layerId, std::string text, MeshSourceState before,
                           MeshSourceState after);

    void undo() override;
    void redo() override;

  private:
    MeshSourceState m_before;
    MeshSourceState m_after;
};

#if SABERCAT_STUDIO_INSTANCE_EDITING
// One instance's override, from `before` to `after` (nullopt: no override). Undo and redo
// keep the override list sorted and unique. Label "Mesh instance <name> <index>".
class MeshInstanceCommand final : public LayerOpCommand
{
  public:
    MeshInstanceCommand(StudioState & stateRef, std::string layerId, uint32_t instance,
                        std::optional<MeshInstanceOverride> before, std::optional<MeshInstanceOverride> after);

    void undo() override;
    void redo() override;

  private:
    // Sets the layer's override of m_instance to `value`.
    void put(const std::optional<MeshInstanceOverride> & value);

    uint32_t m_instance;
    std::optional<MeshInstanceOverride> m_before;
    std::optional<MeshInstanceOverride> m_after;
};
#endif

} // namespace sabercat::studio
