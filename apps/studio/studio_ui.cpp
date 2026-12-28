// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "studio_ui.h"

#include "studio_state.h"

#include "about_panel.h"
#include "app_util.h"
#include "file_dialog.h"
#include "gizmo_draw.h"
#include "relight_panel.h"
#include "transform_fields.h"

#include "sabercat/edit_math.h"
#include "sabercat/edit_pass.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/logger.h"
#include "sabercat/renderer.h"

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <string>

namespace sabercat::studio
{

namespace
{

constexpr const char * kPathPopup = "Path##studio";
constexpr const char * kDiscardPopup = "Discard unsaved changes?##studio";
constexpr const char * kRenamePopup = "Rename layer##studio";
constexpr const char * kErrorPopup = "Error##studio";
constexpr const char * kAssociationPopup = "Point .sabercat files at this copy of Studio?##studio";

// The outline and the wireframe of the selection tools, in display colors.
constexpr ImU32 kSelectColor = IM_COL32(255, 170, 40, 230);
constexpr ImU32 kSelectFill = IM_COL32(255, 170, 40, 40);
// A drag shorter than this (window pixels, on either axis) is a click, not a rectangle.
constexpr float kClickSlop = 3.0f;
constexpr const char * const kPivotNames[] = {"Selection centroid", "Layer origin", "World origin"};
// The History window's sizes are shown in binary units, as the budget is.
constexpr double kKilobyte = 1024.0;
constexpr double kMegabyte = 1024.0 * 1024.0;

// Runs a file action; a failure becomes the error modal, never a crash.
void runAction(UiState & ui, const std::function<void()> & action)
{
    try
    {
        action();
    }
    catch (const std::exception & e)
    {
        reportError(ui, e.what());
    }
}

// --- Transform gizmo targets ------------------------------------------------------------
//
// The gizmo acts on one target: the layer picked last, its instance, or the active layer's
// selection once a selection action leaves Gaussians selected. Picks set it at once; the
// Inspector's selection, which an add, move or undo can also change, sets it on the next frame.

// Targets the layer at `index`, as a mesh layer or a splat layer by its kind.
void setGizmoTargetFromLayer(const StudioState & state, UiState & ui, int index)
{
    if (index < 0 || index >= static_cast<int>(state.project.layers.size()))
    {
        return;
    }
    const ProjectLayer & layer = state.project.layers[static_cast<std::size_t>(index)];
    ui.gizmo.target = GizmoTarget{};
    ui.gizmo.target.kind = layer.isMesh() ? GizmoTargetKind::MeshLayer : GizmoTargetKind::SplatLayer;
    ui.gizmo.target.layerId = layer.id;
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// Targets instance `row` of the selected mesh layer.
void setGizmoTargetFromInstance(const StudioState & state, UiState & ui, int row)
{
    const int index = state.selectedLayer;
    if (index < 0 || index >= static_cast<int>(state.project.layers.size()))
    {
        return;
    }
    const ProjectLayer & layer = state.project.layers[static_cast<std::size_t>(index)];
    if (!layer.isMesh())
    {
        return;
    }
    ui.gizmo.target = GizmoTarget{};
    ui.gizmo.target.kind = GizmoTargetKind::MeshInstance;
    ui.gizmo.target.layerId = layer.id;
    ui.gizmo.target.instance = row;
}
#endif

// Targets the active layer's selection, when that layer has Gaussians selected.
void setGizmoTargetFromSelection(const StudioState & state, UiState & ui)
{
    const int index = state.selectedLayer;
    if (index < 0 || index >= static_cast<int>(state.project.layers.size())
        || selectedCountOfActiveLayer(state) == 0)
    {
        return;
    }
    ui.gizmo.target = GizmoTarget{};
    ui.gizmo.target.kind = GizmoTargetKind::Selection;
    ui.gizmo.target.layerId = state.project.layers[static_cast<std::size_t>(index)].id;
}

// Follows the Inspector's selection when it changed since the last frame.
void retargetFromInspector(const StudioState & state, UiState & ui)
{
    if (state.selectedLayer == ui.gizmo.seenLayer && state.selectedInstance == ui.gizmo.seenInstance)
    {
        return;
    }
    ui.gizmo.seenLayer = state.selectedLayer;
    ui.gizmo.seenInstance = state.selectedInstance;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    if (state.selectedInstance >= 0)
    {
        setGizmoTargetFromInstance(state, ui, state.selectedInstance);
        return;
    }
#endif
    setGizmoTargetFromLayer(state, ui, state.selectedLayer);
}

// Targets light `index` of the Relight panel.
void setGizmoTargetFromLight(UiState & ui, int index)
{
    ui.gizmo.target = GizmoTarget{};
    ui.gizmo.target.kind = GizmoTargetKind::Light;
    ui.gizmo.target.instance = index;
}

// Follows the Relight panel's light selection. Picking a light row targets that light. Any layer or
// selection target ends the light selection (the latest pick decides), so picking the same light row
// again targets it again.
void retargetFromLightPanel(StudioState & state, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    const int selected = state.relight.selectedLight;
    if (selected != g.seenLight)
    {
        g.seenLight = selected;
        if (selected >= 0)
        {
            setGizmoTargetFromLight(ui, selected);
        }
        else if (g.target.kind == GizmoTargetKind::Light)
        {
            g.target = GizmoTarget{}; // the light went (removed, or the lights were placed again)
        }
    }
    if (g.target.kind != GizmoTargetKind::Light)
    {
        state.relight.selectedLight = -1;
        g.seenLight = -1;
    }
}

// A selection action (the Select window, the Edit menu, the shortcuts): it runs, then the gizmo
// targets the active layer's selection when that is not empty.
void runSelectionAction(const StudioState & state, UiState & ui, const std::function<void()> & action)
{
    runAction(ui, action);
    setGizmoTargetFromSelection(state, ui);
}

void openPathDialog(UiState & ui, PathPurpose purpose, const std::string & initial)
{
    ui.pathPurpose = purpose;
    std::snprintf(ui.pathBuffer, sizeof(ui.pathBuffer), "%s", initial.c_str());
    ui.openPathPopup = true;
}

std::string pathUtf8(const std::filesystem::path & path)
{
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char *>(text.data()), text.size());
}

// The file a save dialog starts from: the project's own file name, or a new one's.
std::string defaultProjectFileName(const StudioState & state)
{
    if (state.projectPath.empty())
    {
        return "untitled.sabercat";
    }
    return pathUtf8(std::filesystem::u8path(state.projectPath).filename());
}

// The base name an export dialog starts from: "<project>" or "untitled".
std::string exportBaseName(const StudioState & state)
{
    if (state.projectPath.empty())
    {
        return "untitled";
    }
    return pathUtf8(std::filesystem::u8path(state.projectPath).stem());
}

// The filter of Add layer and Locate: the scene files and the mesh files (OBJ, glTF, GLB).
std::vector<app::FileFilter> addLayerFileFilters()
{
    return {{"Scene and mesh files",
             "*.ply;*.splat;*.spz;*.ksplat;*.sog;*.gltf;*.glb;*.obj;meta.json;manifest.json"},
            {"All files", "*.*"}};
}

// Starts the native dialog a purpose needs: a save for the project and the
// exports, an open for the rest. The dialog runs on a worker thread, so the
// window keeps drawing; pollDialog() takes the result. Refused while another
// dialog is open.
void startDialogFor(StudioState & state, UiState & ui, PathPurpose purpose, DialogUse use)
{
    bool started = false;
    switch (purpose)
    {
    case PathPurpose::OpenProject:
        started = ui.dialog.startOpen(ui.window, app::projectFileFilters(), "Open project",
                                      "studio.openProject");
        break;
    case PathPurpose::SaveAs:
        started = ui.dialog.startSave(ui.window, app::projectFileFilters(), defaultProjectFileName(state),
                                      "sabercat", "studio.saveProject");
        break;
    case PathPurpose::AddLayer:
        started = ui.dialog.startOpen(ui.window, addLayerFileFilters(), "Add scene layer",
                                      "studio.addLayer");
        break;
    case PathPurpose::LocateMesh:
        started = ui.dialog.startOpen(ui.window, addLayerFileFilters(), "Locate mesh file",
                                      "studio.locateMesh");
        break;
    case PathPurpose::ExportPly:
        started = ui.dialog.startSave(ui.window, app::plyFileFilters(), exportBaseName(state) + ".ply",
                                      "ply", "studio.exportPly");
        break;
    case PathPurpose::ExportGlb:
        started = ui.dialog.startSave(ui.window, app::glbFileFilters(), exportBaseName(state) + ".glb",
                                      "glb", "studio.exportGlb");
        break;
    case PathPurpose::ExportSpz:
        started = ui.dialog.startSave(ui.window, app::spzFileFilters(), exportBaseName(state) + ".spz",
                                      "spz", "studio.exportSpz");
        break;
    }
    if (started)
    {
        ui.dialogPurpose = purpose;
        ui.dialogUse = use;
    }
}

// Save As: the native save dialog. Cancel changes nothing.
void chooseSaveAs(StudioState & state, UiState & ui)
{
    startDialogFor(state, ui, PathPurpose::SaveAs, DialogUse::Action);
}

void requestSave(StudioState & state, UiState & ui)
{
    if (state.projectPath.empty())
    {
        chooseSaveAs(state, ui);
        return;
    }
    runAction(ui, [&]() { saveProject(state, state.projectPath); });
}

void chooseOpenProject(StudioState & state, UiState & ui)
{
    startDialogFor(state, ui, PathPurpose::OpenProject, DialogUse::Action);
}

void chooseAddLayer(StudioState & state, UiState & ui)
{
    startDialogFor(state, ui, PathPurpose::AddLayer, DialogUse::Action);
}

void chooseExport(StudioState & state, UiState & ui, PathPurpose format)
{
    startDialogFor(state, ui, format, DialogUse::Action);
}

// Carries out a confirmed path dialog.
void confirmPath(StudioState & state, Renderer & renderer, UiState & ui, PathPurpose purpose,
                 const std::string & path)
{
    switch (purpose)
    {
    case PathPurpose::OpenProject:
        requestOpenProject(state, renderer, ui, path);
        break;
    case PathPurpose::SaveAs:
        runAction(ui, [&]() { saveProject(state, path); });
        break;
    case PathPurpose::AddLayer:
        requestAddLayer(state, renderer, ui, path);
        break;
    case PathPurpose::LocateMesh:
    {
        const std::string id = ui.relocateLayerId;
        runAction(ui, [&]() { relinkMeshLayer(state, id, path); });
        break;
    }
    case PathPurpose::ExportPly:
        runAction(ui, [&]() { exportPly(state, renderer.sabercatDevice(), path); });
        break;
    case PathPurpose::ExportGlb:
        runAction(ui, [&]() { exportGlb(state, path); });
        break;
    case PathPurpose::ExportSpz:
        runAction(ui, [&]() { exportSpz(state, renderer.sabercatDevice(), path); });
        break;
    }
}

// Takes a finished dialog's result, if there is one. From Browse in the path
// dialog a chosen path only fills the path box; otherwise the action the dialog
// was started for runs. A cancel changes nothing.
void pollDialog(StudioState & state, Renderer & renderer, UiState & ui)
{
    const auto picked = ui.dialog.poll();
    if (!picked)
    {
        return;
    }
    const DialogUse use = ui.dialogUse;
    ui.dialogUse = DialogUse::None;
    if (!*picked)
    {
        return;
    }
    const std::string & path = **picked;
    if (use == DialogUse::PathBox)
    {
        std::snprintf(ui.pathBuffer, sizeof(ui.pathBuffer), "%s", path.c_str());
    }
    else
    {
        confirmPath(state, renderer, ui, ui.dialogPurpose, path);
    }
}

const char * purposeText(PathPurpose purpose)
{
    switch (purpose)
    {
    case PathPurpose::OpenProject:
        return "Project file to open (.sabercat):";
    case PathPurpose::SaveAs:
        return "Save the project as (.sabercat):";
    case PathPurpose::AddLayer:
        return "Scene or mesh file to add as a layer:";
    case PathPurpose::LocateMesh:
        return "Mesh file that the layer's source is now at:";
    case PathPurpose::ExportPly:
        return "PLY file to write (visible layers, world space):";
    case PathPurpose::ExportGlb:
        return "GLB file to write (one node per visible layer):";
    case PathPurpose::ExportSpz:
        return "SPZ file to write (visible layers, merged):";
    }
    return "";
}

// Frames the whole visible scene, with exact bounds (refreshExactBounds), as the
// viewer's Frame scene button does.
void frameAll(StudioState & state, Renderer & renderer, UiState & ui)
{
    runAction(ui, [&]()
              {
                  refreshExactBounds(state, renderer);
                  const SceneBounds bounds = currentUnionBounds(state, renderer); // splats and visible meshes
                  if (bounds.valid)
                  {
                      state.camera.frame(bounds, renderer.height(), static_cast<float>(renderer.height()));
                  }
              });
}

// Reads whether .sabercat files open with this copy, for the Help menu.
void refreshAssociation(UiState & ui)
{
    ui.association = app::queryProjectAssociation(ui.exePath);
}

// Points .sabercat files at this copy and reports the result.
void registerThisCopy(UiState & ui)
{
    std::string error;
    if (app::registerProjectAssociation(ui.exePath, error))
    {
        Logger::info("Studio: .sabercat files now open with " + app::wideToUtf8(ui.exePath));
        ui.statusMessage = ".sabercat files now open with this copy of Studio.";
    }
    else
    {
        ui.statusMessage = "Could not register .sabercat files.";
        reportError(ui, "Could not register .sabercat files. " + error);
    }
    refreshAssociation(ui);
}

// Removes this copy's registration. Another copy's is refused by the registry code.
void unregisterThisCopy(UiState & ui)
{
    std::string error;
    if (app::unregisterProjectAssociation(ui.exePath, error))
    {
        Logger::info("Studio: .sabercat files are no longer registered to " + app::wideToUtf8(ui.exePath));
        ui.statusMessage = "Removed the .sabercat file association for this copy of Studio.";
    }
    else
    {
        ui.statusMessage = "Could not unregister .sabercat files.";
        reportError(ui, "Could not unregister .sabercat files. " + error);
    }
    refreshAssociation(ui);
}

// The Register and Unregister items and the state they act on. Unregister is
// offered only for this copy's own registration, so it never removes another's.
void drawAssociationItems(UiState & ui)
{
    switch (ui.association)
    {
    case app::AssociationState::ThisExe:
        ImGui::TextDisabled("Currently: registered to this Studio");
        break;
    case app::AssociationState::OtherExe:
        ImGui::TextDisabled("Currently: registered to another copy or program");
        break;
    case app::AssociationState::NotRegistered:
        ImGui::TextDisabled("Currently: not registered");
        break;
    }
    if (ImGui::MenuItem("Register .sabercat files", nullptr,
                        ui.association == app::AssociationState::ThisExe))
    {
        // Taking over another copy's association needs a confirmation first.
        if (ui.association == app::AssociationState::OtherExe)
        {
            ui.openAssociationPopup = true;
        }
        else
        {
            registerThisCopy(ui);
        }
    }
    ImGui::BeginDisabled(ui.association != app::AssociationState::ThisExe);
    if (ImGui::MenuItem("Unregister .sabercat files"))
    {
        unregisterThisCopy(ui);
    }
    ImGui::EndDisabled();
}

// --- Editing helpers ----------------------------------------------------------

// Drops a live transform preview, restoring the layer's values. A no-op without one.
void dropPreview(StudioState & state, Renderer & renderer, UiState & ui)
{
    // Every structural change comes through here (new, open, add, remove, move): a gizmo drag ends first.
    cancelGizmoDrag(state, renderer, ui);
    runAction(ui, [&]() { cancelTransformPreview(state, renderer); });
}

// True when the transform changes nothing: no translation, no rotation, unit scale.
bool isIdentityParams(const TransformParams & params)
{
    return params.translation == glm::vec3(0.0f) && params.rotationDegrees == glm::vec3(0.0f)
           && params.scale == 1.0f;
}

// Restores the Transform fields to identity. The pivot is a setting, not a field, so
// it stays as the user chose it.
void resetTransformFields(TransformUi & tf)
{
    const PivotMode pivot = tf.params.pivot;
    tf.params = TransformParams{};
    tf.params.pivot = pivot;
    tf.dirtyFields = false;
}

// Starts or updates the live preview with `params`; an identity transform drops it
// instead, so a preview never sits on a layer with nothing to show.
void previewOrDrop(StudioState & state, Renderer & renderer, UiState & ui, const TransformParams & params)
{
    runAction(ui, [&]()
              {
                  if (isIdentityParams(params))
                  {
                      cancelTransformPreview(state, renderer);
                  }
                  else
                  {
                      previewTransform(state, renderer, params);
                  }
              });
}

// The Select window's op index (0 Replace, 1 Add, 2 Subtract) as the edit's SelectOp.
SelectOp selectOpOf(int index)
{
    return static_cast<SelectOp>(index);
}

// The index of the layer with `id`, or -1 when no layer has it.
int indexOfLayerId(const StudioState & state, const std::string & id)
{
    for (std::size_t i = 0; i < state.project.layers.size(); ++i)
    {
        if (state.project.layers[i].id == id)
        {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// Ends the held Inspector drag and records it against its layer, found by id, so a layer
// that moved keeps its drag. A layer that is gone takes its drag with it (nothing is
// recorded). Clears the capture either way.
void endLayerTransformCapture(StudioState & state, UiState & ui)
{
    if (ui.layerTransformBeforeIndex < 0)
    {
        return;
    }
    const int index = indexOfLayerId(state, ui.layerTransformBeforeId);
    if (index >= 0)
    {
        runAction(ui, [&]() { commitLayerTransformEdit(state, index, ui.layerTransformBefore); });
    }
    ui.layerTransformBeforeIndex = -1;
    ui.layerTransformBeforeId.clear();
}

// Keeps a held drag on its own layer. When the drag's layer is no longer the selected one
// (the selection moved, or the layer was removed, while the drag was held), the drag is
// ended now, and the widgets edit the selected layer from here on. Returns true when the
// drag was ended that way, so a drag that goes on starts a new capture for that layer.
bool reconcileLayerTransformCapture(StudioState & state, UiState & ui)
{
    if (ui.layerTransformBeforeIndex < 0)
    {
        return false;
    }
    const int index = indexOfLayerId(state, ui.layerTransformBeforeId);
    if (index >= 0 && index == state.selectedLayer)
    {
        // Still the drag's layer. An undo may have moved it, so keep its index current.
        ui.layerTransformBeforeIndex = index;
        return false;
    }
    endLayerTransformCapture(state, ui);
    return true;
}

// The layer's bounds in its own space: the conservative local box while the GPU copy is
// ahead of the host, the host's exact bounds otherwise.
SceneBounds layerLocalBounds(const StudioState & state, const ProjectLayer & layer)
{
    const auto it = state.edit.layers.find(layer.id);
    if (it != state.edit.layers.end() && it->second.hostStale)
    {
        return it->second.localBounds;
    }
    if (!layer.cloud)
    {
        return SceneBounds{}; // a mesh layer has no Gaussian bounds
    }
    return layer.cloud->bounds();
}

// The axis-aligned world box that holds the layer's bounds: the eight corners of the
// local box, mapped by the layer's placement. False when the layer has no bounds.
bool fitBoxToLayer(const StudioState & state, const ProjectLayer & layer, glm::vec3 & center,
                   glm::vec3 & halfExtents)
{
    const SceneBounds local = layerLocalBounds(state, layer);
    if (!local.valid)
    {
        return false;
    }
    const Similarity placement = similarityOf(layer.transform);
    glm::vec3 lo(std::numeric_limits<float>::infinity());
    glm::vec3 hi(-std::numeric_limits<float>::infinity());
    for (int corner = 0; corner < 8; ++corner)
    {
        const glm::dvec3 point((corner & 1) != 0 ? local.max.x : local.min.x,
                               (corner & 2) != 0 ? local.max.y : local.min.y,
                               (corner & 4) != 0 ? local.max.z : local.min.z);
        const glm::vec3 world(placement.apply(point));
        lo = glm::min(lo, world);
        hi = glm::max(hi, world);
    }
    center = 0.5f * (lo + hi);
    halfExtents = 0.5f * (hi - lo);
    return true;
}

// Deletes the selection of the active layer. A refusal's reason goes to the status line.
void deleteSelected(StudioState & state, Renderer & renderer, UiState & ui)
{
    runAction(ui, [&]()
              {
                  std::string whyNot;
                  if (!deleteSelection(state, renderer, whyNot))
                  {
                      ui.statusMessage = whyNot;
                  }
              });
}

void duplicateSelected(StudioState & state, Renderer & renderer, UiState & ui)
{
    runAction(ui, [&]()
              {
                  std::string whyNot;
                  if (!duplicateSelection(state, renderer, whyNot))
                  {
                      ui.statusMessage = whyNot;
                  }
              });
}

// Edit shortcuts: Ctrl+Z undo, Ctrl+Y or Ctrl+Shift+Z redo, Ctrl+A all, Ctrl+Shift+A
// none, Ctrl+I invert, Delete, Ctrl+D duplicate. Ignored while text is typed, a dialog
// is open or a popup is up. The selection shortcuts run only when the menu items would
// be enabled.
void handleEditShortcuts(StudioState & state, Renderer & renderer, UiState & ui)
{
    const ImGuiIO & io = ImGui::GetIO();
    if (io.WantTextInput || ui.dialog.pending() || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId))
    {
        return;
    }
    ProjectLayer * layer = editableLayer(state);
    const bool canEdit = layer != nullptr;
    const bool canSelection = canEdit && selectedCountOfActiveLayer(state) > 0;

    // A Ctrl+Z or Ctrl+Y that ended a gizmo drag this frame is consumed (gizmoBeginFrame).
    if (!ui.gizmo.consumeUndoKeys && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z))
    {
        runAction(ui, [&]() { undo(state, renderer); });
    }
    if (!ui.gizmo.consumeUndoKeys
        && (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y)
            || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z)))
    {
        runAction(ui, [&]() { redo(state, renderer); });
    }
    if (canEdit && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_A))
    {
        runSelectionAction(state, ui, [&]() { selectAllGaussians(state, renderer); });
    }
    if (canEdit && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_A))
    {
        runSelectionAction(state, ui, [&]() { selectNone(state, renderer); });
    }
    if (canEdit && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_I))
    {
        runSelectionAction(state, ui, [&]() { invertSelection(state, renderer); });
    }
    if (canSelection && ImGui::IsKeyChordPressed(ImGuiKey_Delete))
    {
        deleteSelected(state, renderer, ui);
    }
    if (canSelection && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_D))
    {
        duplicateSelected(state, renderer, ui);
    }
}

// The Edit menu. Its items show the shortcut that runs them; the shortcuts themselves
// are handled by handleEditShortcuts().
void drawEditMenu(StudioState & state, Renderer & renderer, UiState & ui)
{
    if (!ImGui::BeginMenu("Edit"))
    {
        return;
    }
    EditHistory & history = state.edit.history;
    const bool canUndo = history.canUndo();
    const bool canRedo = history.canRedo();
    std::string undoLabel = "Undo";
    if (canUndo)
    {
        undoLabel += " " + history.label(history.cursor() - 1);
    }
    std::string redoLabel = "Redo";
    if (canRedo)
    {
        redoLabel += " " + history.label(history.cursor());
    }

    ProjectLayer * layer = editableLayer(state);
    const bool canEdit = layer != nullptr;
    const bool canSelection = canEdit && selectedCountOfActiveLayer(state) > 0;

    if (ImGui::MenuItem(undoLabel.c_str(), "Ctrl+Z", false, canUndo))
    {
        runAction(ui, [&]() { undo(state, renderer); });
    }
    if (ImGui::MenuItem(redoLabel.c_str(), "Ctrl+Y", false, canRedo))
    {
        runAction(ui, [&]() { redo(state, renderer); });
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Select All", "Ctrl+A", false, canEdit))
    {
        runSelectionAction(state, ui, [&]() { selectAllGaussians(state, renderer); });
    }
    if (ImGui::MenuItem("Select None", "Ctrl+Shift+A", false, canEdit))
    {
        runSelectionAction(state, ui, [&]() { selectNone(state, renderer); });
    }
    if (ImGui::MenuItem("Invert Selection", "Ctrl+I", false, canEdit))
    {
        runSelectionAction(state, ui, [&]() { invertSelection(state, renderer); });
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Delete Selected", "Delete", false, canSelection))
    {
        deleteSelected(state, renderer, ui);
    }
    if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, canSelection))
    {
        duplicateSelected(state, renderer, ui);
    }
    ImGui::EndMenu();
}

void drawWindowMenu(UiState & ui)
{
    if (ImGui::BeginMenu("Window"))
    {
        if (ImGui::MenuItem("Select", nullptr, ui.select.open))
        {
            ui.select.open = !ui.select.open;
        }
        if (ImGui::MenuItem("Transform", nullptr, ui.transform.open))
        {
            ui.transform.open = !ui.transform.open;
        }
        if (ImGui::MenuItem("Gizmo", nullptr, ui.gizmo.open))
        {
            ui.gizmo.open = !ui.gizmo.open;
        }
        if (ImGui::MenuItem("History", nullptr, ui.historyOpen))
        {
            ui.historyOpen = !ui.historyOpen;
        }
        ImGui::EndMenu();
    }
}

// True when the project holds a mesh layer. The exports write splat layers only.
bool hasMeshLayer(const StudioState & state)
{
    for (const ProjectLayer & layer : state.project.layers)
    {
        if (layer.isMesh())
        {
            return true;
        }
    }
    return false;
}

// The tooltip of the last export item hovered: the exports leave mesh layers out.
void exportTooltip(const StudioState & state)
{
    if (hasMeshLayer(state) && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    {
        ImGui::SetTooltip("Mesh layers are not exported: the export writes the visible splat layers.");
    }
}

void drawMenuBar(StudioState & state, Renderer & renderer, UiState & ui)
{
    // Every item that starts a dialog or acts on files waits for the open dialog.
    const bool busy = ui.dialog.pending();
    if (!busy && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S))
    {
        requestSave(state, ui);
    }
    if (!busy && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_O))
    {
        chooseOpenProject(state, ui);
    }
    if (!busy && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S))
    {
        chooseSaveAs(state, ui);
    }
    handleEditShortcuts(state, renderer, ui);

    if (!ImGui::BeginMainMenuBar())
    {
        return;
    }
    if (ImGui::BeginMenu("File"))
    {
        if (ImGui::MenuItem("New"))
        {
            requestNewProject(state, renderer, ui);
        }
        ImGui::BeginDisabled(busy);
        if (ImGui::MenuItem("Open...", "Ctrl+O"))
        {
            chooseOpenProject(state, ui);
        }
        if (ImGui::MenuItem("Save", "Ctrl+S"))
        {
            requestSave(state, ui);
        }
        if (ImGui::MenuItem("Save As...", "Ctrl+Shift+S"))
        {
            chooseSaveAs(state, ui);
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Add Layer..."))
        {
            chooseAddLayer(state, ui);
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Export PLY..."))
        {
            chooseExport(state, ui, PathPurpose::ExportPly);
        }
        exportTooltip(state);
        if (ImGui::MenuItem("Export GLB..."))
        {
            chooseExport(state, ui, PathPurpose::ExportGlb);
        }
        exportTooltip(state);
        if (ImGui::MenuItem("Export SPZ..."))
        {
            chooseExport(state, ui, PathPurpose::ExportSpz);
        }
        exportTooltip(state);
        ImGui::EndDisabled();
        ImGui::Separator();
        // The typed-path fallback, for when a native dialog cannot be shown.
        if (ImGui::BeginMenu("Type a Path"))
        {
            if (ImGui::MenuItem("Open project..."))
            {
                openPathDialog(ui, PathPurpose::OpenProject, "");
            }
            if (ImGui::MenuItem("Save project as..."))
            {
                openPathDialog(ui, PathPurpose::SaveAs, state.projectPath);
            }
            if (ImGui::MenuItem("Add layer..."))
            {
                openPathDialog(ui, PathPurpose::AddLayer, "");
            }
            if (ImGui::MenuItem("Export PLY..."))
            {
                openPathDialog(ui, PathPurpose::ExportPly, "");
            }
            if (ImGui::MenuItem("Export GLB..."))
            {
                openPathDialog(ui, PathPurpose::ExportGlb, "");
            }
            if (ImGui::MenuItem("Export SPZ..."))
            {
                openPathDialog(ui, PathPurpose::ExportSpz, "");
            }
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Quit"))
        {
            requestQuit(state, ui);
        }
        ImGui::EndMenu();
    }
    drawEditMenu(state, renderer, ui);
    drawWindowMenu(ui);
    const bool helpOpen = ImGui::BeginMenu("Help");
    if (helpOpen)
    {
        // Read when the menu opens, so the state shown is current.
        if (!ui.helpMenuWasOpen)
        {
            refreshAssociation(ui);
        }
        drawAssociationItems(ui);
        ImGui::Separator();
        if (ImGui::MenuItem("About Sabercat"))
        {
            ui.aboutOpen = true;
        }
        ImGui::EndMenu();
    }
    ui.helpMenuWasOpen = helpOpen;
    if (!ui.statusMessage.empty())
    {
        // The result of the last Help action, dimmed at the right of the menu bar.
        const float width = ImGui::CalcTextSize(ui.statusMessage.c_str()).x;
        ImGui::SameLine(ImGui::GetWindowWidth() - width - 12.0f);
        ImGui::TextDisabled("%s", ui.statusMessage.c_str());
    }
    ImGui::EndMainMenuBar();
}

// --- Mesh layers: the shared texts and counts ------------------------------------

// The color of the warnings the Layers and Inspector panels show (an unavailable source).
ImVec4 warningColor()
{
    return ImVec4(1.0f, 0.75f, 0.3f, 1.0f);
}

// The text an unavailable mesh layer shows: "(missing)" when its file does not exist.
const char * unavailableText(const ProjectMeshLayer & mesh)
{
    return mesh.problem.rfind("file not found", 0) == 0 ? "(missing)" : "(unreadable)";
}

// Triangles in a mesh source: the index count of its primitives, divided by three.
uint64_t triangleCount(const MeshScene & scene)
{
    uint64_t indices = 0;
    for (const MeshPrimitive & primitive : scene.primitives)
    {
        indices += primitive.indexCount;
    }
    return indices / 3u;
}

// A byte count in binary units, for the source panel.
std::string byteText(uint64_t bytes)
{
    char text[64];
    if (bytes >= 1024u * 1024u)
    {
        std::snprintf(text, sizeof(text), "%.1f MB", static_cast<double>(bytes) / kMegabyte);
    }
    else
    {
        std::snprintf(text, sizeof(text), "%.1f KB", static_cast<double>(bytes) / kKilobyte);
    }
    return text;
}

void drawLayersWindow(StudioState & state, Renderer & renderer, UiState & ui)
{
    ImGui::SetNextWindowPos(ImVec2(12.0f, 32.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(470.0f, 290.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Layers");

    const int count = static_cast<int>(state.project.layers.size());
    if (ImGui::BeginTable("##layers", 7,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                              | ImGuiTableFlags_SizingStretchProp))
    {
        ImGui::TableSetupColumn("Vis", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Lock", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Name");
        ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Gaussians", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("SH", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Relight", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();

        for (int i = 0; i < count; ++i)
        {
            ProjectLayer & layer = state.project.layers[i];
            ImGui::PushID(i);
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex(0);
            bool visible = layer.visible;
            if (ImGui::Checkbox("##visible", &visible))
            {
                setLayerVisible(state, i, visible);
            }

            ImGui::TableSetColumnIndex(1);
            bool locked = layer.locked;
            if (ImGui::Checkbox("##locked", &locked))
            {
                setLayerLocked(state, i, locked);
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Lock toggles are not undoable.");
            }

            ImGui::TableSetColumnIndex(2);
            const char * label = layer.name.empty() ? "(unnamed)" : layer.name.c_str();
            if (ImGui::Selectable(label, state.selectedLayer == i,
                                  ImGuiSelectableFlags_SpanAllColumns))
            {
                if (state.selectedLayer != i)
                {
                    state.selectedInstance = -1;
                }
                state.selectedLayer = i;
                setGizmoTargetFromLayer(state, ui, i);
            }

            ImGui::TableSetColumnIndex(3);
            ImGui::TextUnformatted(layer.isMesh() ? "Mesh" : "Splats");

            const GaussianCloud * cloud = layer.cloud.get();
            ImGui::TableSetColumnIndex(4);
            if (layer.isMesh())
            {
                // A mesh layer counts triangles; a missing or unreadable source says so.
                const ProjectMeshLayer & mesh = *layer.mesh;
                if (mesh.scene)
                {
                    ImGui::Text("%llu tri", static_cast<unsigned long long>(triangleCount(*mesh.scene)));
                }
                else
                {
                    ImGui::TextColored(warningColor(), "%s", unavailableText(mesh));
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("%s", mesh.problem.empty() ? "The source could not be read." : mesh.problem.c_str());
                    }
                }
            }
            else if (cloud)
            {
                ImGui::Text("%zu", cloud->count());
            }
            else
            {
                ImGui::TextUnformatted("-");
            }

            ImGui::TableSetColumnIndex(5);
            if (cloud)
            {
                ImGui::Text("%u", cloud->shDegree());
            }
            else
            {
                ImGui::TextUnformatted("-");
            }

            // Letters for the relight streams the layer carries: N normals,
            // B base color + roughness, M metallic, V visibility. A mesh layer has none.
            ImGui::TableSetColumnIndex(6);
            std::string relight;
            if (cloud)
            {
                const auto add = [&relight](bool present, char letter)
                {
                    if (present)
                    {
                        if (!relight.empty())
                        {
                            relight += ' ';
                        }
                        relight += letter;
                    }
                };
                add(!cloud->normals().empty(), 'N');
                add(!cloud->baseColorRoughness().empty(), 'B');
                add(!cloud->metallic().empty(), 'M');
                add(!cloud->visibility().empty(), 'V');
            }
            ImGui::TextUnformatted(relight.empty() ? "-" : relight.c_str());

            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    const bool hasSelection = state.selectedLayer >= 0 && state.selectedLayer < count;
    const bool selectedLocked = hasSelection && state.project.layers[state.selectedLayer].locked;

    // Add and Remove wait for an open dialog; Rename and the moves do not touch files.
    const bool busy = ui.dialog.pending();
    ImGui::Separator();
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Add..."))
    {
        chooseAddLayer(state, ui);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSelection || selectedLocked || busy);
    if (ImGui::Button("Remove"))
    {
        // A layer's structure changes here: a live transform preview goes first.
        dropPreview(state, renderer, ui);
        removeSelectedLayer(state);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSelection || selectedLocked);
    if (ImGui::Button("Rename..."))
    {
        std::snprintf(ui.nameBuffer, sizeof(ui.nameBuffer), "%s",
                      state.project.layers[state.selectedLayer].name.c_str());
        ui.renameLayerId = state.project.layers[state.selectedLayer].id;
        ui.openRenamePopup = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSelection || state.selectedLayer == 0);
    if (ImGui::Button("Up"))
    {
        dropPreview(state, renderer, ui);
        moveSelectedLayer(state, -1);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSelection || state.selectedLayer == count - 1);
    if (ImGui::Button("Down"))
    {
        dropPreview(state, renderer, ui);
        moveSelectedLayer(state, +1);
    }
    ImGui::EndDisabled();
    if (selectedLocked)
    {
        ImGui::TextDisabled("Layer is locked: unlock it to remove, rename or move it.");
    }

    int visibleCount = 0;
    for (const ProjectLayer & layer : state.project.layers)
    {
        visibleCount += layer.visible ? 1 : 0;
    }
    ImGui::TextDisabled("%d layers, %d visible", count, visibleCount);
    ImGui::End();
}

// --- Inspector helpers ----------------------------------------------------------

// The override of instance `index` of a mesh layer, or nullopt. Overrides are sorted by instance.
std::optional<MeshInstanceOverride> overrideAt(const ProjectMeshLayer & mesh, uint32_t index)
{
    const auto it = std::lower_bound(mesh.overrides.begin(), mesh.overrides.end(), index,
                                     [](const MeshInstanceOverride & entry, uint32_t value)
                                     { return entry.instance < value; });
    if (it != mesh.overrides.end() && it->instance == index)
    {
        return *it;
    }
    return std::nullopt;
}

// Bit-for-bit equality of two quaternions (the held Euler triple's staleness test).
bool sameQuatBits(const glm::dquat & a, const glm::dquat & b)
{
    return std::memcmp(&a, &b, sizeof(glm::dquat)) == 0;
}

// The Rotation triple to show for `target`, in degrees, given the stored quaternion. While a field
// is active the held triple is kept, unless the stored quaternion changed from outside (a gizmo
// drag, undo, reset), which refreshes it. With no field active it is read from the quaternion.
glm::dvec3 shownRotation(RotationHold & hold, const std::string & target, const glm::dquat & stored,
                         bool fieldActive)
{
    const bool changedOutside = !hold.valid || hold.target != target || !sameQuatBits(hold.quat, stored);
    if (changedOutside || !fieldActive)
    {
        hold.valid = true;
        hold.target = target;
        hold.quat = stored;
        hold.degrees = eulerXYZFromQuat(stored);
    }
    return hold.degrees;
}

// Records the triple the user wrote, with the quaternion the state holds for it after the write.
void rememberRotation(RotationHold & hold, const std::string & target, const glm::dvec3 & degrees,
                      const glm::dquat & stored)
{
    hold.valid = true;
    hold.target = target;
    hold.degrees = degrees;
    hold.quat = stored;
}

// Ends the held placement drag, recording it against its layer (found by id; a layer that is gone
// takes nothing). Clears the hold either way.
void endMeshPlacementHold(StudioState & state, UiState & ui)
{
    MeshPlacementHold & hold = ui.meshPlacementHold;
    if (!hold.held)
    {
        return;
    }
    const std::string id = hold.id;
    const MeshLayerPlacement before = hold.before;
    hold = MeshPlacementHold{};
    runAction(ui, [&]() { commitMeshPlacementEdit(state, id, before); });
}

// A held placement drag stays with its own layer: when the selection is no longer that mesh layer,
// the drag is ended now. Returns true when it was ended that way.
bool reconcileMeshPlacementHold(StudioState & state, UiState & ui, const ProjectLayer * selected)
{
    const MeshPlacementHold & hold = ui.meshPlacementHold;
    if (!hold.held || (selected != nullptr && selected->isMesh() && selected->id == hold.id))
    {
        return false;
    }
    endMeshPlacementHold(state, ui);
    return true;
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// Ends the held instance drag, recording it against its layer and instance. Clears the hold.
void endMeshInstanceHold(StudioState & state, UiState & ui)
{
    MeshInstanceHold & hold = ui.meshInstanceHold;
    if (!hold.held)
    {
        return;
    }
    const std::string id = hold.id;
    const uint32_t instance = hold.instance;
    const std::optional<MeshInstanceOverride> before = hold.before;
    hold = MeshInstanceHold{};
    runAction(ui, [&]() { commitMeshInstanceEdit(state, id, instance, before); });
}

// A held instance drag stays with its own instance: when the selection moved away from it, the
// drag is ended now. Returns true when it was ended that way.
bool reconcileMeshInstanceHold(StudioState & state, UiState & ui, const ProjectLayer * selected, int instance)
{
    const MeshInstanceHold & hold = ui.meshInstanceHold;
    const bool same = selected != nullptr && selected->isMesh() && selected->id == hold.id
                      && instance == static_cast<int>(hold.instance);
    if (!hold.held || same)
    {
        return false;
    }
    endMeshInstanceHold(state, ui);
    return true;
}

// The text for an instance whose matrix is not a plain T * R * S.
const char * trsStatusText(TRSStatus status)
{
    switch (status)
    {
    case TRSStatus::Shear:
        return "read-only: shear";
    case TRSStatus::Mirror:
        return "read-only: mirrored";
    case TRSStatus::Singular:
        return "read-only: singular";
    case TRSStatus::Ok:
        break;
    }
    return "";
}

// The layer matrix of an instance, split into translation, rotation and per-axis scale.
TRSDecomposition instanceTrs(const ProjectMeshLayer & mesh, uint32_t index)
{
    return decomposeTRS(glm::dmat4(meshInstanceToLayer(mesh, index)));
}
#else
// Instance editing is compiled out: no instance drag can be held.
bool reconcileMeshInstanceHold(StudioState &, UiState &, const ProjectLayer *, int)
{
    return false;
}
#endif

// The Inspector's splat layer fields: Translation, Rotation (a held Euler triple), Scale and
// Reset transform. Each frame's edits are live (setLayerTransform, not recorded); the drag is
// recorded once, when it ends (commitLayerTransformEdit).
void drawSplatInspector(StudioState & state, UiState & ui, int layerIndex, bool selectionMoved)
{
    ProjectLayer & layer = state.project.layers[layerIndex];

    // The quaternion is authoritative. The Rotation fields show a held Euler triple, refreshed
    // from the quaternion when no field is active or when the quaternion changed from outside.
    // The widgets edit a copy, which setLayerTransform() stores (refused while the layer is
    // locked, so the disabled widgets cannot change it either).
    const LayerTransform frameStart = layer.transform;
    LayerTransform edited = layer.transform;
    const std::string target = "layer:" + layer.id;

    // A drag is an item of this block being active. DragFloat3 ends with its label
    // text, so IsItemActivated() after it would never see the drag: the block is
    // checked as a whole, with IsAnyItemActive() before and after it.
    const bool activeBefore = ImGui::IsAnyItemActive();
    ImGui::BeginDisabled(layer.locked);
    if (ImGui::DragFloat3("Translation", &edited.translation.x, 0.01f))
    {
        setLayerTransform(state, layerIndex, edited);
    }
    glm::vec3 euler(shownRotation(ui.rotationHold, target, glm::dquat(layer.transform.rotation), activeBefore));
    if (ImGui::DragFloat3("Rotation (deg)", &euler.x, 0.1f))
    {
        const glm::dvec3 degrees(euler);
        edited.rotation = glm::quat(quatFromEulerXYZ(degrees));
        setLayerTransform(state, layerIndex, edited);
        rememberRotation(ui.rotationHold, target, degrees, glm::dquat(layer.transform.rotation));
    }
    if (ImGui::DragFloat("Scale", &edited.scale, 0.01f, 1e-4f, 1e6f, "%.4f"))
    {
        setLayerTransform(state, layerIndex, edited);
    }
    const bool activeAfter = ImGui::IsAnyItemActive();

    // A drag starts when the block becomes active, and ends when it stops being active
    // (also when the selection moved under a drag that goes on: selectionMoved). The
    // drag is recorded from the transform at the start of the frame it began in.
    if (ui.layerTransformBeforeIndex < 0)
    {
        if (activeAfter && (!activeBefore || selectionMoved))
        {
            ui.layerTransformBefore = frameStart;
            ui.layerTransformBeforeIndex = layerIndex;
            ui.layerTransformBeforeId = layer.id;
        }
    }
    else if (!activeAfter)
    {
        endLayerTransformCapture(state, ui);
    }

    if (ImGui::Button("Reset transform"))
    {
        const LayerTransform before = layer.transform;
        setLayerTransform(state, layerIndex, LayerTransform{});
        commitLayerTransformEdit(state, layerIndex, before);
    }
    ImGui::EndDisabled();

    ImGui::Separator();
    const GaussianCloud * cloud = layer.cloud.get();
    if (cloud)
    {
        ImGui::Text("Gaussians: %zu", cloud->count());
        ImGui::Text("SH degree: %u", cloud->shDegree());
        ImGui::Text("Antialiased: %s", cloud->antialiased() ? "yes" : "no");
        const SceneBounds & bounds = cloud->bounds();
        if (bounds.valid)
        {
            ImGui::Text("Bounds (layer space):");
            ImGui::Text("  min %.3f %.3f %.3f", bounds.min.x, bounds.min.y, bounds.min.z);
            ImGui::Text("  max %.3f %.3f %.3f", bounds.max.x, bounds.max.y, bounds.max.z);
        }
    }
}

// The placement fields of a mesh layer: Translation, Rotation (a held Euler triple), a uniform
// scale that multiplies all three axes, per-axis scale, and Reset placement. Edits are live
// (setMeshPlacement, not recorded); the drag is recorded once, when it ends.
void drawMeshPlacementFields(StudioState & state, UiState & ui, int layerIndex, bool placementMoved)
{
    ProjectLayer & layer = state.project.layers[layerIndex];
    const std::string id = layer.id;
    const std::string target = "layer:" + id;
    MeshPlacementHold & hold = ui.meshPlacementHold;
    const MeshLayerPlacement frameStart = layer.mesh->placement;
    MeshLayerPlacement edited = frameStart;
    bool changed = false;
    bool rotationEdited = false;

    ImGui::PushID("##placement");
    const bool activeBefore = ImGui::IsAnyItemActive();
    ImGui::BeginDisabled(layer.locked);
    if (ImGui::DragFloat3("Translation", &edited.translation.x, 0.01f))
    {
        changed = true;
    }
    glm::vec3 euler(shownRotation(ui.rotationHold, target, glm::dquat(frameStart.rotation), activeBefore));
    if (ImGui::DragFloat3("Rotation (deg)", &euler.x, 0.1f))
    {
        edited.rotation = glm::quat(quatFromEulerXYZ(glm::dvec3(euler)));
        changed = true;
        rotationEdited = true;
    }

    // The uniform field multiplies the scale the layer had when the field last went idle.
    if (!hold.uniformActive)
    {
        hold.uniformBase = edited.scale;
        hold.uniformFactor = 1.0f;
    }
    if (ImGui::DragFloat("Uniform scale (x)", &hold.uniformFactor, 0.01f, 1e-4f, 1e6f, "%.4f"))
    {
        edited.scale = glm::clamp(hold.uniformBase * hold.uniformFactor, glm::vec3(1e-4f), glm::vec3(1e6f));
        changed = true;
    }
    hold.uniformActive = ImGui::IsItemActive();

    if (ImGui::DragFloat("Scale X", &edited.scale.x, 0.01f, 1e-4f, 1e6f, "%.4f"))
    {
        changed = true;
    }
    if (ImGui::DragFloat("Scale Y", &edited.scale.y, 0.01f, 1e-4f, 1e6f, "%.4f"))
    {
        changed = true;
    }
    if (ImGui::DragFloat("Scale Z", &edited.scale.z, 0.01f, 1e-4f, 1e6f, "%.4f"))
    {
        changed = true;
    }
    const bool activeAfter = ImGui::IsAnyItemActive();

    if (changed)
    {
        const MeshLayerPlacement value = edited;
        runAction(ui, [&]() { setMeshPlacement(state, id, value); });
        const glm::dvec3 degrees = rotationEdited ? glm::dvec3(euler) : ui.rotationHold.degrees;
        rememberRotation(ui.rotationHold, target, degrees, glm::dquat(layer.mesh->placement.rotation));
    }

    // The drag starts when the block becomes active and ends when it stops, as the splat transform
    // does. Its "before" is the placement at the start of the frame it began in.
    if (!hold.held)
    {
        if (activeAfter && (!activeBefore || placementMoved))
        {
            hold.held = true;
            hold.id = id;
            hold.before = frameStart;
        }
    }
    else if (!activeAfter)
    {
        endMeshPlacementHold(state, ui);
    }

    if (ImGui::Button("Reset placement"))
    {
        const MeshLayerPlacement before = layer.mesh->placement;
        runAction(ui,
                  [&]()
                  {
                      setMeshPlacement(state, id, MeshLayerPlacement{});
                      commitMeshPlacementEdit(state, id, before);
                  });
    }
    ImGui::EndDisabled();
    ImGui::PopID();
}

// The source of a mesh layer: its paths, file size, the scene's counts, the reader warnings,
// and the Reload and Locate actions (one undo step each; a failure goes to the error modal).
void drawMeshSourcePanel(StudioState & state, UiState & ui, int layerIndex)
{
    ProjectLayer & layer = state.project.layers[layerIndex];
    const ProjectMeshLayer & mesh = *layer.mesh;
    ImGui::TextUnformatted("Source");
    if (!mesh.problem.empty())
    {
        ImGui::PushStyleColor(ImGuiCol_Text, warningColor());
        ImGui::TextWrapped("%s", mesh.problem.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::TextWrapped("Stored: %s",
                       mesh.storedPath.empty() ? "(saved relative to the project)" : mesh.storedPath.c_str());
    ImGui::TextWrapped("Resolved: %s", mesh.sourcePath.c_str());
    ImGui::Text("File size: %s", byteText(mesh.sourceBytes).c_str());
    if (mesh.scene)
    {
        const MeshScene & scene = *mesh.scene;
        std::size_t alpha[3] = {0, 0, 0}; // OPAQUE, MASK, BLEND
        for (const sabercat::Material & material : scene.materials)
        {
            const auto mode = static_cast<std::size_t>(material.alphaMode);
            if (mode < 3)
            {
                alpha[mode] += 1;
            }
        }
        ImGui::Text("Instances: %zu", scene.instances.size());
        ImGui::Text("Triangles: %llu", static_cast<unsigned long long>(triangleCount(scene)));
        ImGui::Text("Vertices: %zu", scene.vertices.size());
        ImGui::Text("Materials: %zu (OPAQUE %zu, MASK %zu, BLEND %zu)", scene.materials.size(), alpha[0],
                    alpha[1], alpha[2]);
        ImGui::Text("Textures: %zu", scene.textures.size());
    }
    else
    {
        ImGui::TextDisabled("The source is not loaded.");
    }
    if (!mesh.warnings.empty())
    {
        char title[64];
        std::snprintf(title, sizeof(title), "Reader warnings (%zu)##source", mesh.warnings.size());
        if (ImGui::CollapsingHeader(title))
        {
            for (const std::string & warning : mesh.warnings)
            {
                ImGui::TextWrapped("%s", warning.c_str());
            }
        }
    }

    const bool busy = ui.dialog.pending();
    ImGui::BeginDisabled(busy || layer.locked);
    if (ImGui::Button("Reload from disk"))
    {
        const std::string id = layer.id;
        runAction(ui, [&]() { reloadMeshLayer(state, id); });
    }
    if (!mesh.scene)
    {
        ImGui::SameLine();
        if (ImGui::Button("Locate..."))
        {
            ui.relocateLayerId = layer.id;
            startDialogFor(state, ui, PathPurpose::LocateMesh, DialogUse::Action);
        }
    }
    ImGui::EndDisabled();
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// Sets or clears the hidden flag of instance `index` as one step. The override keeps its transform;
// an override left with neither flag is removed.
void setInstanceHidden(StudioState & state, UiState & ui, int layerIndex, uint32_t index, bool hidden)
{
    const ProjectLayer & layer = state.project.layers[layerIndex];
    const std::string id = layer.id;
    const std::optional<MeshInstanceOverride> before = overrideAt(*layer.mesh, index);
    MeshInstanceOverride next = before ? *before : MeshInstanceOverride{};
    next.instance = index;
    if (hidden)
    {
        next.flags |= kMeshOverrideHidden;
    }
    else
    {
        next.flags &= ~kMeshOverrideHidden;
    }
    std::optional<MeshInstanceOverride> after;
    if (next.flags != 0)
    {
        after = next;
    }
    runAction(ui,
              [&]()
              {
                  setMeshInstanceOverride(state, id, index, after);
                  commitMeshInstanceEdit(state, id, index, before);
              });
}
#endif

// One row of the instance list: index, mesh name, the visibility checkbox and the "edited" marker.
void drawInstanceRow(StudioState & state, [[maybe_unused]] UiState & ui, int layerIndex, int row)
{
    const ProjectLayer & layer = state.project.layers[layerIndex];
    const MeshScene & scene = *layer.mesh->scene;
    const MeshInstance & instance = scene.instances[static_cast<std::size_t>(row)];
    const std::optional<MeshInstanceOverride> current = overrideAt(*layer.mesh, static_cast<uint32_t>(row));
    const bool hidden = current && (current->flags & kMeshOverrideHidden) != 0;

    ImGui::PushID(row);
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
#if SABERCAT_STUDIO_INSTANCE_EDITING
    if (ImGui::Selectable(std::to_string(row).c_str(), state.selectedInstance == row,
                          ImGuiSelectableFlags_SpanAllColumns))
    {
        state.selectedInstance = row;
        setGizmoTargetFromInstance(state, ui, row);
    }
#else
    ImGui::Text("%d", row);
#endif

    ImGui::TableSetColumnIndex(1);
    const bool named = instance.mesh < scene.meshes.size() && !scene.meshes[instance.mesh].name.empty();
    ImGui::TextUnformatted(named ? scene.meshes[instance.mesh].name.c_str() : "(unnamed)");

    ImGui::TableSetColumnIndex(2);
    bool visible = !hidden;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    ImGui::BeginDisabled(layer.locked);
    if (ImGui::Checkbox("##visible", &visible))
    {
        setInstanceHidden(state, ui, layerIndex, static_cast<uint32_t>(row), !visible);
    }
    ImGui::EndDisabled();
#else
    ImGui::BeginDisabled(true);
    ImGui::Checkbox("##visible", &visible);
    ImGui::EndDisabled();
#endif

    ImGui::TableSetColumnIndex(3);
    if (current)
    {
        ImGui::TextUnformatted("edited");
    }
    ImGui::PopID();
}

#if SABERCAT_STUDIO_INSTANCE_EDITING
// The editor of the selected instance: Translation, Rotation (a held Euler triple) and per-axis Scale
// in layer space, from the decomposition of the instance's layer matrix. Where the matrix has shear,
// a mirror or no inverse, the fields are read-only and say why. Reset to file removes the override.
void drawInstanceEditor(StudioState & state, UiState & ui, int layerIndex, uint32_t index, bool instanceMoved)
{
    ProjectLayer & layer = state.project.layers[layerIndex];
    const ProjectMeshLayer & mesh = *layer.mesh;
    const std::string id = layer.id;
    const std::string target = "instance:" + id + ":" + std::to_string(index);
    const std::optional<MeshInstanceOverride> frameStart = overrideAt(mesh, index);
    const TRSDecomposition decomposed = instanceTrs(mesh, index);
    MeshInstanceHold & hold = ui.meshInstanceHold;

    ImGui::PushID("##instance");
    ImGui::Text("Instance %u", index);
    if (decomposed.status != TRSStatus::Ok)
    {
        ImGui::TextDisabled("%s", trsStatusText(decomposed.status));
    }
    else
    {
        TRS trs = decomposed.trs;
        bool changed = false;
        bool rotationEdited = false;

        const bool activeBefore = ImGui::IsAnyItemActive();
        ImGui::BeginDisabled(layer.locked);
        glm::vec3 translation(trs.translation);
        if (ImGui::DragFloat3("Translation", &translation.x, 0.01f))
        {
            trs.translation = glm::dvec3(translation);
            changed = true;
        }
        glm::vec3 euler(shownRotation(ui.rotationHold, target, decomposed.trs.rotation, activeBefore));
        if (ImGui::DragFloat3("Rotation (deg)", &euler.x, 0.1f))
        {
            trs.rotation = quatFromEulerXYZ(glm::dvec3(euler));
            changed = true;
            rotationEdited = true;
        }
        glm::vec3 scale(trs.scale);
        if (ImGui::DragFloat3("Scale", &scale.x, 0.01f, 1e-4f, 1e6f, "%.4f"))
        {
            trs.scale = glm::dvec3(scale);
            changed = true;
        }
        const bool activeAfter = ImGui::IsAnyItemActive();
        ImGui::EndDisabled();

        // The composed matrix becomes the override's transform (rounded to float once); the hidden
        // flag is kept. The triple shown is remembered with the quaternion the written matrix
        // decomposes to, which is what the next frame reads.
        if (changed)
        {
            MeshInstanceOverride next;
            next.objectToLayer = glm::mat4(composeTRS(trs));
            next.instance = index;
            const uint32_t hiddenFlag = frameStart ? (frameStart->flags & kMeshOverrideHidden) : 0u;
            next.flags = kMeshOverrideTransform | hiddenFlag;
            const std::optional<MeshInstanceOverride> value = next;
            runAction(ui, [&]() { setMeshInstanceOverride(state, id, index, value); });
            const glm::dvec3 degrees = rotationEdited ? glm::dvec3(euler) : ui.rotationHold.degrees;
            rememberRotation(ui.rotationHold, target, degrees, instanceTrs(*layer.mesh, index).trs.rotation);
        }

        // The drag starts when the block becomes active (or the selection moved under it) and ends when
        // it stops being active. Its "before" is the override at the start of the frame it began in.
        if (!hold.held)
        {
            if (activeAfter && (!activeBefore || instanceMoved))
            {
                hold.held = true;
                hold.id = id;
                hold.instance = index;
                hold.before = frameStart;
            }
        }
        else if (!activeAfter)
        {
            endMeshInstanceHold(state, ui);
        }
    }

    ImGui::BeginDisabled(layer.locked || !frameStart.has_value());
    if (ImGui::Button("Reset to file"))
    {
        const std::optional<MeshInstanceOverride> before = frameStart;
        runAction(ui,
                  [&]()
                  {
                      setMeshInstanceOverride(state, id, index, std::nullopt);
                      commitMeshInstanceEdit(state, id, index, before);
                  });
    }
    ImGui::EndDisabled();
    ImGui::PopID();
}
#endif

// The instance list of a mesh layer. ImGuiListClipper builds only the visible rows, so 10000
// instances stay cheap. With instance editing built in, a click on a row selects the instance for
// the editor below the list; the checkboxes and the editor commit one step each.
void drawMeshInstances(StudioState & state, UiState & ui, int layerIndex, [[maybe_unused]] bool instanceMoved)
{
    ProjectLayer & layer = state.project.layers[layerIndex];
    const ProjectMeshLayer & mesh = *layer.mesh;
    if (!mesh.scene)
    {
        ImGui::TextDisabled("Instances: none, the source is not loaded.");
        return;
    }
    const int count = static_cast<int>(mesh.scene->instances.size());
    if (state.selectedInstance >= count)
    {
        state.selectedInstance = -1;
    }
    ImGui::Text("Instances: %d", count);
    ImGui::BeginChild("##instances", ImVec2(0.0f, 150.0f), ImGuiChildFlags_Borders);
    if (ImGui::BeginTable("##instance_rows", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
    {
        ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Mesh");
        ImGui::TableSetupColumn("Visible", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Edited", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        ImGuiListClipper clipper;
        clipper.Begin(count);
        while (clipper.Step())
        {
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row)
            {
                drawInstanceRow(state, ui, layerIndex, row);
            }
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();

#if SABERCAT_STUDIO_INSTANCE_EDITING
    if (state.selectedInstance >= 0)
    {
        ImGui::Separator();
        drawInstanceEditor(state, ui, layerIndex, static_cast<uint32_t>(state.selectedInstance), instanceMoved);
    }
    else
    {
        ImGui::TextDisabled("Click an instance to edit it.");
    }
#else
    ImGui::TextDisabled("instance editing is not built into this Studio");
#endif
}

// The Inspector of a mesh layer: its placement, its source, and its instances.
void drawMeshInspector(StudioState & state, UiState & ui, int layerIndex, bool placementMoved, bool instanceMoved)
{
    drawMeshPlacementFields(state, ui, layerIndex, placementMoved);
    ImGui::Separator();
    drawMeshSourcePanel(state, ui, layerIndex);
    ImGui::Separator();
    drawMeshInstances(state, ui, layerIndex, instanceMoved);
}

void drawInspectorWindow(StudioState & state, UiState & ui)
{
    const ImGuiIO & io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 330.0f, 32.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(318.0f, 300.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Inspector");

    // Drags held from an earlier frame stay with their own layer, instance or field (see the helpers).
    const bool selectionMoved = reconcileLayerTransformCapture(state, ui);

    const int count = static_cast<int>(state.project.layers.size());
    const bool haveSelection = state.selectedLayer >= 0 && state.selectedLayer < count;
    ProjectLayer * selected = haveSelection ? &state.project.layers[state.selectedLayer] : nullptr;
    const bool placementMoved = reconcileMeshPlacementHold(state, ui, selected);
    const bool instanceMoved = reconcileMeshInstanceHold(state, ui, selected, state.selectedInstance);
    if (!haveSelection)
    {
        ImGui::TextDisabled("No layer selected");
        ImGui::End();
        return;
    }

    const int layerIndex = state.selectedLayer;
    ProjectLayer & layer = state.project.layers[layerIndex];
    if (!layer.isMesh())
    {
        state.selectedInstance = -1;
    }
    if (layer.isMesh())
    {
        ImGui::Text("Mesh layer: %s", layer.name.c_str());
    }
    else
    {
        ImGui::Text("%s", layer.name.c_str());
    }
    ImGui::TextDisabled("id %s%s", layer.id.c_str(), layer.locked ? " (locked)" : "");
    ImGui::Separator();

    if (layer.isMesh())
    {
        drawMeshInspector(state, ui, layerIndex, placementMoved, instanceMoved);
    }
    else
    {
        drawSplatInspector(state, ui, layerIndex, selectionMoved);
    }
    ImGui::End();
}

void drawViewportWindow(StudioState & state, Renderer & renderer, UiState & ui)
{
    ImGui::SetNextWindowPos(ImVec2(12.0f, 335.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(470.0f, 260.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Viewport");

    const ImGuiIO & io = ImGui::GetIO();
    ImGui::Text("%.1f FPS (%.2f ms/frame)", io.Framerate, 1000.0f / io.Framerate);
    ImGui::Text("Gaussians on screen: %u", renderer.gaussianCount());
    ImGui::Text("Scene rebuild: %.2f ms", state.lastRebuildMs);
    ImGui::Separator();

    if (ImGui::Button("Frame all"))
    {
        frameAll(state, renderer, ui);
    }
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("Move the camera back until the whole visible scene fits.");
    }
    ImGui::TextDisabled("Camera: left-drag orbit, right-drag pan, scroll zoom, Q/E roll.");
    ImGui::TextDisabled("With the Select window's Rectangle tool: Alt+left-drag orbits.");

    ImGui::Separator();
    ImGui::Text("Debug view:");
    // A view the scene cannot present is disabled (mesh-only scenes show only Final). This reads
    // the content, not the selection, and never changes the chosen view: it is saved in the project.
    const bool visibleMeshes = renderer.meshBounds().valid;
    for (size_t i = 0; i < app::kDebugViewCycle.size(); ++i)
    {
        ImGui::BeginDisabled(!app::debugViewAvailable(renderer, app::kDebugViewCycle[i], visibleMeshes));
        if (ImGui::RadioButton(app::debugViewName(app::kDebugViewCycle[i]),
                               state.debugViewIndex == static_cast<int>(i)))
        {
            state.debugViewIndex = static_cast<int>(i);
        }
        ImGui::EndDisabled();
    }
    if (!app::debugViewAvailable(renderer, app::kDebugViewCycle[state.debugViewIndex], visibleMeshes))
    {
        ImGui::TextDisabled("%s is not available with the visible meshes: the frame shows Final.",
                            app::debugViewName(app::kDebugViewCycle[state.debugViewIndex]));
    }

    ImGui::Separator();
    // The scene's own degree is shown; the slider still runs to 3, since a
    // layer added later may carry more (the renderer reads what is there).
    const int sceneSHDegree = static_cast<int>(renderer.sceneSHDegree());
    ImGui::BeginDisabled(renderer.gaussianCount() == 0); // a mesh-only scene has no SH
    ImGui::SliderInt("Max SH degree", &state.shDegree, 0, 3);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    {
        ImGui::SetTooltip("SH0 = flat color. SH3 = full view-dependent color.");
    }
    ImGui::TextDisabled("Scene carries SH%d", sceneSHDegree);
    ImGui::End();
}

// The Select window's tool, op and fields, for an editable active layer.
void drawSelectControls(StudioState & state, Renderer & renderer, UiState & ui, const ProjectLayer & layer)
{
    SelectUi & sel = ui.select;
    if (ImGui::RadioButton("Rectangle", sel.tool == SelectTool::Rectangle))
    {
        sel.tool = SelectTool::Rectangle;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Box", sel.tool == SelectTool::Box))
    {
        sel.tool = SelectTool::Box;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Sphere", sel.tool == SelectTool::Sphere))
    {
        sel.tool = SelectTool::Sphere;
    }
    if (ImGui::RadioButton("Replace", sel.op == 0))
    {
        sel.op = 0;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Add", sel.op == 1))
    {
        sel.op = 1;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Subtract", sel.op == 2))
    {
        sel.op = 2;
    }
    ImGui::TextDisabled("Shift = Add, Ctrl = Subtract while dragging");
    ImGui::Separator();

    if (sel.tool == SelectTool::Rectangle)
    {
        ImGui::TextDisabled("Drag in the viewport to select; Alt+drag orbits");
    }
    else if (sel.tool == SelectTool::Box)
    {
        ImGui::DragFloat3("Center", &sel.boxCenter.x, 0.01f);
        ImGui::DragFloat3("Half extents", &sel.boxHalfExtents.x, 0.01f, 0.0f, 1e6f);
        if (ImGui::Button("Fit to layer bounds"))
        {
            runAction(ui, [&]()
                      {
                          glm::vec3 center(0.0f);
                          glm::vec3 halfExtents(0.0f);
                          if (fitBoxToLayer(state, layer, center, halfExtents))
                          {
                              sel.boxCenter = center;
                              sel.boxHalfExtents = halfExtents;
                          }
                          else
                          {
                              ui.statusMessage = "The layer has no bounds to fit.";
                          }
                      });
        }
        ImGui::SameLine();
        if (ImGui::Button("Apply"))
        {
            runSelectionAction(state, ui, [&]() { selectBox(state, renderer, selectOpOf(sel.op), sel.boxCenter, sel.boxHalfExtents); });
        }
    }
    else
    {
        ImGui::DragFloat3("Center", &sel.sphereCenter.x, 0.01f);
        ImGui::DragFloat("Radius", &sel.sphereRadius, 0.01f, 0.0f, 1e6f, "%.4f");
        if (ImGui::Button("Apply"))
        {
            runSelectionAction(state, ui, [&]() { selectSphere(state, renderer, selectOpOf(sel.op), sel.sphereCenter, sel.sphereRadius); });
        }
    }

    ImGui::Separator();
    ImGui::Text("Selected %u of %zu", selectedCountOfActiveLayer(state),
                layer.cloud ? layer.cloud->count() : size_t{0});
    if (ImGui::Button("Clear"))
    {
        runSelectionAction(state, ui, [&]() { selectNone(state, renderer); });
    }
    ImGui::SameLine();
    if (ImGui::Button("All"))
    {
        runSelectionAction(state, ui, [&]() { selectAllGaussians(state, renderer); });
    }
    ImGui::SameLine();
    if (ImGui::Button("Invert"))
    {
        runSelectionAction(state, ui, [&]() { invertSelection(state, renderer); });
    }

    // The highlight is display only; it tints the selected Gaussians in the viewport.
    ImGui::Separator();
    bool highlight = state.edit.highlight.enabled != 0;
    bool highlightChanged = false;
    if (ImGui::Checkbox("Highlight selection", &highlight))
    {
        state.edit.highlight.enabled = highlight ? 1u : 0u;
        highlightChanged = true;
    }
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("Tints the selected Gaussians in the viewport.");
    }
    if (ImGui::ColorEdit4("Tint", state.edit.highlight.tint))
    {
        highlightChanged = true;
    }
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("The color the selected Gaussians move toward. The alpha is the strength.");
    }
    if (highlightChanged)
    {
        runAction(ui, [&]() { refreshHighlight(state, renderer); });
    }
    if (state.relight.enabled)
    {
        ImGui::TextDisabled("Highlight needs Relight off (it tints the unlit image)");
    }
}

void drawSelectWindow(StudioState & state, Renderer & renderer, UiState & ui)
{
    SelectUi & sel = ui.select;
    sel.rectangleArmed = false;
    if (!sel.open)
    {
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(490.0f, 32.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(300.0f, 330.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Select", &sel.open);

    ProjectLayer * layer = editableLayer(state);
    if (layer == nullptr)
    {
        ImGui::TextDisabled("%s", whyNotEditable(state));
    }
    else
    {
        drawSelectControls(state, renderer, ui, *layer);
    }
    ImGui::End();

    // The Rectangle tool is armed while its drag can start: the window is open, the
    // tool is Rectangle, the active layer is editable and no dialog or popup is up.
    // The main loop reads this next frame, so left drags select instead of orbiting.
    sel.rectangleArmed = sel.open && sel.tool == SelectTool::Rectangle && layer != nullptr
                         && !ui.dialog.pending() && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
}

// Applies the Transform fields to the active layer's selection, live or on Apply.
void drawTransformWindow(StudioState & state, Renderer & renderer, UiState & ui)
{
    TransformUi & tf = ui.transform;
    if (!tf.open)
    {
        // Closing the window drops a live preview: the layer goes back to its values.
        dropPreview(state, renderer, ui);
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(490.0f, 370.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(300.0f, 330.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Transform", &tf.open);

    ProjectLayer * layer = editableLayer(state);
    const uint32_t selected = selectedCountOfActiveLayer(state);
    const bool ready = layer != nullptr && selected > 0;

    // A preview belongs to one layer and one selection: switching either drops it.
    TransformPreview & preview = state.edit.preview;
    if (preview.active && (!ready || layer->id != preview.layerId))
    {
        dropPreview(state, renderer, ui);
    }
    if (!ready)
    {
        ImGui::TextDisabled("%s", layer == nullptr ? whyNotEditable(state) : "Select Gaussians first (Select window)");
    }

    if (ImGui::Checkbox("Live preview", &tf.livePreview))
    {
        if (!tf.livePreview)
        {
            dropPreview(state, renderer, ui);
        }
        else if (ready)
        {
            previewOrDrop(state, renderer, ui, tf.params);
        }
    }
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("Show the transform on the layer as you edit it. Apply makes it permanent.");
    }

    // Any drag in progress marks the scene as interacting (the renderer keeps its
    // conservative bounds); when it ends, the exact bounds come back.
    bool changed = false;
    bool anyActive = false;
    bool endedEdit = false;

    ImGui::BeginDisabled(!ready);
    int pivot = static_cast<int>(tf.params.pivot);
    if (ImGui::Combo("Pivot", &pivot, kPivotNames, IM_ARRAYSIZE(kPivotNames)))
    {
        tf.params.pivot = static_cast<PivotMode>(pivot);
        changed = true;
    }
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("The point the rotation and scale turn about.");
    }
    if (ImGui::DragFloat3("Translate", &tf.params.translation.x, 0.01f))
    {
        changed = true;
    }
    anyActive |= ImGui::IsAnyItemActive();
    endedEdit |= ImGui::IsItemDeactivatedAfterEdit();
    if (ImGui::DragFloat3("Rotate (deg)", &tf.params.rotationDegrees.x, 0.1f))
    {
        changed = true;
    }
    anyActive |= ImGui::IsAnyItemActive();
    endedEdit |= ImGui::IsItemDeactivatedAfterEdit();
    if (ImGui::DragFloat("Scale", &tf.params.scale, 0.005f, 1e-4f, 1e6f, "%.4f"))
    {
        changed = true;
    }
    anyActive |= ImGui::IsItemActive();
    endedEdit |= ImGui::IsItemDeactivatedAfterEdit();
    ImGui::EndDisabled();

    if (anyActive)
    {
        state.edit.interacting = true;
    }
    else if (state.edit.interacting || endedEdit)
    {
        state.edit.interacting = false;
        state.sceneDirty = true;
    }

    if (changed)
    {
        tf.dirtyFields = true;
        if (tf.livePreview && ready)
        {
            previewOrDrop(state, renderer, ui, tf.params);
        }
    }
    if (tf.dirtyFields && !tf.livePreview)
    {
        ImGui::TextDisabled("Press Apply to transform the selection.");
    }

    ImGui::BeginDisabled(!ready || isIdentityParams(tf.params));
    if (ImGui::Button("Apply"))
    {
        bool committed = false;
        runAction(ui, [&]() { commitTransform(state, renderer, tf.params); committed = true; });
        if (committed)
        {
            resetTransformFields(tf);
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!ready);
    if (ImGui::Button("Reset fields"))
    {
        bool canceled = false;
        runAction(ui, [&]() { cancelTransformPreview(state, renderer); canceled = true; });
        if (canceled)
        {
            resetTransformFields(tf);
        }
    }
    ImGui::EndDisabled();
    ImGui::End();
}

// The History window: every undo step in order, with the cursor between the applied steps
// (normal text) and the undone ones (greyed). The row at the cursor is selected. A click
// moves the cursor to that row's position, undoing or redoing as needed; jumpToHistory()
// cancels a live transform preview first.
void drawHistoryWindow(StudioState & state, Renderer & renderer, UiState & ui)
{
    if (!ui.historyOpen)
    {
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(800.0f, 32.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(300.0f, 330.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("History", &ui.historyOpen);

    const EditHistory & history = state.edit.history;
    const std::size_t count = history.size();
    const std::size_t cursor = history.cursor();
    const auto jumpTo = [&](std::size_t index)
    {
        runAction(ui, [&]() { jumpToHistory(state, renderer, index); });
    };

    // The list scrolls; the footer below it stays in view.
    const float footerHeight = ImGui::GetTextLineHeightWithSpacing() * 2.0f
                               + ImGui::GetFrameHeightWithSpacing() * 2.0f + ImGui::GetStyle().ItemSpacing.y * 2.0f
                               + 1.0f;
    if (ImGui::BeginChild("##history_list", ImVec2(0.0f, -footerHeight), ImGuiChildFlags_Borders))
    {
        const float sizeWidth = ImGui::CalcTextSize("0000.0 KB").x + ImGui::GetStyle().CellPadding.x * 2.0f;
        if (ImGui::BeginTable("##history_rows", 2, ImGuiTableFlags_RowBg))
        {
            ImGui::TableSetupColumn("Step", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, sizeWidth);

            // Position 0: before the first command.
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (ImGui::Selectable("(initial state)", cursor == 0, ImGuiSelectableFlags_SpanAllColumns))
            {
                jumpTo(0);
            }

            // Entry i sits at position i + 1: the cursor is after it when it is applied.
            for (std::size_t i = 0; i < count; ++i)
            {
                const bool applied = i < cursor;
                ImGui::PushID(static_cast<int>(i));
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                if (!applied)
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                }
                if (ImGui::Selectable(history.label(i).c_str(), cursor == i + 1, ImGuiSelectableFlags_SpanAllColumns))
                {
                    jumpTo(i + 1);
                }

                ImGui::TableSetColumnIndex(1);
                char size[32];
                std::snprintf(size, sizeof(size), "%.1f KB", static_cast<double>(history.entryBytes(i)) / kKilobyte);
                const float textWidth = ImGui::CalcTextSize(size).x;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - textWidth);
                ImGui::TextUnformatted(size);
                if (!applied)
                {
                    ImGui::PopStyleColor();
                }
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();

    ImGui::Separator();
    ImGui::Text("%zu entries, cursor %zu", count, cursor);
    if (history.evictedCount() > 0)
    {
        ImGui::TextDisabled("evicted: %llu", static_cast<unsigned long long>(history.evictedCount()));
    }
    const double used = static_cast<double>(history.bytesUsed());
    const double budget = static_cast<double>(history.budget());
    const float fraction = budget > 0.0 ? static_cast<float>(std::min(1.0, used / budget)) : 0.0f;
    char memory[64];
    std::snprintf(memory, sizeof(memory), "%.1f MB of %.1f MB", used / kMegabyte, budget / kMegabyte);
    ImGui::ProgressBar(fraction, ImVec2(-FLT_MIN, 0.0f), memory);

    // The same actions as the Edit menu's Undo and Redo.
    const bool canUndo = history.canUndo();
    const bool canRedo = history.canRedo();
    ImGui::BeginDisabled(!canUndo);
    if (ImGui::Button("Undo"))
    {
        runAction(ui, [&]() { undo(state, renderer); });
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!canRedo);
    if (ImGui::Button("Redo"))
    {
        runAction(ui, [&]() { redo(state, renderer); });
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(count == 0);
    if (ImGui::Button("Clear history"))
    {
        clearEditHistory(state);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    {
        ImGui::SetTooltip("Forgets every undo step. Edits already made stay.");
    }
    ImGui::EndDisabled();
    ImGui::End();
}

// --- Viewport overlay ---------------------------------------------------------

// DisplayFramebufferScale (framebuffer pixels per window pixel), never zero.
ImVec2 framebufferScaleOf(const ImGuiIO & io)
{
    ImVec2 scale = io.DisplayFramebufferScale;
    if (!(scale.x > 0.0f))
    {
        scale.x = 1.0f;
    }
    if (!(scale.y > 0.0f))
    {
        scale.y = 1.0f;
    }
    return scale;
}

// Projects a world point into window pixels with the forward pass's camera. False for a
// point behind the camera (or one that does not project).
bool projectToWindow(const glm::dvec3 & point, const CameraUniforms & camera, const ImVec2 & scale, ImVec2 & out)
{
    glm::dvec2 pixel(0.0);
    double depth = 0.0;
    if (!projectToPixels(point, camera, pixel, depth))
    {
        return false;
    }
    out = ImVec2(static_cast<float>(pixel.x / scale.x), static_cast<float>(pixel.y / scale.y));
    return true;
}

// A wireframe segment; skipped when either end does not project.
void drawWireSegment(ImDrawList * draw, const glm::dvec3 & a, const glm::dvec3 & b, const CameraUniforms & camera,
                     const ImVec2 & scale)
{
    ImVec2 pa(0.0f, 0.0f);
    ImVec2 pb(0.0f, 0.0f);
    if (projectToWindow(a, camera, scale, pa) && projectToWindow(b, camera, scale, pb))
    {
        draw->AddLine(pa, pb, kSelectColor, 1.5f);
    }
}

// The twelve edges of the axis-aligned box `center` +- `halfExtents`.
void drawBoxWire(ImDrawList * draw, const glm::vec3 & center, const glm::vec3 & halfExtents,
                 const CameraUniforms & camera, const ImVec2 & scale)
{
    const glm::dvec3 c(center);
    const glm::dvec3 h(halfExtents);
    glm::dvec3 corners[8];
    for (int i = 0; i < 8; ++i)
    {
        corners[i] = c + glm::dvec3((i & 1) != 0 ? h.x : -h.x, (i & 2) != 0 ? h.y : -h.y, (i & 4) != 0 ? h.z : -h.z);
    }
    for (int i = 0; i < 8; ++i)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const int bit = 1 << axis;
            if ((i & bit) == 0)
            {
                drawWireSegment(draw, corners[i], corners[i | bit], camera, scale);
            }
        }
    }
}

// Three great circles of the sphere `center`, `radius`, 48 segments each.
void drawSphereWire(ImDrawList * draw, const glm::vec3 & center, float radius, const CameraUniforms & camera,
                    const ImVec2 & scale)
{
    constexpr int kSegments = 48;
    constexpr double kTwoPi = 6.283185307179586;
    const glm::dvec3 c(center);
    const double r = static_cast<double>(radius);
    // Each circle is spanned by two orthogonal unit axes: XY, YZ and XZ.
    const glm::dvec3 spans[3][2] = {
        {glm::dvec3(1.0, 0.0, 0.0), glm::dvec3(0.0, 1.0, 0.0)},
        {glm::dvec3(0.0, 1.0, 0.0), glm::dvec3(0.0, 0.0, 1.0)},
        {glm::dvec3(1.0, 0.0, 0.0), glm::dvec3(0.0, 0.0, 1.0)},
    };
    for (const auto & span : spans)
    {
        glm::dvec3 previous = c + r * span[0];
        for (int s = 1; s <= kSegments; ++s)
        {
            const double t = kTwoPi * static_cast<double>(s) / static_cast<double>(kSegments);
            const glm::dvec3 next = c + r * (std::cos(t) * span[0] + std::sin(t) * span[1]);
            drawWireSegment(draw, previous, next, camera, scale);
            previous = next;
        }
    }
}

// The viewport overlay: the Rectangle drag (start, rubber band, release), the Box and
// Sphere wireframes, and the "Selected N" label of the active layer.
void drawSelectionOverlay(StudioState & state, Renderer & renderer, UiState & ui)
{
    const ImGuiIO & io = ImGui::GetIO();
    SelectUi & sel = ui.select;
    ImDrawList * draw = ImGui::GetForegroundDrawList();
    const ImVec2 scale = framebufferScaleOf(io);
    const ImVec2 mouse = ImGui::GetMousePos();
    ProjectLayer * layer = editableLayer(state);

    if (sel.tool == SelectTool::Rectangle)
    {
        if (sel.dragging)
        {
            if (!sel.rectangleArmed || ImGui::IsKeyPressed(ImGuiKey_Escape))
            {
                sel.dragging = false;
            }
            else if (ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            {
                sel.dragging = false;
                const float dx = mouse.x - sel.dragStart.x;
                const float dy = mouse.y - sel.dragStart.y;
                if (std::fabs(dx) >= kClickSlop || std::fabs(dy) >= kClickSlop)
                {
                    SelectOp op = selectOpOf(sel.op);
                    if (io.KeyShift)
                    {
                        op = SelectOp::Add;
                    }
                    else if (io.KeyCtrl)
                    {
                        op = SelectOp::Subtract;
                    }
                    const glm::vec2 cornerA(sel.dragStart.x * scale.x, sel.dragStart.y * scale.y);
                    const glm::vec2 cornerB(mouse.x * scale.x, mouse.y * scale.y);
                    runSelectionAction(state, ui, [&]() { selectRectangle(state, renderer, op, cornerA, cornerB); });
                }
            }
            else
            {
                const ImVec2 lo(std::min(sel.dragStart.x, mouse.x), std::min(sel.dragStart.y, mouse.y));
                const ImVec2 hi(std::max(sel.dragStart.x, mouse.x), std::max(sel.dragStart.y, mouse.y));
                draw->AddRectFilled(lo, hi, kSelectFill);
                draw->AddRect(lo, hi, kSelectColor, 0.0f, 0, 1.5f);
            }
        }
        else if (sel.rectangleArmed && !io.WantCaptureMouse && !io.KeyAlt && !ui.gizmo.claimsMouse
                 && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
        {
            sel.dragging = true;
            sel.dragStart = mouse;
        }
    }
    else if (sel.open && layer != nullptr)
    {
        // The wireframe is projected with the last completed frame's camera; with no
        // frame yet there is nothing to project through, so nothing is drawn.
        CameraUniforms camera{};
        bool haveCamera = true;
        try
        {
            camera = renderer.lastForwardCamera();
        }
        catch (const std::exception &)
        {
            haveCamera = false;
        }
        if (haveCamera)
        {
            if (sel.tool == SelectTool::Box)
            {
                drawBoxWire(draw, sel.boxCenter, sel.boxHalfExtents, camera, scale);
            }
            else
            {
                drawSphereWire(draw, sel.sphereCenter, sel.sphereRadius, camera, scale);
            }
        }
    }

    if (layer != nullptr)
    {
        char text[32];
        std::snprintf(text, sizeof(text), "Selected %u",
                      static_cast<unsigned int>(selectedCountOfActiveLayer(state)));
        const ImGuiViewport * viewport = ImGui::GetMainViewport();
        const ImVec2 pos(viewport->Pos.x + 12.0f, viewport->Pos.y + ImGui::GetFrameHeight() + 6.0f);
        const ImVec2 size = ImGui::CalcTextSize(text);
        draw->AddRectFilled(ImVec2(pos.x - 4.0f, pos.y - 2.0f), ImVec2(pos.x + size.x + 4.0f, pos.y + size.y + 2.0f),
                            IM_COL32(0, 0, 0, 160), 3.0f);
        draw->AddText(pos, IM_COL32(255, 255, 255, 255), text);
    }
}

// --- Transform gizmo: frame, drag and drawing -------------------------------------------

// True when the mouse is over the scene: inside the window and not over a window or a popup.
bool viewportHovered(const ImGuiIO & io)
{
    return io.MousePos.x >= 0.0f && io.MousePos.y >= 0.0f && io.MousePos.x < io.DisplaySize.x
           && io.MousePos.y < io.DisplaySize.y && !io.WantCaptureMouse;
}

// The mouse in framebuffer pixels, the Camera's units.
glm::dvec2 mouseInFramebuffer(const ImGuiIO & io, const ImVec2 & scale)
{
    return glm::dvec2(static_cast<double>(io.MousePos.x) * static_cast<double>(scale.x),
                      static_cast<double>(io.MousePos.y) * static_cast<double>(scale.y));
}

// The gizmo camera of `camera` at the window's DPI scale; nullopt when the camera is not usable yet.
std::optional<GizmoCamera> gizmoCameraOf(const Camera & camera, const ImVec2 & scale)
{
    try
    {
        return makeGizmoCamera(camera, static_cast<double>(scale.x));
    }
    catch (const std::exception &)
    {
        return std::nullopt;
    }
}

// The frame with its handle radius set for the window's DPI scale (kGizmoRadiusPx times the scale).
GizmoFrame frameWithRadius(const GizmoFrame & frame, const ImVec2 & scale)
{
    GizmoFrame out = frame;
    out.radiusPx = kGizmoRadiusPx * static_cast<double>(scale.x);
    return out;
}

bool sameGizmoTarget(const GizmoTarget & a, const GizmoTarget & b)
{
    return a.kind == b.kind && a.layerId == b.layerId && a.instance == b.instance;
}

// True for a mesh instance target. Always false without instance editing.
bool isInstanceTarget(const GizmoTarget & target)
{
#if SABERCAT_STUDIO_INSTANCE_EDITING
    return target.kind == GizmoTargetKind::MeshInstance;
#else
    (void)target;
    return false;
#endif
}

// True when the target's layer exists and is locked: its gizmo is drawn gray and is not pickable.
bool targetLocked(const StudioState & state, const GizmoTarget & target)
{
    const ProjectLayer * layer = findLayerById(state, target.layerId);
    return layer != nullptr && layer->locked;
}

// The frame of a locked target, drawn gray: the layer's origin, along its axes in Local space.
bool lockedGizmoFrame(const StudioState & state, const GizmoTarget & target, GizmoSpace space, GizmoFrame & frame)
{
    const ProjectLayer * layer = findLayerById(state, target.layerId);
    if (layer == nullptr)
    {
        return false;
    }
    const glm::vec3 translation = layer->isMesh() ? layer->mesh->placement.translation : layer->transform.translation;
    const glm::quat rotation = layer->isMesh() ? layer->mesh->placement.rotation : layer->transform.rotation;
    frame = GizmoFrame{};
    frame.pivot = glm::dvec3(translation);
    frame.axes = space == GizmoSpace::Local ? glm::dmat3(glm::mat3_cast(glm::dquat(rotation))) : glm::dmat3(1.0);
    return true;
}

// The line that names the gizmo target, for the Gizmo window.
std::string gizmoTargetLabel(const StudioState & state, const GizmoTarget & target)
{
    if (target.kind == GizmoTargetKind::None)
    {
        return "Gizmo target: none. Pick a layer in the Layers window.";
    }
    if (target.kind == GizmoTargetKind::Light)
    {
        if (target.instance < 0 || static_cast<std::size_t>(target.instance) >= state.relight.lights.size())
        {
            return "Gizmo target: none (the light is gone).";
        }
        static const char * const kTypeNames[] = {"Directional", "Point", "Rect"};
        const int type = static_cast<int>(state.relight.lights[static_cast<std::size_t>(target.instance)].type);
        return "Gizmo target: Light " + std::to_string(target.instance + 1) + " (" + kTypeNames[type] + ")";
    }
    const ProjectLayer * layer = findLayerById(state, target.layerId);
    if (layer == nullptr)
    {
        return "Gizmo target: none (the layer is gone).";
    }
    const std::string name = layer->name.empty() ? std::string("(unnamed)") : layer->name;
    if (target.kind == GizmoTargetKind::SplatLayer)
    {
        return "Gizmo target: Layer '" + name + "'";
    }
    if (target.kind == GizmoTargetKind::Selection)
    {
        return "Gizmo target: Selection of '" + name + "'";
    }
    if (target.kind == GizmoTargetKind::MeshLayer)
    {
        return "Gizmo target: Mesh layer '" + name + "'";
    }
    if (isInstanceTarget(target))
    {
        return "Gizmo target: Instance " + std::to_string(target.instance) + " of '" + name + "'";
    }
    return "Gizmo target: none.";
}

// Rebuilds the cached frame when its inputs changed (GizmoUi). Not called during a drag: the drag
// keeps the frame it began with. A centroid frame (a selection or an instance) is kept until the
// target, space, pivot mode or the edit history changes, or a drag ends. Every recorded edit, undo
// and redo moves the history, so a changed centroid is seen. Other frames are rebuilt each frame.
void refreshGizmoBuild(StudioState & state, Renderer & renderer, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    const PivotMode pivot = ui.transform.params.pivot;
    const EditHistory & history = state.edit.history;
    const bool keyChanged = !g.buildValid || !sameGizmoTarget(g.buildTarget, g.target)
                            || g.buildSpace != g.space || g.buildPivot != pivot;
    const bool historyChanged = history.size() != g.buildHistorySize || history.cursor() != g.buildHistoryCursor
                                || history.evictedCount() != g.buildEvicted;
    const bool full = keyChanged || historyChanged || g.buildDirty;
    const bool centroid = pivot == PivotMode::SelectionCentroid
                          && (g.target.kind == GizmoTargetKind::Selection || isInstanceTarget(g.target));
    if (full)
    {
        g.buildValid = true;
        g.buildDirty = false;
        g.buildTarget = g.target;
        g.buildSpace = g.space;
        g.buildPivot = pivot;
        g.buildHistorySize = history.size();
        g.buildHistoryCursor = history.cursor();
        g.buildEvicted = history.evictedCount();
        try
        {
            g.snapBounds = currentUnionBounds(state, renderer);
        }
        catch (const std::exception &)
        {
            g.snapBounds = SceneBounds{};
        }
    }
    else if (centroid)
    {
        return;
    }
    try
    {
        g.build = buildGizmoFrame(state, renderer, g.target, g.space, pivot, &g.snapBounds);
    }
    catch (const std::exception & e)
    {
        g.build = GizmoBuild{};
        g.build.reason = e.what();
    }
}

// True when two deltas are the same total, so the state needs no new write.
bool sameDelta(const GizmoDelta & a, const GizmoDelta & b)
{
    for (int i = 0; i < 3; ++i)
    {
        if (a.rotation[i] != b.rotation[i] || a.scaleAxes[i] != b.scaleAxes[i])
        {
            return false;
        }
    }
    return a.scale == b.scale && a.translation == b.translation && a.angleDeg == b.angleDeg
           && a.factor == b.factor && a.distance == b.distance;
}

// Starts a drag on `handle`: the core drag first, then the session on the target. Leaves no drag
// when either refuses.
void beginGizmoDrag(StudioState & state, Renderer & renderer, UiState & ui, GizmoHandle handle,
                    const GizmoFrame & frame, const GizmoCamera & camera, glm::dvec2 mouse)
{
    GizmoUi & g = ui.gizmo;
    if (!beginDrag(g.drag, frame, handle, mouse, camera))
    {
        return;
    }
    try
    {
        if (g.session.begin(state, g.target, frame))
        {
            g.applied = GizmoDelta{};
            return;
        }
    }
    catch (const std::exception & e)
    {
        reportError(ui, e.what());
    }
    cancelDrag(g.drag);
}

// Writes the drag's total for this frame (the mouse, with Ctrl snapping) through the session.
void updateGizmoDrag(StudioState & state, Renderer & renderer, UiState & ui, const ImGuiIO & io,
                     const ImVec2 & scale)
{
    GizmoUi & g = ui.gizmo;
    GizmoSnap snap;
    snap.enabled = io.KeyCtrl;
    snap.translateStep = g.build.translateStep;
    GizmoDelta delta;
    if (!updateDrag(g.drag, mouseInFramebuffer(io, scale), snap, delta) || sameDelta(delta, g.applied))
    {
        return;
    }
    try
    {
        g.session.update(state, renderer, delta);
        g.applied = delta;
    }
    catch (const std::exception & e)
    {
        reportError(ui, e.what());
        cancelGizmoDrag(state, renderer, ui);
    }
}

// Ends the drag with the value it has: the session records one step when the value changed.
void commitGizmoDrag(StudioState & state, Renderer & renderer, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    try
    {
        g.session.commit(state, renderer);
    }
    catch (const std::exception & e)
    {
        reportError(ui, e.what());
    }
    commitDrag(g.drag);
    g.applied = GizmoDelta{};
    g.buildDirty = true;
}

// The gizmo's plain keys: W, R and S set the mode and X toggles World and Local. They need the
// viewport hovered, no text field, and no Ctrl or Alt, so the chords keep their meaning.
void handleGizmoKeys(UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    const ImGuiIO & io = ImGui::GetIO();
    if (io.WantTextInput || io.KeyCtrl || io.KeyAlt || ui.dialog.pending()
        || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) || !viewportHovered(io))
    {
        return;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_W, false))
    {
        g.mode = GizmoMode::Move;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_R, false))
    {
        g.mode = GizmoMode::Rotate;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_S, false))
    {
        g.mode = GizmoMode::Scale;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_X, false))
    {
        g.space = g.space == GizmoSpace::World ? GizmoSpace::Local : GizmoSpace::World;
    }
}

// The light icons over the viewport, one per light of the Relight panel; the targeted light is drawn
// brighter. A directional light's icon sits at the scene's center, its anchor for the gizmo.
void drawLightIcons(const StudioState & state, const Renderer & renderer, const UiState & ui)
{
    if (state.relight.lights.empty())
    {
        return;
    }
    const std::optional<GizmoCamera> camera = gizmoCameraOf(ui.gizmo.camera, framebufferScaleOf(ImGui::GetIO()));
    if (!camera)
    {
        return;
    }
    const SceneBounds bounds = app::relightSceneBounds(renderer);
    const glm::dvec3 anchor = bounds.valid ? glm::dvec3(bounds.focusCenter) : glm::dvec3(0.0);
    const bool targeted = ui.gizmo.target.kind == GizmoTargetKind::Light;
    for (std::size_t i = 0; i < state.relight.lights.size(); ++i)
    {
        const Light & light = state.relight.lights[i];
        LightIconRequest request;
        request.directional = light.type == LightType::Directional;
        request.position = request.directional ? anchor : glm::dvec3(light.position);
        request.direction = glm::dvec3(light.direction);
        request.selected = targeted && ui.gizmo.target.instance == static_cast<int>(i);
        drawLightIcon(*camera, request);
    }
}

// The gizmo over the viewport. While a drag runs, its handle with the readout. Otherwise the mode's
// handles, the hovered one highlighted, and for a locked target the handles drawn gray.
void drawGizmoOverlay(StudioState & state, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    const ImGuiIO & io = ImGui::GetIO();
    const ImVec2 scale = framebufferScaleOf(io);
    GizmoDrawRequest request;
    request.mode = g.mode;
    if (g.drag.active)
    {
        request.frame = frameWithRadius(g.drag.frame, scale);
        request.camera = g.drag.camera;
        request.highlighted = g.drag.handle;
        request.dragging = true;
        request.delta = &g.applied;
        drawGizmo(request);
        return;
    }
    const std::optional<GizmoCamera> camera = gizmoCameraOf(g.camera, scale);
    if (!camera)
    {
        return;
    }
    request.camera = *camera;
    if (g.build.available)
    {
        request.frame = frameWithRadius(g.build.frame, scale);
        request.highlighted = g.hovered;
    }
    else
    {
        GizmoFrame locked;
        if (!targetLocked(state, g.target) || !lockedGizmoFrame(state, g.target, g.space, locked))
        {
            return;
        }
        request.frame = frameWithRadius(locked, scale);
        request.locked = true;
    }
    drawGizmo(request);
}

// The Gizmo window: the target and why it is unavailable, the mode and space, the pivot (the
// Transform window's PivotMode, shared), and the snap steps.
void drawGizmoWindow(StudioState & state, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    if (!g.open)
    {
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(800.0f, 370.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(300.0f, 0.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Gizmo", &g.open);

    ImGui::TextUnformatted(gizmoTargetLabel(state, g.target).c_str());
    const bool locked = targetLocked(state, g.target);
    if (locked)
    {
        ImGui::TextDisabled("The layer is locked: the gizmo is gray and cannot be dragged.");
    }
    else if (!g.build.available && !g.build.reason.empty() && g.target.kind != GizmoTargetKind::None)
    {
        ImGui::TextDisabled("Not available: %s", g.build.reason.c_str());
    }
    ImGui::Separator();

    ImGui::BeginDisabled(g.drag.active);
    if (ImGui::RadioButton("Move", g.mode == GizmoMode::Move))
    {
        g.mode = GizmoMode::Move;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Rotate", g.mode == GizmoMode::Rotate))
    {
        g.mode = GizmoMode::Rotate;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Scale", g.mode == GizmoMode::Scale))
    {
        g.mode = GizmoMode::Scale;
    }
    if (ImGui::RadioButton("World", g.space == GizmoSpace::World))
    {
        g.space = GizmoSpace::World;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Local", g.space == GizmoSpace::Local))
    {
        g.space = GizmoSpace::Local;
    }
    ImGui::TextUnformatted("Pivot (shared with the Transform window):");
    const int pivot = static_cast<int>(ui.transform.params.pivot);
    for (int i = 0; i < IM_ARRAYSIZE(kPivotNames); ++i)
    {
        if (ImGui::RadioButton(kPivotNames[i], pivot == i))
        {
            ui.transform.params.pivot = static_cast<PivotMode>(i);
        }
    }
    ImGui::EndDisabled();

    ImGui::Separator();
    if (g.build.translateStep > 0.0)
    {
        ImGui::TextDisabled("Hold Ctrl to snap: 15 deg, scale 2^0.1, move %.4g units.", g.build.translateStep);
    }
    else
    {
        ImGui::TextDisabled("Hold Ctrl to snap: 15 deg and scale 2^0.1 (no move step: no scene bounds).");
    }
    ImGui::TextDisabled("W move, R rotate, S scale, X world or local, with the viewport hovered.");
    ImGui::TextDisabled("Esc cancels a drag. Ctrl+Z also cancels a drag.");
    ImGui::End();
}

} // namespace

// Cancels an active gizmo drag: the start value is restored and nothing is recorded.
void cancelGizmoDrag(StudioState & state, Renderer & renderer, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    if (!g.drag.active)
    {
        return;
    }
    try
    {
        g.session.cancel(state, renderer);
    }
    catch (const std::exception & e)
    {
        reportError(ui, e.what());
    }
    cancelDrag(g.drag);
    g.applied = GizmoDelta{};
    g.buildDirty = true;
}

bool gizmoBeginFrame(StudioState & state, Renderer & renderer, UiState & ui)
{
    GizmoUi & g = ui.gizmo;
    const ImGuiIO & io = ImGui::GetIO();
    const ImVec2 scale = framebufferScaleOf(io);
    g.consumeUndoKeys = false;
    g.hovered = GizmoHandle::None;
    g.claimsMouse = false;

    retargetFromInspector(state, ui);
    retargetFromLightPanel(state, ui);

    // During a drag, Esc, the edit chords and Ctrl+Z or Ctrl+Y end it first, then the key acts.
    // Ctrl+Z and Ctrl+Y are consumed, so the undo does not also run this frame.
    const bool undoChord = ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)
                           || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y)
                           || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z);
    if (g.drag.active)
    {
        const bool editChord = ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsKeyPressed(ImGuiKey_Delete)
                               || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_A)
                               || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_A)
                               || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_I)
                               || ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_D);
        if (undoChord || editChord)
        {
            cancelGizmoDrag(state, renderer, ui);
            g.consumeUndoKeys = undoChord;
        }
    }
    else
    {
        handleGizmoKeys(ui);
    }

    // A drag runs while the left button is down; a release, or one missed outside the window,
    // commits it. A drag holds the left button, so the orbit waits.
    if (g.drag.active)
    {
        if (missedRelease(g.drag, ImGui::IsMouseDown(ImGuiMouseButton_Left)))
        {
            commitGizmoDrag(state, renderer, ui);
            return false;
        }
        updateGizmoDrag(state, renderer, ui, io, scale);
        g.claimsMouse = true;
        return true;
    }

    // Not dragging: find the handle under the mouse with the last forward's camera, and start a drag
    // on a press. The frame is refreshed first, so the drawn gizmo and the hit test agree.
    refreshGizmoBuild(state, renderer, ui);
    if (!g.hasLastCamera || !g.build.available || !viewportHovered(io))
    {
        return false;
    }
    const std::optional<GizmoCamera> camera = gizmoCameraOf(g.lastCamera, scale);
    if (!camera)
    {
        return false;
    }
    const GizmoFrame frame = frameWithRadius(g.build.frame, scale);
    const glm::dvec2 mouse = mouseInFramebuffer(io, scale);
    g.hovered = hitTest(frame, g.mode, *camera, mouse);
    if (g.hovered == GizmoHandle::None)
    {
        return false;
    }
    g.claimsMouse = true;
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left))
    {
        beginGizmoDrag(state, renderer, ui, g.hovered, frame, *camera, mouse);
    }
    return true;
}

namespace
{

void drawDialogs(StudioState & state, Renderer & renderer, UiState & ui)
{
    // Path entry: one modal for every "type a path" action.
    if (ui.openPathPopup)
    {
        ImGui::OpenPopup(kPathPopup);
        ui.openPathPopup = false;
    }
    if (ImGui::BeginPopupModal(kPathPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted(purposeText(ui.pathPurpose));
        // Browse fills the box from a native dialog; OK then confirms the path.
        // Both wait while a dialog is open (the box itself stays editable).
        const bool busy = ui.dialog.pending();
        ImGui::SetNextItemWidth(400.0f);
        const bool enter = ImGui::InputText("##path", ui.pathBuffer, sizeof(ui.pathBuffer),
                                            ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        ImGui::BeginDisabled(busy);
#ifdef _WIN32
        // Browse is a Windows control: the native dialogs are unavailable elsewhere.
        if (ImGui::Button("Browse...", ImVec2(110.0f, 0.0f)))
        {
            startDialogFor(state, ui, ui.pathPurpose, DialogUse::PathBox);
        }
        ImGui::SameLine();
#endif
        const bool ok = (ImGui::Button("OK", ImVec2(110.0f, 0.0f)) || enter) && !busy;
        ImGui::EndDisabled();
        ImGui::SameLine();
        const bool cancel = ImGui::Button("Cancel", ImVec2(110.0f, 0.0f));
        if (ui.pathPurpose == PathPurpose::OpenProject || ui.pathPurpose == PathPurpose::SaveAs)
        {
            ImGui::TextDisabled("A .sabercat project file.");
        }
        else if (ui.pathPurpose == PathPurpose::AddLayer)
        {
            ImGui::TextDisabled(".ply .splat .spz .ksplat .sog .gltf .glb, or a cloud-v1 manifest.json");
        }
        if (ok && ui.pathBuffer[0] != '\0')
        {
            const std::string path = ui.pathBuffer;
            ImGui::CloseCurrentPopup();
            confirmPath(state, renderer, ui, ui.pathPurpose, path);
        }
        else if (cancel)
        {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (ui.openDiscardPopup)
    {
        ImGui::OpenPopup(kDiscardPopup);
        ui.openDiscardPopup = false;
    }
    if (ImGui::BeginPopupModal(kDiscardPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted("The project has unsaved changes. Discard them?");
        if (ImGui::Button("Yes", ImVec2(120.0f, 0.0f)))
        {
            const PendingAction action = ui.pending;
            ui.pending = PendingAction::None;
            ImGui::CloseCurrentPopup();
            switch (action)
            {
            case PendingAction::NewProject:
                dropPreview(state, renderer, ui);
                newProject(state);
                break;
            case PendingAction::OpenProject:
            {
                const std::string path = ui.pendingOpenPath;
                runAction(ui, [&]() { openProject(state, renderer, path); });
                break;
            }
            case PendingAction::Quit:
                ui.quitConfirmed = true;
                break;
            case PendingAction::None:
                break;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("No", ImVec2(120.0f, 0.0f)))
        {
            ui.pending = PendingAction::None;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (ui.openAssociationPopup)
    {
        ImGui::OpenPopup(kAssociationPopup);
        ui.openAssociationPopup = false;
    }
    if (ImGui::BeginPopupModal(kAssociationPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted("The .sabercat files now open with another copy of Studio or another program.");
        ImGui::TextUnformatted("They will open with this copy instead.");
        if (ImGui::Button("Yes", ImVec2(120.0f, 0.0f)))
        {
            ImGui::CloseCurrentPopup();
            registerThisCopy(ui);
        }
        ImGui::SameLine();
        if (ImGui::Button("No", ImVec2(120.0f, 0.0f)))
        {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (ui.openRenamePopup)
    {
        ImGui::OpenPopup(kRenamePopup);
        ui.openRenamePopup = false;
    }
    if (ImGui::BeginPopupModal(kRenamePopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::InputText("Name", ui.nameBuffer, sizeof(ui.nameBuffer));
        if (ImGui::Button("OK", ImVec2(120.0f, 0.0f)))
        {
            // The layer is found by the id it had when the popup opened; a layer
            // that is gone (or moved) is not renamed by index.
            const int index = indexOfLayerId(state, ui.renameLayerId);
            if (index >= 0)
            {
                renameLayer(state, index, ui.nameBuffer);
            }
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f)))
        {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (ui.openErrorPopup)
    {
        ImGui::OpenPopup(kErrorPopup);
        ui.openErrorPopup = false;
    }
    if (ImGui::BeginPopupModal(kErrorPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::PushTextWrapPos(480.0f);
        ImGui::TextWrapped("%s", ui.errorMessage.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::Button("OK", ImVec2(120.0f, 0.0f)))
        {
            ui.errorMessage.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

} // namespace

void reportError(UiState & ui, const std::string & message)
{
    Logger::error("Studio: " + message);
    ui.errorMessage = message;
    ui.openErrorPopup = true;
}

void requestNewProject(StudioState & state, Renderer & renderer, UiState & ui)
{
    if (state.dirty)
    {
        ui.pending = PendingAction::NewProject;
        ui.openDiscardPopup = true;
        return;
    }
    dropPreview(state, renderer, ui);
    newProject(state);
}

void requestOpenProject(StudioState & state, Renderer & renderer, UiState & ui,
                        const std::string & path)
{
    if (state.dirty)
    {
        ui.pending = PendingAction::OpenProject;
        ui.pendingOpenPath = path;
        ui.openDiscardPopup = true;
        return;
    }
    dropPreview(state, renderer, ui);
    runAction(ui, [&]() { openProject(state, renderer, path); });
}

void requestQuit(StudioState & state, UiState & ui)
{
    if (state.dirty)
    {
        ui.pending = PendingAction::Quit;
        ui.openDiscardPopup = true;
        return;
    }
    ui.quitConfirmed = true;
}

void requestAddLayer(StudioState & state, Renderer & renderer, UiState & ui,
                     const std::string & path)
{
    dropPreview(state, renderer, ui);
    runAction(ui, [&]() { addLayerFromFile(state, renderer.sabercatDevice(), path); });
}

void drawStudioUi(StudioState & state, Renderer & renderer, UiState & ui)
{
    // First, so a result that opens a popup or a discard prompt shows this frame.
    pollDialog(state, renderer, ui);
    drawMenuBar(state, renderer, ui);
    drawLayersWindow(state, renderer, ui);
    drawInspectorWindow(state, ui);
    drawViewportWindow(state, renderer, ui);
    drawSelectWindow(state, renderer, ui);
    drawTransformWindow(state, renderer, ui);
    drawGizmoWindow(state, ui);
    drawHistoryWindow(state, renderer, ui);
    drawRelightPanel(renderer, state.relight, true);
    // After the windows, so the overlay sits on top and the mouse state reflects them.
    drawLightIcons(state, renderer, ui);
    drawGizmoOverlay(state, ui);
    drawSelectionOverlay(state, renderer, ui);
    app::drawAboutWindow(ui.aboutOpen, ui.systemInfo, ui.aboutLogo);
    drawDialogs(state, renderer, ui);
}

} // namespace sabercat::studio
