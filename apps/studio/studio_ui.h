// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Sabercat Studio's Dear ImGui surface: the main menu, the Layers and Inspector
// windows, the Viewport window, the Select and Transform windows with their
// viewport overlay, and the modal dialogs (path entry, discard confirmation,
// rename, errors). The UI edits a StudioState and reads the renderer; it never
// touches Vulkan directly.
#pragma once

#include "file_association.h"
#include "file_dialog.h"
#include "gizmo_targets.h"
#include "studio_edit.h"
#include "system_info.h"

#include <imgui.h>

#include "sabercat/project.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace sabercat
{
class Renderer;
} // namespace sabercat

struct GLFWwindow;

namespace sabercat::studio
{

struct StudioState;

// What the path dialog does with the path once it is confirmed.
enum class PathPurpose
{
    OpenProject,
    SaveAs,
    AddLayer,
    ExportPly,
    ExportGlb,
    ExportSpz,
    LocateMesh, // the file a missing mesh layer is relinked to (UiState::relocateLayerId)
};

// What a finished native dialog's path is for: the path box (Browse in the
// path dialog), or the action the dialog was started for.
enum class DialogUse
{
    None,
    Action,
    PathBox,
};

// What the discard prompt (or a clean quit) does when the user says Yes.
enum class PendingAction
{
    None,
    NewProject,
    OpenProject,
    Quit,
};

// The shape the Select window's tool picks with (the viewport's Rectangle drag, or
// the Box and Sphere fields).
enum class SelectTool
{
    Rectangle,
    Box,
    Sphere,
};

// The Select window's state: the Box and Sphere fields (world space), the viewport
// drag in progress, and the tool, op and window flags.
struct SelectUi
{
    glm::vec3 boxCenter{0.0f};
    glm::vec3 boxHalfExtents{1.0f};
    glm::vec3 sphereCenter{0.0f};
    float sphereRadius = 1.0f;
    ImVec2 dragStart;                  // window pixels, while dragging
    bool dragging = false;             // a Rectangle drag is in progress
    bool open = true;                  // the Select window is shown
    // Set each frame by the Select window: the Rectangle tool is usable (window open,
    // the active layer editable, no dialog or popup open). The main loop passes it to
    // updateOrbitCamera so Alt-less left drags select instead of orbiting.
    bool rectangleArmed = false;
    SelectTool tool = SelectTool::Rectangle;
    int op = 0; // 0 Replace, 1 Add, 2 Subtract (SelectOp)
};

// The Transform window's state: the fields it edits, and whether they are applied
// live (as a preview) or only on Apply.
struct TransformUi
{
    TransformParams params;
    bool open = true;
    bool livePreview = true;
    bool dirtyFields = false; // a field changed since the last Apply or reset
};

// The Rotation fields' held Euler triple (degrees, XYZ) for one Inspector target: "layer:<id>",
// or "instance:<id>:<index>". The triple is shown while a field is active; it is refreshed from
// the stored quaternion when no field is active, or when the stored quaternion differs bit for
// bit from `quat` (the quaternion the state held when the triple was last read or written).
struct RotationHold
{
    bool valid = false;
    std::string target;
    glm::dquat quat{1.0, 0.0, 0.0, 0.0};
    glm::dvec3 degrees{0.0};
};

// A mesh layer placement drag held across frames (see drawMeshPlacementFields). The uniform
// scale field multiplies the scale the layer had when the field became idle (uniformBase).
struct MeshPlacementHold
{
    bool held = false; // a drag began on `id` and has not ended
    std::string id;
    MeshLayerPlacement before; // the placement when the drag began
    bool uniformActive = false;
    glm::vec3 uniformBase{1.0f};
    float uniformFactor = 1.0f;
};

// A mesh instance edit drag held across frames (the instance fields of the Inspector).
struct MeshInstanceHold
{
    bool held = false; // a drag began on `id`, instance `instance`, and has not ended
    std::string id;
    uint32_t instance = 0;
    std::optional<MeshInstanceOverride> before; // the override when the drag began
};

// The transform gizmo (gizmo.h, gizmo_targets.h, gizmo_draw.h): the mode and space it shows, what it
// acts on, the cached frame of that target, and the drag in progress. Hit tests use the camera of
// the last forward() (lastCamera); the drawing uses this frame's camera, the one forward() gets
// (camera), so the picture and the gizmo agree. A drag holds the camera still (see main.cpp).
struct GizmoUi
{
    bool open = true; // the Gizmo window is shown
    GizmoMode mode = GizmoMode::Move;
    GizmoSpace space = GizmoSpace::World;
    GizmoTarget target; // what the gizmo acts on: set by picks and selection actions
    // The Inspector's selection last frame. A change retargets the gizmo, so an add, move or undo
    // that selects another layer also moves it.
    int seenLayer = -1;
    int seenInstance = -1;
    // The Relight panel's selected light last frame (RelightPanelState::selectedLight).
    int seenLight = -1;

    // The cached frame for `target` (buildGizmoFrame). Costly frames (a selection or instance
    // centroid) are kept until the target, space, pivot mode or the edit history changes, or a drag
    // ends (buildDirty). Other frames are rebuilt each frame, so a field edit moves the gizmo at once.
    GizmoBuild build;
    bool buildValid = false;
    bool buildDirty = true;
    GizmoTarget buildTarget;
    GizmoSpace buildSpace = GizmoSpace::World;
    PivotMode buildPivot = PivotMode::SelectionCentroid;
    std::size_t buildHistorySize = 0;
    std::size_t buildHistoryCursor = 0;
    std::uint64_t buildEvicted = 0;
    SceneBounds snapBounds; // the scene bounds the Ctrl translate snap step comes from

    GizmoSession session; // the adapter that writes the state during a drag
    GizmoDrag drag;       // the core drag state (idle when !drag.active)
    GizmoDelta applied;   // the last delta the session was given; the readout shows it
    GizmoHandle hovered = GizmoHandle::None; // the handle under the mouse, found before the orbit
    // A handle is hovered or a drag runs: the left button is the gizmo's, so the Select rectangle
    // and the orbit wait.
    bool claimsMouse = false;
    bool consumeUndoKeys = false; // Ctrl+Z or Ctrl+Y ended a drag this frame; the undo is skipped

    Camera camera;     // this frame's camera (the one forward() gets)
    Camera lastCamera; // the camera of the last forward(); hit tests use it
    bool hasLastCamera = false;
};

// UI-only state: which dialogs are open, their text buffers, the error to
// show, and the action waiting on the discard prompt.
struct UiState
{
    GLFWwindow * window = nullptr; // owns the native file dialogs; set once at start-up

    // The one native dialog that may be open (it runs off the UI thread). While
    // pending(), the controls that start or act on files are disabled.
    app::AsyncFileDialog dialog;
    PathPurpose dialogPurpose = PathPurpose::OpenProject; // for DialogUse::Action
    DialogUse dialogUse = DialogUse::None;

    std::string errorMessage;    // non-empty: the error modal shows it
    std::string pendingOpenPath; // for PendingAction::OpenProject
    PendingAction pending = PendingAction::None;
    PathPurpose pathPurpose = PathPurpose::OpenProject;
    char pathBuffer[1024] = "";
    char nameBuffer[256] = "";

    // One-shot requests, consumed when the matching popup is opened.
    bool openPathPopup = false;
    bool openDiscardPopup = false;
    bool openRenamePopup = false;
    bool openErrorPopup = false;

    // Set once the user has confirmed quitting; the main loop then closes.
    bool quitConfirmed = false;

    // Help > About is open.
    bool aboutOpen = false;
    // What Help > About shows and copies; filled in once the device is up.
    app::SystemInfoFacts systemInfo;
    // The logo texture for Help > About (AboutLogo::texture); 0 until created.
    ImTextureID aboutLogo = 0;

    // Help > Register / Unregister .sabercat files. The state is read again
    // each time the Help menu opens, and after each change.
    std::wstring exePath; // this executable; set once at start-up
    app::AssociationState association = app::AssociationState::NotRegistered;
    bool helpMenuWasOpen = false;
    bool openAssociationPopup = false; // asks before pointing .sabercat files at this copy
    // The result of the last Help action, shown beside the menu bar.
    std::string statusMessage;

    // The Select and Transform windows (and the viewport overlay they draw).
    SelectUi select;
    TransformUi transform;

    // Window > History is open.
    bool historyOpen = true;

    // The layer the rename popup renames, by id: the list can change while it is open.
    std::string renameLayerId;

    // The Inspector's transform drag, held from the frame it starts until it ends (see
    // drawInspectorWindow). The layer's transform when the drag began, and the layer it
    // began on, by id; the index is where that layer was last seen, and -1 when no drag
    // is held.
    LayerTransform layerTransformBefore;
    int layerTransformBeforeIndex = -1;
    std::string layerTransformBeforeId;

    // The Inspector's Rotation triple, and the held placement and instance drags of the mesh
    // Inspector (see the structs above).
    RotationHold rotationHold;
    MeshPlacementHold meshPlacementHold;
    MeshInstanceHold meshInstanceHold;
    // The mesh layer that Locate... relinks, by id, while its file dialog is open.
    std::string relocateLayerId;

    // The transform gizmo (see GizmoUi).
    GizmoUi gizmo;
};

// Records an error for the error modal and logs it.
void reportError(UiState & ui, const std::string & message);

// File actions. Each one that would discard unsaved changes opens the discard
// prompt instead and runs when the user says Yes.
void requestNewProject(StudioState & state, Renderer & renderer, UiState & ui);
void requestOpenProject(StudioState & state, Renderer & renderer, UiState & ui,
                        const std::string & path);
void requestQuit(StudioState & state, UiState & ui);
// Adds a scene file as a layer; a failure goes to the error modal.
void requestAddLayer(StudioState & state, Renderer & renderer, UiState & ui,
                     const std::string & path);

// Draws everything for one frame, after the ImGui frame has begun and before
// it is rendered.
void drawStudioUi(StudioState & state, Renderer & renderer, UiState & ui);

// The transform gizmo, called by the main loop. gizmoBeginFrame runs after the ImGui frame has begun
// and before the orbit camera reads the mouse: it retargets, handles the gizmo keys, starts, updates
// and ends a drag, and returns true when the gizmo claims the left mouse (a handle is hovered or a
// drag runs), so the orbit must not take it.
bool gizmoBeginFrame(StudioState & state, Renderer & renderer, UiState & ui);
// Cancels an active gizmo drag: the start value is restored and no history step is pushed. A no-op
// without a drag. Called on focus loss, a zero framebuffer, a structural change and the edit keys.
void cancelGizmoDrag(StudioState & state, Renderer & renderer, UiState & ui);

} // namespace sabercat::studio
