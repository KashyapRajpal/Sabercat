// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Gizmo targets for Studio: what the transform gizmo acts on (a splat layer, the active
// layer's selection, a mesh layer or a mesh instance), the frame it is drawn in (pivot and
// axes), and the adapter that turns a drag into state changes, with one undo step per drag.
// No ImGui and no Vulkan in the logic: the UI draws the gizmo and feeds gizmo.h's drag state
// into a GizmoSession. Lights (the Relight panel's, in RelightPanelState) are targets too; their
// logic is GPU-free and takes the panel state. Light drags are not recorded (gizmo.md D7).
#pragma once

#include "gizmo.h"
#include "relight_panel.h"
#include "studio_edit.h"
#include "studio_state.h"

#include "sabercat/lighting.h"
#include "sabercat/scene_bounds.h"

#include <cstdint>
#include <optional>
#include <string>

namespace sabercat
{
class Renderer;
} // namespace sabercat

namespace sabercat::studio
{

// The kinds of gizmo target. MeshInstance exists only with SABERCAT_STUDIO_INSTANCE_EDITING.
enum class GizmoTargetKind : uint8_t
{
    None,
    SplatLayer,
    Selection,
    MeshLayer,
#if SABERCAT_STUDIO_INSTANCE_EDITING
    MeshInstance,
#endif
    Light, // a light of the Relight panel: instance is its index in RelightPanelState::lights
};

struct GizmoTarget
{
    GizmoTargetKind kind = GizmoTargetKind::None;
    std::string layerId; // ProjectLayer::id; the active layer for Selection; empty for None and Light
    int instance = -1;   // MeshInstance: the instance of the mesh layer; Light: the light's index
};

// The result of buildGizmoFrame(). When available is false, reason says why, for the UI to show,
// and frame is unset.
struct GizmoBuild
{
    bool available = false;
    std::string reason;
    GizmoFrame frame;
    bool perAxisScale = false;  // mesh targets in Local space; the same as frame.allowPerAxisScale
    // The Ctrl snap step for moves, in scene units: 10^floor(log10(diagonal / 100)) of the
    // scene bounds, or 0 (no snapping) when there are no valid bounds.
    double translateStep = 0.0;
};

// The frame for `target`: pivot and axes. The pivot is the splat layer's translation, the
// selection's pivot (`pivot`: the selection centroid, the layer origin or the world origin), the
// mesh layer's placement translation, or the instance's pivot the same way (the centroid is the
// center of the instance's box). The axes are the world axes in World space, and the target's
// rotation in Local space (a layer's, a placement's, or the polar factor of an instance's world
// matrix, identity when it does not decompose). Per-axis scale is allowed for mesh targets in
// Local space only. The centroid of a selection is read through `renderer` (a GPU reduction, so
// each call reads back once); it needs no preview applied. sceneBoundsForSnapStep may be null.
//
// Unavailable, with a reason: a missing or hidden or locked layer ("The layer is locked"), an
// unavailable mesh layer (no scene), a selection that is empty or on another layer, and a
// selection while the Transform window holds an applied preview (D12).
GizmoBuild buildGizmoFrame(const StudioState & state, Renderer & renderer, const GizmoTarget & target,
                           GizmoSpace space, PivotMode pivot, const SceneBounds * sceneBoundsForSnapStep);

// The frame and limits of a light target, GPU-free. `bounds` is the scene's union bounds (the
// relight panel's relightSceneBounds), the anchor of a Directional light. Point: move only. Rect:
// move; rotate (axes, in Local space the frame's X and Y) and per-axis size (X and Y, Local only; a
// uniform scale in World). Directional: rotate only, drawn at the anchor, in world axes. Unavailable,
// with a reason, when the index is out of range or the Rect's axes are degenerate.
GizmoBuild buildLightGizmoFrame(const app::RelightPanelState & relight, const GizmoTarget & target,
                                GizmoSpace space, const SceneBounds & bounds);

// The drag adapter. begin captures the value a drag starts from, update writes the state for the
// drag's total delta (from that value, never incrementally) with no history step, commit records
// one step when the value changed bit for bit, and cancel restores the start value and records
// nothing. A selection's start value is its preview's snapshot, which update takes. One session
// per editor; one drag at a time.
class GizmoSession
{
  public:
    // Starts a drag on `target` with the frame built for it. Returns false, changing nothing,
    // when a drag is already active or the target is not editable now.
    bool begin(StudioState & state, const GizmoTarget & target, const GizmoFrame & frame);
    // Writes the state for `delta`, the drag's total since begin, about frame.pivot. Ignores a
    // non-finite delta. Throws what the underlying edit throws.
    void update(StudioState & state, Renderer & renderer, const GizmoDelta & delta);
    // Ends the drag. Records one step if the value changed; returns whether a step was pushed.
    bool commit(StudioState & state, Renderer & renderer);
    // Ends the drag and restores the start value. Pushes nothing.
    void cancel(StudioState & state, Renderer & renderer);
    bool active() const { return m_active; }

  private:
    bool m_active = false;
    bool m_updated = false;      // update() has written the state since begin
    bool m_dirtyBefore = false;  // StudioState::dirty at begin; cancel restores it
    GizmoTarget m_target;
    GizmoFrame m_frame;
    GizmoDelta m_lastDelta;      // the last finite delta (a selection's commit replays it)
    LayerTransform m_beforeLayer;          // SplatLayer
    MeshLayerPlacement m_beforePlacement;  // MeshLayer
#if SABERCAT_STUDIO_INSTANCE_EDITING
    std::optional<MeshInstanceOverride> m_beforeOverride; // MeshInstance: the override at begin
    glm::dmat4 m_placement{1.0};        // MeshInstance: the layer placement T * R * S, in double
    glm::dmat4 m_baseLayerMatrix{1.0};  // MeshInstance: the instance's objectToLayer at begin, in double
#endif
    Light m_beforeLight;                // Light: the light at begin
    uint8_t m_beforeAim = 1;            // Light: its aimAtCenter flag at begin
};

} // namespace sabercat::studio
