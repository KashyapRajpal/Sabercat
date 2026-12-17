// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The transform gizmo's ImGui drawing for Studio. It lays out the handles of one mode with
// buildGizmoLayout (gizmo.h), draws them colored by axis (X red, Y green, Z blue; the planes
// take the color of their normal, the center and the view ring are neutral), highlights the
// hovered handle, and, while a drag runs, draws only the active handle with a readout. It
// draws onto ImGui::GetBackgroundDrawList(), so the gizmo sits above the scene and below the
// windows. It keeps no state: the caller owns the frame, the camera and the drag.
//
// Pixels. The core's shapes are framebuffer pixels, the Camera's units; this file divides
// them by GizmoCamera::dpiScale to get ImGui's window pixels.
#pragma once

#include "gizmo.h"

namespace sabercat::studio
{

struct GizmoDrawRequest
{
    // The frame to draw, with radiusPx already set to kGizmoRadiusPx times the DPI scale.
    GizmoFrame frame;
    GizmoMode mode = GizmoMode::Move;
    GizmoCamera camera;
    // The hovered handle, or the active handle while dragging. None highlights nothing.
    GizmoHandle highlighted = GizmoHandle::None;
    // While true, only `highlighted` is drawn, and its readout is shown from `delta`.
    bool dragging = false;
    // The drag's total so far, for the readout. May be null, which skips the readout.
    const GizmoDelta * delta = nullptr;
    // A locked target: the gizmo is drawn gray and nothing is highlighted. The caller must not
    // hit test it.
    bool locked = false;
};

// Draws the gizmo for `request`. Draws nothing when the pivot is hidden (behind the camera).
void drawGizmo(const GizmoDrawRequest & request);

// One light's icon in the viewport: a ring at a point or rect light's position, or an arrow along
// `direction` at a directional light's anchor (`position`). A selected light is drawn brighter.
struct LightIconRequest
{
    glm::dvec3 position{0.0};             // world space: the light's position, or the anchor
    glm::dvec3 direction{0.0, -1.0, 0.0}; // Directional: the way the light travels, unit length
    bool directional = false;
    bool selected = false;
};

// Draws the icon for `request` on the background draw list, after the scene and below the windows.
// Draws nothing when the position is behind the camera.
void drawLightIcon(const GizmoCamera & camera, const LightIconRequest & request);

} // namespace sabercat::studio
