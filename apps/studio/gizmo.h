// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <glm/glm.hpp>

#include <array>
#include <cstdint>

#include "sabercat/camera.h"
#include "sabercat/edit_math.h"

namespace sabercat::studio
{

// Transform gizmo core for Studio: layout, picking and the drag state machine. It has
// no ImGui and no Vulkan, allocates nothing per frame, and computes in double.
//
// Units. Pixels are framebuffer pixels, the same units as the Camera intrinsics. A
// "px" constant below is its value at DPI 1; the core scales it by
// GizmoCamera::dpiScale where it is used. Lengths are scene units. Angles are radians,
// except fields whose name ends in Deg.
//
// A drag yields one edit about the pivot p: x' = s * R * (x - p) + p + t, the convention
// of worldEditAboutPivot. Scale may be non-uniform along the frame axes (see
// instanceEditMatrix). Every drag is computed from its start state, so the result does
// not depend on the frame rate.
//
// Per-frame use: hitTest with last frame's GizmoCamera, and OR the result into the
// orbit suppression. On a press over a handle, beginDrag. While the button is down,
// updateDrag, and apply the delta when it returns true and it changed. On release, or
// when missedRelease is true, commitDrag. On Esc or focus loss, cancelDrag, and restore
// the start state yourself.

// Handle radius in px at DPI 1. GizmoFrame::radiusPx is this times the DPI scale.
constexpr double kGizmoRadiusPx = 96.0;
// Pick tolerance in px at DPI 1.
constexpr double kGizmoPickTolerancePx = 6.0;
// A ring is a polyline of this many segments, so kGizmoRingSegments + 1 points with the
// last point equal to the first.
constexpr int kGizmoRingSegments = 64;
// The most shapes one mode lays out (Move: 3 axes, 3 planes, 1 center).
constexpr int kGizmoMaxShapes = 7;

enum class GizmoMode : uint8_t
{
    Move,
    Rotate,
    Scale,
};

// Which frame the caller builds in GizmoFrame::axes. World: the world axes. Local: the
// target's rotation (a layer's, a mesh instance's polar factor, a light's axes). The core
// uses only the axes it is given; the caller picks the frame from this value.
enum class GizmoSpace : uint8_t
{
    World,
    Local,
};

enum class GizmoHandle : uint8_t
{
    None,
    MoveAxisX,        // arrow along frame axis X, from the pivot
    MoveAxisY,
    MoveAxisZ,
    MovePlaneXY,      // square in the plane through the pivot, spanned by X and Y
    MovePlaneYZ,
    MovePlaneZX,
    MoveCenter,       // disc, moves in the view plane
    RotateRingX,      // ring about frame axis X
    RotateRingY,
    RotateRingZ,
    RotateView,       // outer ring about the view axis
    RotateTrackball,  // disc inside the rings, arcball of the view rotation
    ScaleCenter,      // uniform scale
    ScaleAxisX,       // per-axis scale along frame axis X
    ScaleAxisY,
    ScaleAxisZ,
};

// The mode a handle belongs to. None maps to Move.
GizmoMode gizmoModeOf(GizmoHandle handle);

// The camera the gizmo projects with: the forward pass's Camera in double, plus the DPI
// scale. Both matrices are the double forms of the Camera's matrix, so the ray and the
// projection agree exactly. They can differ from projectToPixels by float rounding of
// the Camera's matrix.
struct GizmoCamera
{
    glm::dmat4 cameraToWorld{1.0};       // camera -> world, the double form of the Camera's matrix
    glm::dmat4 viewMatrix{1.0};          // world -> camera; the camera looks along -Z; the inverse of cameraToWorld
    glm::dvec3 position{0.0};            // camera origin, world space
    glm::dvec3 forward{0.0, 0.0, -1.0};  // unit view direction, world space
    glm::dvec3 up{0.0, 1.0, 0.0};        // unit camera up, world space
    glm::dvec3 right{1.0, 0.0, 0.0};     // unit camera right, world space
    double fx = 1.0;                     // focal lengths, px
    double fy = 1.0;
    double cx = 0.0;                     // principal point, px
    double cy = 0.0;
    uint32_t width = 0;                  // viewport size, px
    uint32_t height = 0;
    double dpiScale = 1.0;               // window pixels to framebuffer pixels
};

// Builds the gizmo camera from the forward pass's Camera. Throws std::invalid_argument
// unless camera.valid() and dpiScale is finite and positive.
GizmoCamera makeGizmoCamera(const Camera & camera, double dpiScale);

// Projects a world point the way projectToPixels does, in double. Returns false, with the
// outputs untouched, when depth <= kMinDepth or the result is not finite. depth is the
// camera-space depth, positive in front of the camera.
bool gizmoProject(const GizmoCamera & camera, const glm::dvec3 & p, glm::dvec2 & pixel, double & depth);

// A ray through a pixel, from the camera position. direction is unit length. The world
// point at camera depth d along the ray is origin + d * direction / g, where
// g = -(viewMatrix * (direction, 0)).z. For an orthonormal camera, g = dot(direction,
// forward).
struct GizmoRay
{
    glm::dvec3 origin{0.0};
    glm::dvec3 direction{0.0, 0.0, -1.0};
};

// The inverse of gizmoProject: the ray through a pixel.
GizmoRay screenRay(const GizmoCamera & camera, glm::dvec2 pixel);

// What the gizmo is drawn around and which parts of it are allowed.
struct GizmoFrame
{
    glm::dvec3 pivot{0.0};     // world space
    // Orthonormal columns X, Y and Z: the world axes in World space, or the target's
    // local axes in Local space. Move, rotate and scale act along these axes.
    glm::dmat3 axes{1.0};
    // Per frame axis. A move or rotate on a disallowed axis is not shown. A scale
    // factor is applied to the allowed axes only. A uniform scale multiplies the
    // allowed axes; disallowed components stay 1.
    std::array<bool, 3> moveAllowed{true, true, true};
    std::array<bool, 3> rotateAllowed{true, true, true};
    std::array<bool, 3> scaleAllowed{true, true, true};
    // true shows the per-axis scale handles. Keep it false for uniform-only targets, such
    // as splat layers, and in World space.
    bool allowPerAxisScale = false;
    // Handle radius in framebuffer px: kGizmoRadiusPx * DPI scale. Constant on screen.
    double radiusPx = kGizmoRadiusPx;
};

// Snapping, applied to the TOTAL since the drag started, never per frame. Only Ctrl
// held enables it, so all other fields are ignored when enabled is false.
struct GizmoSnap
{
    bool enabled = false;
    double rotateStepDeg = 15.0;   // rotations snap to multiples of this, in degrees
    double scaleStepLog2 = 0.1;    // factors snap to multiples of this in log2 (2^0.1 steps)
    double translateStep = 0.0;    // scene units; no translate snapping when not > 0
};

// The result of a drag, relative to the drag start. Converts to a world edit as in the
// header comment.
struct GizmoDelta
{
    glm::dmat3 rotation{1.0};      // proper rotation about the pivot; identity for move and scale
    // Factors along scaleAxes, each > 0. (s, s, s) for a uniform scale; 1 on axes that are
    // not scaled. The value is (1, 1, 1) for moves and rotations.
    glm::dvec3 scale{1.0};
    glm::dmat3 scaleAxes{1.0};     // the frame axes that scale is taken along
    glm::dvec3 translation{0.0};   // scene units
    // Readouts for the overlay.
    double angleDeg = 0.0;         // rotation angle, degrees
    double factor = 1.0;           // the handle's scale factor
    double distance = 0.0;         // signed move along an axis; |translation| for plane and center moves
};

// Layout, for the draw pass and for hit testing. The shapes are pixel geometry. A shape is
// left out when it is hidden: an axis whose projected length is under 15% of the radius, a
// plane whose normal is within 8 degrees of the view plane, or a point that does not project.
enum class GizmoShapeKind : uint8_t
{
    Segment,  // points[0] = pivot, points[1] = tip
    Quad,     // four corners in order around the square
    Disc,     // points[0] = center, radiusPx = radius
    Ring,     // kGizmoRingSegments + 1 points, closed
};

struct GizmoShape
{
    GizmoHandle handle = GizmoHandle::None;
    GizmoShapeKind kind = GizmoShapeKind::Segment;
    // Breaks ties in hitTest: 2 center (MoveCenter, ScaleCenter, RotateTrackball),
    // 1 plane, 0 axis or ring.
    uint8_t priority = 0;
    uint8_t count = 0;                          // points in use
    glm::dvec2 points[kGizmoRingSegments + 1];  // px
    double radiusPx = 0.0;                      // Disc only
};

struct GizmoLayout
{
    // false when the pivot is at or behind kMinDepth. Then count is 0 and pivotPx is unset.
    bool visible = false;
    glm::dvec2 pivotPx{0.0};      // px
    // Set for any pivot in front of the camera, even a hidden one, so the screen-size
    // relation can be checked at any depth.
    double depth = 0.0;           // camera-space depth of the pivot
    double worldRadius = 0.0;     // scene units: radiusPx * depth / fy, so it spans radiusPx on screen
    uint8_t count = 0;            // shapes in use
    GizmoShape shapes[kGizmoMaxShapes];
};

// Lays out the handles of one mode into layout, and returns layout.visible. Does not
// allocate. depth and worldRadius are set for any pivot in front of the camera.
bool buildGizmoLayout(const GizmoFrame & frame, GizmoMode mode, const GizmoCamera & camera, GizmoLayout & layout);

// The handle under the mouse, or None. The distance from the mouse to each shape is in
// px. Shapes within 6 px * DPI of the mouse are candidates. Among the candidates within
// 1 px * DPI of the nearest, the highest priority wins: center, then plane, then axis or
// ring. Then the smaller distance wins, then layout order. Pass last frame's camera.
GizmoHandle hitTest(const GizmoFrame & frame, GizmoMode mode, const GizmoCamera & camera, glm::dvec2 mouse);

// The drag state machine. The start values are set by beginDrag and then read-only.
// The members are public so a caller can inspect them in tests.
struct GizmoDrag
{
    bool active = false;                       // dragging, or idle
    GizmoHandle handle = GizmoHandle::None;    // active handle
    GizmoFrame frame{};                        // frame at drag start
    GizmoCamera camera{};                      // camera at drag start; rays use it throughout
    glm::dvec2 startMouse{0.0};                // px
    glm::dvec2 pivotPx{0.0};                   // px
    double radiusPx = 0.0;                     // handle radius, px
    double worldRadius = 0.0;                  // handle radius at the pivot, scene units
    double ringRadius = 0.0;                   // ring radius for rotation, scene units
    glm::dvec3 axis{0.0};                      // axis move and axis scale: frame axis, unit
    glm::dvec3 normal{0.0};                    // plane move: plane normal; rotation: ring normal
    glm::dvec3 startHit{0.0};                  // plane move: hit point at start
    glm::dvec3 startVector{0.0};               // ring: start hit - pivot; trackball: camera-space start vector
    double startParam = 0.0;                   // axis move: closest parameter on the axis at start
    glm::dvec2 screenDir{0.0};                 // scale: unit screen direction. ring: unit screen tangent at the grab
    double screenSpeed = 0.0;                  // ring: px per radian at the grab
    double lastTotalRad = 0.0;                 // ring: last total angle, to unwrap across 360 degrees
};

// Starts a drag. The handle must be laid out for `frame` and `camera`, and the start
// ray must hit the plane or axis, or the drag does not begin. Returns false, and leaves
// drag idle, when the handle is not shown, the drag is already active, or the start is
// degenerate. The camera is frozen for the drag.
bool beginDrag(GizmoDrag & drag, const GizmoFrame & frame, GizmoHandle handle, glm::dvec2 mouse,
               const GizmoCamera & camera);

// Updates an active drag from the mouse position. delta is the total since the start,
// computed from the start state, never incremental. Returns false, and leaves delta
// unchanged, when the drag is idle or the new value is not finite, or the ray misses or
// is behind the camera. The caller then keeps its last valid delta.
//
// A ring seen edge-on (|dot(ray, normal)| < 0.2) uses the mouse motion along the screen
// tangent of the grab point, divided by the screen speed there, instead of the hit angle.
// The two agree to first order only for motion along that tangent. A motion with a
// component across the ring jumps at the threshold, by a few degrees within 5 px of the
// grab and by much more farther out. A ring's total is unwrapped against the last total,
// so a drag past 360 degrees stays one continuous count. The scale factor is clamped per
// drag to [2^-20, 2^20] and is always positive.
bool updateDrag(GizmoDrag & drag, glm::dvec2 mouse, const GizmoSnap & snap, GizmoDelta & delta);

// Ends an active drag with the last valid delta applied by the caller. The core returns
// to idle; the caller records one history step.
void commitDrag(GizmoDrag & drag);

// Ends an active drag and restores nothing. The caller restores the start state, and the
// core returns to idle with no history step.
void cancelDrag(GizmoDrag & drag);

// True when a drag is active and the left button is up. That means it was released
// outside the window, and the caller should commitDrag.
bool missedRelease(const GizmoDrag & drag, bool leftMouseDown);

// The 4x4 edit for a mesh instance: T(pivot + t) * R * S * T(-pivot), with
// S = F * diag(scale) * F^T and F = scaleAxes. Apply it as W' = result * W, in double.
glm::dmat4 instanceEditMatrix(const GizmoDelta & delta, glm::dvec3 pivot);

// The delta as a world edit about the pivot: x' = s * R * (x - pivot) + pivot + t, where
// s = delta.scale.x. Throws std::invalid_argument unless the three scale factors are
// equal, that is, for a uniform delta.
Similarity gizmoWorldEdit(const GizmoDelta & delta, glm::dvec3 pivot);

} // namespace sabercat::studio
