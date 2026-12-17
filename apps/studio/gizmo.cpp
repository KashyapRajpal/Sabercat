// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "gizmo.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "sabercat/render_config.h"

namespace sabercat::studio
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRingSampleStep = kTwoPi / kGizmoRingSegments;

// Layout, as fractions of the handle radius. They are fixed on screen with the radius.
constexpr double kCenterDiscFraction = 0.12;  // center disc radius
constexpr double kPlaneInnerFraction = 0.25;  // plane squares span [0.25, 0.50] along each plane axis
constexpr double kPlaneOuterFraction = 0.50;
constexpr double kAxisMinFraction = 0.15;     // an axis shorter than this on screen is hidden
constexpr double kTrackballFraction = 0.85;   // trackball disc radius
constexpr double kViewRingFraction = 1.15;    // view ring radius, in world radius units

// Edge-on limits.
const double kPlaneEdgeOnDot = std::sin(8.0 * kDegToRad);  // plane hidden when |dot(normal, forward)| is below this
constexpr double kRingEdgeOnDot = 0.2;                     // ring falls back to the screen tangent below this
constexpr double kParallelEpsilon = 1e-9;                  // rays and planes or axes this parallel are rejected

// Screen-space tie band, in px at DPI 1.
constexpr double kTieBandPx = 1.0;
// Center scale: a grab this close to the pivot uses the horizontal direction.
constexpr double kCenterGuardPx = 1.0;

// Scale rate: exp(k * dpx), with k = ln 2 / 100, so 100 px doubles the size.
const double kScaleRate = std::log(2.0) / 100.0;
const double kMinFactor = std::exp2(-20.0);
const double kMaxFactor = std::exp2(20.0);

// Step of the central difference for the ring's screen tangent, in radians.
constexpr double kRingTangentStep = 1e-6;

// Handle order matches the enum, per axis.
constexpr GizmoHandle kMoveAxes[3] = {GizmoHandle::MoveAxisX, GizmoHandle::MoveAxisY, GizmoHandle::MoveAxisZ};
constexpr GizmoHandle kRingHandles[3] = {GizmoHandle::RotateRingX, GizmoHandle::RotateRingY, GizmoHandle::RotateRingZ};
constexpr GizmoHandle kScaleAxes[3] = {GizmoHandle::ScaleAxisX, GizmoHandle::ScaleAxisY, GizmoHandle::ScaleAxisZ};

bool isFinite(const glm::dvec2 & v)
{
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool isFinite(const glm::dvec3 & v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Index of a per-axis handle (move axis, ring or scale axis), or -1.
int axisIndexOf(GizmoHandle h)
{
    switch (h)
    {
    case GizmoHandle::MoveAxisX:
    case GizmoHandle::RotateRingX:
    case GizmoHandle::ScaleAxisX:
        return 0;
    case GizmoHandle::MoveAxisY:
    case GizmoHandle::RotateRingY:
    case GizmoHandle::ScaleAxisY:
        return 1;
    case GizmoHandle::MoveAxisZ:
    case GizmoHandle::RotateRingZ:
    case GizmoHandle::ScaleAxisZ:
        return 2;
    default:
        return -1;
    }
}

// Index of the frame axis that is the normal of a move plane, or -1 for a non-plane.
int planeNormalIndexOf(GizmoHandle h)
{
    switch (h)
    {
    case GizmoHandle::MovePlaneXY:
        return 2;
    case GizmoHandle::MovePlaneYZ:
        return 0;
    case GizmoHandle::MovePlaneZX:
        return 1;
    default:
        return -1;
    }
}

// The round trip of a value to a multiple of step.
double snapTo(double value, double step)
{
    return std::round(value / step) * step;
}

// A ring: a normal and two in-plane unit vectors, with e1 x e2 = normal.
struct RingBasis
{
    glm::dvec3 normal{0.0};
    glm::dvec3 e1{1.0, 0.0, 0.0};
    glm::dvec3 e2{0.0, 1.0, 0.0};
};

// Ring about frame axis i. The cyclic order makes e1 x e2 = normal.
RingBasis ringBasisOf(const GizmoFrame & frame, int i)
{
    return {frame.axes[i], frame.axes[(i + 1) % 3], frame.axes[(i + 2) % 3]};
}

// The view ring: about -forward, which is toward the viewer. Right x up = -forward.
RingBasis viewRingBasis(const GizmoCamera & camera)
{
    return {-camera.forward, camera.right, camera.up};
}

// The ring for a rotate handle.
RingBasis ringBasisFor(const GizmoFrame & frame, const GizmoCamera & camera, GizmoHandle handle)
{
    if (handle == GizmoHandle::RotateView)
    {
        return viewRingBasis(camera);
    }
    return ringBasisOf(frame, axisIndexOf(handle));
}

glm::dvec2 projectOrFail(const GizmoCamera & camera, const glm::dvec3 & p, bool & ok)
{
    glm::dvec2 px(0.0);
    double depth = 0.0;
    ok = gizmoProject(camera, p, px, depth);
    return px;
}

// World point of a ring at angle theta.
glm::dvec3 ringPoint(const glm::dvec3 & pivot, const RingBasis & rb, double radius, double theta)
{
    return pivot + radius * (std::cos(theta) * rb.e1 + std::sin(theta) * rb.e2);
}

// Parameter t of the closest point on the axis line p + t * a to the ray, with the ray
// parameter of that point positive. False when the ray and the axis are parallel, the
// point is behind the camera, or the result is not finite.
bool rayAxisParam(const GizmoRay & ray, const glm::dvec3 & p, const glm::dvec3 & a, double & t)
{
    const glm::dvec3 w0 = ray.origin - p;
    const double b = glm::dot(a, ray.direction);
    const double den = 1.0 - b * b;
    if (!(den > kParallelEpsilon))
    {
        return false;
    }
    const double aw = glm::dot(a, w0);
    const double dw = glm::dot(ray.direction, w0);
    t = (aw - b * dw) / den;
    const double s = t * b - dw;  // the ray parameter of the closest point
    return std::isfinite(t) && s > 0.0;
}

// The ray's hit with the plane through p with normal n. False when the ray is parallel to
// the plane, the hit is behind the camera, or the hit is not finite.
bool rayPlaneHit(const GizmoRay & ray, const glm::dvec3 & p, const glm::dvec3 & n, glm::dvec3 & hit)
{
    const double den = glm::dot(ray.direction, n);
    if (!(std::abs(den) > kParallelEpsilon))
    {
        return false;
    }
    const double s = glm::dot(p - ray.origin, n) / den;
    if (!(s > 0.0))
    {
        return false;
    }
    hit = ray.origin + s * ray.direction;
    return isFinite(hit);
}

// Unit screen tangent and screen speed (px per radian) of a ring at angle theta, for a
// ring of the given radius. False when the projection fails.
bool ringScreenTangent(const GizmoCamera & camera, const glm::dvec3 & pivot, const RingBasis & rb, double radius,
                       double theta, glm::dvec2 & tangent, double & speed)
{
    bool okPlus = false;
    bool okMinus = false;
    const glm::dvec2 qp = projectOrFail(camera, ringPoint(pivot, rb, radius, theta + kRingTangentStep), okPlus);
    const glm::dvec2 qm = projectOrFail(camera, ringPoint(pivot, rb, radius, theta - kRingTangentStep), okMinus);
    if (!okPlus || !okMinus)
    {
        return false;
    }
    const glm::dvec2 diff = qp - qm;
    const double len = glm::length(diff);
    if (!(len > 0.0) || !std::isfinite(len))
    {
        return false;
    }
    tangent = diff / len;
    speed = len / (2.0 * kRingTangentStep);
    return true;
}

// The grab angle on a ring when the start ray is edge-on: the sample nearest the mouse.
double nearestRingSample(const GizmoCamera & camera, const glm::dvec3 & pivot, const RingBasis & rb, double radius,
                         glm::dvec2 mouse)
{
    double best = 0.0;
    double bestDist2 = std::numeric_limits<double>::infinity();
    for (int k = 0; k < kGizmoRingSegments; ++k)
    {
        const double theta = k * kRingSampleStep;
        bool ok = false;
        const glm::dvec2 q = projectOrFail(camera, ringPoint(pivot, rb, radius, theta), ok);
        if (!ok)
        {
            continue;
        }
        const glm::dvec2 d = q - mouse;
        const double dist2 = glm::dot(d, d);
        if (dist2 < bestDist2)
        {
            bestDist2 = dist2;
            best = theta;
        }
    }
    return best;
}

// The arcball vector of a mouse position, in camera coordinates (x right, y up, z toward
// the viewer). The ball has radiusPx and is centered at centerPx. Outside the ball, the
// vector is the silhouette point.
glm::dvec3 arcballVector(const glm::dvec2 & centerPx, double radiusPx, const glm::dvec2 & mouse)
{
    const double x = (mouse.x - centerPx.x) / radiusPx;
    const double y = -(mouse.y - centerPx.y) / radiusPx;
    const double r2 = x * x + y * y;
    if (r2 <= 1.0)
    {
        return glm::dvec3(x, y, std::sqrt(1.0 - r2));
    }
    const double len = std::sqrt(r2);
    return glm::dvec3(x / len, y / len, 0.0);
}

// Frame-space clamp of a translation: disallowed axes are zero, and allowed components
// snap to the translate step when snapping is on.
glm::dvec3 constrainTranslation(const GizmoFrame & frame, const glm::dvec3 & t, const GizmoSnap & snap)
{
    glm::dvec3 local = glm::transpose(frame.axes) * t;
    const bool snapping = snap.enabled && snap.translateStep > 0.0;
    for (int i = 0; i < 3; ++i)
    {
        if (!frame.moveAllowed[i])
        {
            local[i] = 0.0;
        }
        else if (snapping)
        {
            local[i] = snapTo(local[i], snap.translateStep);
        }
    }
    return frame.axes * local;
}

// Layout helpers. Each adds one shape, unless it is hidden or does not project.
struct LayoutContext
{
    const GizmoCamera & camera;
    glm::dvec3 pivot;
    glm::dvec2 pivotPx;
    double worldRadius;
    double radiusPx;
};

// The next free shape slot, or null when none is left. It is not counted until filled.
GizmoShape * nextShape(GizmoLayout & layout)
{
    if (layout.count >= kGizmoMaxShapes)
    {
        return nullptr;
    }
    return &layout.shapes[layout.count];
}

// An arrow from the pivot along dir. Hidden when its projected length is short.
void addAxis(const LayoutContext & c, GizmoLayout & layout, const glm::dvec3 & dir, GizmoHandle handle)
{
    bool ok = false;
    const glm::dvec2 tip = projectOrFail(c.camera, c.pivot + c.worldRadius * dir, ok);
    if (!ok || glm::length(tip - c.pivotPx) < kAxisMinFraction * c.radiusPx)
    {
        return;
    }
    GizmoShape * s = nextShape(layout);
    if (s == nullptr)
    {
        return;
    }
    s->handle = handle;
    s->kind = GizmoShapeKind::Segment;
    s->priority = 0;
    s->count = 2;
    s->points[0] = c.pivotPx;
    s->points[1] = tip;
    s->radiusPx = 0.0;
    ++layout.count;
}

// A square in the plane spanned by u and v, through the pivot. Hidden when the plane is
// edge-on, or when any corner does not project.
void addPlane(const LayoutContext & c, GizmoLayout & layout, const glm::dvec3 & u, const glm::dvec3 & v,
              const glm::dvec3 & normal, GizmoHandle handle)
{
    if (std::abs(glm::dot(normal, c.camera.forward)) < kPlaneEdgeOnDot)
    {
        return;
    }
    GizmoShape * s = nextShape(layout);
    if (s == nullptr)
    {
        return;
    }
    const double lo = kPlaneInnerFraction * c.worldRadius;
    const double hi = kPlaneOuterFraction * c.worldRadius;
    const double corners[4][2] = {{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}};
    for (int k = 0; k < 4; ++k)
    {
        bool ok = false;
        s->points[k] = projectOrFail(c.camera, c.pivot + corners[k][0] * u + corners[k][1] * v, ok);
        if (!ok)
        {
            return;
        }
    }
    s->handle = handle;
    s->kind = GizmoShapeKind::Quad;
    s->priority = 1;
    s->count = 4;
    s->radiusPx = 0.0;
    ++layout.count;
}

// A disc at the pivot, with a constant px radius. Center class, priority 2.
void addDisc(const LayoutContext & c, GizmoLayout & layout, double radiusPx, GizmoHandle handle)
{
    GizmoShape * s = nextShape(layout);
    if (s == nullptr)
    {
        return;
    }
    s->handle = handle;
    s->kind = GizmoShapeKind::Disc;
    s->priority = 2;
    s->count = 1;
    s->points[0] = c.pivotPx;
    s->radiusPx = radiusPx;
    ++layout.count;
}

// A ring polyline. Hidden when any point does not project. Priority 0.
void addRing(const LayoutContext & c, GizmoLayout & layout, const RingBasis & rb, double radius, GizmoHandle handle)
{
    GizmoShape * s = nextShape(layout);
    if (s == nullptr)
    {
        return;
    }
    for (int k = 0; k <= kGizmoRingSegments; ++k)
    {
        bool ok = false;
        s->points[k] = projectOrFail(c.camera, ringPoint(c.pivot, rb, radius, k * kRingSampleStep), ok);
        if (!ok)
        {
            return;
        }
    }
    s->handle = handle;
    s->kind = GizmoShapeKind::Ring;
    s->priority = 0;
    s->count = static_cast<uint8_t>(kGizmoRingSegments + 1);
    s->radiusPx = 0.0;
    ++layout.count;
}

// Distance from p to segment ab, in px.
double segmentDistance(const glm::dvec2 & p, const glm::dvec2 & a, const glm::dvec2 & b)
{
    const glm::dvec2 ab = b - a;
    const double len2 = glm::dot(ab, ab);
    double t = 0.0;
    if (len2 > 0.0)
    {
        t = std::clamp(glm::dot(p - a, ab) / len2, 0.0, 1.0);
    }
    return glm::length(p - (a + t * ab));
}

// Distance from the mouse to a shape, in px. Zero inside a disc or a quad.
double shapeDistance(const GizmoShape & s, const glm::dvec2 & m)
{
    const double inf = std::numeric_limits<double>::infinity();
    switch (s.kind)
    {
    case GizmoShapeKind::Segment:
        return segmentDistance(m, s.points[0], s.points[1]);
    case GizmoShapeKind::Disc:
        return std::max(0.0, glm::length(m - s.points[0]) - s.radiusPx);
    case GizmoShapeKind::Ring:
    {
        double d = inf;
        for (int k = 0; k + 1 < s.count; ++k)
        {
            d = std::min(d, segmentDistance(m, s.points[k], s.points[k + 1]));
        }
        return d;
    }
    case GizmoShapeKind::Quad:
    {
        // Convex: inside when every edge has the same side.
        bool allNonNegative = true;
        bool allNonPositive = true;
        for (int k = 0; k < 4; ++k)
        {
            const glm::dvec2 a = s.points[k];
            const glm::dvec2 b = s.points[(k + 1) % 4];
            const glm::dvec2 e = b - a;
            const glm::dvec2 w = m - a;
            const double cross = e.x * w.y - e.y * w.x;
            allNonNegative = allNonNegative && cross >= 0.0;
            allNonPositive = allNonPositive && cross <= 0.0;
        }
        if (allNonNegative || allNonPositive)
        {
            return 0.0;
        }
        double d = inf;
        for (int k = 0; k < 4; ++k)
        {
            d = std::min(d, segmentDistance(m, s.points[k], s.points[(k + 1) % 4]));
        }
        return d;
    }
    }
    return inf;
}

bool hasHandle(const GizmoLayout & layout, GizmoHandle handle)
{
    for (int i = 0; i < layout.count; ++i)
    {
        if (layout.shapes[i].handle == handle)
        {
            return true;
        }
    }
    return false;
}

} // namespace

GizmoMode gizmoModeOf(GizmoHandle handle)
{
    switch (handle)
    {
    case GizmoHandle::RotateRingX:
    case GizmoHandle::RotateRingY:
    case GizmoHandle::RotateRingZ:
    case GizmoHandle::RotateView:
    case GizmoHandle::RotateTrackball:
        return GizmoMode::Rotate;
    case GizmoHandle::ScaleCenter:
    case GizmoHandle::ScaleAxisX:
    case GizmoHandle::ScaleAxisY:
    case GizmoHandle::ScaleAxisZ:
        return GizmoMode::Scale;
    default:
        return GizmoMode::Move;
    }
}

GizmoCamera makeGizmoCamera(const Camera & camera, double dpiScale)
{
    if (!camera.valid() || !std::isfinite(dpiScale) || !(dpiScale > 0.0))
    {
        throw std::invalid_argument("makeGizmoCamera: the camera must be valid and the DPI scale positive");
    }
    const glm::dmat4 cameraToWorld(camera.cameraToWorld);
    GizmoCamera g;
    g.cameraToWorld = cameraToWorld;
    g.viewMatrix = glm::inverse(cameraToWorld);
    g.position = glm::dvec3(cameraToWorld[3]);
    g.right = glm::normalize(glm::dvec3(cameraToWorld[0]));
    g.up = glm::normalize(glm::dvec3(cameraToWorld[1]));
    g.forward = -glm::normalize(glm::dvec3(cameraToWorld[2]));  // the camera looks along local -Z
    g.fx = camera.fx;
    g.fy = camera.fy;
    g.cx = camera.cx;
    g.cy = camera.cy;
    g.width = camera.width;
    g.height = camera.height;
    g.dpiScale = dpiScale;
    return g;
}

bool gizmoProject(const GizmoCamera & camera, const glm::dvec3 & p, glm::dvec2 & pixel, double & depth)
{
    const glm::dvec4 local = camera.viewMatrix * glm::dvec4(p, 1.0);
    const double d = -local.z;
    if (!(d > static_cast<double>(kMinDepth)) || !std::isfinite(d))
    {
        return false;
    }
    const double u = camera.fx * local.x / d + camera.cx;
    const double v = camera.cy - camera.fy * local.y / d;
    if (!std::isfinite(u) || !std::isfinite(v))
    {
        return false;
    }
    pixel = glm::dvec2(u, v);
    depth = d;
    return true;
}

GizmoRay screenRay(const GizmoCamera & camera, glm::dvec2 pixel)
{
    // Inverts u = fx x / d + cx and v = cy - fy y / d at unit depth. The direction goes
    // through the same matrix gizmoProject inverts, so the round trip is exact in double.
    const double x = (pixel.x - camera.cx) / camera.fx;
    const double y = (camera.cy - pixel.y) / camera.fy;
    GizmoRay ray;
    ray.origin = camera.position;
    ray.direction = glm::normalize(glm::dvec3(camera.cameraToWorld * glm::dvec4(x, y, -1.0, 0.0)));
    return ray;
}

bool buildGizmoLayout(const GizmoFrame & frame, GizmoMode mode, const GizmoCamera & camera, GizmoLayout & layout)
{
    layout.count = 0;
    layout.visible = false;
    if (!(frame.radiusPx > 0.0) || !std::isfinite(frame.radiusPx))
    {
        return false;
    }
    // The depth and world radius are set for any pivot in front of the camera, even one
    // below kMinDepth, which is hidden.
    const double depth = -(camera.viewMatrix * glm::dvec4(frame.pivot, 1.0)).z;
    if (!(depth > 0.0) || !std::isfinite(depth))
    {
        return false;
    }
    layout.depth = depth;
    layout.worldRadius = frame.radiusPx * depth / camera.fy;
    glm::dvec2 pivotPx(0.0);
    double projectedDepth = 0.0;
    if (!gizmoProject(camera, frame.pivot, pivotPx, projectedDepth))
    {
        return false;
    }
    layout.visible = true;
    layout.pivotPx = pivotPx;
    const double worldRadius = layout.worldRadius;

    const LayoutContext c{camera, frame.pivot, pivotPx, worldRadius, frame.radiusPx};
    const glm::dvec3 x = frame.axes[0];
    const glm::dvec3 y = frame.axes[1];
    const glm::dvec3 z = frame.axes[2];
    const glm::dvec3 axes[3] = {x, y, z};
    const double centerRadiusPx = kCenterDiscFraction * frame.radiusPx;

    switch (mode)
    {
    case GizmoMode::Move:
    {
        for (int i = 0; i < 3; ++i)
        {
            if (frame.moveAllowed[i])
            {
                addAxis(c, layout, axes[i], kMoveAxes[i]);
            }
        }
        if (frame.moveAllowed[0] && frame.moveAllowed[1])
        {
            addPlane(c, layout, x, y, z, GizmoHandle::MovePlaneXY);
        }
        if (frame.moveAllowed[1] && frame.moveAllowed[2])
        {
            addPlane(c, layout, y, z, x, GizmoHandle::MovePlaneYZ);
        }
        if (frame.moveAllowed[2] && frame.moveAllowed[0])
        {
            addPlane(c, layout, z, x, y, GizmoHandle::MovePlaneZX);
        }
        if (frame.moveAllowed[0] || frame.moveAllowed[1] || frame.moveAllowed[2])
        {
            addDisc(c, layout, centerRadiusPx, GizmoHandle::MoveCenter);
        }
        break;
    }
    case GizmoMode::Rotate:
    {
        for (int i = 0; i < 3; ++i)
        {
            if (frame.rotateAllowed[i])
            {
                addRing(c, layout, ringBasisOf(frame, i), worldRadius, kRingHandles[i]);
            }
        }
        if (frame.rotateAllowed[0] && frame.rotateAllowed[1] && frame.rotateAllowed[2])
        {
            addRing(c, layout, viewRingBasis(camera), worldRadius * kViewRingFraction, GizmoHandle::RotateView);
            addDisc(c, layout, kTrackballFraction * frame.radiusPx, GizmoHandle::RotateTrackball);
        }
        break;
    }
    case GizmoMode::Scale:
    {
        if (frame.scaleAllowed[0] || frame.scaleAllowed[1] || frame.scaleAllowed[2])
        {
            addDisc(c, layout, centerRadiusPx, GizmoHandle::ScaleCenter);
        }
        if (frame.allowPerAxisScale)
        {
            for (int i = 0; i < 3; ++i)
            {
                if (frame.scaleAllowed[i])
                {
                    addAxis(c, layout, axes[i], kScaleAxes[i]);
                }
            }
        }
        break;
    }
    }
    return true;
}

GizmoHandle hitTest(const GizmoFrame & frame, GizmoMode mode, const GizmoCamera & camera, glm::dvec2 mouse)
{
    if (!isFinite(mouse))
    {
        return GizmoHandle::None;
    }
    GizmoLayout layout;
    if (!buildGizmoLayout(frame, mode, camera, layout))
    {
        return GizmoHandle::None;
    }
    const double tolerance = kGizmoPickTolerancePx * camera.dpiScale;
    const double band = kTieBandPx * camera.dpiScale;

    double dist[kGizmoMaxShapes];
    double nearest = std::numeric_limits<double>::infinity();
    for (int i = 0; i < layout.count; ++i)
    {
        dist[i] = shapeDistance(layout.shapes[i], mouse);
        if (dist[i] <= tolerance)
        {
            nearest = std::min(nearest, dist[i]);
        }
    }

    int best = -1;
    for (int i = 0; i < layout.count; ++i)
    {
        if (dist[i] > tolerance || dist[i] > nearest + band)
        {
            continue;
        }
        if (best < 0 || layout.shapes[i].priority > layout.shapes[best].priority ||
            (layout.shapes[i].priority == layout.shapes[best].priority && dist[i] < dist[best]))
        {
            best = i;
        }
    }
    return best < 0 ? GizmoHandle::None : layout.shapes[best].handle;
}

bool beginDrag(GizmoDrag & drag, const GizmoFrame & frame, GizmoHandle handle, glm::dvec2 mouse,
               const GizmoCamera & camera)
{
    if (drag.active || handle == GizmoHandle::None || !isFinite(mouse))
    {
        return false;
    }
    GizmoLayout layout;
    if (!buildGizmoLayout(frame, gizmoModeOf(handle), camera, layout) || !hasHandle(layout, handle))
    {
        return false;
    }

    GizmoDrag d;
    d.handle = handle;
    d.frame = frame;
    d.camera = camera;
    d.startMouse = mouse;
    d.pivotPx = layout.pivotPx;
    d.radiusPx = frame.radiusPx;
    d.worldRadius = layout.worldRadius;
    const GizmoRay ray = screenRay(camera, mouse);
    const glm::dvec3 pivot = frame.pivot;

    switch (handle)
    {
    case GizmoHandle::MoveAxisX:
    case GizmoHandle::MoveAxisY:
    case GizmoHandle::MoveAxisZ:
        d.axis = frame.axes[axisIndexOf(handle)];
        if (!rayAxisParam(ray, pivot, d.axis, d.startParam))
        {
            return false;
        }
        break;
    case GizmoHandle::MovePlaneXY:
    case GizmoHandle::MovePlaneYZ:
    case GizmoHandle::MovePlaneZX:
    case GizmoHandle::MoveCenter:
        // The center moves in the view plane through the pivot.
        d.normal = handle == GizmoHandle::MoveCenter ? camera.forward : frame.axes[planeNormalIndexOf(handle)];
        if (!rayPlaneHit(ray, pivot, d.normal, d.startHit))
        {
            return false;
        }
        break;
    case GizmoHandle::RotateRingX:
    case GizmoHandle::RotateRingY:
    case GizmoHandle::RotateRingZ:
    case GizmoHandle::RotateView:
    {
        const RingBasis rb = ringBasisFor(frame, camera, handle);
        d.normal = rb.normal;
        d.ringRadius = handle == GizmoHandle::RotateView ? layout.worldRadius * kViewRingFraction : layout.worldRadius;
        if (!rayPlaneHit(ray, pivot, rb.normal, d.startHit))
        {
            return false;
        }
        d.startVector = d.startHit - pivot;
        // The grab angle, for the screen tangent. With a usable ray, it is the start hit.
        double grab = 0.0;
        if (std::abs(glm::dot(ray.direction, rb.normal)) >= kRingEdgeOnDot)
        {
            grab = std::atan2(glm::dot(d.startVector, rb.e2), glm::dot(d.startVector, rb.e1));
        }
        else
        {
            grab = nearestRingSample(camera, pivot, rb, d.ringRadius, mouse);
        }
        if (!ringScreenTangent(camera, pivot, rb, d.ringRadius, grab, d.screenDir, d.screenSpeed))
        {
            d.screenDir = glm::dvec2(1.0, 0.0);
            d.screenSpeed = frame.radiusPx;
        }
        break;
    }
    case GizmoHandle::RotateTrackball:
        d.startVector = arcballVector(layout.pivotPx, kTrackballFraction * frame.radiusPx, mouse);
        break;
    case GizmoHandle::ScaleCenter:
    {
        // Grab direction, from the pivot to the mouse. Scale changes with the mouse
        // moved along it.
        glm::dvec2 g = mouse - layout.pivotPx;
        const double len = glm::length(g);
        g = len < kCenterGuardPx * camera.dpiScale ? glm::dvec2(1.0, 0.0) : g / len;
        d.screenDir = g;
        break;
    }
    case GizmoHandle::ScaleAxisX:
    case GizmoHandle::ScaleAxisY:
    case GizmoHandle::ScaleAxisZ:
    {
        d.axis = frame.axes[axisIndexOf(handle)];
        bool ok = false;
        const glm::dvec2 tip = projectOrFail(camera, pivot + layout.worldRadius * d.axis, ok);
        const glm::dvec2 dir = tip - layout.pivotPx;
        const double len = glm::length(dir);
        if (!ok || !(len > 0.0))
        {
            return false;
        }
        d.screenDir = dir / len;
        break;
    }
    default:
        return false;
    }

    d.active = true;
    drag = d;
    return true;
}

bool updateDrag(GizmoDrag & drag, glm::dvec2 mouse, const GizmoSnap & snap, GizmoDelta & delta)
{
    if (!drag.active || !isFinite(mouse))
    {
        return false;
    }
    const GizmoRay ray = screenRay(drag.camera, mouse);
    const glm::dvec3 pivot = drag.frame.pivot;
    const bool snapTranslate = snap.enabled && snap.translateStep > 0.0;
    const double rotateStep = snap.rotateStepDeg * kDegToRad;

    GizmoDelta next;
    next.scaleAxes = drag.frame.axes;
    double lastTotal = drag.lastTotalRad;

    switch (drag.handle)
    {
    case GizmoHandle::MoveAxisX:
    case GizmoHandle::MoveAxisY:
    case GizmoHandle::MoveAxisZ:
    {
        double t = 0.0;
        if (!rayAxisParam(ray, pivot, drag.axis, t))
        {
            return false;
        }
        double total = t - drag.startParam;
        if (snapTranslate)
        {
            total = snapTo(total, snap.translateStep);
        }
        next.translation = drag.axis * total;
        next.distance = total;
        break;
    }
    case GizmoHandle::MovePlaneXY:
    case GizmoHandle::MovePlaneYZ:
    case GizmoHandle::MovePlaneZX:
    case GizmoHandle::MoveCenter:
    {
        glm::dvec3 hit(0.0);
        if (!rayPlaneHit(ray, pivot, drag.normal, hit))
        {
            return false;
        }
        const glm::dvec3 t = constrainTranslation(drag.frame, hit - drag.startHit, snap);
        next.translation = t;
        next.distance = glm::length(t);
        break;
    }
    case GizmoHandle::RotateRingX:
    case GizmoHandle::RotateRingY:
    case GizmoHandle::RotateRingZ:
    case GizmoHandle::RotateView:
    {
        double total = 0.0;
        if (std::abs(glm::dot(ray.direction, drag.normal)) >= kRingEdgeOnDot)
        {
            glm::dvec3 hit(0.0);
            if (!rayPlaneHit(ray, pivot, drag.normal, hit))
            {
                return false;
            }
            // Signed angle from the start vector to the current one, about the normal. It
            // is unwrapped against the last total, so a drag past 360 degrees stays on
            // one continuous count.
            const glm::dvec3 v = hit - pivot;
            const double raw = std::atan2(glm::dot(drag.normal, glm::cross(drag.startVector, v)),
                                          glm::dot(drag.startVector, v));
            total = raw + kTwoPi * std::round((lastTotal - raw) / kTwoPi);
        }
        else
        {
            // Edge-on: mouse motion along the screen tangent of the grab point, divided by
            // the screen speed there.
            total = glm::dot(mouse - drag.startMouse, drag.screenDir) / drag.screenSpeed;
        }
        if (!std::isfinite(total))
        {
            return false;
        }
        lastTotal = total;
        double shown = total;
        if (snap.enabled)
        {
            shown = snapTo(total, rotateStep);
        }
        next.rotation = glm::mat3_cast(glm::angleAxis(shown, drag.normal));
        next.angleDeg = shown / kDegToRad;
        break;
    }
    case GizmoHandle::RotateTrackball:
    {
        const glm::dvec3 v = arcballVector(drag.pivotPx, kTrackballFraction * drag.radiusPx, mouse);
        const glm::dvec3 c = glm::cross(drag.startVector, v);
        const double len = glm::length(c);
        double angle = std::atan2(len, glm::dot(drag.startVector, v));
        if (snap.enabled)
        {
            angle = snapTo(angle, rotateStep);
        }
        if (len > 1e-12)
        {
            // Camera-space axis to world: x right, y up, z toward the viewer (-forward).
            const glm::dvec3 axisCam = c / len;
            const glm::dvec3 axisWorld = axisCam.x * drag.camera.right + axisCam.y * drag.camera.up -
                                         axisCam.z * drag.camera.forward;
            next.rotation = glm::mat3_cast(glm::angleAxis(angle, axisWorld));
        }
        next.angleDeg = angle / kDegToRad;
        break;
    }
    case GizmoHandle::ScaleCenter:
    case GizmoHandle::ScaleAxisX:
    case GizmoHandle::ScaleAxisY:
    case GizmoHandle::ScaleAxisZ:
    {
        const double dpx = glm::dot(mouse - drag.startMouse, drag.screenDir);
        double factor = std::clamp(std::exp(kScaleRate * dpx), kMinFactor, kMaxFactor);
        if (snap.enabled && snap.scaleStepLog2 > 0.0)
        {
            factor = std::exp2(snapTo(std::log2(factor), snap.scaleStepLog2));
            factor = std::clamp(factor, kMinFactor, kMaxFactor);
        }
        next.factor = factor;
        if (drag.handle == GizmoHandle::ScaleCenter)
        {
            for (int i = 0; i < 3; ++i)
            {
                next.scale[i] = drag.frame.scaleAllowed[i] ? factor : 1.0;
            }
        }
        else
        {
            next.scale = glm::dvec3(1.0);
            next.scale[axisIndexOf(drag.handle)] = factor;
        }
        break;
    }
    default:
        return false;
    }

    if (!isFinite(next.translation) || !isFinite(next.scale) || !isFinite(next.rotation[0]) ||
        !isFinite(next.rotation[1]) || !isFinite(next.rotation[2]))
    {
        return false;
    }
    delta = next;
    drag.lastTotalRad = lastTotal;
    return true;
}

void commitDrag(GizmoDrag & drag)
{
    drag = GizmoDrag{};
}

void cancelDrag(GizmoDrag & drag)
{
    drag = GizmoDrag{};
}

bool missedRelease(const GizmoDrag & drag, bool leftMouseDown)
{
    return drag.active && !leftMouseDown;
}

glm::dmat4 instanceEditMatrix(const GizmoDelta & delta, glm::dvec3 pivot)
{
    const glm::dmat3 f = delta.scaleAxes;
    const glm::dmat3 diagonal(delta.scale.x, 0.0, 0.0, 0.0, delta.scale.y, 0.0, 0.0, 0.0, delta.scale.z);
    const glm::dmat3 s = f * diagonal * glm::transpose(f);
    const glm::dmat3 rs = delta.rotation * s;

    glm::dmat4 toPivot(1.0);
    toPivot[3] = glm::dvec4(-pivot, 1.0);
    glm::dmat4 fromPivot(1.0);
    fromPivot[3] = glm::dvec4(pivot + delta.translation, 1.0);
    return fromPivot * glm::dmat4(rs) * toPivot;
}

Similarity gizmoWorldEdit(const GizmoDelta & delta, glm::dvec3 pivot)
{
    if (!(delta.scale.x == delta.scale.y && delta.scale.y == delta.scale.z))
    {
        throw std::invalid_argument("gizmoWorldEdit: the delta's scale is not uniform");
    }
    return worldEditAboutPivot(delta.rotation, delta.scale.x, delta.translation, pivot);
}

} // namespace sabercat::studio
