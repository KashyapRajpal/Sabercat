// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The Studio gizmo core (gizmo.h), through its public header only. Every closed form
// here is computed in double from the camera and the synthetic mouse paths, independently
// of the implementation: the ray through a pixel, the projection, the closest point on an
// axis, the plane hits, the ring's signed atan2, the snapped totals, the instance and
// world edits. The inputs come from a fixed xorshift32 stream, so every run checks the
// same cases.
#include "unit_test.h"

#include "gizmo.h"

#include "sabercat/camera.h"
#include "sabercat/edit_math.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sabercat::unit
{

namespace studio = sabercat::studio;

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kLn2 = 0.69314718055994530942;
// The relative tolerance of the drag math (plan 8.1), in double.
constexpr double kDragRel = 1e-12;
// The pixel tolerance of the ray round trip (plan 8.1).
constexpr double kRoundTripPx = 1e-9;
// Depth at which a point stops projecting (kMinDepth is 0.2 in the float build).
constexpr double kVisibleDepth = 0.2;
// The edge-on threshold of a ring (|dot(ray, normal)| below it uses the screen fallback).
constexpr double kEdgeOn = 0.2;
const double kInf = std::numeric_limits<double>::infinity();

const studio::GizmoSnap kNoSnap{};

// xorshift32: the same sequence on every run.
class Rng
{
  public:
    explicit Rng(uint32_t seed) : m_state(seed) {}

    // Uniform in [lo, hi).
    double uniform(double lo, double hi)
    {
        m_state ^= m_state << 13;
        m_state ^= m_state >> 17;
        m_state ^= m_state << 5;
        return lo + (hi - lo) * (static_cast<double>(m_state) / 4294967296.0);
    }

    glm::dvec3 point(double lo, double hi)
    {
        const double x = uniform(lo, hi);
        const double y = uniform(lo, hi);
        const double z = uniform(lo, hi);
        return glm::dvec3(x, y, z);
    }

    // A unit quaternion: a normalized sample of the 4-cube.
    glm::dquat unitQuaternion()
    {
        for (;;)
        {
            const double w = uniform(-1.0, 1.0);
            const double x = uniform(-1.0, 1.0);
            const double y = uniform(-1.0, 1.0);
            const double z = uniform(-1.0, 1.0);
            const double length = std::sqrt(w * w + x * x + y * y + z * z);
            if (length >= 0.1)
            {
                return glm::dquat(w / length, x / length, y / length, z / length);
            }
        }
    }

  private:
    uint32_t m_state;
};

// ---------------------------------------------------------------------------------------
// Cameras and references.

// A camera at eye, turned by a quarter turn about +Y. The basis is exact (entries 0, 1
// and -1), so the double form is exactly orthonormal and the references need no rounding
// care. The camera looks along its local -Z.
Camera makeCamera(const glm::vec3 & eye, int quarter, float fx, float fy, float cx, float cy, uint32_t width,
                  uint32_t height)
{
    static const float kSin[4] = {0.0f, 1.0f, 0.0f, -1.0f};
    static const float kCos[4] = {1.0f, 0.0f, -1.0f, 0.0f};
    const int q = quarter & 3;
    const glm::vec3 right(kCos[q], 0.0f, -kSin[q]);
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const glm::vec3 back(kSin[q], 0.0f, kCos[q]);
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;
    camera.cameraToWorld = glm::mat4(glm::vec4(right, 0.0f), glm::vec4(up, 0.0f), glm::vec4(back, 0.0f),
                                     glm::vec4(eye, 1.0f));
    return camera;
}

// A general camera from a look-at, for the round trip only: its basis is not exact in
// float, and the gizmo and the reference both use the double inverse of the same matrix.
Camera makeLookAtCamera(const glm::vec3 & eye, const glm::vec3 & target, float fx, float fy, float cx, float cy,
                        uint32_t width, uint32_t height)
{
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;
    camera.cameraToWorld = glm::inverse(glm::lookAt(eye, target, glm::vec3(0.0f, 1.0f, 0.0f)));
    return camera;
}

// The camera as the test reads it: the public Camera, its double matrices, and the gizmo
// camera built from it.
struct Rig
{
    Camera camera;
    studio::GizmoCamera gizmo;
    glm::dmat4 c2w{1.0};
    glm::dmat4 w2c{1.0};
    glm::dvec3 eye{0.0};
    glm::dvec3 forward{0.0, 0.0, -1.0};
    double width = 0.0;
    double height = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

Rig makeRig(const Camera & camera)
{
    Rig rig;
    rig.camera = camera;
    rig.gizmo = studio::makeGizmoCamera(camera, 1.0);
    rig.c2w = glm::dmat4(camera.cameraToWorld);
    rig.w2c = glm::inverse(rig.c2w);
    rig.eye = glm::dvec3(rig.c2w[3]);
    rig.forward = -glm::dvec3(rig.c2w[2]);
    rig.width = static_cast<double>(camera.width);
    rig.height = static_cast<double>(camera.height);
    rig.fx = static_cast<double>(camera.fx);
    rig.fy = static_cast<double>(camera.fy);
    rig.cx = static_cast<double>(camera.cx);
    rig.cy = static_cast<double>(camera.cy);
    return rig;
}

// Four exact axis-aligned cameras with different positions, turns and intrinsics.
std::array<Rig, 4> standardRigs()
{
    return {
        makeRig(makeCamera(glm::vec3(0.0f), 0, 100.0f, 100.0f, 128.0f, 96.0f, 256, 192)),
        makeRig(makeCamera(glm::vec3(1.5f, -0.75f, 2.0f), 1, 100.0f, 100.0f, 128.0f, 96.0f, 256, 192)),
        makeRig(makeCamera(glm::vec3(-2.0f, 0.5f, 3.25f), 2, 120.0f, 90.0f, 120.0f, 100.0f, 256, 192)),
        makeRig(makeCamera(glm::vec3(0.5f, 2.0f, -1.0f), 3, 150.0f, 140.0f, 100.0f, 40.0f, 200, 80)),
    };
}

// Frame axes to test with: the world axes, and a cyclic permutation (a proper rotation).
std::array<glm::dmat3, 2> testFrames()
{
    return {glm::dmat3(1.0),
            glm::dmat3(glm::dvec3(0.0, 1.0, 0.0), glm::dvec3(0.0, 0.0, 1.0), glm::dvec3(1.0, 0.0, 0.0))};
}

struct RefRay
{
    glm::dvec3 origin{0.0};
    glm::dvec3 direction{0.0, 0.0, -1.0};
};

// The reference ray through a pixel: the camera-space direction ((u - cx) / fx,
// -(v - cy) / fy, -1), rotated to world and normalized.
RefRay refRay(const Rig & rig, const glm::dvec2 & pixel)
{
    const glm::dvec3 cameraDir((pixel.x - rig.cx) / rig.fx, -(pixel.y - rig.cy) / rig.fy, -1.0);
    const glm::dvec3 world = glm::dvec3(rig.c2w * glm::dvec4(cameraDir, 0.0));
    RefRay ray;
    ray.origin = rig.eye;
    ray.direction = world / glm::length(world);
    return ray;
}

// The reference projection in double: camera-space depth -z, u = fx x / depth + cx,
// v = cy - fy y / depth. False when the point is not in front of the camera.
bool refProject(const Rig & rig, const glm::dvec3 & p, glm::dvec2 & pixel, double & depth)
{
    const glm::dvec3 c = glm::dvec3(rig.w2c * glm::dvec4(p, 1.0));
    depth = -c.z;
    if (!(depth > 0.0))
    {
        return false;
    }
    pixel = glm::dvec2(rig.fx * c.x / depth + rig.cx, rig.cy - rig.fy * c.y / depth);
    return true;
}

// The point on the rig's forward axis at the given depth, from the eye.
glm::dvec3 pivotAt(const Rig & rig, double depth)
{
    return rig.eye + depth * rig.forward;
}

glm::dvec2 randomPixel(Rng & rng, const Rig & rig, double margin)
{
    const double x = rng.uniform(-margin, rig.width + margin);
    const double y = rng.uniform(-margin, rig.height + margin);
    return glm::dvec2(x, y);
}

// The parameter of the point on the line p + t a that is closest to the ray (unit a).
double axisParameter(const RefRay & ray, const glm::dvec3 & p, const glm::dvec3 & a)
{
    const glm::dvec3 w = ray.origin - p;
    const double b = glm::dot(ray.direction, a);
    const double d = glm::dot(ray.direction, w);
    const double e = glm::dot(a, w);
    return (e - b * d) / (1.0 - b * b);
}

// The ray parameter of the point on the ray closest to the axis line through p with unit
// a. Positive when that point is in front of the camera.
double rayParameter(const RefRay & ray, const glm::dvec3 & p, const glm::dvec3 & a)
{
    const glm::dvec3 w = ray.origin - p;
    const double b = glm::dot(ray.direction, a);
    return (b * glm::dot(a, w) - glm::dot(ray.direction, w)) / (1.0 - b * b);
}

// The hit of the ray with the plane through p with normal n.
glm::dvec3 planeHit(const RefRay & ray, const glm::dvec3 & p, const glm::dvec3 & n)
{
    const double t = glm::dot(p - ray.origin, n) / glm::dot(ray.direction, n);
    return ray.origin + t * ray.direction;
}

// True when the ray is not edge-on to the plane and hits it in front of the camera.
bool hitsPlaneInFront(const RefRay & ray, const glm::dvec3 & p, const glm::dvec3 & n)
{
    const double d = glm::dot(ray.direction, n);
    if (std::abs(d) < kEdgeOn)
    {
        return false;
    }
    return glm::dot(p - ray.origin, n) / d > 0.0;
}

// The closed-form ring angle about n through p, from two mouse pixels: the signed atan2
// of the start and current hit vectors, in radians. False when either ray is edge-on or
// misses the plane in front of the camera, where the core uses its screen fallback.
bool ringAngle(const Rig & rig, const glm::dvec3 & p, const glm::dvec3 & n, const glm::dvec2 & m0,
               const glm::dvec2 & m1, double & radians)
{
    const RefRay r0 = refRay(rig, m0);
    const RefRay r1 = refRay(rig, m1);
    if (!hitsPlaneInFront(r0, p, n) || !hitsPlaneInFront(r1, p, n))
    {
        return false;
    }
    const glm::dvec3 v0 = planeHit(r0, p, n) - p;
    const glm::dvec3 v1 = planeHit(r1, p, n) - p;
    radians = std::atan2(glm::dot(n, glm::cross(v0, v1)), glm::dot(v0, v1));
    return true;
}

// Rodrigues' rotation about the unit axis n by angle, in double.
glm::dmat3 rodrigues(const glm::dvec3 & n, double angle)
{
    const glm::dmat3 k(glm::dvec3(0.0, n.z, -n.y), glm::dvec3(-n.z, 0.0, n.x), glm::dvec3(n.y, -n.x, 0.0));
    return glm::dmat3(1.0) + std::sin(angle) * k + (1.0 - std::cos(angle)) * (k * k);
}

// ---------------------------------------------------------------------------------------
// Comparison helpers.

double maxAbsDiff(const glm::dvec3 & a, const glm::dvec3 & b)
{
    const glm::dvec3 d = a - b;
    return std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)});
}

double matrixDiff(const glm::dmat3 & a, const glm::dmat3 & b)
{
    double d = 0.0;
    for (int c = 0; c < 3; ++c)
    {
        d = std::max(d, maxAbsDiff(a[c], b[c]));
    }
    return d;
}

double matrixDiff(const glm::dmat4 & a, const glm::dmat4 & b)
{
    double d = 0.0;
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            d = std::max(d, std::abs(a[c][r] - b[c][r]));
        }
    }
    return d;
}

double maxAbsValue(const glm::dmat4 & m)
{
    double v = 0.0;
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            v = std::max(v, std::abs(m[c][r]));
        }
    }
    return v;
}

double orthonormalError(const glm::dmat3 & r)
{
    return matrixDiff(glm::transpose(r) * r, glm::dmat3(1.0));
}

double determinant3(const glm::dmat3 & r)
{
    return glm::dot(r[0], glm::cross(r[1], r[2]));
}

// The largest difference of every field a drag reports.
double deltaDifference(const studio::GizmoDelta & a, const studio::GizmoDelta & b)
{
    double d = 0.0;
    d = std::max(d, maxAbsDiff(a.translation, b.translation));
    d = std::max(d, maxAbsDiff(a.scale, b.scale));
    d = std::max(d, matrixDiff(a.rotation, b.rotation));
    d = std::max(d, matrixDiff(a.scaleAxes, b.scaleAxes));
    d = std::max(d, std::abs(a.angleDeg - b.angleDeg));
    d = std::max(d, std::abs(a.factor - b.factor));
    d = std::max(d, std::abs(a.distance - b.distance));
    return d;
}

// The layout shape of a handle, or null when the handle is not shown.
const studio::GizmoShape * findShape(const studio::GizmoLayout & layout, studio::GizmoHandle handle)
{
    for (int i = 0; i < layout.count; ++i)
    {
        if (layout.shapes[i].handle == handle)
        {
            return &layout.shapes[i];
        }
    }
    return nullptr;
}

bool hasShape(const studio::GizmoLayout & layout, studio::GizmoHandle handle)
{
    return findShape(layout, handle) != nullptr;
}

studio::GizmoHandle offsetHandle(studio::GizmoHandle first, int k)
{
    return static_cast<studio::GizmoHandle>(static_cast<int>(first) + k);
}

// True when every sample of the straight mouse path from m0 to m1 is clear of the ring
// or plane with normal n (or n is zero), so that the path never meets the fallback.
bool pathClear(const Rig & rig, const glm::dvec2 & m0, const glm::dvec2 & m1, const glm::dvec3 & n)
{
    if (glm::length(n) == 0.0)
    {
        return true;
    }
    for (int i = 0; i <= 50; ++i)
    {
        const glm::dvec2 m = m0 + (static_cast<double>(i) / 50.0) * (m1 - m0);
        if (std::abs(glm::dot(refRay(rig, m).direction, n)) < 0.3)
        {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// Test 1: the screen ray round trip.

void testRayRoundTrip(Context & ctx)
{
    const std::array<Rig, 5> rigs = {
        makeRig(makeCamera(glm::vec3(0.0f), 0, 100.0f, 100.0f, 128.0f, 96.0f, 256, 192)),
        makeRig(makeCamera(glm::vec3(1.5f, -0.75f, 2.0f), 1, 100.0f, 100.0f, 64.0f, 48.0f, 128, 96)),
        makeRig(makeCamera(glm::vec3(-2.0f, 0.5f, 3.25f), 2, 120.0f, 90.0f, 60.0f, 50.0f, 128, 96)),
        makeRig(makeCamera(glm::vec3(0.5f, 2.0f, -1.0f), 3, 150.0f, 140.0f, 100.0f, 40.0f, 200, 80)),
        makeRig(makeLookAtCamera(glm::vec3(1.0f, 2.0f, 3.0f), glm::vec3(0.2f, -0.4f, -1.0f), 80.0f, 80.0f, 50.0f,
                                 40.0f, 100, 80)),
    };
    const double depths[] = {1e-3, 0.05, 0.5, 3.0, 1e2, 1e6};
    for (const Rig & rig : rigs)
    {
        const glm::dvec2 pixels[] = {glm::dvec2(0.5, 0.5), glm::dvec2(rig.cx, rig.cy),
                                     glm::dvec2(rig.width - 0.5, rig.height - 0.5),
                                     glm::dvec2(0.3 * rig.width, 0.7 * rig.height)};
        for (const glm::dvec2 & pixel : pixels)
        {
            const studio::GizmoRay ray = studio::screenRay(rig.gizmo, pixel);
            const RefRay reference = refRay(rig, pixel);
            UNIT_CHECK_NEAR(ctx, glm::length(ray.direction), 1.0, 1e-12);
            UNIT_CHECK_NEAR(ctx, maxAbsDiff(ray.direction, reference.direction), 0.0, 1e-12);
            for (const double depth : depths)
            {
                // The world point at camera depth `depth` along the ray: camera-space z = -depth.
                const double zOrigin = (rig.w2c * glm::dvec4(ray.origin, 1.0)).z;
                const double zDirection = (rig.w2c * glm::dvec4(ray.direction, 0.0)).z;
                const double t = (-depth - zOrigin) / zDirection;
                const glm::dvec3 point = ray.origin + t * ray.direction;

                glm::dvec2 back(0.0);
                double backDepth = 0.0;
                UNIT_CHECK(ctx, refProject(rig, point, back, backDepth));
                UNIT_CHECK_NEAR(ctx, backDepth, depth, 1e-9 * depth);
                UNIT_CHECK_NEAR(ctx, back.x, pixel.x, kRoundTripPx);
                UNIT_CHECK_NEAR(ctx, back.y, pixel.y, kRoundTripPx);

                glm::dvec2 gizmoPixel(0.0);
                double gizmoDepth = 0.0;
                const bool projected = studio::gizmoProject(rig.gizmo, point, gizmoPixel, gizmoDepth);
                if (depth > kVisibleDepth)
                {
                    UNIT_CHECK(ctx, projected);
                    UNIT_CHECK_NEAR(ctx, gizmoPixel.x, pixel.x, kRoundTripPx);
                    UNIT_CHECK_NEAR(ctx, gizmoPixel.y, pixel.y, kRoundTripPx);
                    UNIT_CHECK_NEAR(ctx, gizmoDepth, depth, 1e-9 * depth);
                }
                else
                {
                    // At or below kMinDepth the projection refuses, and leaves the outputs alone.
                    UNIT_CHECK(ctx, !projected);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Test 2: axis moves, plane moves and the center move, against the closed forms.

void testAxisAndPlaneMoves(Context & ctx)
{
    Rng rng(0x5E6F7081u);
    const std::array<Rig, 4> rigs = standardRigs();
    const std::array<glm::dmat3, 2> frames = testFrames();
    const studio::GizmoHandle planes[] = {studio::GizmoHandle::MovePlaneXY, studio::GizmoHandle::MovePlaneYZ,
                                          studio::GizmoHandle::MovePlaneZX};
    // The normal of each plane is the frame axis it does not span.
    const int planeNormal[] = {2, 0, 1};

    for (const Rig & rig : rigs)
    {
        for (const glm::dmat3 & axes : frames)
        {
            for (const double depth : {2.5, 12.0})
            {
                studio::GizmoFrame frame;
                frame.pivot = pivotAt(rig, depth) + rng.point(-0.5, 0.5);
                frame.axes = axes;
                studio::GizmoLayout layout;
                studio::buildGizmoLayout(frame, studio::GizmoMode::Move, rig.gizmo, layout);

                // Axis moves.
                for (int k = 0; k < 3; ++k)
                {
                    const studio::GizmoHandle handle = offsetHandle(studio::GizmoHandle::MoveAxisX, k);
                    const bool shown = hasShape(layout, handle);
                    const glm::dvec3 a = axes[k];
                    for (int c = 0; c < 20; ++c)
                    {
                        const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
                        const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
                        // The core refuses a ray whose closest point on the axis is behind the
                        // camera, at the start or at the update; those pairs are not in scope.
                        const RefRay r0 = refRay(rig, m0);
                        const RefRay r1 = refRay(rig, m1);
                        if (rayParameter(r0, frame.pivot, a) <= 0.0 || rayParameter(r1, frame.pivot, a) <= 0.0)
                        {
                            continue;
                        }
                        studio::GizmoDrag drag;
                        const bool began = studio::beginDrag(drag, frame, handle, m0, rig.gizmo);
                        UNIT_CHECK(ctx, began == shown);
                        if (!shown)
                        {
                            continue;
                        }
                        studio::GizmoDelta delta;
                        UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
                        const double t0 = axisParameter(r0, frame.pivot, a);
                        const double t1 = axisParameter(r1, frame.pivot, a);
                        const glm::dvec3 expected = (t1 - t0) * a;
                        UNIT_CHECK_NEAR(ctx, delta.distance, t1 - t0, kDragRel * (1.0 + std::abs(t1 - t0)));
                        UNIT_CHECK_NEAR(ctx, maxAbsDiff(delta.translation, expected), 0.0,
                                        kDragRel * (1.0 + glm::length(expected)));
                    }
                }

                // Plane moves: the translation is the difference of the two plane hits.
                for (int k = 0; k < 3; ++k)
                {
                    const studio::GizmoHandle handle = planes[k];
                    const glm::dvec3 n = axes[planeNormal[k]];
                    const bool shown = hasShape(layout, handle);
                    for (int c = 0; c < 20; ++c)
                    {
                        const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
                        const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
                        const RefRay r0 = refRay(rig, m0);
                        const RefRay r1 = refRay(rig, m1);
                        if (!hitsPlaneInFront(r0, frame.pivot, n) || !hitsPlaneInFront(r1, frame.pivot, n))
                        {
                            continue;
                        }
                        studio::GizmoDrag drag;
                        const bool began = studio::beginDrag(drag, frame, handle, m0, rig.gizmo);
                        UNIT_CHECK(ctx, began == shown);
                        if (!shown)
                        {
                            continue;
                        }
                        studio::GizmoDelta delta;
                        UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
                        const glm::dvec3 expected = planeHit(r1, frame.pivot, n) - planeHit(r0, frame.pivot, n);
                        UNIT_CHECK_NEAR(ctx, maxAbsDiff(delta.translation, expected), 0.0,
                                        kDragRel * (1.0 + glm::length(expected)));
                        UNIT_CHECK_NEAR(ctx, delta.distance, glm::length(expected),
                                        kDragRel * (1.0 + glm::length(expected)));
                    }
                }

                // The center move: the plane through the pivot, normal to the view direction.
                for (int c = 0; c < 20; ++c)
                {
                    const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
                    const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
                    studio::GizmoDrag drag;
                    UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveCenter, m0, rig.gizmo));
                    studio::GizmoDelta delta;
                    UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
                    const RefRay r0 = refRay(rig, m0);
                    const RefRay r1 = refRay(rig, m1);
                    const glm::dvec3 expected
                        = planeHit(r1, frame.pivot, rig.forward) - planeHit(r0, frame.pivot, rig.forward);
                    UNIT_CHECK_NEAR(ctx, maxAbsDiff(delta.translation, expected), 0.0,
                                    kDragRel * (1.0 + glm::length(expected)));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Test 3: ring rotation, the signed atan2 and the rotation it generates.

void testRingRotation(Context & ctx)
{
    Rng rng(0x6F708192u);
    const std::array<Rig, 4> rigs = standardRigs();
    const std::array<glm::dmat3, 2> frames = testFrames();
    for (const Rig & rig : rigs)
    {
        for (const glm::dmat3 & axes : frames)
        {
            for (const double depth : {2.5, 12.0})
            {
                studio::GizmoFrame frame;
                frame.pivot = pivotAt(rig, depth) + rng.point(-0.5, 0.5);
                frame.axes = axes;
                studio::GizmoLayout layout;
                studio::buildGizmoLayout(frame, studio::GizmoMode::Rotate, rig.gizmo, layout);
                for (int k = 0; k < 3; ++k)
                {
                    const studio::GizmoHandle handle = offsetHandle(studio::GizmoHandle::RotateRingX, k);
                    const bool shown = hasShape(layout, handle);
                    const glm::dvec3 n = axes[k];
                    for (int c = 0; c < 40; ++c)
                    {
                        const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
                        const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
                        double radians = 0.0;
                        if (!ringAngle(rig, frame.pivot, n, m0, m1, radians))
                        {
                            continue;
                        }
                        studio::GizmoDrag drag;
                        const bool began = studio::beginDrag(drag, frame, handle, m0, rig.gizmo);
                        UNIT_CHECK(ctx, began == shown);
                        if (!shown)
                        {
                            continue;
                        }
                        studio::GizmoDelta delta;
                        UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
                        const double expectedDeg = radians * 180.0 / kPi;
                        UNIT_CHECK_NEAR(ctx, delta.angleDeg, expectedDeg, kDragRel * (1.0 + std::abs(expectedDeg)));
                        UNIT_CHECK_NEAR(ctx, matrixDiff(delta.rotation, rodrigues(n, radians)), 0.0, 1e-12);
                        UNIT_CHECK_NEAR(ctx, orthonormalError(delta.rotation), 0.0, 1e-12);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Test 3b: the edge-on ring fallback, and its continuity at the 0.2 threshold.

// The grab sits on the Y ring, which is drawn at its layout radius (96 px at the pivot's
// depth), and the mouse runs along the screen tangent through the 0.2 edge-on threshold.
// A ring is left out of the layout when any of its points does not project, so every
// point of this ring is kept in front of the camera.
struct EdgeOnScene
{
    Rig rig;
    studio::GizmoFrame frame;
    glm::dvec3 normal{0.0, 1.0, 0.0};
    glm::dvec3 grab{0.0};
    glm::dvec2 grabPx{0.0};
    glm::dvec2 screenTangent{1.0, 0.0};
};

EdgeOnScene makeEdgeOnScene()
{
    EdgeOnScene scene;
    // The eye 1 above the origin, the pivot 3 ahead on the ring plane y = 0. Along the ring
    // the eye-to-point distance L runs over [1.9, 5.5], and the ray's dot with the normal is
    // -1 / L, so the 0.2 threshold (L = 5) lies on the ring.
    const double height = 1.0;
    const double pivotDepth = 3.0;
    scene.rig = makeRig(makeCamera(glm::vec3(0.0f, 1.0f, 0.0f), 0, 120.0f, 120.0f, 128.0f, 96.0f, 256, 192));
    scene.frame.pivot = glm::dvec3(0.0, 0.0, -pivotDepth);
    // The layout ring's world radius: 96 px at this depth.
    const double radius = 96.0 * pivotDepth / 120.0;
    // The grab: the ring point 0.03 short of the threshold distance, so that the threshold
    // lies a few pixels down the screen tangent. Its distance to the eye is
    // |q - eye|^2 = R^2 + h^2 + D^2 - 2 D R sin(theta).
    const double L = height / kEdgeOn - 0.03;
    const double sinTheta
        = (radius * radius + height * height + pivotDepth * pivotDepth - L * L) / (2.0 * pivotDepth * radius);
    const double cosTheta = std::sqrt(1.0 - sinTheta * sinTheta);
    scene.grab = scene.frame.pivot + radius * glm::dvec3(cosTheta, 0.0, sinTheta);
    glm::dvec2 pixel(0.0);
    double depth = 0.0;
    refProject(scene.rig, scene.grab, pixel, depth);
    scene.grabPx = pixel;
    // The ring's world tangent at the grab, projected: the screen tangent.
    const glm::dvec3 tangent = glm::normalize(glm::cross(scene.normal, scene.grab - scene.frame.pivot));
    const double eps = 1e-7;
    glm::dvec2 a(0.0);
    glm::dvec2 b(0.0);
    refProject(scene.rig, scene.grab + eps * tangent, a, depth);
    refProject(scene.rig, scene.grab - eps * tangent, b, depth);
    scene.screenTangent = glm::normalize(a - b);
    return scene;
}

void testRingEdgeOnContinuity(Context & ctx)
{
    const EdgeOnScene scene = makeEdgeOnScene();
    // A ring that is hidden cannot be grabbed, so the grab needs the Y ring shown.
    studio::GizmoLayout layout;
    studio::buildGizmoLayout(scene.frame, studio::GizmoMode::Rotate, scene.rig.gizmo, layout);
    UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::RotateRingY));
    studio::GizmoDrag drag;
    UNIT_CHECK(ctx, studio::beginDrag(drag, scene.frame, studio::GizmoHandle::RotateRingY, scene.grabPx,
                                      scene.rig.gizmo));

    // Mouse motion along the screen tangent at the grab, through the threshold.
    const int samples = 60001;
    const double span = 20.0;
    std::vector<double> angles(static_cast<size_t>(samples), 0.0);
    bool allValid = true;
    bool sawHit = false;
    bool sawFallback = false;
    bool allFinite = true;
    for (int i = 0; i < samples; ++i)
    {
        const double s = -span + 2.0 * span * static_cast<double>(i) / static_cast<double>(samples - 1);
        const glm::dvec2 m = scene.grabPx + s * scene.screenTangent;
        studio::GizmoDelta delta;
        allValid = studio::updateDrag(drag, m, kNoSnap, delta) && allValid;
        angles[static_cast<size_t>(i)] = delta.angleDeg;
        allFinite = allFinite && std::isfinite(delta.angleDeg);
        const double dotAbs = std::abs(glm::dot(refRay(scene.rig, m).direction, scene.normal));
        sawHit = sawHit || dotAbs >= kEdgeOn;
        sawFallback = sawFallback || dotAbs < kEdgeOn;
    }
    UNIT_CHECK(ctx, allValid);
    UNIT_CHECK(ctx, allFinite);
    UNIT_CHECK(ctx, sawHit && sawFallback);

    double maxJump = 0.0;
    for (int i = 0; i + 1 < samples; ++i)
    {
        maxJump = std::max(maxJump, std::abs(angles[static_cast<size_t>(i + 1)] - angles[static_cast<size_t>(i)]));
    }
    std::cout << "ring edge-on continuity: max jump between consecutive samples (" << samples
              << " samples over +/-" << span << " px) = " << maxJump << " deg" << std::endl;
    UNIT_CHECK(ctx, maxJump <= 1.0);

    // Edge-on (the ray lies in the ring plane, row cy): the fallback gives a finite angle.
    studio::GizmoDrag edgeDrag;
    UNIT_CHECK(ctx, studio::beginDrag(edgeDrag, scene.frame, studio::GizmoHandle::RotateRingY, scene.grabPx,
                                      scene.rig.gizmo));
    studio::GizmoDelta edgeDelta;
    const glm::dvec2 edgePixel(scene.rig.cx + 36.0, scene.rig.cy);
    UNIT_CHECK(ctx, std::abs(glm::dot(refRay(scene.rig, edgePixel).direction, scene.normal)) < 1e-12);
    UNIT_CHECK(ctx, studio::updateDrag(edgeDrag, edgePixel, kNoSnap, edgeDelta));
    UNIT_CHECK(ctx, std::isfinite(edgeDelta.angleDeg));
    UNIT_CHECK(ctx, orthonormalError(edgeDelta.rotation) <= 1e-12);
}

// ---------------------------------------------------------------------------------------
// Test 4: the trackball is a proper rotation, and the identity at zero motion.

void testTrackball(Context & ctx)
{
    Rng rng(0x7081929Au);
    const std::array<Rig, 4> rigs = standardRigs();
    for (const Rig & rig : rigs)
    {
        studio::GizmoFrame frame;
        frame.pivot = pivotAt(rig, 5.0);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Rotate, rig.gizmo, layout);
        const bool shown = hasShape(layout, studio::GizmoHandle::RotateTrackball);
        const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
        studio::GizmoDrag drag;
        const bool began = studio::beginDrag(drag, frame, studio::GizmoHandle::RotateTrackball, m0, rig.gizmo);
        UNIT_CHECK(ctx, began == shown);
        if (!shown)
        {
            continue;
        }

        // Zero motion: the identity.
        studio::GizmoDelta still;
        UNIT_CHECK(ctx, studio::updateDrag(drag, m0, kNoSnap, still));
        UNIT_CHECK_NEAR(ctx, matrixDiff(still.rotation, glm::dmat3(1.0)), 0.0, 1e-12);

        for (int c = 0; c < 40; ++c)
        {
            const glm::dvec2 m1 = randomPixel(rng, rig, 300.0);
            studio::GizmoDelta delta;
            UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
            UNIT_CHECK_NEAR(ctx, orthonormalError(delta.rotation), 0.0, 1e-12);
            UNIT_CHECK_NEAR(ctx, determinant3(delta.rotation), 1.0, 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Test 5: scale. factor = exp(ln 2 / 100 * dpx), positive, clamped to [2^-20, 2^20].

void testScale(Context & ctx)
{
    Rng rng(0x8192A3B4u);
    const std::array<Rig, 4> rigs = standardRigs();
    const studio::GizmoHandle axisHandles[] = {studio::GizmoHandle::ScaleAxisX, studio::GizmoHandle::ScaleAxisY,
                                               studio::GizmoHandle::ScaleAxisZ};
    const double twoPow20 = std::ldexp(1.0, 20);
    const double twoPowMinus20 = std::ldexp(1.0, -20);
    for (const Rig & rig : rigs)
    {
        studio::GizmoFrame frame;
        frame.pivot = pivotAt(rig, 5.0);
        frame.allowPerAxisScale = true;
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Scale, rig.gizmo, layout);

        glm::dvec2 pivotPx(0.0);
        double pivotDepth = 0.0;
        UNIT_CHECK(ctx, refProject(rig, frame.pivot, pivotPx, pivotDepth));
        const glm::dvec2 m0 = pivotPx + glm::dvec2(5.0, 3.0);

        for (int k = 0; k < 3; ++k)
        {
            const studio::GizmoHandle handle = axisHandles[k];
            if (!hasShape(layout, handle))
            {
                studio::GizmoDrag drag;
                UNIT_CHECK(ctx, !studio::beginDrag(drag, frame, handle, m0, rig.gizmo));
                continue;
            }
            // The screen direction of the axis: the projected line through the pivot.
            const glm::dvec3 axis = frame.axes[k];
            glm::dvec2 tipPx(0.0);
            double tipDepth = 0.0;
            UNIT_CHECK(ctx, refProject(rig, frame.pivot + axis, tipPx, tipDepth));
            const glm::dvec2 dir = glm::normalize(tipPx - pivotPx);
            const glm::dvec2 perp(-dir.y, dir.x);
            for (int c = 0; c < 40; ++c)
            {
                const double along = rng.uniform(-150.0, 150.0);
                const double across = rng.uniform(-60.0, 60.0);
                const glm::dvec2 m1 = m0 + along * dir + across * perp;
                studio::GizmoDrag drag;
                UNIT_CHECK(ctx, studio::beginDrag(drag, frame, handle, m0, rig.gizmo));
                studio::GizmoDelta delta;
                UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
                const double dpx = glm::dot(m1 - m0, dir);
                const double factor = std::exp(kLn2 / 100.0 * dpx);
                UNIT_CHECK_NEAR(ctx, delta.factor, factor, kDragRel * factor);
                UNIT_CHECK_NEAR(ctx, delta.scale[k], factor, kDragRel * factor);
                for (int j = 0; j < 3; ++j)
                {
                    if (j != k)
                    {
                        UNIT_CHECK_NEAR(ctx, delta.scale[j], 1.0, kDragRel);
                    }
                }
                UNIT_CHECK(ctx, delta.factor > 0.0);
                UNIT_CHECK_NEAR(ctx, matrixDiff(delta.scaleAxes, frame.axes), 0.0, kDragRel);
            }

            // Clamp: huge motion either way saturates at 2^20 and 2^-20.
            studio::GizmoDrag up;
            UNIT_CHECK(ctx, studio::beginDrag(up, frame, handle, m0, rig.gizmo));
            studio::GizmoDelta big;
            UNIT_CHECK(ctx, studio::updateDrag(up, m0 + 1e6 * dir, kNoSnap, big));
            UNIT_CHECK_NEAR(ctx, big.factor, twoPow20, kDragRel * twoPow20);
            studio::GizmoDrag down;
            UNIT_CHECK(ctx, studio::beginDrag(down, frame, handle, m0, rig.gizmo));
            studio::GizmoDelta shrink;
            UNIT_CHECK(ctx, studio::updateDrag(down, m0 - 1e6 * dir, kNoSnap, shrink));
            UNIT_CHECK_NEAR(ctx, shrink.factor, twoPowMinus20, kDragRel * twoPowMinus20);
        }

        // The uniform scale: always positive and inside the clamp, for any motion.
        studio::GizmoDrag center;
        UNIT_CHECK(ctx, studio::beginDrag(center, frame, studio::GizmoHandle::ScaleCenter, m0, rig.gizmo));
        bool inRange = true;
        for (int c = 0; c < 300; ++c)
        {
            const glm::dvec2 m1 = randomPixel(rng, rig, 2000.0);
            studio::GizmoDrag drag;
            studio::beginDrag(drag, frame, studio::GizmoHandle::ScaleCenter, m0, rig.gizmo);
            studio::GizmoDelta delta;
            inRange = studio::updateDrag(drag, m1, kNoSnap, delta) && inRange;
            inRange = inRange && delta.factor > 0.0 && delta.factor >= twoPowMinus20 && delta.factor <= twoPow20;
        }
        UNIT_CHECK(ctx, inRange);
    }
}

// ---------------------------------------------------------------------------------------
// Test 6: snapping applies to the total since the drag start.

void testSnapping(Context & ctx)
{
    Rng rng(0x92A3B4C5u);
    const std::array<Rig, 4> rigs = standardRigs();
    const std::array<glm::dmat3, 2> frames = testFrames();

    studio::GizmoSnap rotateSnap;
    rotateSnap.enabled = true;
    rotateSnap.rotateStepDeg = 15.0;

    studio::GizmoSnap scaleSnap;
    scaleSnap.enabled = true;
    scaleSnap.scaleStepLog2 = 0.1;

    studio::GizmoSnap translateSnap;
    translateSnap.enabled = true;
    translateSnap.translateStep = 0.5;

    // Rotations snap to the nearest multiple of 15 degrees of the closed-form total.
    for (const Rig & rig : rigs)
    {
        for (const glm::dmat3 & axes : frames)
        {
            studio::GizmoFrame frame;
            frame.pivot = pivotAt(rig, 5.0);
            frame.axes = axes;
            for (int k = 0; k < 3; ++k)
            {
                const studio::GizmoHandle handle = offsetHandle(studio::GizmoHandle::RotateRingX, k);
                const glm::dvec3 n = axes[k];
                for (int c = 0; c < 30; ++c)
                {
                    const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
                    const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
                    double radians = 0.0;
                    if (!ringAngle(rig, frame.pivot, n, m0, m1, radians))
                    {
                        continue;
                    }
                    const double rawDeg = radians * 180.0 / kPi;
                    const double snappedDeg = std::round(rawDeg / 15.0) * 15.0;

                    studio::GizmoDrag snapped;
                    UNIT_CHECK(ctx, studio::beginDrag(snapped, frame, handle, m0, rig.gizmo));
                    studio::GizmoDelta snapOut;
                    UNIT_CHECK(ctx, studio::updateDrag(snapped, m1, rotateSnap, snapOut));
                    UNIT_CHECK_NEAR(ctx, snapOut.angleDeg, snappedDeg, 1e-9);
                    UNIT_CHECK_NEAR(ctx, matrixDiff(snapOut.rotation, rodrigues(n, snappedDeg * kPi / 180.0)), 0.0,
                                    1e-12);

                    studio::GizmoDrag raw;
                    UNIT_CHECK(ctx, studio::beginDrag(raw, frame, handle, m0, rig.gizmo));
                    studio::GizmoDelta rawOut;
                    UNIT_CHECK(ctx, studio::updateDrag(raw, m1, kNoSnap, rawOut));
                    UNIT_CHECK_NEAR(ctx, rawOut.angleDeg, rawDeg, kDragRel * (1.0 + std::abs(rawDeg)));
                }
            }
        }
    }

    // Scale factors snap to 2^(0.1 k), with the closed-form total as the input.
    for (const Rig & rig : rigs)
    {
        studio::GizmoFrame frame;
        frame.pivot = pivotAt(rig, 5.0);
        frame.allowPerAxisScale = true;
        // The X scale handle is hidden on a rig whose X axis points at the camera.
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Scale, rig.gizmo, layout);
        if (!hasShape(layout, studio::GizmoHandle::ScaleAxisX))
        {
            continue;
        }
        glm::dvec2 pivotPx(0.0);
        double depth = 0.0;
        refProject(rig, frame.pivot, pivotPx, depth);
        glm::dvec2 tipPx(0.0);
        refProject(rig, frame.pivot + frame.axes[0], tipPx, depth);
        const glm::dvec2 dir = glm::normalize(tipPx - pivotPx);
        const glm::dvec2 m0 = pivotPx + glm::dvec2(5.0, 3.0);
        for (int c = 0; c < 60; ++c)
        {
            const glm::dvec2 m1 = m0 + rng.uniform(-150.0, 150.0) * dir;
            const double factor = std::exp(kLn2 / 100.0 * glm::dot(m1 - m0, dir));
            const double expected = std::exp2(std::round(std::log2(factor) / 0.1) * 0.1);
            studio::GizmoDrag drag;
            UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::ScaleAxisX, m0, rig.gizmo));
            studio::GizmoDelta delta;
            UNIT_CHECK(ctx, studio::updateDrag(drag, m1, scaleSnap, delta));
            UNIT_CHECK_NEAR(ctx, delta.factor, expected, kDragRel * (1.0 + expected));
            UNIT_CHECK_NEAR(ctx, delta.scale[0], expected, kDragRel * (1.0 + expected));
        }
    }

    // Translations snap to multiples of the step along the axis.
    {
        const Rig rig = rigs[0];
        studio::GizmoFrame frame;
        frame.pivot = pivotAt(rig, 5.0);
        const glm::dvec3 a = frame.axes[0];
        for (int c = 0; c < 60; ++c)
        {
            const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
            const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
            const RefRay r0 = refRay(rig, m0);
            const RefRay r1 = refRay(rig, m1);
            const double raw = axisParameter(r1, frame.pivot, a) - axisParameter(r0, frame.pivot, a);
            const double expected = std::round(raw / 0.5) * 0.5;
            studio::GizmoDrag drag;
            UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, m0, rig.gizmo));
            studio::GizmoDelta delta;
            UNIT_CHECK(ctx, studio::updateDrag(drag, m1, translateSnap, delta));
            UNIT_CHECK_NEAR(ctx, delta.distance, expected, kDragRel * (1.0 + std::abs(expected)));
            UNIT_CHECK_NEAR(ctx, maxAbsDiff(delta.translation, expected * a), 0.0,
                            kDragRel * (1.0 + std::abs(expected)));
        }

        // A disabled snap ignores the steps: the closed form comes through.
        studio::GizmoSnap off;
        off.enabled = false;
        off.translateStep = 0.5;
        off.rotateStepDeg = 15.0;
        off.scaleStepLog2 = 0.1;
        const glm::dvec2 m0 = randomPixel(rng, rig, 20.0);
        const glm::dvec2 m1 = randomPixel(rng, rig, 20.0);
        const double raw
            = axisParameter(refRay(rig, m1), frame.pivot, a) - axisParameter(refRay(rig, m0), frame.pivot, a);
        studio::GizmoDrag drag;
        UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, m0, rig.gizmo));
        studio::GizmoDelta delta;
        UNIT_CHECK(ctx, studio::updateDrag(drag, m1, off, delta));
        UNIT_CHECK_NEAR(ctx, delta.distance, raw, kDragRel * (1.0 + std::abs(raw)));
    }
}

// The total from many updates equals the single update to the same mouse position: no
// drift, whatever the frame rate. Each case runs with every snap on.
void testSplitDrags(Context & ctx)
{
    Rng rng(0xA3B4C5D6u);
    // The edge-on scene's camera and pivot, so that every handle used here is shown: the Y
    // ring is left out on a camera whose points do not all project.
    const EdgeOnScene scene = makeEdgeOnScene();
    const Rig rig = scene.rig;
    studio::GizmoFrame frame = scene.frame;
    frame.allowPerAxisScale = true;

    studio::GizmoSnap snap;
    snap.enabled = true;
    snap.rotateStepDeg = 15.0;
    snap.scaleStepLog2 = 0.1;
    snap.translateStep = 0.25;

    struct Case
    {
        studio::GizmoMode mode;
        studio::GizmoHandle handle;
        glm::dvec3 normal;  // zero when the path has no ring or plane to stay clear of
        bool ring;          // the total must stay within +/- pi (the core unwraps across it)
    };
    const Case cases[] = {
        {studio::GizmoMode::Move, studio::GizmoHandle::MoveAxisX, glm::dvec3(0.0), false},
        {studio::GizmoMode::Move, studio::GizmoHandle::MovePlaneXY, glm::dvec3(0.0, 0.0, 1.0), false},
        {studio::GizmoMode::Rotate, studio::GizmoHandle::RotateRingY, glm::dvec3(0.0, 1.0, 0.0), true},
        {studio::GizmoMode::Scale, studio::GizmoHandle::ScaleAxisX, glm::dvec3(0.0), false},
        {studio::GizmoMode::Scale, studio::GizmoHandle::ScaleCenter, glm::dvec3(0.0), false},
    };
    for (const Case & item : cases)
    {
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, item.mode, rig.gizmo, layout);
        UNIT_CHECK(ctx, hasShape(layout, item.handle));
        if (!hasShape(layout, item.handle))
        {
            continue;
        }
        glm::dvec2 m0(0.0);
        glm::dvec2 m1(0.0);
        bool found = false;
        for (int attempt = 0; attempt < 500 && !found; ++attempt)
        {
            m0 = randomPixel(rng, rig, 20.0);
            m1 = randomPixel(rng, rig, 20.0);
            found = pathClear(rig, m0, m1, item.normal);
            if (found && item.ring)
            {
                double radians = 0.0;
                found = ringAngle(rig, frame.pivot, item.normal, m0, m1, radians) && std::abs(radians) < 2.5;
            }
        }
        UNIT_CHECK(ctx, found);

        const int steps = 50;
        studio::GizmoDrag drag;
        UNIT_CHECK(ctx, studio::beginDrag(drag, frame, item.handle, m0, rig.gizmo));
        bool allUpdates = true;
        for (int i = 1; i <= steps; ++i)
        {
            const glm::dvec2 mi = m0 + (static_cast<double>(i) / steps) * (m1 - m0);
            studio::GizmoDelta delta;
            allUpdates = studio::updateDrag(drag, mi, snap, delta) && allUpdates;
            if (i == 10 || i == 25 || i == steps)
            {
                studio::GizmoDrag fresh;
                UNIT_CHECK(ctx, studio::beginDrag(fresh, frame, item.handle, m0, rig.gizmo));
                studio::GizmoDelta single;
                UNIT_CHECK(ctx, studio::updateDrag(fresh, mi, snap, single));
                UNIT_CHECK_NEAR(ctx, deltaDifference(delta, single), 0.0, kDragRel);
            }
        }
        UNIT_CHECK(ctx, allUpdates);
    }
}

// ---------------------------------------------------------------------------------------
// Test 7: layout (screen size, visibility, hidden handles) and the hit test.

void testLayout(Context & ctx)
{
    const Rig rig = standardRigs()[0];
    studio::GizmoFrame frame;

    // The ring spans 96 px at every depth in front of the camera; hidden below kMinDepth.
    for (const double depth : {1e-3, 0.1, 0.5, 1.0, 1e3, 1e6})
    {
        frame.pivot = glm::dvec3(0.0, 0.0, -depth);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Rotate, rig.gizmo, layout);
        UNIT_CHECK_NEAR(ctx, layout.depth, depth, kDragRel * depth);
        UNIT_CHECK_NEAR(ctx, layout.worldRadius, 96.0 * depth / rig.fy, kDragRel * 96.0 * depth / rig.fy);
        UNIT_CHECK_NEAR(ctx, rig.fy * layout.worldRadius / layout.depth, 96.0, 0.5);
        const bool visible = depth > kVisibleDepth;
        UNIT_CHECK(ctx, layout.visible == visible);
        if (!visible)
        {
            UNIT_CHECK(ctx, layout.count == 0);
            continue;
        }
        glm::dvec2 pivotPx(0.0);
        double pivotDepth = 0.0;
        refProject(rig, frame.pivot, pivotPx, pivotDepth);
        UNIT_CHECK_NEAR(ctx, layout.pivotPx.x, pivotPx.x, 1e-9);
        UNIT_CHECK_NEAR(ctx, layout.pivotPx.y, pivotPx.y, 1e-9);
        const studio::GizmoShape * ring = findShape(layout, studio::GizmoHandle::RotateRingZ);
        UNIT_CHECK(ctx, ring != nullptr);
        if (ring != nullptr)
        {
            for (int i = 0; i <= studio::kGizmoRingSegments; ++i)
            {
                UNIT_CHECK_NEAR(ctx, glm::length(ring->points[i] - layout.pivotPx), 96.0, 0.5);
            }
        }
    }

    // The DPI scale doubles the handle radius in framebuffer px.
    {
        studio::GizmoCamera dpi2 = studio::makeGizmoCamera(rig.camera, 2.0);
        studio::GizmoFrame big;
        big.pivot = glm::dvec3(0.0, 0.0, -5.0);
        big.radiusPx = studio::kGizmoRadiusPx * 2.0;
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(big, studio::GizmoMode::Rotate, dpi2, layout);
        const studio::GizmoShape * ring = findShape(layout, studio::GizmoHandle::RotateRingZ);
        UNIT_CHECK(ctx, ring != nullptr);
        if (ring != nullptr)
        {
            for (int i = 0; i <= studio::kGizmoRingSegments; ++i)
            {
                UNIT_CHECK_NEAR(ctx, glm::length(ring->points[i] - layout.pivotPx), 192.0, 0.5);
            }
        }
    }

    // Behind the camera, and at or below kMinDepth: hidden, with no shapes.
    for (const double z : {2.0, -0.2})
    {
        frame.pivot = glm::dvec3(0.0, 0.0, z);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Move, rig.gizmo, layout);
        UNIT_CHECK(ctx, !layout.visible);
        UNIT_CHECK(ctx, layout.count == 0);
    }
    frame.pivot = glm::dvec3(0.0, 0.0, -0.25);
    studio::GizmoLayout just;
    studio::buildGizmoLayout(frame, studio::GizmoMode::Move, rig.gizmo, just);
    UNIT_CHECK(ctx, just.visible);

    // Move, the front-facing camera: the X and Y axes and the XY plane are shown; the Z axis
    // points at the camera (its projection collapses) and the YZ and ZX planes are seen edge-on.
    {
        frame.pivot = glm::dvec3(0.0, 0.0, -5.0);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Move, rig.gizmo, layout);
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MoveCenter));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MoveAxisX));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MoveAxisY));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MovePlaneXY));
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MoveAxisZ));
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MovePlaneYZ));
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MovePlaneZX));
        UNIT_CHECK(ctx, layout.count == 4);
    }

    // The same pivot seen from the side (quarter turn): the X axis points at the camera now.
    {
        const Rig side = standardRigs()[1];
        frame.pivot = pivotAt(side, 5.0);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Move, side.gizmo, layout);
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MoveAxisX));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MoveAxisY));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MoveAxisZ));
        UNIT_CHECK(ctx, hasShape(layout, studio::GizmoHandle::MovePlaneYZ));
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MovePlaneXY));
        UNIT_CHECK(ctx, !hasShape(layout, studio::GizmoHandle::MovePlaneZX));
        UNIT_CHECK(ctx, layout.count == 4);
    }

    // The priorities: center 2, planes 1, axes and rings 0.
    {
        frame.pivot = glm::dvec3(0.0, 0.0, -5.0);
        studio::GizmoLayout layout;
        studio::buildGizmoLayout(frame, studio::GizmoMode::Move, rig.gizmo, layout);
        for (int i = 0; i < layout.count; ++i)
        {
            const studio::GizmoHandle h = layout.shapes[i].handle;
            uint8_t expected = 0;
            if (h == studio::GizmoHandle::MoveCenter)
            {
                expected = 2;
            }
            else if (h == studio::GizmoHandle::MovePlaneXY || h == studio::GizmoHandle::MovePlaneYZ
                     || h == studio::GizmoHandle::MovePlaneZX)
            {
                expected = 1;
            }
            UNIT_CHECK(ctx, layout.shapes[i].priority == expected);
        }
    }
}

// The oracle for the hit test: the distance from a mouse to each shape, and the rule
// of the header applied to the layout's shapes in order.
double segmentDistance(const glm::dvec2 & m, const glm::dvec2 & a, const glm::dvec2 & b)
{
    const glm::dvec2 ab = b - a;
    const double len2 = glm::dot(ab, ab);
    double s = 0.0;
    if (len2 > 0.0)
    {
        s = std::clamp(glm::dot(m - a, ab) / len2, 0.0, 1.0);
    }
    return glm::length(m - (a + s * ab));
}

bool insideConvex(const glm::dvec2 & m, const glm::dvec2 * pts, int n)
{
    bool positive = false;
    bool negative = false;
    for (int i = 0; i < n; ++i)
    {
        const glm::dvec2 e = pts[(i + 1) % n] - pts[i];
        const glm::dvec2 w = m - pts[i];
        const double cross = e.x * w.y - e.y * w.x;
        positive = positive || cross > 0.0;
        negative = negative || cross < 0.0;
    }
    return !(positive && negative);
}

double shapeDistance(const studio::GizmoShape & shape, const glm::dvec2 & m)
{
    if (shape.kind == studio::GizmoShapeKind::Segment)
    {
        return segmentDistance(m, shape.points[0], shape.points[1]);
    }
    if (shape.kind == studio::GizmoShapeKind::Disc)
    {
        return std::max(0.0, glm::length(m - shape.points[0]) - shape.radiusPx);
    }
    double best = kInf;
    if (shape.kind == studio::GizmoShapeKind::Quad)
    {
        if (insideConvex(m, shape.points, shape.count))
        {
            return 0.0;
        }
        for (int i = 0; i < shape.count; ++i)
        {
            best = std::min(best, segmentDistance(m, shape.points[i], shape.points[(i + 1) % shape.count]));
        }
        return best;
    }
    // A ring: the polyline's segments.
    for (int i = 0; i + 1 < shape.count; ++i)
    {
        best = std::min(best, segmentDistance(m, shape.points[i], shape.points[i + 1]));
    }
    return best;
}

studio::GizmoHandle oracleHandle(const studio::GizmoLayout & layout, const glm::dvec2 & m)
{
    if (!layout.visible)
    {
        return studio::GizmoHandle::None;
    }
    const double pickPx = studio::kGizmoPickTolerancePx;
    const double tiePx = 1.0;
    double dist[studio::kGizmoMaxShapes] = {};
    double nearest = kInf;
    for (int i = 0; i < layout.count; ++i)
    {
        dist[i] = shapeDistance(layout.shapes[i], m);
        nearest = std::min(nearest, dist[i]);
    }
    if (!(nearest <= pickPx))
    {
        return studio::GizmoHandle::None;
    }
    const double band = std::min(nearest + tiePx, pickPx);
    int best = -1;
    for (int i = 0; i < layout.count; ++i)
    {
        if (dist[i] > band)
        {
            continue;
        }
        if (best < 0 || layout.shapes[i].priority > layout.shapes[best].priority
            || (layout.shapes[i].priority == layout.shapes[best].priority && dist[i] < dist[best]))
        {
            best = i;
        }
    }
    return best < 0 ? studio::GizmoHandle::None : layout.shapes[best].handle;
}

// A mouse position at a random point of a random shape, with a little noise, so the
// sample hits the ties and the near misses as well as the open space.
glm::dvec2 pointNearShape(Rng & rng, const studio::GizmoLayout & layout)
{
    const studio::GizmoShape & shape = layout.shapes[static_cast<int>(rng.uniform(0.0, layout.count)) % layout.count];
    glm::dvec2 p(0.0);
    const double u = rng.uniform(0.0, 1.0);
    if (shape.kind == studio::GizmoShapeKind::Segment)
    {
        p = shape.points[0] + u * (shape.points[1] - shape.points[0]);
    }
    else if (shape.kind == studio::GizmoShapeKind::Disc)
    {
        const double angle = rng.uniform(0.0, 2.0 * kPi);
        p = shape.points[0] + shape.radiusPx * glm::dvec2(std::cos(angle), std::sin(angle));
    }
    else
    {
        const int i = static_cast<int>(rng.uniform(0.0, shape.count)) % shape.count;
        const int j = (shape.kind == studio::GizmoShapeKind::Quad) ? (i + 1) % shape.count : i;
        p = shape.points[i] + u * (shape.points[j] - shape.points[i]);
    }
    return p + glm::dvec2(rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0));
}

void checkHitTestConfig(Context & ctx, Rng & rng, const Rig & rig, const studio::GizmoFrame & frame,
                        studio::GizmoMode mode, const char * label)
{
    studio::GizmoLayout layout;
    studio::buildGizmoLayout(frame, mode, rig.gizmo, layout);
    if (!layout.visible)
    {
        return;
    }
    int mismatches = 0;
    for (int c = 0; c < 400; ++c)
    {
        const glm::dvec2 m = (c < 150) ? randomPixel(rng, rig, 130.0) : pointNearShape(rng, layout);
        const studio::GizmoHandle got = studio::hitTest(frame, mode, rig.gizmo, m);
        const studio::GizmoHandle want = oracleHandle(layout, m);
        if (got != want)
        {
            ++mismatches;
        }
    }
    std::cout << "hit test, " << label << ": mismatches against the oracle = " << mismatches << " of 400" << std::endl;
    UNIT_CHECK(ctx, mismatches == 0);
}

void testHitTest(Context & ctx)
{
    Rng rng(0xB4C5D6E7u);
    const std::array<Rig, 4> rigs = standardRigs();
    const std::array<glm::dmat3, 2> frames = testFrames();

    // Exact cases on the front-facing camera.
    const Rig & front = rigs[0];
    studio::GizmoFrame frame;
    frame.pivot = pivotAt(front, 5.0);
    {
        glm::dvec2 pivotPx(0.0);
        double depth = 0.0;
        refProject(front, frame.pivot, pivotPx, depth);
        // The center beats the axes and the planes, which all start at the pivot.
        UNIT_CHECK(ctx, studio::hitTest(frame, studio::GizmoMode::Move, front.gizmo, pivotPx)
                            == studio::GizmoHandle::MoveCenter);
    }
    {
        // Rotate: the Z ring at 45 degrees, 96 px from the pivot. Nothing else is within 6 px.
        glm::dvec2 ringPx(0.0);
        double depth = 0.0;
        const glm::dvec3 onRing = frame.pivot + 4.8 * glm::dvec3(std::cos(kPi / 4.0), std::sin(kPi / 4.0), 0.0);
        refProject(front, onRing, ringPx, depth);
        UNIT_CHECK(ctx, studio::hitTest(frame, studio::GizmoMode::Rotate, front.gizmo, ringPx)
                            == studio::GizmoHandle::RotateRingZ);
    }
    {
        // The Z axis points at the camera, so it is not shown and never picked: sweep the screen.
        bool pickedZ = false;
        for (double v = 0.0; v <= front.height; v += 4.0)
        {
            for (double u = 0.0; u <= front.width; u += 4.0)
            {
                pickedZ = pickedZ
                          || studio::hitTest(frame, studio::GizmoMode::Move, front.gizmo, glm::dvec2(u, v))
                                 == studio::GizmoHandle::MoveAxisZ;
            }
        }
        UNIT_CHECK(ctx, !pickedZ);
    }

    // Randomized agreement with the oracle, over every mode and configuration.
    for (const Rig & rig : rigs)
    {
        for (const glm::dmat3 & axes : frames)
        {
            studio::GizmoFrame f;
            f.pivot = pivotAt(rig, 4.0) + rng.point(-0.3, 0.3);
            f.axes = axes;
            checkHitTestConfig(ctx, rng, rig, f, studio::GizmoMode::Move, "Move");
            checkHitTestConfig(ctx, rng, rig, f, studio::GizmoMode::Rotate, "Rotate");
            studio::GizmoFrame scaleFrame = f;
            scaleFrame.allowPerAxisScale = true;
            checkHitTestConfig(ctx, rng, rig, scaleFrame, studio::GizmoMode::Scale, "Scale");
        }
    }
}

// ---------------------------------------------------------------------------------------
// Test 8: the instance edit, W' = T(p + t) R S T(-p) W, with S = F diag(s) F^T.

void testInstanceEdit(Context & ctx)
{
    Rng rng(0xC5D6E7F8u);
    for (int c = 0; c < 200; ++c)
    {
        studio::GizmoDelta delta;
        delta.rotation = glm::mat3_cast(rng.unitQuaternion());
        delta.scale = rng.point(0.5, 2.0);
        delta.scaleAxes = glm::mat3_cast(rng.unitQuaternion());
        delta.translation = rng.point(-5.0, 5.0);
        const glm::dvec3 pivot = rng.point(-5.0, 5.0);

        const glm::dmat3 f = delta.scaleAxes;
        const glm::dmat3 diagonal(glm::dvec3(delta.scale.x, 0.0, 0.0), glm::dvec3(0.0, delta.scale.y, 0.0),
                                  glm::dvec3(0.0, 0.0, delta.scale.z));
        const glm::dmat4 s = glm::dmat4(f * diagonal * glm::transpose(f));
        const glm::dmat4 r = glm::dmat4(delta.rotation);
        const glm::dmat4 expected = glm::translate(glm::dmat4(1.0), pivot + delta.translation) * r * s
                                    * glm::translate(glm::dmat4(1.0), -pivot);

        const glm::dmat4 actual = studio::instanceEditMatrix(delta, pivot);
        UNIT_CHECK_NEAR(ctx, matrixDiff(actual, expected), 0.0, 1e-6 * (1.0 + maxAbsValue(expected)));

        glm::dmat4 w(1.0);
        for (int col = 0; col < 4; ++col)
        {
            for (int row = 0; row < 4; ++row)
            {
                w[col][row] = rng.uniform(-2.0, 2.0);
            }
        }
        const glm::dmat4 expectedW = expected * w;
        const glm::dmat4 actualW = actual * w;
        UNIT_CHECK_NEAR(ctx, matrixDiff(actualW, expectedW), 0.0, 1e-6 * (1.0 + maxAbsValue(expectedW)));
    }
}

// ---------------------------------------------------------------------------------------
// Test 9: the world edit about the pivot, and the non-uniform refusal.

void testWorldEdit(Context & ctx)
{
    Rng rng(0xD6E7F809u);
    for (int c = 0; c < 200; ++c)
    {
        const glm::dmat3 rotation = glm::mat3_cast(rng.unitQuaternion());
        const double s = rng.uniform(0.2, 4.0);
        const glm::dvec3 translation = rng.point(-5.0, 5.0);
        const glm::dvec3 pivot = rng.point(-5.0, 5.0);

        studio::GizmoDelta delta;
        delta.rotation = rotation;
        delta.scale = glm::dvec3(s);
        delta.translation = translation;

        const Similarity world = studio::gizmoWorldEdit(delta, pivot);
        const Similarity reference = worldEditAboutPivot(rotation, s, translation, pivot);
        UNIT_CHECK_NEAR(ctx, world.scale, s, kDragRel * s);
        UNIT_CHECK_NEAR(ctx, matrixDiff(world.rotation, rotation), 0.0, kDragRel);
        UNIT_CHECK_NEAR(ctx, maxAbsDiff(world.translation, reference.translation), 0.0,
                        kDragRel * (1.0 + glm::length(reference.translation)));
        for (int k = 0; k < 5; ++k)
        {
            const glm::dvec3 x = rng.point(-5.0, 5.0);
            const glm::dvec3 closed = s * (rotation * (x - pivot)) + pivot + translation;
            UNIT_CHECK_NEAR(ctx, maxAbsDiff(world.apply(x), closed), 0.0, kDragRel * (1.0 + glm::length(closed)));
        }
    }

    // Non-uniform factors are refused.
    studio::GizmoDelta skewed;
    skewed.scale = glm::dvec3(2.0, 2.0, 1.0);
    bool threw = false;
    try
    {
        (void)studio::gizmoWorldEdit(skewed, glm::dvec3(0.0));
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    UNIT_CHECK(ctx, threw);
}

// ---------------------------------------------------------------------------------------
// Test 10: timing of hitTest + updateDrag.

void testTiming(Context & ctx)
{
    using Clock = std::chrono::steady_clock;
    const Rig rig = standardRigs()[0];
    studio::GizmoFrame frame;
    frame.pivot = pivotAt(rig, 5.0);
    glm::dvec2 pivotPx(0.0);
    double depth = 0.0;
    refProject(rig, frame.pivot, pivotPx, depth);

    studio::GizmoDrag drag;
    UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, pivotPx + glm::dvec2(30.0, 10.0),
                                      rig.gizmo));

    const int calls = 10000;
    Rng rng(0xE7F8091Au);
    std::vector<glm::dvec2> mice;
    mice.reserve(static_cast<size_t>(calls));
    for (int i = 0; i < calls; ++i)
    {
        mice.push_back(randomPixel(rng, rig, 0.0));
    }

    int hits = 0;
    double sum = 0.0;
    const Clock::time_point t0 = Clock::now();
    for (const glm::dvec2 & m : mice)
    {
        if (studio::hitTest(frame, studio::GizmoMode::Move, rig.gizmo, m) != studio::GizmoHandle::None)
        {
            ++hits;
        }
        studio::GizmoDelta delta;
        if (studio::updateDrag(drag, m, kNoSnap, delta))
        {
            sum += delta.translation.x;
        }
    }
    const Clock::time_point t1 = Clock::now();
    const double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double perCallMs = totalMs / (2.0 * calls);
    std::cout << "gizmo timing: " << calls << " hitTest + updateDrag pairs, " << totalMs << " ms total, "
              << perCallMs << " ms per call (hits " << hits << ", checksum " << sum << ")" << std::endl;
    UNIT_CHECK(ctx, std::isfinite(sum));
    UNIT_CHECK(ctx, hits >= 0);
#ifdef NDEBUG
    const double limitMs = 0.05;
#else
    const double limitMs = 0.5;
#endif
    UNIT_CHECK(ctx, perCallMs <= limitMs);
}

// ---------------------------------------------------------------------------------------
// Test 11: the drag state machine.

void testDragStateMachine(Context & ctx)
{
    const Rig rig = standardRigs()[0];
    studio::GizmoFrame frame;
    frame.pivot = pivotAt(rig, 5.0);
    glm::dvec2 pivotPx(0.0);
    double depth = 0.0;
    refProject(rig, frame.pivot, pivotPx, depth);
    const glm::dvec2 m0 = pivotPx + glm::dvec2(30.0, 10.0);
    const glm::dvec2 m1 = pivotPx + glm::dvec2(60.0, -20.0);

    studio::GizmoDrag drag;
    UNIT_CHECK(ctx, !drag.active);
    UNIT_CHECK(ctx, !missedRelease(drag, false));

    studio::GizmoDelta delta;
    delta.translation = glm::dvec3(7.0, 8.0, 9.0);
    UNIT_CHECK(ctx, !studio::updateDrag(drag, m1, kNoSnap, delta));
    UNIT_CHECK(ctx, delta.translation == glm::dvec3(7.0, 8.0, 9.0));

    // A handle that is not shown does not begin, and leaves the drag idle.
    UNIT_CHECK(ctx, !studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisZ, m0, rig.gizmo));
    UNIT_CHECK(ctx, !drag.active);

    // Begin, refuse a second begin, update, and keep the button down.
    UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, m0, rig.gizmo));
    UNIT_CHECK(ctx, drag.active);
    UNIT_CHECK(ctx, drag.handle == studio::GizmoHandle::MoveAxisX);
    UNIT_CHECK(ctx, !studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, m0, rig.gizmo));
    UNIT_CHECK(ctx, drag.active);
    UNIT_CHECK(ctx, studio::updateDrag(drag, m1, kNoSnap, delta));
    UNIT_CHECK(ctx, !missedRelease(drag, true));

    // Released outside the window: a missed release, so the caller commits.
    UNIT_CHECK(ctx, missedRelease(drag, false));
    studio::commitDrag(drag);
    UNIT_CHECK(ctx, !drag.active);
    UNIT_CHECK(ctx, !missedRelease(drag, false));
    UNIT_CHECK(ctx, !studio::updateDrag(drag, m1, kNoSnap, delta));

    // Cancel returns to idle; a new drag then begins.
    UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MoveAxisX, m0, rig.gizmo));
    studio::cancelDrag(drag);
    UNIT_CHECK(ctx, !drag.active);
    UNIT_CHECK(ctx, studio::beginDrag(drag, frame, studio::GizmoHandle::MovePlaneXY, m0, rig.gizmo));
    UNIT_CHECK(ctx, drag.active);
    studio::commitDrag(drag);
    UNIT_CHECK(ctx, !drag.active);
}

// ---------------------------------------------------------------------------------------
// Test 12: the handle-to-mode map, the camera builder and its refusals.

void testModeAndCamera(Context & ctx)
{
    UNIT_CHECK(ctx, studio::gizmoModeOf(studio::GizmoHandle::None) == studio::GizmoMode::Move);
    UNIT_CHECK(ctx, studio::gizmoModeOf(studio::GizmoHandle::MovePlaneYZ) == studio::GizmoMode::Move);
    UNIT_CHECK(ctx, studio::gizmoModeOf(studio::GizmoHandle::RotateTrackball) == studio::GizmoMode::Rotate);
    UNIT_CHECK(ctx, studio::gizmoModeOf(studio::GizmoHandle::RotateView) == studio::GizmoMode::Rotate);
    UNIT_CHECK(ctx, studio::gizmoModeOf(studio::GizmoHandle::ScaleAxisZ) == studio::GizmoMode::Scale);

    Camera invalid = makeCamera(glm::vec3(0.0f), 0, 100.0f, 100.0f, 128.0f, 96.0f, 256, 192);
    invalid.width = 0;
    bool threw = false;
    try
    {
        (void)studio::makeGizmoCamera(invalid, 1.0);
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    UNIT_CHECK(ctx, threw);

    const Camera valid = makeCamera(glm::vec3(0.0f), 0, 100.0f, 100.0f, 128.0f, 96.0f, 256, 192);
    threw = false;
    try
    {
        (void)studio::makeGizmoCamera(valid, 0.0);
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    UNIT_CHECK(ctx, threw);
}

} // namespace

void testGizmo(Context & ctx)
{
    testRayRoundTrip(ctx);
    testAxisAndPlaneMoves(ctx);
    testRingRotation(ctx);
    testRingEdgeOnContinuity(ctx);
    testTrackball(ctx);
    testScale(ctx);
    testSnapping(ctx);
    testSplitDrags(ctx);
    testLayout(ctx);
    testHitTest(ctx);
    testInstanceEdit(ctx);
    testWorldEdit(ctx);
    testTiming(ctx);
    testDragStateMachine(ctx);
    testModeAndCamera(ctx);
}

} // namespace sabercat::unit
