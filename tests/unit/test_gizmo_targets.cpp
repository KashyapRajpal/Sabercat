// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The light gizmo of Studio (apps/studio/gizmo_targets.h), without a window or a GPU: the light
// frames and limits, and the drag adapter on a Light target through GizmoSession. A light's
// edit never reads the renderer, so the session gets a Renderer that is never initialized.
#include "unit_test.h"

#include "gizmo.h"
#include "gizmo_targets.h"
#include "relight_panel.h"
#include "studio_state.h"

#include "sabercat/camera.h"
#include "sabercat/lighting.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_bounds.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace sabercat::unit
{

namespace
{

using studio::GizmoBuild;
using studio::GizmoDelta;
using studio::GizmoFrame;
using studio::GizmoHandle;
using studio::GizmoMode;
using studio::GizmoSession;
using studio::GizmoSpace;
using studio::GizmoTarget;
using studio::GizmoTargetKind;
using studio::StudioState;

GizmoTarget lightTarget(int index)
{
    GizmoTarget target;
    target.kind = GizmoTargetKind::Light;
    target.instance = index;
    return target;
}

// A uniformly random proper rotation, as a double matrix.
glm::dmat3 randomRotation(std::mt19937 & rng)
{
    std::uniform_real_distribution<double> component(-1.0, 1.0);
    std::uniform_real_distribution<double> angle(-glm::pi<double>(), glm::pi<double>());
    glm::dvec3 axis(component(rng), component(rng), component(rng));
    while (glm::length(axis) < 1e-3)
    {
        axis = glm::dvec3(component(rng), component(rng), component(rng));
    }
    return glm::mat3_cast(glm::angleAxis(angle(rng), glm::normalize(axis)));
}

// A delta that only rotates, about the frame's pivot.
GizmoDelta rotateDelta(const glm::dmat3 & rotation)
{
    GizmoDelta delta;
    delta.rotation = rotation;
    return delta;
}

// A state with the given lights, no scene. The aim flags are sized with the lights, as the panel keeps them.
void setLights(StudioState & state, const std::vector<Light> & lights)
{
    state.relight.lights = lights;
    state.relight.aimAtCenter.assign(lights.size(), 1);
}

Light rectLight()
{
    Light light;
    light.type = LightType::Rect;
    light.position = glm::vec3(0.25f, 1.0f, -0.5f);
    light.axisX = glm::vec3(1.0f, 0.0f, 0.0f);
    light.axisY = glm::vec3(0.0f, 0.0f, 1.0f);
    light.halfWidth = 0.5f;
    light.halfHeight = 0.75f;
    return light;
}

Light directionalLight()
{
    Light light;
    light.type = LightType::Directional;
    light.direction = glm::normalize(glm::vec3(0.3f, -1.0f, 0.2f));
    return light;
}

Light pointLight()
{
    Light light;
    light.type = LightType::Point;
    light.position = glm::vec3(-0.5f, 2.0f, 0.75f);
    return light;
}

// Whether two lights hold the same bits (Light has no padding).
bool sameLight(const Light & a, const Light & b)
{
    return std::memcmp(&a, &b, sizeof(Light)) == 0;
}

// A camera that looks at the origin from (0, 1, 9), as the self-test's fixed camera does.
studio::GizmoCamera gizmoCameraForTests()
{
    Camera camera;
    camera.width = 640;
    camera.height = 360;
    camera.fx = 500.0f;
    camera.fy = 500.0f;
    camera.cx = 320.0f;
    camera.cy = 180.0f;
    camera.cameraToWorld =
        glm::inverse(glm::lookAt(glm::vec3(0.0f, 1.0f, 9.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    return studio::makeGizmoCamera(camera, 1.0);
}

// True when the layout of `mode` shows any shape whose handle is one of `handles`.
bool showsAny(const GizmoFrame & frame, GizmoMode mode, const std::vector<GizmoHandle> & handles)
{
    studio::GizmoLayout layout;
    if (!studio::buildGizmoLayout(frame, mode, gizmoCameraForTests(), layout))
    {
        return false;
    }
    for (uint8_t i = 0; i < layout.count; ++i)
    {
        for (const GizmoHandle handle : handles)
        {
            if (layout.shapes[i].handle == handle)
            {
                return true;
            }
        }
    }
    return false;
}

// Rect: after 100 random rotate drags (each from the start value of its own drag), the axes stay
// orthonormal within 1e-6, and each drag is one state write with no history step.
void testRectRotateDrags(Context & ctx)
{
    std::mt19937 rng(20261207u);
    StudioState state;
    setLights(state, {rectLight()});
    Renderer renderer(64, 64); // a light's drag never reads the renderer
    const GizmoTarget target = lightTarget(0);
    for (int drag = 0; drag < 100; ++drag)
    {
        const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, target, GizmoSpace::Local,
                                                              SceneBounds{});
        UNIT_CHECK(ctx, build.available);
        GizmoSession session;
        UNIT_CHECK(ctx, session.begin(state, target, build.frame));
        session.update(state, renderer, rotateDelta(randomRotation(rng)));
        UNIT_CHECK(ctx, !session.commit(state, renderer)); // a light is not project state: no step
        const Light & light = state.relight.lights[0];
        const glm::dvec3 x(light.axisX);
        const glm::dvec3 y(light.axisY);
        UNIT_CHECK_NEAR(ctx, glm::length(x), 1.0, 1e-6);
        UNIT_CHECK_NEAR(ctx, glm::length(y), 1.0, 1e-6);
        UNIT_CHECK_NEAR(ctx, glm::dot(x, y), 0.0, 1e-6);
    }
    UNIT_CHECK(ctx, state.edit.history.cursor() == 0);
}

// Directional: a random rotation keeps the direction unit within 1e-6.
void testDirectionalRotateDrags(Context & ctx)
{
    std::mt19937 rng(7u);
    StudioState state;
    setLights(state, {directionalLight()});
    Renderer renderer(64, 64);
    const GizmoTarget target = lightTarget(0);
    for (int drag = 0; drag < 100; ++drag)
    {
        const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, target, GizmoSpace::World,
                                                              SceneBounds{});
        UNIT_CHECK(ctx, build.available);
        GizmoSession session;
        UNIT_CHECK(ctx, session.begin(state, target, build.frame));
        session.update(state, renderer, rotateDelta(randomRotation(rng)));
        session.commit(state, renderer);
        UNIT_CHECK_NEAR(ctx, glm::length(glm::dvec3(state.relight.lights[0].direction)), 1.0, 1e-6);
    }
}

// Point: move only. Its frame allows no rotation and no scale, and the layouts show no such handles.
void testPointHasNoRotateOrScale(Context & ctx)
{
    StudioState state;
    setLights(state, {pointLight()});
    const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, lightTarget(0), GizmoSpace::Local,
                                                          SceneBounds{});
    UNIT_CHECK(ctx, build.available);
    for (int axis = 0; axis < 3; ++axis)
    {
        UNIT_CHECK(ctx, !build.frame.rotateAllowed[axis]);
        UNIT_CHECK(ctx, !build.frame.scaleAllowed[axis]);
    }
    UNIT_CHECK(ctx, !showsAny(build.frame, GizmoMode::Rotate,
                              {GizmoHandle::RotateRingX, GizmoHandle::RotateRingY, GizmoHandle::RotateRingZ,
                               GizmoHandle::RotateView, GizmoHandle::RotateTrackball}));
    UNIT_CHECK(ctx, !showsAny(build.frame, GizmoMode::Scale,
                              {GizmoHandle::ScaleCenter, GizmoHandle::ScaleAxisX, GizmoHandle::ScaleAxisY,
                               GizmoHandle::ScaleAxisZ}));
    UNIT_CHECK(ctx, showsAny(build.frame, GizmoMode::Move, {GizmoHandle::MoveAxisX}));
}

// Rect: the per-axis scale is positive and clamped to the light size limits (1e-4 to 1e6).
void testRectScaleClamped(Context & ctx)
{
    StudioState state;
    setLights(state, {rectLight()});
    Renderer renderer(64, 64);
    const GizmoTarget target = lightTarget(0);
    const float startWidth = state.relight.lights[0].halfWidth;
    const float startHeight = state.relight.lights[0].halfHeight;

    struct Case
    {
        double x;
        double y;
        double expectWidth;
        double expectHeight;
    };
    const Case cases[] = {
        {2.0, 0.5, 2.0 * startWidth, 0.5 * startHeight},
        {1e12, 1e-12, 1e6, 1e-4},
        {1e-12, 1e12, 1e-4, 1e6},
    };
    for (const Case & c : cases)
    {
        const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, target, GizmoSpace::Local,
                                                              SceneBounds{});
        UNIT_CHECK(ctx, build.available);
        GizmoSession session;
        UNIT_CHECK(ctx, session.begin(state, target, build.frame));
        GizmoDelta delta;
        delta.scale = glm::dvec3(c.x, c.y, 1.0);
        session.update(state, renderer, delta);
        session.commit(state, renderer);
        const Light & light = state.relight.lights[0];
        UNIT_CHECK(ctx, light.halfWidth > 0.0f && light.halfHeight > 0.0f);
        UNIT_CHECK_NEAR(ctx, light.halfWidth, c.expectWidth, 1e-6 * c.expectWidth);
        UNIT_CHECK_NEAR(ctx, light.halfHeight, c.expectHeight, 1e-6 * c.expectHeight);
    }
}

// Cancel restores the light and its aim flag bit for bit, after a rotation and a move.
void testLightCancelRestores(Context & ctx)
{
    std::mt19937 rng(11u);
    for (const Light & start : {rectLight(), directionalLight(), pointLight()})
    {
        StudioState state;
        setLights(state, {start});
        Renderer renderer(64, 64);
        const GizmoTarget target = lightTarget(0);
        const Light before = state.relight.lights[0];
        const uint8_t aimBefore = state.relight.aimAtCenter[0];
        const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, target, GizmoSpace::Local,
                                                              SceneBounds{});
        UNIT_CHECK(ctx, build.available);
        GizmoSession session;
        UNIT_CHECK(ctx, session.begin(state, target, build.frame));
        GizmoDelta delta = rotateDelta(randomRotation(rng));
        delta.translation = glm::dvec3(0.5, -0.25, 0.125);
        session.update(state, renderer, delta);
        session.cancel(state, renderer);
        UNIT_CHECK(ctx, sameLight(state.relight.lights[0], before));
        UNIT_CHECK(ctx, state.relight.aimAtCenter[0] == aimBefore);
        UNIT_CHECK(ctx, state.edit.history.cursor() == 0);
        UNIT_CHECK(ctx, !session.active());
    }
}

// Commit on a light records no history step, with or without a change.
void testLightCommitNoStep(Context & ctx)
{
    StudioState state;
    setLights(state, {pointLight()});
    Renderer renderer(64, 64);
    const GizmoTarget target = lightTarget(0);
    const GizmoBuild build = studio::buildLightGizmoFrame(state.relight, target, GizmoSpace::World, SceneBounds{});
    UNIT_CHECK(ctx, build.available);
    const size_t cursor = state.edit.history.cursor();
    GizmoSession session;
    UNIT_CHECK(ctx, session.begin(state, target, build.frame));
    GizmoDelta delta;
    delta.translation = glm::dvec3(1.0, 0.0, 0.0);
    session.update(state, renderer, delta);
    UNIT_CHECK(ctx, !session.commit(state, renderer));
    UNIT_CHECK(ctx, state.edit.history.cursor() == cursor);
    UNIT_CHECK_NEAR(ctx, state.relight.lights[0].position.x, -0.5 + 1.0, 1e-6); // the move was kept
    // A drag that changes nothing is no step either.
    UNIT_CHECK(ctx, session.begin(state, target, build.frame));
    session.update(state, renderer, GizmoDelta{});
    UNIT_CHECK(ctx, !session.commit(state, renderer));
    UNIT_CHECK(ctx, state.edit.history.cursor() == cursor);
}

} // namespace

void testGizmoTargets(Context & ctx)
{
    testRectRotateDrags(ctx);
    testDirectionalRotateDrags(ctx);
    testPointHasNoRotateOrScale(ctx);
    testRectScaleClamped(ctx);
    testLightCancelRestores(ctx);
    testLightCommitNoStep(ctx);
}

} // namespace sabercat::unit
