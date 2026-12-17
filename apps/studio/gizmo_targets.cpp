// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "gizmo_targets.h"

#include "studio_edits.h"
#include "transform_fields.h"

#include "sabercat/edit_math.h"
#include "sabercat/mesh.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace sabercat::studio
{

namespace
{

// The per-axis scale limits of a layer, a placement and an instance.
constexpr double kMinScale = 1e-6;
constexpr double kMaxScale = 1e6;

double clampScale(double scale)
{
    return std::clamp(scale, kMinScale, kMaxScale);
}

// The Rect light's halfWidth and halfHeight limits, in scene units.
constexpr double kMinLightSize = 1e-4;
constexpr double kMaxLightSize = 1e6;
// An axis shorter than this is degenerate.
constexpr double kMinAxisLength = 1e-12;

double clampLightSize(double size)
{
    return std::clamp(size, kMinLightSize, kMaxLightSize);
}

// True when every component of the vector is finite.
bool isFiniteVec(const glm::dvec3 & v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// x is ax normalized; y is ay minus its component along x, normalized. False when either is
// degenerate (or not finite).
bool orthonormalPair(const glm::dvec3 & ax, const glm::dvec3 & ay, glm::dvec3 & x, glm::dvec3 & y)
{
    if (!(glm::length(ax) > kMinAxisLength))
    {
        return false;
    }
    const glm::dvec3 nx = glm::normalize(ax);
    const glm::dvec3 orthogonal = ay - glm::dot(ay, nx) * nx;
    if (!(glm::length(orthogonal) > kMinAxisLength))
    {
        return false;
    }
    x = nx;
    y = glm::normalize(orthogonal);
    return true;
}

// A Rect light's orthonormal axes in double (see orthonormalPair). Its emission direction is
// x cross y, the Local frame's Z.
bool rectAxesOf(const Light & light, glm::dvec3 & x, glm::dvec3 & y)
{
    return orthonormalPair(glm::dvec3(light.axisX), glm::dvec3(light.axisY), x, y);
}

// The Local frame of a Rect light: columns X, Y and Z = X cross Y.
glm::dmat3 rectFrameOf(const glm::dvec3 & x, const glm::dvec3 & y)
{
    return glm::dmat3(x, y, glm::cross(x, y));
}

// The reason a light target cannot be edited now, or empty when it can.
std::string lightProblem(const app::RelightPanelState & relight, const GizmoTarget & target)
{
    if (target.instance < 0 || static_cast<size_t>(target.instance) >= relight.lights.size())
    {
        return "The light is gone";
    }
    if (relight.aimAtCenter.size() != relight.lights.size())
    {
        return "The lights are not ready yet";
    }
    return {};
}


// True when every component of the delta is finite.
bool isFiniteDelta(const GizmoDelta & delta)
{
    for (int column = 0; column < 3; ++column)
    {
        for (int row = 0; row < 3; ++row)
        {
            if (!std::isfinite(delta.rotation[column][row]))
            {
                return false;
            }
        }
        if (!std::isfinite(delta.translation[column]) || !std::isfinite(delta.scale[column]))
        {
            return false;
        }
    }
    return true;
}

// True for the delta that changes nothing: no rotation, unit scale, no translation. The
// adapters then write the start value back exactly, so a drag that returns to its start is no
// change.
bool isIdentityDelta(const GizmoDelta & delta)
{
    return delta.rotation == glm::dmat3(1.0) && delta.scale == glm::dvec3(1.0)
           && delta.translation == glm::dvec3(0.0);
}

// The delta's scale as one factor, for the selection, which takes uniform scale only. Throws
// std::invalid_argument for a per-axis scale.
double uniformScaleOf(const GizmoDelta & delta)
{
    if (!(delta.scale.x == delta.scale.y && delta.scale.y == delta.scale.z))
    {
        throw std::invalid_argument("Studio gizmo: a selection takes a uniform scale");
    }
    return delta.scale.x;
}

// The 3x3 rotation of a layer's or placement's quaternion, normalized in double.
glm::dmat3 rotationOf(const glm::quat & rotation)
{
    return glm::mat3_cast(glm::normalize(glm::dquat(rotation)));
}

// The snap step for moves: 10^floor(log10(diagonal / 100)) of the scene bounds, or 0.
double snapStepOf(const SceneBounds * bounds)
{
    if (bounds == nullptr || !bounds->valid)
    {
        return 0.0;
    }
    const double diagonal = glm::length(glm::dvec3(bounds->max - bounds->min));
    if (!(diagonal > 0.0) || !std::isfinite(diagonal))
    {
        return 0.0;
    }
    return std::pow(10.0, std::floor(std::log10(diagonal / 100.0)));
}

// The index of the layer `id` in the project, or -1.
int indexOfLayer(const StudioState & state, const std::string & id)
{
    for (size_t index = 0; index < state.project.layers.size(); ++index)
    {
        if (state.project.layers[index].id == id)
        {
            return static_cast<int>(index);
        }
    }
    return -1;
}

// The reason `target` cannot be edited now, or empty when it can. Every check except the
// selection centroid, which needs the GPU.
std::string targetProblem(const StudioState & state, const GizmoTarget & target)
{
    if (target.kind == GizmoTargetKind::None)
    {
        return "No gizmo target";
    }
    if (target.kind == GizmoTargetKind::Light)
    {
        return lightProblem(state.relight, target); // a light has no layer
    }
    const ProjectLayer * layer = findLayerById(state, target.layerId);
    if (layer == nullptr)
    {
        return "The layer is missing";
    }
    if (!layer->visible)
    {
        return "The layer is hidden";
    }
    if (layer->locked)
    {
        return "The layer is locked";
    }
    switch (target.kind)
    {
    case GizmoTargetKind::None:
    case GizmoTargetKind::Light:
        break; // None and Light are handled above
    case GizmoTargetKind::SplatLayer:
        if (layer->isMesh())
        {
            return "The layer is a mesh layer";
        }
        if (!layer->cloud)
        {
            return "The layer has no Gaussians";
        }
        return {};
    case GizmoTargetKind::Selection:
    {
        const int active = state.selectedLayer;
        if (active < 0 || active >= static_cast<int>(state.project.layers.size())
            || state.project.layers[static_cast<size_t>(active)].id != target.layerId)
        {
            return "Select the layer first";
        }
        const char * why = whyNotEditable(state);
        if (*why != '\0')
        {
            return why;
        }
        const auto it = state.edit.layers.find(layer->id);
        if (it == state.edit.layers.end() || it->second.selectedCount == 0)
        {
            return "Nothing selected";
        }
        if (state.edit.preview.active && !state.edit.preview.appliedLayerSpace.isIdentity())
        {
            return "Apply or cancel the Transform window first";
        }
        return {};
    }
    case GizmoTargetKind::MeshLayer:
        if (!layer->isMesh())
        {
            return "The layer is not a mesh layer";
        }
        if (!layer->mesh->scene)
        {
            return "The mesh layer's source is not loaded";
        }
        return {};
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
        if (!layer->isMesh())
        {
            return "The layer is not a mesh layer";
        }
        if (!layer->mesh->scene)
        {
            return "The mesh layer's source is not loaded";
        }
        if (target.instance < 0 || static_cast<size_t>(target.instance) >= layer->mesh->scene->instances.size())
        {
            return "The instance is not in the mesh layer";
        }
        return {};
#endif
    }
    return "No gizmo target";
}

#if SABERCAT_STUDIO_INSTANCE_EDITING

// True when every element of the matrix is finite.
bool allFinite(const glm::mat4 & m)
{
    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row)
        {
            if (!std::isfinite(m[column][row]))
            {
                return false;
            }
        }
    }
    return true;
}

// T * R * S of a placement, in double. The rotation is normalized in double first.
glm::dmat4 placementMatrixOf(const MeshLayerPlacement & placement)
{
    TRS trs;
    trs.translation = glm::dvec3(placement.translation);
    trs.rotation = glm::normalize(glm::dquat(placement.rotation));
    trs.scale = glm::dvec3(placement.scale);
    return composeTRS(trs);
}

// The box of mesh `meshIndex` in its own space, over the vertices its primitives reference.
// False when the mesh has no triangles.
bool localBoxOf(const MeshScene & scene, uint32_t meshIndex, glm::dvec3 & lo, glm::dvec3 & hi)
{
    if (meshIndex >= scene.meshes.size())
    {
        return false;
    }
    const Mesh & mesh = scene.meshes[meshIndex];
    lo = glm::dvec3(std::numeric_limits<double>::infinity());
    hi = glm::dvec3(-std::numeric_limits<double>::infinity());
    bool any = false;
    for (uint32_t p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p)
    {
        const MeshPrimitive & primitive = scene.primitives[p];
        for (uint32_t k = primitive.firstIndex; k < primitive.firstIndex + primitive.indexCount; ++k)
        {
            const MeshVertex & vertex = scene.vertices[primitive.baseVertex + scene.indices[k]];
            const glm::dvec3 position(vertex.position[0], vertex.position[1], vertex.position[2]);
            lo = glm::min(lo, position);
            hi = glm::max(hi, position);
            any = true;
        }
    }
    return any;
}

// The center of an instance's box: the eight corners of its mesh's local box, transformed by the
// instance's world matrix, and the center of their box. The instance origin when the mesh has no
// triangles.
glm::dvec3 instanceBoxCenter(const MeshScene & scene, uint32_t instance, const glm::dmat4 & world)
{
    glm::dvec3 lo(0.0);
    glm::dvec3 hi(0.0);
    if (!localBoxOf(scene, scene.instances[instance].mesh, lo, hi))
    {
        return glm::dvec3(world[3]);
    }
    glm::dvec3 worldLo(std::numeric_limits<double>::infinity());
    glm::dvec3 worldHi(-std::numeric_limits<double>::infinity());
    for (int corner = 0; corner < 8; ++corner)
    {
        const glm::dvec3 point((corner & 1) != 0 ? hi.x : lo.x, (corner & 2) != 0 ? hi.y : lo.y,
                               (corner & 4) != 0 ? hi.z : lo.z);
        const glm::dvec3 mapped(world * glm::dvec4(point, 1.0));
        worldLo = glm::min(worldLo, mapped);
        worldHi = glm::max(worldHi, mapped);
    }
    return 0.5 * (worldLo + worldHi);
}

#endif

// The splat layer's transform after a drag: E o L, with E the delta about the layer origin,
// composed in double and rounded once. An identity delta gives `before` exactly.
LayerTransform splatTransformFor(const LayerTransform & before, const GizmoDelta & delta, glm::dvec3 pivot)
{
    if (isIdentityDelta(delta))
    {
        return before;
    }
    const Similarity edited = compose(gizmoWorldEdit(delta, pivot), similarityOf(before));
    LayerTransform out;
    if (delta.rotation == glm::dmat3(1.0))
    {
        out.rotation = before.rotation; // a move or a scale keeps the rotation bit for bit
    }
    else
    {
        const glm::dquat q = glm::normalize(glm::quat_cast(edited.rotation));
        out.rotation = glm::quat(static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y),
                                 static_cast<float>(q.z));
    }
    out.translation = glm::vec3(edited.translation);
    out.scale = static_cast<float>(clampScale(edited.scale));
    return out;
}

// The mesh placement after a drag, about the placement translation `pivot`: translation' = pivot +
// t, rotation' = normalize(R * rotation), and per-axis scale' = scale * the delta's factors (along
// the placement's own axes in Local space; the uniform factor in World space). An identity delta
// gives `before` exactly.
MeshLayerPlacement placementFor(const MeshLayerPlacement & before, const GizmoDelta & delta, glm::dvec3 pivot)
{
    if (isIdentityDelta(delta))
    {
        return before;
    }
    MeshLayerPlacement out;
    if (delta.rotation == glm::dmat3(1.0))
    {
        out.rotation = before.rotation;
    }
    else
    {
        const glm::dquat q = glm::normalize(glm::quat_cast(delta.rotation) * glm::dquat(before.rotation));
        out.rotation = glm::quat(static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y),
                                 static_cast<float>(q.z));
    }
    out.translation = glm::vec3(pivot + delta.translation);
    for (int axis = 0; axis < 3; ++axis)
    {
        out.scale[axis] = static_cast<float>(
            clampScale(static_cast<double>(before.scale[axis]) * delta.scale[axis]));
    }
    return out;
}

// The light after a drag, from its start value `before` (and its aim flag `beforeAim`). The
// position moves by the delta about the light's own position `pivot`. A Directional light turns its
// direction (normalized). A Rect light also turns its axes, X first and Y re-orthogonalized, in
// double; turning it clears its aim at the scene center; and its halfWidth and halfHeight scale by
// the delta's factors along X and Y, clamped. An identity delta gives `before` exactly. Returns false,
// leaving `out` and `aimOut` unchanged, when a value would not be finite or degenerate.
bool lightAfterDelta(const Light & before, uint8_t beforeAim, const GizmoDelta & delta, glm::dvec3 pivot,
                     Light & out, uint8_t & aimOut)
{
    if (isIdentityDelta(delta))
    {
        out = before;
        aimOut = beforeAim;
        return true;
    }
    Light next = before;
    uint8_t aim = beforeAim;
    const glm::dmat3 & rotation = delta.rotation;
    const bool rotated = rotation != glm::dmat3(1.0);
    if (before.type == LightType::Directional)
    {
        if (rotated)
        {
            const glm::dvec3 direction = rotation * glm::dvec3(before.direction);
            if (!isFiniteVec(direction) || !(glm::length(direction) > kMinAxisLength))
            {
                return false;
            }
            next.direction = glm::vec3(glm::normalize(direction));
        }
    }
    else
    {
        const glm::dvec3 position = pivot + rotation * (glm::dvec3(before.position) - pivot) + delta.translation;
        if (!isFiniteVec(position))
        {
            return false;
        }
        next.position = glm::vec3(position);
        if (before.type == LightType::Rect)
        {
            if (rotated)
            {
                glm::dvec3 x(0.0);
                glm::dvec3 y(0.0);
                if (!rectAxesOf(before, x, y))
                {
                    return false;
                }
                glm::dvec3 nextX(0.0);
                glm::dvec3 nextY(0.0);
                if (!orthonormalPair(rotation * x, rotation * y, nextX, nextY))
                {
                    return false;
                }
                next.axisX = glm::vec3(nextX);
                next.axisY = glm::vec3(nextY);
                aim = 0;
            }
            if (delta.scale.x != 1.0)
            {
                next.halfWidth = static_cast<float>(clampLightSize(static_cast<double>(before.halfWidth) * delta.scale.x));
            }
            if (delta.scale.y != 1.0)
            {
                next.halfHeight = static_cast<float>(clampLightSize(static_cast<double>(before.halfHeight) * delta.scale.y));
            }
        }
    }
    out = next;
    aimOut = aim;
    return true;
}

} // namespace

GizmoBuild buildLightGizmoFrame(const app::RelightPanelState & relight, const GizmoTarget & target,
                                GizmoSpace space, const SceneBounds & bounds)
{
    GizmoBuild build;
    build.reason = lightProblem(relight, target);
    if (!build.reason.empty())
    {
        return build;
    }
    const Light & light = relight.lights[static_cast<size_t>(target.instance)];
    const bool local = space == GizmoSpace::Local;
    GizmoFrame frame;
    switch (light.type)
    {
    case LightType::Point:
        // A point light has no orientation or size: move only.
        frame.pivot = glm::dvec3(light.position);
        frame.rotateAllowed = {false, false, false};
        frame.scaleAllowed = {false, false, false};
        break;
    case LightType::Rect:
    {
        glm::dvec3 x(0.0);
        glm::dvec3 y(0.0);
        if (!rectAxesOf(light, x, y))
        {
            build.reason = "The light's axes are degenerate";
            return build;
        }
        frame.pivot = glm::dvec3(light.position);
        frame.axes = local ? rectFrameOf(x, y) : glm::dmat3(1.0);
        // The plane's normal (Z) does not change a planar light's size: no Z scale handle.
        frame.scaleAllowed = {true, true, false};
        frame.allowPerAxisScale = local;
        break;
    }
    case LightType::Directional:
        // No position: rotate only, drawn at the scene's center (the anchor), in world axes.
        frame.pivot = bounds.valid ? glm::dvec3(bounds.focusCenter) : glm::dvec3(0.0);
        frame.moveAllowed = {false, false, false};
        frame.scaleAllowed = {false, false, false};
        break;
    }
    build.frame = frame;
    build.perAxisScale = frame.allowPerAxisScale;
    build.available = true;
    return build;
}

GizmoBuild buildGizmoFrame(const StudioState & state, Renderer & renderer, const GizmoTarget & target,
                           GizmoSpace space, PivotMode pivotMode, const SceneBounds * sceneBoundsForSnapStep)
{
    GizmoBuild build;
    build.translateStep = snapStepOf(sceneBoundsForSnapStep);
    if (target.kind == GizmoTargetKind::Light)
    {
        const double translateStep = build.translateStep;
        build = buildLightGizmoFrame(state.relight, target, space, app::relightSceneBounds(renderer));
        build.translateStep = translateStep;
        return build;
    }
    build.reason = targetProblem(state, target);
    if (!build.reason.empty())
    {
        return build;
    }

    const ProjectLayer & layer = *findLayerById(state, target.layerId);
    const bool local = space == GizmoSpace::Local;
    GizmoFrame frame;
    bool perAxis = false;
    switch (target.kind)
    {
    case GizmoTargetKind::None:
    case GizmoTargetKind::Light:
        return build; // unreachable: targetProblem() refuses None, and Light returns above
    case GizmoTargetKind::SplatLayer:
        frame.pivot = glm::dvec3(layer.transform.translation);
        frame.axes = local ? rotationOf(layer.transform.rotation) : glm::dmat3(1.0);
        break;
    case GizmoTargetKind::Selection:
        if (pivotMode == PivotMode::SelectionCentroid)
        {
            frame.pivot = selectionCentroidWorld(state, renderer);
        }
        else if (pivotMode == PivotMode::LayerOrigin)
        {
            frame.pivot = glm::dvec3(layer.transform.translation);
        }
        else
        {
            frame.pivot = glm::dvec3(0.0);
        }
        frame.axes = local ? rotationOf(layer.transform.rotation) : glm::dmat3(1.0);
        break;
    case GizmoTargetKind::MeshLayer:
        frame.pivot = glm::dvec3(layer.mesh->placement.translation);
        frame.axes = local ? rotationOf(layer.mesh->placement.rotation) : glm::dmat3(1.0);
        perAxis = local;
        break;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
    {
        const uint32_t instance = static_cast<uint32_t>(target.instance);
        const glm::dmat4 world = placementMatrixOf(layer.mesh->placement)
                                 * glm::dmat4(meshInstanceToLayer(*layer.mesh, instance));
        glm::dmat3 localAxes(1.0);
        const TRSDecomposition decomposition = decomposeTRS(world);
        if (decomposition.status == TRSStatus::Ok)
        {
            localAxes = glm::mat3_cast(decomposition.trs.rotation);
        }
        if (pivotMode == PivotMode::SelectionCentroid)
        {
            frame.pivot = instanceBoxCenter(*layer.mesh->scene, instance, world);
        }
        else if (pivotMode == PivotMode::LayerOrigin)
        {
            frame.pivot = glm::dvec3(layer.mesh->placement.translation);
        }
        else
        {
            frame.pivot = glm::dvec3(0.0);
        }
        frame.axes = local ? localAxes : glm::dmat3(1.0);
        perAxis = local;
        break;
    }
#endif
    }

    frame.allowPerAxisScale = perAxis;
    build.frame = frame;
    build.perAxisScale = perAxis;
    build.available = true;
    return build;
}

bool GizmoSession::begin(StudioState & state, const GizmoTarget & target, const GizmoFrame & frame)
{
    if (m_active || !targetProblem(state, target).empty())
    {
        return false;
    }
    m_target = target;
    m_frame = frame;
    m_lastDelta = GizmoDelta{};
    m_updated = false;
    m_dirtyBefore = state.dirty;

    ProjectLayer * layer = findLayerById(state, target.layerId);
    switch (target.kind)
    {
    case GizmoTargetKind::None:
    case GizmoTargetKind::Selection:
        break; // a selection's start value is the preview snapshot, taken by update()
    case GizmoTargetKind::Light:
        m_beforeLight = state.relight.lights[static_cast<size_t>(target.instance)];
        m_beforeAim = state.relight.aimAtCenter[static_cast<size_t>(target.instance)];
        break;
    case GizmoTargetKind::SplatLayer:
        m_beforeLayer = layer->transform;
        break;
    case GizmoTargetKind::MeshLayer:
        m_beforePlacement = layer->mesh->placement;
        break;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
    {
        const uint32_t instance = static_cast<uint32_t>(target.instance);
        m_beforeOverride = meshOverrideOf(layer->mesh->overrides, instance);
        m_placement = placementMatrixOf(layer->mesh->placement);
        m_baseLayerMatrix = glm::dmat4(meshInstanceToLayer(*layer->mesh, instance));
        break;
    }
#endif
    }
    m_active = true;
    return true;
}

void GizmoSession::update(StudioState & state, Renderer & renderer, const GizmoDelta & delta)
{
    if (!m_active || !isFiniteDelta(delta))
    {
        return;
    }
    const std::string & id = m_target.layerId;
    switch (m_target.kind)
    {
    case GizmoTargetKind::None:
        return;
    case GizmoTargetKind::SplatLayer:
    {
        const int index = indexOfLayer(state, id);
        if (index < 0)
        {
            return;
        }
        if (!setLayerTransform(state, index, splatTransformFor(m_beforeLayer, delta, m_frame.pivot)))
        {
            return;
        }
        break;
    }
    case GizmoTargetKind::Light:
    {
        const size_t index = static_cast<size_t>(m_target.instance);
        Light light;
        uint8_t aim = 0;
        if (!lightAfterDelta(m_beforeLight, m_beforeAim, delta, m_frame.pivot, light, aim))
        {
            return; // keep the last valid value
        }
        state.relight.lights[index] = light;
        state.relight.aimAtCenter[index] = aim;
        break;
    }
    case GizmoTargetKind::Selection:
        previewWorldEdit(state, renderer, delta.rotation, uniformScaleOf(delta), delta.translation, m_frame.pivot);
        break;
    case GizmoTargetKind::MeshLayer:
        if (!setMeshPlacement(state, id, placementFor(m_beforePlacement, delta, m_frame.pivot)))
        {
            return;
        }
        break;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
    {
        const uint32_t instance = static_cast<uint32_t>(m_target.instance);
        std::optional<MeshInstanceOverride> value;
        if (isIdentityDelta(delta))
        {
            value = m_beforeOverride;
        }
        else
        {
            // W' = E * P * base about the frame pivot, and the layer-space matrix is P^-1 * W',
            // rounded to float once.
            const glm::dmat4 world = instanceEditMatrix(delta, m_frame.pivot) * (m_placement * m_baseLayerMatrix);
            const glm::mat4 layerMatrix(glm::inverse(m_placement) * world);
            if (!allFinite(layerMatrix))
            {
                return; // keep the last valid value
            }
            MeshInstanceOverride ov;
            ov.objectToLayer = layerMatrix;
            ov.instance = instance;
            ov.flags = kMeshOverrideTransform;
            if (m_beforeOverride && (m_beforeOverride->flags & kMeshOverrideHidden) != 0)
            {
                ov.flags |= kMeshOverrideHidden;
            }
            value = ov;
        }
        if (!setMeshInstanceOverride(state, id, instance, value))
        {
            return;
        }
        break;
    }
#endif
    }
    m_lastDelta = delta;
    m_updated = true;
}

bool GizmoSession::commit(StudioState & state, Renderer & renderer)
{
    if (!m_active)
    {
        return false;
    }
    m_active = false;
    if (!m_updated)
    {
        return false;
    }
    m_updated = false;
    const std::string & id = m_target.layerId;
    switch (m_target.kind)
    {
    case GizmoTargetKind::None:
        return false;
    case GizmoTargetKind::SplatLayer:
    {
        const int index = indexOfLayer(state, id);
        return index >= 0 && commitLayerTransformEdit(state, index, m_beforeLayer);
    }
    case GizmoTargetKind::Selection:
    {
        const TransformPreview & preview = state.edit.preview;
        if (!preview.active || preview.layerId != id)
        {
            return false;
        }
        if (preview.appliedLayerSpace.isIdentity())
        {
            cancelTransformPreview(state, renderer); // nothing changed: no step
            return false;
        }
        commitWorldEdit(state, renderer, m_lastDelta.rotation, uniformScaleOf(m_lastDelta),
                        m_lastDelta.translation, m_frame.pivot);
        return true;
    }
    case GizmoTargetKind::Light:
        return false; // lights are not project state: no history step (gizmo.md D7)
    case GizmoTargetKind::MeshLayer:
        return commitMeshPlacementEdit(state, id, m_beforePlacement);
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
        return commitMeshInstanceEdit(state, id, static_cast<uint32_t>(m_target.instance), m_beforeOverride);
#endif
    }
    return false;
}

void GizmoSession::cancel(StudioState & state, Renderer & renderer)
{
    if (!m_active)
    {
        return;
    }
    const bool updated = m_updated;
    m_active = false;
    m_updated = false;
    if (!updated)
    {
        return;
    }
    const std::string & id = m_target.layerId;
    switch (m_target.kind)
    {
    case GizmoTargetKind::None:
        break;
    case GizmoTargetKind::SplatLayer:
    {
        const int index = indexOfLayer(state, id);
        if (index >= 0)
        {
            setLayerTransform(state, index, m_beforeLayer);
        }
        break;
    }
    case GizmoTargetKind::Selection:
        if (state.edit.preview.active && state.edit.preview.layerId == id)
        {
            cancelTransformPreview(state, renderer);
        }
        break;
    case GizmoTargetKind::Light:
    {
        const size_t index = static_cast<size_t>(m_target.instance);
        state.relight.lights[index] = m_beforeLight;
        state.relight.aimAtCenter[index] = m_beforeAim;
        break;
    }
    case GizmoTargetKind::MeshLayer:
        setMeshPlacement(state, id, m_beforePlacement);
        break;
#if SABERCAT_STUDIO_INSTANCE_EDITING
    case GizmoTargetKind::MeshInstance:
        setMeshInstanceOverride(state, id, static_cast<uint32_t>(m_target.instance), m_beforeOverride);
        break;
#endif
    }
    state.dirty = m_dirtyBefore;
}

} // namespace sabercat::studio
