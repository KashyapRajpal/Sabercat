// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The mesh placement and per-instance transform math of sabercat/project.h, in memory and
// without a GPU: the placement's T * R * S against a double reference over random
// placements; the instance-to-world product; the identity placement's bit-exact
// pass-through; isIdentity; the override lookup; the visibility rules; and the null-scene
// and out-of-range behavior. The inputs come from a fixed xorshift32 stream, so every run
// checks the same cases.
#include "unit_test.h"

#include "sabercat/mesh.h"
#include "sabercat/project.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sabercat::unit
{

namespace
{

static_assert(sizeof(MeshInstanceOverride) == 72, "MeshInstanceOverride must be 72 B");
static_assert(sizeof(MeshLayerPlacement) == 40, "MeshLayerPlacement must be 40 B");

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

    // Log-uniform in [lo, hi), with 0 < lo.
    double logUniform(double lo, double hi) { return std::exp(uniform(std::log(lo), std::log(hi))); }

    glm::dvec3 point(double lo, double hi)
    {
        const double x = uniform(lo, hi);
        const double y = uniform(lo, hi);
        const double z = uniform(lo, hi);
        return glm::dvec3(x, y, z);
    }

    // A unit quaternion, as (w, x, y, z): a normalized sample of the 4-cube.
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

// The float quaternion a placement stores, from a double unit quaternion.
glm::quat toFloatQuat(const glm::dquat & q)
{
    return glm::quat(static_cast<float>(q.w), static_cast<float>(q.x), static_cast<float>(q.y),
                     static_cast<float>(q.z));
}

// A placement with a unit rotation, a translation in [-t, t] per axis, and a per-axis
// scale log-uniform in [sLo, sHi]. Each draw is its own statement so the stream order is
// fixed.
MeshLayerPlacement randomPlacement(Rng & rng, double sLo, double sHi, double t)
{
    MeshLayerPlacement placement;
    placement.rotation = toFloatQuat(rng.unitQuaternion());
    placement.translation = glm::vec3(rng.point(-t, t));
    const double sx = rng.logUniform(sLo, sHi);
    const double sy = rng.logUniform(sLo, sHi);
    const double sz = rng.logUniform(sLo, sHi);
    placement.scale = glm::vec3(sx, sy, sz);
    return placement;
}

// T * R * S in double, built from the placement's float fields. The rotation is the float
// quaternion as stored, with no renormalization.
glm::dmat4 doubleTRS(const MeshLayerPlacement & placement)
{
    const glm::dquat q(static_cast<double>(placement.rotation.w), static_cast<double>(placement.rotation.x),
                       static_cast<double>(placement.rotation.y), static_cast<double>(placement.rotation.z));
    glm::dmat4 translation(1.0);
    translation[3] = glm::dvec4(glm::dvec3(placement.translation), 1.0);
    glm::dmat4 diagonal(1.0);
    diagonal[0][0] = static_cast<double>(placement.scale.x);
    diagonal[1][1] = static_cast<double>(placement.scale.y);
    diagonal[2][2] = static_cast<double>(placement.scale.z);
    return translation * glm::mat4_cast(q) * diagonal;
}

// Rounds a double matrix to float, with -0.0 entries made +0.0.
glm::mat4 toFloatMatrix(const glm::dmat4 & m)
{
    glm::mat4 result(m);
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            result[c][r] = result[c][r] == 0.0f ? 0.0f : result[c][r];
        }
    }
    return result;
}

// A random affine instance matrix: a unit rotation, a per-axis scale log-uniform in
// [1e-2, 1e2], and a translation in [-1e4, 1e4]. Its entries are never -0.0, so a
// bit-exact comparison has no sign-of-zero case to resolve.
glm::mat4 randomInstanceMatrix(Rng & rng) { return toFloatMatrix(doubleTRS(randomPlacement(rng, 1e-2, 1e2, 1e4))); }

// The largest absolute element of a double matrix.
double maxAbsElement(const glm::dmat4 & m)
{
    double result = 0.0;
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            result = std::max(result, std::abs(m[c][r]));
        }
    }
    return result;
}

// The largest absolute element difference of a float matrix and a double reference.
double maxAbsDiff(const glm::mat4 & actual, const glm::dmat4 & expected)
{
    double result = 0.0;
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            result = std::max(result, std::abs(static_cast<double>(actual[c][r]) - expected[c][r]));
        }
    }
    return result;
}

// Bit-for-bit equality of two float matrices.
bool sameBits(const glm::mat4 & a, const glm::mat4 & b)
{
    return std::memcmp(&a, &b, sizeof(glm::mat4)) == 0;
}

// A scene of one mesh whose instances have these file matrices, all flagged visible.
std::shared_ptr<MeshScene> makeScene(const std::vector<glm::mat4> & fileMatrices)
{
    auto scene = std::make_shared<MeshScene>();
    for (const glm::mat4 & matrix : fileMatrices)
    {
        MeshInstance instance{};
        instance.objectToWorld = matrix;
        instance.mesh = 0;
        instance.flags = kMeshInstanceVisible;
        scene->instances.push_back(instance);
    }
    return scene;
}

MeshInstanceOverride makeOverride(uint32_t instance, uint32_t flags, const glm::mat4 & objectToLayer)
{
    MeshInstanceOverride edit{};
    edit.objectToLayer = objectToLayer;
    edit.instance = instance;
    edit.flags = flags;
    return edit;
}

// A mesh layer over `scene` with `placement` and the sorted, unique `overrides`.
ProjectLayer makeMeshLayer(std::shared_ptr<const MeshScene> scene, const MeshLayerPlacement & placement,
                           std::vector<MeshInstanceOverride> overrides)
{
    ProjectMeshLayer mesh;
    mesh.instanceCount = scene ? static_cast<uint32_t>(scene->instances.size()) : 0u;
    mesh.scene = std::move(scene);
    mesh.placement = placement;
    mesh.overrides = std::move(overrides);
    ProjectLayer layer;
    layer.id = "mesh";
    layer.name = "Mesh";
    layer.mesh = std::move(mesh);
    return layer;
}

// What a call that may throw did: returned, threw std::out_of_range, or threw anything else.
enum class Outcome
{
    Returned,
    OutOfRange,
    Other,
};

template <typename Call>
Outcome outcomeOf(Call call)
{
    try
    {
        call();
        return Outcome::Returned;
    }
    catch (const std::out_of_range &)
    {
        return Outcome::OutOfRange;
    }
    catch (...)
    {
        return Outcome::Other;
    }
}

// Both transform queries must throw std::out_of_range for `instance`, and nothing else.
void checkOutOfRange(Context & ctx, const ProjectMeshLayer & mesh, uint32_t instance)
{
    const Outcome toLayer = outcomeOf([&] { (void)meshInstanceToLayer(mesh, instance); });
    const Outcome toWorld = outcomeOf([&] { (void)meshInstanceToWorld(mesh, instance); });
    UNIT_CHECK(ctx, toLayer == Outcome::OutOfRange);
    UNIT_CHECK(ctx, toWorld == Outcome::OutOfRange);
}

// Applies `mutate` to an identity placement; the result must not be identity.
template <typename Mutate>
void checkNotIdentity(Context & ctx, Mutate mutate)
{
    MeshLayerPlacement placement;
    mutate(placement);
    UNIT_CHECK(ctx, !placement.isIdentity());
}

// MeshLayerPlacement::matrix() against the double T * R * S over random placements: scales
// log-uniform in [1e-3, 1e3], translations up to 1e5, unit rotations. The tolerance is
// 1e-6 * max(1, largest element).
void testPlacementMatrix(Context & ctx)
{
    Rng rng(0x5A6B7C8Du);
    for (int c = 0; c < 2000; ++c)
    {
        const MeshLayerPlacement placement = randomPlacement(rng, 1e-3, 1e3, 1e5);
        const glm::dmat4 reference = doubleTRS(placement);
        const double tolerance = 1e-6 * std::max(1.0, maxAbsElement(reference));
        UNIT_CHECK_NEAR(ctx, maxAbsDiff(placement.matrix(), reference), 0.0, tolerance);
    }
}

// meshInstanceToWorld against placement * objectToLayer in double, over random placements,
// random instance matrices and a random mix of transform overrides and hidden-only
// overrides. The hidden-only overrides leave the matrix at the file's.
void testInstanceToWorld(Context & ctx)
{
    Rng rng(0x6B7C8D9Eu);
    constexpr uint32_t kInstances = 8;
    for (int c = 0; c < 500; ++c)
    {
        const MeshLayerPlacement placement = randomPlacement(rng, 1e-3, 1e3, 1e5);
        const glm::dmat4 placed = doubleTRS(placement);

        std::vector<glm::mat4> files;
        std::vector<glm::mat4> inLayer; // the objectToLayer each instance should use
        std::vector<MeshInstanceOverride> overrides;
        for (uint32_t i = 0; i < kInstances; ++i)
        {
            files.push_back(randomInstanceMatrix(rng));
            inLayer.push_back(files.back());
            const double pick = rng.uniform(0.0, 1.0);
            if (pick < 0.4)
            {
                const glm::mat4 edit = randomInstanceMatrix(rng);
                overrides.push_back(makeOverride(i, kMeshOverrideTransform, edit));
                inLayer.back() = edit;
            }
            else if (pick < 0.6)
            {
                const glm::mat4 unused = randomInstanceMatrix(rng);
                overrides.push_back(makeOverride(i, kMeshOverrideHidden, unused));
            }
        }

        const ProjectLayer layer = makeMeshLayer(makeScene(files), placement, overrides);
        for (uint32_t i = 0; i < kInstances; ++i)
        {
            const glm::dmat4 reference = placed * glm::dmat4(inLayer[i]);
            const double tolerance = 1e-6 * std::max(1.0, maxAbsElement(reference));
            UNIT_CHECK_NEAR(ctx, maxAbsDiff(meshInstanceToWorld(*layer.mesh, i), reference), 0.0, tolerance);
        }
    }
}

// An identity placement passes the instance matrix through bit for bit, with or without
// an override transform.
void testIdentityPlacement(Context & ctx)
{
    const MeshLayerPlacement identity;
    UNIT_CHECK(ctx, sameBits(identity.matrix(), glm::mat4(1.0f)));

    Rng rng(0x7C8D9EAFu);
    for (int c = 0; c < 100; ++c)
    {
        const glm::mat4 file = randomInstanceMatrix(rng);
        const glm::mat4 edit = randomInstanceMatrix(rng);

        const ProjectLayer plain = makeMeshLayer(makeScene({file}), identity, {});
        UNIT_CHECK(ctx, sameBits(meshInstanceToWorld(*plain.mesh, 0), file));

        const ProjectLayer edited
            = makeMeshLayer(makeScene({file}), identity, {makeOverride(0, kMeshOverrideTransform, edit)});
        UNIT_CHECK(ctx, sameBits(meshInstanceToWorld(*edited.mesh, 0), edit));
    }
}

// isIdentity is true for exactly (1, 0, 0, 0), zero translation and unit scale. Each
// field nudged by one ulp, or the sign-flipped quaternion, is not identity.
void testIsIdentity(Context & ctx)
{
    const MeshLayerPlacement identity;
    UNIT_CHECK(ctx, identity.isIdentity());

    Rng rng(0x9EB1C2D3u);
    for (int c = 0; c < 100; ++c)
    {
        const MeshLayerPlacement placement = randomPlacement(rng, 1e-3, 1e3, 1e5);
        UNIT_CHECK(ctx, !placement.isIdentity());
    }

    const float up = std::nextafter(1.0f, 2.0f);
    const float down = std::nextafter(1.0f, 0.0f);
    const float tiny = std::nextafter(0.0f, 1.0f);
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation.w = down; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation = glm::quat(-1.0f, 0.0f, 0.0f, 0.0f); });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation.x = tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation.y = tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation.z = tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.rotation = glm::quat(0.7071068f, 0.7071068f, 0.0f, 0.0f); });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.translation.x = tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.translation.y = tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.translation.z = -tiny; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.scale.x = up; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.scale.y = down; });
    checkNotIdentity(ctx, [&](MeshLayerPlacement & p) { p.scale.z = up; });
}

// The override lookup: an override with kMeshOverrideTransform replaces the matrix; an
// instance without one uses the file matrix; a hidden-only override does not replace it.
// Visibility: a hidden override hides, a cleared source flag hides, layer.visible = false
// hides, and a splat layer is never a visible mesh instance.
void testOverrideLookupAndVisibility(Context & ctx)
{
    Rng rng(0x8DA0B1C2u);
    const MeshLayerPlacement placement = randomPlacement(rng, 1e-3, 1e3, 1e5);
    std::vector<glm::mat4> files;
    for (int i = 0; i < 6; ++i)
    {
        files.push_back(randomInstanceMatrix(rng));
    }
    const glm::mat4 edit1 = randomInstanceMatrix(rng);
    const glm::mat4 edit3 = randomInstanceMatrix(rng);
    const glm::mat4 edit4 = randomInstanceMatrix(rng);

    auto scene = makeScene(files);
    scene->instances[5].flags = 0; // the source no longer marks instance 5 visible

    // Sorted by instance, unique.
    const std::vector<MeshInstanceOverride> overrides = {
        makeOverride(1, kMeshOverrideTransform, edit1),
        makeOverride(3, kMeshOverrideTransform | kMeshOverrideHidden, edit3),
        makeOverride(4, kMeshOverrideHidden, edit4),
    };
    const ProjectLayer layer = makeMeshLayer(scene, placement, overrides);
    const ProjectMeshLayer & mesh = *layer.mesh;

    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 0), files[0]));
    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 1), edit1));
    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 2), files[2]));
    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 3), edit3));
    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 4), files[4]));
    UNIT_CHECK(ctx, sameBits(meshInstanceToLayer(mesh, 5), files[5]));

    // Instances 3 (hidden override) and 4 (hidden override) and 5 (cleared flag) are hidden.
    const bool expectVisible[6] = {true, true, true, false, false, false};
    for (uint32_t i = 0; i < 6; ++i)
    {
        UNIT_CHECK(ctx, meshInstanceVisible(layer, i) == expectVisible[i]);
    }

    ProjectLayer hidden = layer;
    hidden.visible = false;
    for (uint32_t i = 0; i < 6; ++i)
    {
        UNIT_CHECK(ctx, !meshInstanceVisible(hidden, i));
    }

    ProjectLayer splat;
    splat.id = "splat";
    splat.visible = true;
    UNIT_CHECK(ctx, !meshInstanceVisible(splat, 0));
}

// A null scene and an out-of-range instance: the visibility query is false, and both
// transform queries throw std::out_of_range and nothing else.
void testNullSceneAndRange(Context & ctx)
{
    Rng rng(0xAEC3D5E7u);
    const MeshLayerPlacement placement = randomPlacement(rng, 1e-3, 1e3, 1e5);

    const ProjectLayer empty = makeMeshLayer(nullptr, placement, {});
    for (uint32_t i = 0; i < 3; ++i)
    {
        UNIT_CHECK(ctx, !meshInstanceVisible(empty, i));
    }
    checkOutOfRange(ctx, *empty.mesh, 0);
    checkOutOfRange(ctx, *empty.mesh, 2);

    const glm::mat4 first = randomInstanceMatrix(rng);
    const glm::mat4 second = randomInstanceMatrix(rng);
    const ProjectLayer layer = makeMeshLayer(makeScene({first, second}), placement, {});
    UNIT_CHECK(ctx, meshInstanceVisible(layer, 0));
    UNIT_CHECK(ctx, meshInstanceVisible(layer, 1));
    UNIT_CHECK(ctx, !meshInstanceVisible(layer, 2));
    UNIT_CHECK(ctx, !meshInstanceVisible(layer, 0xFFFFFFFFu));
    checkOutOfRange(ctx, *layer.mesh, 2);
    checkOutOfRange(ctx, *layer.mesh, 0xFFFFFFFFu);
}

} // namespace

void testMeshPlacement(Context & ctx)
{
    testPlacementMatrix(ctx);
    testInstanceToWorld(ctx);
    testIdentityPlacement(ctx);
    testIsIdentity(ctx);
    testOverrideLookupAndVisibility(ctx);
    testNullSceneAndRange(ctx);
}

} // namespace sabercat::unit
