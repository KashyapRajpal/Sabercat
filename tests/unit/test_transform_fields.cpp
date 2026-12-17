// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The transform fields (apps/studio/transform_fields.h): the XYZ Euler convention
// R = Rz * Ry * Rx, the Euler round trip of rotations in double and through float, and
// the split of an affine matrix into translation, rotation and scale, with its shear,
// mirror and singular cases. The references are computed here with glm, independently
// of the implementation. The inputs come from a fixed xorshift32 stream, so every run
// checks the same cases.
#include "unit_test.h"

#include "transform_fields.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

namespace sabercat::unit
{

namespace
{

namespace studio = ::sabercat::studio;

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

bool isFinite(const glm::dvec3 & v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool isFinite(const glm::dquat & q)
{
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

bool isFinite(const glm::dmat4 & m)
{
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            if (!std::isfinite(m[c][r]))
            {
                return false;
            }
        }
    }
    return true;
}

bool isFinite(const studio::TRS & trs)
{
    return isFinite(trs.translation) && isFinite(trs.rotation) && isFinite(trs.scale);
}

// The largest absolute component of a vector.
double maxAbsComponent(const glm::dvec3 & v)
{
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

// The largest absolute component difference of two vectors.
double maxAbsComponentDiff(const glm::dvec3 & a, const glm::dvec3 & b)
{
    return maxAbsComponent(a - b);
}

// The largest absolute element of a 3 x 3 matrix.
double maxAbsElement(const glm::dmat3 & m)
{
    double worst = 0.0;
    for (int c = 0; c < 3; ++c)
    {
        for (int r = 0; r < 3; ++r)
        {
            worst = std::max(worst, std::abs(m[c][r]));
        }
    }
    return worst;
}

// The largest absolute element difference of two 3 x 3 matrices.
double maxAbsDiff(const glm::dmat3 & a, const glm::dmat3 & b)
{
    return maxAbsElement(a - b);
}

// The shortest signed difference of two angles in degrees, in [-180, 180].
double angleDifference(double a, double b)
{
    return std::remainder(a - b, 360.0);
}

// Rz * Ry * Rx for XYZ Euler angles in degrees, as a matrix product of axis-angle matrices.
glm::dmat3 referenceRotation(const glm::dvec3 & degrees)
{
    const glm::dmat3 rx = glm::mat3_cast(glm::angleAxis(glm::radians(degrees.x), glm::dvec3(1.0, 0.0, 0.0)));
    const glm::dmat3 ry = glm::mat3_cast(glm::angleAxis(glm::radians(degrees.y), glm::dvec3(0.0, 1.0, 0.0)));
    const glm::dmat3 rz = glm::mat3_cast(glm::angleAxis(glm::radians(degrees.z), glm::dvec3(0.0, 0.0, 1.0)));
    return rz * ry * rx;
}

// The same rotation as a quaternion product qz * qy * qx, which is Rz * Ry * Rx.
glm::dquat referenceQuat(const glm::dvec3 & degrees)
{
    const glm::dquat qx = glm::angleAxis(glm::radians(degrees.x), glm::dvec3(1.0, 0.0, 0.0));
    const glm::dquat qy = glm::angleAxis(glm::radians(degrees.y), glm::dvec3(0.0, 1.0, 0.0));
    const glm::dquat qz = glm::angleAxis(glm::radians(degrees.z), glm::dvec3(0.0, 0.0, 1.0));
    return qz * qy * qx;
}

// A rotation with the pitch y fixed and roll x and yaw z random in [-180, 180).
glm::dquat randomPitchRotation(Rng & rng, double pitch)
{
    const double roll = rng.uniform(-180.0, 180.0);
    const double yaw = rng.uniform(-180.0, 180.0);
    return referenceQuat(glm::dvec3(roll, pitch, yaw));
}

// log-uniform in [lo, hi), so each decade of the range is sampled alike.
double logUniform(Rng & rng, double lo, double hi)
{
    return std::exp(rng.uniform(std::log(lo), std::log(hi)));
}

// A TRS in the ranges of the spec: translation in [-1e5, 1e5), scale in [1e-3, 1e3]
// (log-uniform), and a unit rotation.
studio::TRS randomTRS(Rng & rng)
{
    studio::TRS trs{};
    trs.translation = rng.point(-1e5, 1e5);
    trs.rotation = rng.unitQuaternion();
    trs.scale = glm::dvec3(logUniform(rng, 1e-3, 1e3), logUniform(rng, 1e-3, 1e3), logUniform(rng, 1e-3, 1e3));
    return trs;
}

// The matrix with its 3 x 3 part replaced and its translation column kept.
glm::dmat4 withLinear(const glm::dmat4 & m, const glm::dmat3 & linear)
{
    return glm::dmat4(glm::dvec4(linear[0], 0.0), glm::dvec4(linear[1], 0.0), glm::dvec4(linear[2], 0.0), m[3]);
}

// The identity with every off-diagonal entry set to offdiag.
glm::dmat3 shearMatrix(double offdiag)
{
    glm::dmat3 s(1.0);
    for (int c = 0; c < 3; ++c)
    {
        for (int r = 0; r < 3; ++r)
        {
            if (c != r)
            {
                s[c][r] = offdiag;
            }
        }
    }
    return s;
}

// Prints the worst error seen in a block on stderr, with the number of checks that failed
// in it, but only when a check in the block failed, so a passing run stays quiet.
void reportWorst(const Context & ctx, int failuresBefore, const std::string & what, double worst)
{
    if (ctx.failures != failuresBefore)
    {
        std::cerr << "  worst " << what << ": " << worst << " (" << (ctx.failures - failuresBefore)
                  << " checks failed)" << std::endl;
    }
}

// eulerXYZFromQuat and quatFromEulerXYZ on rotations, in blocks: 10000 random unit
// quaternions, and rotations with the pitch fixed at +-90, +-89.999 and 0 degrees (roll
// and yaw random). Each is taken to Euler angles and back, in double and with the angles
// cast to float.
void testEulerRoundTrip(Context & ctx)
{
    // One rotation: returns the double matrix error and stores the float-cast one.
    const auto check = [&](const glm::dquat & q, double & floatError) -> double
    {
        const glm::dvec3 euler = studio::eulerXYZFromQuat(q);
        UNIT_CHECK(ctx, isFinite(euler));
        const glm::dmat3 reference = glm::mat3_cast(q);

        const glm::dquat back = studio::quatFromEulerXYZ(euler);
        UNIT_CHECK(ctx, isFinite(back));
        const double errorDouble = maxAbsDiff(glm::mat3_cast(back), reference);
        UNIT_CHECK_NEAR(ctx, errorDouble, 0.0, 1e-12);

        const glm::dvec3 eulerThroughFloat = glm::dvec3(glm::vec3(euler));
        const glm::dquat backFloat = studio::quatFromEulerXYZ(eulerThroughFloat);
        UNIT_CHECK(ctx, isFinite(backFloat));
        floatError = maxAbsDiff(glm::mat3_cast(backFloat), reference);
        UNIT_CHECK_NEAR(ctx, floatError, 0.0, 2e-6);
        return errorDouble;
    };

    // One block of rotations, each from nextRotation(); the worst errors are reported.
    const auto block = [&](const char * name, int count, const auto & nextRotation)
    {
        const int failuresBefore = ctx.failures;
        double worstDouble = 0.0;
        double worstFloat = 0.0;
        for (int c = 0; c < count; ++c)
        {
            double floatError = 0.0;
            worstDouble = std::max(worstDouble, check(nextRotation(), floatError));
            worstFloat = std::max(worstFloat, floatError);
        }
        reportWorst(ctx, failuresBefore, std::string(name) + ", double matrix error", worstDouble);
        reportWorst(ctx, failuresBefore, std::string(name) + ", float-cast matrix error", worstFloat);
    };

    Rng rng(0x5A6B7C8Du);
    block("random unit quaternions", 10000, [&]() { return rng.unitQuaternion(); });
    const struct
    {
        const char * name;
        double pitch;
    } pitches[] = {{"pitch +90", 90.0}, {"pitch -90", -90.0}, {"pitch +89.999", 89.999},
                   {"pitch -89.999", -89.999}, {"pitch 0", 0.0}};
    for (const auto & p : pitches)
    {
        block(p.name, 1000, [&]() { return randomPitchRotation(rng, p.pitch); });
    }
}

// Rotations built as Rz * Ry * Rx from known angles with |y| < 89 degrees: eulerXYZFromQuat
// returns those angles. x and z are unique there only up to multiples of 360, so they
// are compared modulo 360. quatFromEulerXYZ also gives the matrix Rz * Ry * Rx.
void testEulerFromAngles(Context & ctx)
{
    const int failuresBefore = ctx.failures;
    Rng rng(0x7D8E9FA0u);
    double worst = 0.0;
    for (int c = 0; c < 2000; ++c)
    {
        const double roll = rng.uniform(-180.0, 180.0);
        const double pitch = rng.uniform(-89.0, 89.0);
        const double yaw = rng.uniform(-180.0, 180.0);
        const glm::dvec3 degrees(roll, pitch, yaw);

        // The reference itself: the quaternion product and the matrix product agree.
        UNIT_CHECK_NEAR(ctx, maxAbsDiff(glm::mat3_cast(referenceQuat(degrees)), referenceRotation(degrees)), 0.0,
                        1e-12);

        const glm::dvec3 euler = studio::eulerXYZFromQuat(referenceQuat(degrees));
        UNIT_CHECK(ctx, isFinite(euler));
        const double error = std::max({std::abs(angleDifference(euler.x, degrees.x)),
                                       std::abs(euler.y - degrees.y),
                                       std::abs(angleDifference(euler.z, degrees.z))});
        worst = std::max(worst, error);
        UNIT_CHECK_NEAR(ctx, error, 0.0, 1e-9);

        const glm::dquat fromEuler = studio::quatFromEulerXYZ(degrees);
        UNIT_CHECK(ctx, isFinite(fromEuler));
        UNIT_CHECK_NEAR(ctx, maxAbsDiff(glm::mat3_cast(fromEuler), referenceRotation(degrees)), 0.0, 1e-12);
    }
    reportWorst(ctx, failuresBefore, "euler angle recovery, degrees", worst);
}

// decomposeTRS(composeTRS(trs)) for 2000 random TRS: status Ok, translation exact to 1e-9
// relative, scale to 1e-12 relative, rotation matrix to 1e-12 relative to its element max.
void testTrsRoundTrip(Context & ctx)
{
    const int failuresBefore = ctx.failures;
    Rng rng(0x8E9FA0B1u);
    double worstTranslation = 0.0;
    double worstScale = 0.0;
    double worstRotation = 0.0;
    for (int c = 0; c < 2000; ++c)
    {
        const studio::TRS trs = randomTRS(rng);
        const glm::dmat4 m = studio::composeTRS(trs);
        UNIT_CHECK(ctx, isFinite(m));

        const studio::TRSDecomposition result = studio::decomposeTRS(m);
        UNIT_CHECK(ctx, isFinite(result.trs));
        UNIT_CHECK(ctx, result.status == studio::TRSStatus::Ok);

        const double translationMagnitude = maxAbsComponent(trs.translation);
        const double translationError = maxAbsComponentDiff(result.trs.translation, trs.translation);
        worstTranslation = std::max(worstTranslation, translationError / translationMagnitude);
        UNIT_CHECK_NEAR(ctx, translationError, 0.0, 1e-9 * translationMagnitude);

        for (int axis = 0; axis < 3; ++axis)
        {
            const double relative = std::abs(result.trs.scale[axis] - trs.scale[axis]) / trs.scale[axis];
            worstScale = std::max(worstScale, relative);
            UNIT_CHECK_NEAR(ctx, relative, 0.0, 1e-12);
        }

        const glm::dmat3 expectedRotation = glm::mat3_cast(trs.rotation);
        const double rotationError
            = maxAbsDiff(glm::mat3_cast(result.trs.rotation), expectedRotation) / maxAbsElement(expectedRotation);
        worstRotation = std::max(worstRotation, rotationError);
        UNIT_CHECK_NEAR(ctx, rotationError, 0.0, 1e-12);
    }
    reportWorst(ctx, failuresBefore, "TRS translation relative error", worstTranslation);
    reportWorst(ctx, failuresBefore, "TRS scale relative error", worstScale);
    reportWorst(ctx, failuresBefore, "TRS rotation relative error", worstRotation);
}

// The four statuses, each made from a random TRS by changing its 3 x 3 part: a shear of
// 1e-3 gives Shear; a shear of 1e-9 is not reported as Shear; a negated column gives
// Mirror; a zero column gives Singular. Every output is finite.
void testDecompositionStatus(Context & ctx)
{
    Rng rng(0x9FA0B1C2u);
    for (int c = 0; c < 200; ++c)
    {
        const studio::TRS trs = randomTRS(rng);
        const glm::dmat4 m = studio::composeTRS(trs);
        const glm::dmat3 linear(m);

        const studio::TRSDecomposition sheared = studio::decomposeTRS(withLinear(m, linear * shearMatrix(1e-3)));
        UNIT_CHECK(ctx, isFinite(sheared.trs));
        UNIT_CHECK(ctx, sheared.status == studio::TRSStatus::Shear);

        const studio::TRSDecomposition tinyShear
            = studio::decomposeTRS(withLinear(m, linear * shearMatrix(1e-9)));
        UNIT_CHECK(ctx, isFinite(tinyShear.trs));
        UNIT_CHECK(ctx, tinyShear.status != studio::TRSStatus::Shear);

        glm::dmat3 mirrored = linear;
        mirrored[0] = -mirrored[0];
        UNIT_CHECK(ctx, glm::determinant(mirrored) < 0.0);
        const studio::TRSDecomposition mirror = studio::decomposeTRS(withLinear(m, mirrored));
        UNIT_CHECK(ctx, isFinite(mirror.trs));
        UNIT_CHECK(ctx, mirror.status == studio::TRSStatus::Mirror);

        glm::dmat3 flat = linear;
        flat[0] = glm::dvec3(0.0);
        UNIT_CHECK(ctx, glm::determinant(flat) == 0.0);
        const studio::TRSDecomposition singular = studio::decomposeTRS(withLinear(m, flat));
        UNIT_CHECK(ctx, isFinite(singular.trs));
        UNIT_CHECK(ctx, singular.status == studio::TRSStatus::Singular);
    }
}

} // namespace

void testTransformFields(Context & ctx)
{
    testEulerRoundTrip(ctx);
    testEulerFromAngles(ctx);
    testTrsRoundTrip(ctx);
    testDecompositionStatus(ctx);
}

} // namespace sabercat::unit
