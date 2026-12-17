// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "transform_fields.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>

namespace sabercat::studio {
namespace {

constexpr int kPolarMaxIterations = 100;
constexpr double kPolarTolerance = 1e-15;
constexpr double kShearRelativeTolerance = 1e-6;
constexpr double kSingularDeterminant = 1e-300;
constexpr double kTwoPi = 6.283185307179586476925286766559;
// Below kNearGimbalCosine the atan2 pairs for x and z are ill-conditioned, so the
// sum x + z and difference x - z are taken from the well-conditioned entries instead.
constexpr double kNearGimbalCosine = 1e-3;
// Below kGimbalCosine x is reported as 0 and z absorbs the combined angle.
constexpr double kGimbalCosine = 1e-12;

// Element at (row, col) of a column-major matrix.
double at(const glm::dmat3& m, int row, int col) {
    return m[col][row];
}

// Polar rotation factor R of m (m = R * P, R orthogonal), by the Newton
// iteration R <- (R + R^-T) / 2 started from m.
glm::dmat3 polarFactor(const glm::dmat3& m) {
    glm::dmat3 r = m;
    for (int iteration = 0; iteration < kPolarMaxIterations; ++iteration) {
        const glm::dmat3 next = 0.5 * (r + glm::inverse(glm::transpose(r)));
        double change = 0.0;
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                change = std::max(change, std::abs(next[col][row] - r[col][row]));
            }
        }
        r = next;
        if (change < kPolarTolerance) {
            break;
        }
    }
    return r;
}

// Largest |s_ij| over the off-diagonal elements of s.
double maxOffDiagonal(const glm::dmat3& s) {
    double worst = 0.0;
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            if (row != col) {
                worst = std::max(worst, std::abs(s[col][row]));
            }
        }
    }
    return worst;
}

// Largest diagonal element of s.
double maxDiagonal(const glm::dmat3& s) {
    return std::max({s[0][0], s[1][1], s[2][2]});
}

// The angle congruent to angle modulo 2*pi that lies closest to reference.
double nearestSheet(double angle, double reference) {
    return angle + kTwoPi * std::round((reference - angle) / kTwoPi);
}

}  // namespace

glm::dvec3 eulerXYZFromQuat(const glm::dquat& q) {
    const glm::dmat3 r = glm::mat3_cast(glm::normalize(q));
    const double r00 = at(r, 0, 0);
    const double r01 = at(r, 0, 1);
    const double r10 = at(r, 1, 0);
    const double r11 = at(r, 1, 1);
    const double r20 = at(r, 2, 0);
    const double r21 = at(r, 2, 1);
    const double r22 = at(r, 2, 2);

    // R = Rz * Ry * Rx gives r01 = cz*sy*sx - sz*cx and r11 = sz*sy*sx + cz*cx, with
    // sy = -r20. With D = x - z and S = x + z:
    //   r01 = p*sin(D) + q*sin(S),  r11 = p*cos(D) - q*cos(S),
    // where p = (1 + sy)/2 and q = (sy - 1)/2. Near gimbal one of p, -q is close to 1
    // and the other is close to 0 (|q| or p is at most cosY^2/4), so the dominant
    // combination is solved exactly from r01 and r11 and the other one comes from
    // the ill-conditioned pairs. Its error (about eps/cosY) only reaches the matrix
    // multiplied by cosY, which keeps the round trip at roundoff.
    const double sinY = -r20;
    const double cosY = std::hypot(r00, r10);
    const double y = std::atan2(sinY, cosY);
    double x = 0.0;
    double z = 0.0;
    if (cosY >= kNearGimbalCosine) {
        x = std::atan2(r21, r22);
        z = std::atan2(r10, r00);
    } else if (cosY >= kGimbalCosine) {
        const double pCoef = 0.5 * (1.0 + sinY);
        const double qCoef = 0.5 * (sinY - 1.0);
        const double x0 = std::atan2(r21, r22);
        const double z0 = std::atan2(r10, r00);
        const double sum0 = x0 + z0;
        const double diff0 = x0 - z0;
        // Each angle is only known modulo 2*pi, and x = (sum + diff) / 2 is correct only
        // when sum and diff are on the same sheets. Taking the sheet of the other
        // estimate keeps them consistent.
        double sum = 0.0;
        double diff = 0.0;
        if (sinY >= 0.0) {
            sum = sum0;
            diff = nearestSheet(std::atan2(r01 - qCoef * std::sin(sum), r11 + qCoef * std::cos(sum)), diff0);
        } else {
            diff = diff0;
            sum = nearestSheet(std::atan2(-(r01 - pCoef * std::sin(diff)), r11 - pCoef * std::cos(diff)), sum0);
        }
        x = 0.5 * (sum + diff);
        z = 0.5 * (sum - diff);
    } else {
        // Exact gimbal lock: only x + z (sy < 0) or x - z (sy > 0) matters; x = 0.
        z = (sinY >= 0.0) ? -std::atan2(r01, r11) : std::atan2(-r01, r11);
    }
    return glm::degrees(glm::dvec3(x, y, z));
}

glm::dquat quatFromEulerXYZ(const glm::dvec3& degrees) {
    return glm::normalize(glm::dquat(glm::radians(degrees)));
}

TRSDecomposition decomposeTRS(const glm::dmat4& m) {
    const glm::dmat3 m3(m);
    const glm::dvec3 columnLengths(glm::length(m3[0]), glm::length(m3[1]), glm::length(m3[2]));
    const double det = glm::determinant(m3);

    TRSDecomposition out{};
    out.trs.translation = glm::dvec3(m[3]);
    out.trs.rotation = glm::dquat(1.0, 0.0, 0.0, 0.0);
    out.trs.scale = columnLengths;

    if (columnLengths.x == 0.0 || columnLengths.y == 0.0 || columnLengths.z == 0.0 ||
        std::abs(det) < kSingularDeterminant) {
        out.status = TRSStatus::Singular;
        return out;
    }
    if (det < 0.0) {
        out.status = TRSStatus::Mirror;
        return out;
    }

    // m3 = r * s with r orthogonal (det +1 here) and s symmetric positive definite.
    const glm::dmat3 r = polarFactor(m3);
    const glm::dmat3 s = glm::transpose(r) * m3;
    out.trs.rotation = glm::normalize(glm::quat_cast(r));
    out.trs.scale = glm::dvec3(s[0][0], s[1][1], s[2][2]);

    out.status = maxOffDiagonal(s) > kShearRelativeTolerance * maxDiagonal(s) ? TRSStatus::Shear
                                                                             : TRSStatus::Ok;
    return out;
}

glm::dmat4 composeTRS(const TRS& trs) {
    const glm::dmat4 t = glm::translate(glm::dmat4(1.0), trs.translation);
    const glm::dmat4 r = glm::mat4_cast(trs.rotation);
    const glm::dmat4 s = glm::scale(glm::dmat4(1.0), trs.scale);
    return t * r * s;
}

}  // namespace sabercat::studio
