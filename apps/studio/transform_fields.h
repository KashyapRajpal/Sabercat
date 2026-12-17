// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace sabercat::studio {

// Rotation convention for every Euler function here: R = Rz * Ry * Rx (XYZ
// Euler, degrees, X applied first about fixed axes), identical to
// glm::quat(glm::radians(euler)). Matrices are glm column-major: m[col][row].
// All math is double precision; the functions allocate nothing and do not throw.

// Euler angles in degrees of the rotation q. q need not be exactly unit length
// (it is normalized first). At gimbal lock (|cos y| below 1e-12) x is reported
// as 0 and z absorbs the combined angle.
glm::dvec3 eulerXYZFromQuat(const glm::dquat& q);

// Rotation for XYZ Euler angles in degrees: normalize(quat(radians(degrees))).
glm::dquat quatFromEulerXYZ(const glm::dvec3& degrees);

// An affine transform as translation, rotation and per-axis scale, applied as
// T * R * S. The rotation is a unit quaternion.
struct TRS {
    glm::dvec3 translation;
    glm::dquat rotation;
    glm::dvec3 scale;
};

// Result of decomposeTRS:
//   Ok       the matrix is exactly T * R * S; all scales are positive.
//   Shear    the matrix has shear; rotation is the polar factor and scale is
//            the diagonal of the stretch. Treat the fields as read-only.
//   Mirror   det < 0; rotation is identity and scale is the column lengths.
//            Treat the fields as read-only.
//   Singular a zero column or a (near) zero determinant; rotation is identity
//            and scale is the column lengths. Treat the fields as read-only.
enum class TRSStatus : uint32_t { Ok = 0, Shear = 1, Mirror = 2, Singular = 3 };

struct TRSDecomposition {
    TRS trs;
    TRSStatus status;
};

// Splits an affine matrix into TRS. Translation is column 3; the 3x3 part is
// split into a polar rotation factor and a symmetric stretch.
TRSDecomposition decomposeTRS(const glm::dmat4& m);

// T * R * S in double. trs.rotation must be a unit quaternion.
glm::dmat4 composeTRS(const TRS& trs);

}  // namespace sabercat::studio
