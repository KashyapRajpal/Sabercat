// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Double-precision CPU reference for the splat forward pass: the projection,
// SH evaluation and front-to-back tile blend that the GPU path is checked
// against. Header-only (inline) so several test translation units can share it.

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sabercat/gaussian_cloud.h"
#include "sabercat/render_config.h"

namespace sabercat::cpu_reference
{

struct SyntheticGaussian
{
    glm::vec3 position;
    glm::vec3 scale;
    glm::vec4 rotation; // xyzw, normalized
    float opacity;
    glm::vec3 sh0;
    // Higher-order SH coefficients (bands 1-3), band-ascending to
    // match the loader's layout. Value-initializes to zero, so every
    // fixture below predating the higher bands keeps behaving exactly as it did when only
    // the DC term existed.
    glm::vec3 shRest[kShCoefficientsPerGaussian - 1] = {};
};

// Packs a SyntheticGaussian's DC + higher-order terms into one contiguous
// 16-entry run, matching how the loader/GPU buffer stores them.
inline void packSHCoefficients(const SyntheticGaussian & g, glm::vec3 * out)
{
    out[0] = g.sh0;
    for (int i = 1; i < kShCoefficientsPerGaussian; ++i)
    {
        out[i] = g.shRest[i - 1];
    }
}

// A pinhole camera plus the exact values the GPU receives. The reference reads
// worldToCamera and cameraPosition as stored (float), so both sides evaluate
// the same numbers.
struct CpuCamera
{
    glm::mat4 worldToCamera{1.0f};
    glm::vec3 cameraPosition{0.0f}; // world space; the SH view direction starts here
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t shDegree = kShDegree;
    bool antialiased = false;

    uint32_t tilesX() const
    {
        return dispatchGroups(width, kTileSize);
    }
    uint32_t tilesY() const
    {
        return dispatchGroups(height, kTileSize);
    }
};

// -- Double-precision reference. Written from the shader's formulas, not
// copied from them: every intermediate is a double, and nothing is shared
// with the GPU path except the numeric constants. --

// One Gaussian as the reference projects it. `visible` is false wherever the
// GPU must cull (tileCount == 0); fields are only meaningful when visible.
struct CpuSplat
{
    bool visible = false;
    double center[2] = {0.0, 0.0};
    double depth = 0.0;
    double radius = 0.0;
    double conic[3] = {0.0, 0.0, 0.0}; // (a, b, c) of [[a, b], [b, c]]
    double alpha = 0.0;
    double color[3] = {0.0, 0.0, 0.0};
    uint32_t tileCount = 0;
    int tileMin[2] = {0, 0};
    int tileMax[2] = {-1, -1};
};

// Sigma = R diag(s^2) R^T, with the quaternion used as stored (no
// normalization), as quaternionToMatrix does.
inline void cpuCovariance(const glm::vec3 & scale, const glm::vec4 & q, double sigma[3][3])
{
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    const double R[3][3] = {
        {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)},
        {2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)},
        {2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)},
    };
    const double s2[3] = {static_cast<double>(scale.x) * scale.x,
                          static_cast<double>(scale.y) * scale.y,
                          static_cast<double>(scale.z) * scale.z};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            double s = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                s += R[i][k] * s2[k] * R[j][k];
            }
            sigma[i][j] = s;
        }
    }
}

// Mirrors evaluateSH in forward_common.slangh, including the band-ascending
// coefficient order and the +0.5 / [0, 1] tail, in double precision.
inline void cpuEvaluateSH(uint32_t degree, const glm::vec3 * c, const double dir[3], double out[3])
{
    const double x = dir[0], y = dir[1], z = dir[2];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, yz = y * z, xz = x * z;
    const double c0 = kShC0, c1 = kShC1;
    const double c20 = kShC2_0, c21 = kShC2_1, c22 = kShC2_2, c23 = kShC2_3, c24 = kShC2_4;
    const double c30 = kShC3_0, c31 = kShC3_1, c32 = kShC3_2, c33 = kShC3_3;
    const double c34 = kShC3_4, c35 = kShC3_5, c36 = kShC3_6;
    for (int ch = 0; ch < 3; ++ch)
    {
        auto k = [&](int i)
        {
            return static_cast<double>(c[i][ch]);
        };
        double v = c0 * k(0);
        if (degree >= 1)
        {
            v += c1 * (-y * k(1) + z * k(2) - x * k(3));
        }
        if (degree >= 2)
        {
            v += c20 * xy * k(4) + c21 * yz * k(5) + c22 * (2.0 * zz - xx - yy) * k(6)
                 + c23 * xz * k(7) + c24 * (xx - yy) * k(8);
        }
        if (degree >= 3)
        {
            v += c30 * y * (3.0 * xx - yy) * k(9) + c31 * xy * z * k(10)
                 + c32 * y * (4.0 * zz - xx - yy) * k(11)
                 + c33 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * k(12)
                 + c34 * x * (4.0 * zz - xx - yy) * k(13) + c35 * z * (xx - yy) * k(14)
                 + c36 * x * (xx - 3.0 * yy) * k(15);
        }
        out[ch] = std::clamp(v + 0.5, 0.0, 1.0);
    }
}

// Projects one Gaussian with the same frustum clamp, dilation, footprint and
// tile rules as forward_project.slang, but in double precision. Every test is
// written NaN-safe: a value that is not a number is culled, never rendered.
inline CpuSplat cpuProject(const SyntheticGaussian & g, const CpuCamera & cam)
{
    CpuSplat out;
    const glm::mat4 & m = cam.worldToCamera;

    // Column-major: row i of worldToCamera * (p, 1) is sum_j m[j][i] p_j + m[3][i].
    double local[3];
    for (int i = 0; i < 3; ++i)
    {
        local[i] = static_cast<double>(m[3][i]);
        for (int j = 0; j < 3; ++j)
        {
            local[i] += static_cast<double>(m[j][i]) * static_cast<double>(g.position[j]);
        }
    }

    const double depth = -local[2];
    if (!(depth > static_cast<double>(kMinDepth)))
    {
        return out;
    }

    const double fx = cam.fx, fy = cam.fy;
    const double center[2] = {fx * local[0] / depth + cam.cx, cam.cy - fy * local[1] / depth};

    double W[3][3];
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            W[i][j] = static_cast<double>(m[j][i]);
        }
    }
    double sigmaWorld[3][3];
    cpuCovariance(g.scale, g.rotation, sigmaWorld);
    double WS[3][3], sigmaCam[3][3];
    for (int i = 0; i < 3; ++i)
    {
        for (int l = 0; l < 3; ++l)
        {
            double s = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                s += W[i][k] * sigmaWorld[k][l];
            }
            WS[i][l] = s;
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            double s = 0.0;
            for (int l = 0; l < 3; ++l)
            {
                s += WS[i][l] * W[j][l];
            }
            sigmaCam[i][j] = s;
        }
    }

    // Projection Jacobian with x/z and y/z clamped to the widened frustum (the
    // center itself is projected unclamped).
    const double limX = static_cast<double>(kFrustumClamp) * (0.5 * cam.width) / fx;
    const double limY = static_cast<double>(kFrustumClamp) * (0.5 * cam.height) / fy;
    const double tx = local[0] / depth, ty = local[1] / depth;
    const double jx = std::clamp(tx, -limX, limX) * depth;
    const double jy = std::clamp(ty, -limY, limY) * depth;
    const double inv = 1.0 / depth, invSq = inv * inv;
    const double J[2][3] = {
        {fx * inv, 0.0, fx * jx * invSq},
        {0.0, -fy * inv, -fy * jy * invSq},
    };

    double JS[2][3], cov[2][2];
    for (int i = 0; i < 2; ++i)
    {
        for (int l = 0; l < 3; ++l)
        {
            double s = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                s += J[i][k] * sigmaCam[k][l];
            }
            JS[i][l] = s;
        }
    }
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            double s = 0.0;
            for (int l = 0; l < 3; ++l)
            {
                s += JS[i][l] * J[j][l];
            }
            cov[i][j] = s;
        }
    }

    const double detBeforeDilation = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0];
    cov[0][0] += static_cast<double>(kCovarianceDilation);
    cov[1][1] += static_cast<double>(kCovarianceDilation);
    const double det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0];
    if (!(det > 0.0))
    {
        return out;
    }

    const double invDet = 1.0 / det;
    const double conic[3] = {cov[1][1] * invDet, -cov[0][1] * invDet, cov[0][0] * invDet};

    const double mid = 0.5 * (cov[0][0] + cov[1][1]);
    const double offset = std::sqrt(std::max(mid * mid - det, 0.0));
    const double minEig = mid - offset;
    if (!(minEig > 0.0))
    {
        return out;
    }
    const double radius = static_cast<double>(kRadiusSigmas) * std::sqrt(mid + offset);

    // Recorded before any cull, so a culled Gaussian's footprint can still be measured.
    out.center[0] = center[0];
    out.center[1] = center[1];
    out.radius = radius;

    if (!std::isfinite(center[0]) || !std::isfinite(center[1]) || !std::isfinite(radius)
        || !std::isfinite(conic[0]) || !std::isfinite(conic[1]) || !std::isfinite(conic[2]))
    {
        return out;
    }

    if (center[0] + radius < 0.0 || center[0] - radius > cam.width || center[1] + radius < 0.0
        || center[1] - radius > cam.height)
    {
        return out;
    }

    const int tileSize = static_cast<int>(kTileSize);
    const int tilesX = static_cast<int>(cam.tilesX()), tilesY = static_cast<int>(cam.tilesY());
    const int minTileX = std::max(static_cast<int>(std::floor((center[0] - radius) / tileSize)), 0);
    const int minTileY = std::max(static_cast<int>(std::floor((center[1] - radius) / tileSize)), 0);
    const int maxTileX =
        std::min(static_cast<int>(std::floor((center[0] + radius) / tileSize)), tilesX - 1);
    const int maxTileY =
        std::min(static_cast<int>(std::floor((center[1] + radius) / tileSize)), tilesY - 1);
    if (minTileX > maxTileX || minTileY > maxTileY)
    {
        return out;
    }

    out.visible = true;
    out.depth = depth;
    out.conic[0] = conic[0];
    out.conic[1] = conic[1];
    out.conic[2] = conic[2];
    out.tileMin[0] = minTileX;
    out.tileMin[1] = minTileY;
    out.tileMax[0] = maxTileX;
    out.tileMax[1] = maxTileY;
    out.tileCount = static_cast<uint32_t>((maxTileX - minTileX + 1) * (maxTileY - minTileY + 1));

    const double compensation =
        cam.antialiased ? std::sqrt(std::max(detBeforeDilation, 0.0) / det) : 1.0;
    out.alpha = static_cast<double>(g.opacity) * compensation;

    glm::vec3 coefficients[kShCoefficientsPerGaussian];
    packSHCoefficients(g, coefficients);
    const double mean[3] = {g.position.x, g.position.y, g.position.z};
    const double camPos[3] = {cam.cameraPosition.x, cam.cameraPosition.y, cam.cameraPosition.z};
    double dir[3] = {mean[0] - camPos[0], mean[1] - camPos[1], mean[2] - camPos[2]};
    const double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (double & d : dir)
    {
        d /= len;
    }
    cpuEvaluateSH(cam.shDegree, coefficients, dir, out.color);
    return out;
}

// Double-precision image: per tile, the Gaussians whose footprint covers it,
// in (depth, index) order; per pixel, the same front-to-back blend and the
// same early-outs the shader uses.
struct CpuImage
{
    std::vector<double> rgba; // 4 per pixel, row-major
    std::vector<double> depth;
    std::vector<double> depthSum; // sum of T*alpha*z per pixel: the depth output's D
};

inline CpuImage cpuRender(const std::vector<CpuSplat> & splats, const CpuCamera & cam)
{
    const uint32_t tilesX = cam.tilesX(), tilesY = cam.tilesY();
    std::vector<std::vector<uint32_t>> tiles(static_cast<size_t>(tilesX) * tilesY);
    for (uint32_t i = 0; i < splats.size(); ++i)
    {
        const CpuSplat & s = splats[i];
        if (!s.visible)
        {
            continue;
        }
        for (int ty = s.tileMin[1]; ty <= s.tileMax[1]; ++ty)
        {
            for (int tx = s.tileMin[0]; tx <= s.tileMax[0]; ++tx)
            {
                tiles[static_cast<size_t>(ty) * tilesX + tx].push_back(i);
            }
        }
    }
    for (std::vector<uint32_t> & list : tiles)
    {
        std::stable_sort(list.begin(), list.end(), [&](uint32_t a, uint32_t b)
                         { return splats[a].depth < splats[b].depth; });
    }

    CpuImage img;
    img.rgba.assign(static_cast<size_t>(cam.width) * cam.height * 4, 0.0);
    img.depth.assign(static_cast<size_t>(cam.width) * cam.height, 0.0);
    img.depthSum.assign(static_cast<size_t>(cam.width) * cam.height, 0.0);
    for (uint32_t y = 0; y < cam.height; ++y)
    {
        for (uint32_t x = 0; x < cam.width; ++x)
        {
            const std::vector<uint32_t> & list = tiles[(y / kTileSize) * tilesX + x / kTileSize];
            double acc[3] = {0.0, 0.0, 0.0};
            double depthSum = 0.0;
            double transmittance = 1.0;
            double front = 0.0;
            bool hasFront = false;
            for (uint32_t i : list)
            {
                const CpuSplat & s = splats[i];
                const double dx = static_cast<double>(x) - s.center[0];
                const double dy = static_cast<double>(y) - s.center[1];
                const double exponent = s.conic[0] * dx * dx + 2.0 * s.conic[1] * dx * dy
                                        + s.conic[2] * dy * dy;
                if (exponent < 0.0)
                {
                    continue;
                }
                const double alpha = std::min(s.alpha * std::exp(-0.5 * exponent),
                                              static_cast<double>(kMaxAlpha));
                if (alpha < 1.0 / 255.0)
                {
                    continue;
                }
                if (!hasFront)
                {
                    front = s.depth;
                    hasFront = true;
                }
                for (int ch = 0; ch < 3; ++ch)
                {
                    acc[ch] += transmittance * alpha * s.color[ch];
                }
                depthSum += transmittance * alpha * s.depth;
                transmittance *= 1.0 - alpha;
                if (transmittance < 1e-4)
                {
                    break;
                }
            }
            const size_t p = static_cast<size_t>(y) * cam.width + x;
            img.rgba[4 * p + 0] = acc[0];
            img.rgba[4 * p + 1] = acc[1];
            img.rgba[4 * p + 2] = acc[2];
            img.rgba[4 * p + 3] = 1.0 - transmittance;
            img.depth[p] = front;
            img.depthSum[p] = depthSum;
        }
    }
    return img;
}

} // namespace sabercat::cpu_reference
