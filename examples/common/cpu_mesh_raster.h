// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Independent double-precision CPU rasterizer for triangle meshes. It is the test
// oracle for the GPU mesh path (plan 3.1.1, 5 and 8.5). It is written from the
// spec and shares no code with the shaders or the GPU mesh rasterizer.
//
// Camera convention (camera.h): right-handed, +Y up, the camera looks along its
// local -Z, depth d = -z is positive in front, u = fx * x / d + cx and
// v = cy - fy * y / d. worldToCamera is read as stored (float) and promoted to
// double, as cpu_splat_reference.h does. The splat reference has no flipUpAxis
// flag; the caller bakes flipUpAxis into worldToCamera, as Renderer::forward() does.
//
// Image coordinates are Sabercat's: integer pixel centers, so pixel (i, j) covers
// [i - 0.5, i + 0.5) x [j - 0.5, j + 0.5), and v increases downward.
//
// Sample positions. Vulkan's standard sample locations are given from the
// upper-left corner of the pixel (Vulkan spec, Multisampling, "Standard sample
// locations"). Their pixel-center offset is location - 0.5 in each axis. Sabercat
// coordinates are Vulkan coordinates shifted by -0.5, so a sample of pixel (i, j)
// sits at (i + location.x - 0.5, j + location.y - 0.5):
//   1x: (0.5, 0.5)
//   2x: (0.75, 0.75), (0.25, 0.25)
//   4x: (0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)
//   8x: (0.5625, 0.3125), (0.4375, 0.6875), (0.8125, 0.5625), (0.3125, 0.1875),
//       (0.1875, 0.8125), (0.0625, 0.4375), (0.6875, 0.9375), (0.9375, 0.0625)
//
// Depth. z_ndc = nearDepth / d is reversed-Z (larger is nearer, cleared to 0,
// GREATER). 1 / d is affine in screen space, so z_ndc interpolates linearly with
// the screen barycentrics. Per sample the code computes z_ndc = nearDepth *
// sum(w_i / d_i) and reports d = nearDepth / z_ndc.
//
// Winding. In camera space (x right, y up, z toward the viewer) a triangle is
// front-facing when (B - A) x (C - A) points toward +z, which means a positive
// signed area in (x, y). The projection maps x to u with du/dx > 0 and y to v with
// dv/dy < 0, so the signed area in image coordinates (v down) has the opposite
// sign. Front-facing therefore means area2 < 0 in image coordinates, which is
// counter-clockwise as displayed. This is Vulkan frontFace CLOCKWISE with a
// positive-height viewport (plan 3.1.1). A reflecting objectToWorld
// (kMeshInstanceFlipWinding) and a reflecting worldToCamera each invert the test,
// so the two are XOR-ed.
//
// Vertex snapping. Hardware converts projected vertices to fixed point with
// subPixelPrecisionBits fractional bits (the device property; the test reads it). After
// near-plane clipping, every projected framebuffer coordinate is rounded to the grid
// 2^-subPixelBits in the Vulkan frame, where pixel (i, j) has its center at (i + 0.5,
// j + 0.5). The rounding happens before the edge functions and the depth interpolation.
// An exact double model disagrees with the GPU by up to 2^-subPixelBits px per vertex,
// which moves edges and depth on steep triangles, so the reference models the snap.
// A negative tieBand selects 2^-subPixelBits px, the same grid.
//
// Coverage uses inclusive edge functions in double. Top-left fill rules are not
// modeled. A pixel is marked ambiguous when any of its sample positions is within
// tieBand pixels of an edge of any non-Blend triangle of a visible instance, or
// when two covering surfaces tie in depth within kDepthTieRelative. The tests skip
// ambiguous pixels.
//
// Texture sampling uses the base level only. The MeshSampler magFilter selects
// nearest (0) or bilinear (1). minFilter and mipmap are not used, because no LOD is
// computed. Bilinear filtering happens in linear light, after the sRGB decode.

#include <sabercat/mesh.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sabercat::cpu
{

// Pinhole camera as the CPU reference reads it. Fields are float, as in Camera and
// CameraUniforms, so the reference and the GPU use identical values.
struct CpuMeshCamera
{
    glm::mat4 worldToCamera{1.0f};
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    uint32_t width = 0;
    uint32_t height = 0;
};

// Resolved layer, row-major, width * height entries per vector.
struct CpuMeshLayer
{
    std::vector<double> depth;      // linear view depth d of the nearest covered sample; +inf where coverage is 0
    std::vector<double> coverage;   // covered samples / msaaSamples
    std::vector<float> color;       // 4 per pixel: premultiplied display color (sum over covered samples / N), alpha = coverage
    std::vector<uint8_t> ambiguous; // 1 where tests must not compare
    // Smallest nearest-sampling texel margin over the covered samples (texel units, see
    // detail::nearestTexelMargin); +inf where no nearest-sampled texture covers the pixel.
    std::vector<double> texelMargin;
};

// IEC 61966-2-1 sRGB decode of one 8-bit code value, in double. Values are the
// exact piecewise function at v / 255, so the table is identical to the function.
inline double srgbToLinear8(uint8_t value)
{
    static const std::array<double, 256> kTable = []
    {
        std::array<double, 256> table{};
        for (int i = 0; i < 256; ++i)
        {
            const double c = static_cast<double>(i) / 255.0;
            table[static_cast<size_t>(i)] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
        }
        return table;
    }();
    return kTable[value];
}

// IEC 61966-2-1 sRGB encode in double. The input is clamped to [0, 1] first, which
// is what the display color rule (saturate, then encode) does.
inline double linearToSrgb(double linear)
{
    const double c = std::clamp(linear, 0.0, 1.0);
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

namespace detail
{

// Round to IEEE binary16 with round-to-nearest-even, returning the value as float.
// Used once per sample color, to model the RGBA16F attachment before the average.
// It is exact: scaling by powers of two is exact, and nearbyint uses the default
// (ties-to-even) rounding mode.
inline float roundToHalf(double value)
{
    if (!std::isfinite(value) || value == 0.0)
    {
        return static_cast<float>(value);
    }
    const double a = std::fabs(value);
    double q = 0.0;
    if (a < 0x1p-14)
    {
        // Subnormal range: fixed step 2^-24.
        q = std::nearbyint(a * 0x1p24) * 0x1p-24;
    }
    else
    {
        int e = 0;
        std::frexp(a, &e); // a = m * 2^e with m in [0.5, 1)
        // Ten explicit mantissa bits below the leading bit 2^(e-1).
        const double step = std::ldexp(1.0, e - 11);
        q = std::nearbyint(a / step) * step;
    }
    if (q > 65504.0)
    {
        q = std::numeric_limits<double>::infinity();
    }
    return static_cast<float>(std::copysign(q, value));
}

// Relative depth difference below which two covering surfaces count as tied. It
// covers fp32 storage and interpolation error on the GPU side.
constexpr double kDepthTieRelative = 1e-6;

struct SampleLocation
{
    double x;
    double y;
};

// Vulkan standard sample locations, relative to the upper-left pixel corner.
constexpr std::array<SampleLocation, 1> kLocations1 = {{{0.5, 0.5}}};
constexpr std::array<SampleLocation, 2> kLocations2 = {{{0.75, 0.75}, {0.25, 0.25}}};
constexpr std::array<SampleLocation, 4> kLocations4 = {
    {{0.375, 0.125}, {0.875, 0.375}, {0.125, 0.625}, {0.625, 0.875}}};
constexpr std::array<SampleLocation, 8> kLocations8 = {{{0.5625, 0.3125},
                                                         {0.4375, 0.6875},
                                                         {0.8125, 0.5625},
                                                         {0.3125, 0.1875},
                                                         {0.1875, 0.8125},
                                                         {0.0625, 0.4375},
                                                         {0.6875, 0.9375},
                                                         {0.9375, 0.0625}}};

// Standard locations for a validated sample count (1, 2, 4 or 8).
inline const SampleLocation * sampleLocationsFor(uint32_t count)
{
    switch (count)
    {
    case 1:
        return kLocations1.data();
    case 2:
        return kLocations2.data();
    case 4:
        return kLocations4.data();
    default:
        return kLocations8.data();
    }
}

// Sample offset from the pixel center, in Sabercat coordinates.
inline SampleLocation sampleOffset(const SampleLocation & location)
{
    return {location.x - 0.5, location.y - 0.5};
}

struct CamVertex
{
    double x;
    double y;
    double z;
    double uv[2];
};

struct ScreenVertex
{
    double u;
    double v;
    double invDepth; // 1 / d
    double uvOverDepth[2];
};

struct ScreenTriangle
{
    ScreenVertex vertex[3];
    double area2;               // (B - A) x (C - A) in image coordinates
    bool shade;                 // front-facing, or double-sided
    const Material * material;
    const MeshTexture * texture; // null when the material has no base color texture
    MeshSampler sampler;
};

// Per-sample state for the whole image. zBest is 0 where nothing is covered.
struct Buffers
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t samples = 0;
    double nearDepth = 0.0;
    double tieBand = 0.0;
    std::vector<double> zBest;
    std::vector<float> rgb;
    std::vector<double> margin; // nearest texel margin of the winning sample
    std::vector<uint8_t> covered;
    std::vector<uint8_t> ambiguous;
};

// One decoded texel: linear rgb (after the sRGB decode) and alpha in [0, 1].
struct Texel
{
    double r;
    double g;
    double b;
    double a;
};

// Wrap an integer texel index: 0 repeat, 1 clamp to edge, 2 mirrored repeat.
inline int64_t wrapTexelIndex(int64_t i, int64_t n, uint32_t mode)
{
    if (mode == 1)
    {
        return std::clamp<int64_t>(i, 0, n - 1);
    }
    if (mode == 2)
    {
        const int64_t period = 2 * n;
        const int64_t m = ((i % period) + period) % period;
        return m < n ? m : period - 1 - m;
    }
    return ((i % n) + n) % n;
}

inline Texel fetchTexel(const MeshTexture & tex, int64_t x, int64_t y)
{
    const uint8_t * p = &tex.rgba8[(static_cast<size_t>(y) * tex.width + static_cast<size_t>(x)) * 4];
    return {srgbToLinear8(p[0]), srgbToLinear8(p[1]), srgbToLinear8(p[2]), static_cast<double>(p[3]) / 255.0};
}

inline Texel sampleTexture(const MeshTexture & tex, const MeshSampler & sampler, double u, double v)
{
    const int64_t w = tex.width;
    const int64_t h = tex.height;
    if (sampler.magFilter == 0)
    {
        const int64_t x = wrapTexelIndex(static_cast<int64_t>(std::floor(u * static_cast<double>(w))), w, sampler.wrapS);
        const int64_t y = wrapTexelIndex(static_cast<int64_t>(std::floor(v * static_cast<double>(h))), h, sampler.wrapT);
        return fetchTexel(tex, x, y);
    }

    // Bilinear: texel centers at (i + 0.5) / size, weights from the fractional part.
    const double cx = u * static_cast<double>(w) - 0.5;
    const double cy = v * static_cast<double>(h) - 0.5;
    const double x0 = std::floor(cx);
    const double y0 = std::floor(cy);
    const double tx = cx - x0;
    const double ty = cy - y0;
    const int64_t xs[2] = {wrapTexelIndex(static_cast<int64_t>(x0), w, sampler.wrapS),
                           wrapTexelIndex(static_cast<int64_t>(x0) + 1, w, sampler.wrapS)};
    const int64_t ys[2] = {wrapTexelIndex(static_cast<int64_t>(y0), h, sampler.wrapT),
                           wrapTexelIndex(static_cast<int64_t>(y0) + 1, h, sampler.wrapT)};
    Texel out{0.0, 0.0, 0.0, 0.0};
    for (int j = 0; j < 2; ++j)
    {
        for (int i = 0; i < 2; ++i)
        {
            const double weight = (i == 0 ? 1.0 - tx : tx) * (j == 0 ? 1.0 - ty : ty);
            const Texel t = fetchTexel(tex, xs[i], ys[j]);
            out.r += weight * t.r;
            out.g += weight * t.g;
            out.b += weight * t.b;
            out.a += weight * t.a;
        }
    }
    return out;
}

// Distance in texels from the sampled point to the nearest texel boundary, taken on the
// tighter axis: 0 at a boundary, 0.5 at a texel center. Only nearest sampling has a
// margin; other samples return +inf. Tests use it to keep comparisons away from texel
// boundaries, where a last-bit difference in the coordinates can pick another texel.
inline double nearestTexelMargin(const MeshTexture & tex, const MeshSampler & sampler, double u, double v)
{
    if (sampler.magFilter != 0)
    {
        return std::numeric_limits<double>::infinity();
    }
    const double sx = u * static_cast<double>(tex.width);
    const double sy = v * static_cast<double>(tex.height);
    const double fx = sx - std::floor(sx);
    const double fy = sy - std::floor(sy);
    return std::min(std::min(fx, 1.0 - fx), std::min(fy, 1.0 - fy));
}

// KHR_texture_transform: uv' = T * R * S * uv, with the glTF rotation matrix
// [[c, -s], [s, c]].
inline void transformUv(const TextureTransform & transform, double uv[2])
{
    const double sx = uv[0] * static_cast<double>(transform.scale[0]);
    const double sy = uv[1] * static_cast<double>(transform.scale[1]);
    const double c = std::cos(static_cast<double>(transform.rotation));
    const double s = std::sin(static_cast<double>(transform.rotation));
    uv[0] = static_cast<double>(transform.offset[0]) + (c * sx - s * sy);
    uv[1] = static_cast<double>(transform.offset[1]) + (s * sx + c * sy);
}

// Display color and alpha of one sample. The color is the linear factor times the
// texel, plus emissive, saturated and encoded with the IEC function, then rounded
// through half precision.
inline void shadeSample(const ScreenTriangle & tri, double u, double v, float rgbOut[3], double & alphaOut,
                        double & marginOut)
{
    const Material & m = *tri.material;
    double alpha = static_cast<double>(m.baseColorFactor.a);
    double linear[3] = {static_cast<double>(m.baseColorFactor.r), static_cast<double>(m.baseColorFactor.g),
                        static_cast<double>(m.baseColorFactor.b)};
    marginOut = std::numeric_limits<double>::infinity();
    if (tri.texture != nullptr)
    {
        double uv[2] = {u, v};
        if (m.baseColorTransform.enabled != 0)
        {
            transformUv(m.baseColorTransform, uv);
        }
        marginOut = nearestTexelMargin(*tri.texture, tri.sampler, uv[0], uv[1]);
        const Texel t = sampleTexture(*tri.texture, tri.sampler, uv[0], uv[1]);
        alpha *= t.a;
        linear[0] *= t.r;
        linear[1] *= t.g;
        linear[2] *= t.b;
    }
    for (int c = 0; c < 3; ++c)
    {
        const double lin = linear[c] + static_cast<double>(m.emissiveFactor[c]);
        rgbOut[c] = roundToHalf(linearToSrgb(std::clamp(lin, 0.0, 1.0)));
    }
    alphaOut = alpha;
}

// Barycentric weights of a point with respect to A, B and C (image coordinates).
inline void barycentrics(const ScreenTriangle & tri, double px, double py, double w[3])
{
    const ScreenVertex & a = tri.vertex[0];
    const ScreenVertex & b = tri.vertex[1];
    const ScreenVertex & c = tri.vertex[2];
    const double inv = 1.0 / tri.area2;
    w[0] = ((c.u - b.u) * (py - b.v) - (c.v - b.v) * (px - b.u)) * inv;
    w[1] = ((a.u - c.u) * (py - c.v) - (a.v - c.v) * (px - c.u)) * inv;
    w[2] = ((b.u - a.u) * (py - a.v) - (b.v - a.v) * (px - a.u)) * inv;
}

// Distance from a point to the segment ab.
inline double segmentDistance(double px, double py, const ScreenVertex & a, const ScreenVertex & b)
{
    const double ex = b.u - a.u;
    const double ey = b.v - a.v;
    const double len2 = ex * ex + ey * ey;
    const double t = std::clamp(((px - a.u) * ex + (py - a.v) * ey) / len2, 0.0, 1.0);
    const double dx = px - (a.u + t * ex);
    const double dy = py - (a.v + t * ey);
    return std::sqrt(dx * dx + dy * dy);
}

// Inclusive pixel index range covering [lo, hi] in image coordinates, clamped to
// [0, n - 1]. Returns false when the range is empty.
inline bool pixelRange(double lo, double hi, uint32_t n, uint32_t & first, uint32_t & last)
{
    const double a = std::max(std::floor(lo), 0.0);
    const double b = std::min(std::ceil(hi), static_cast<double>(n) - 1.0);
    if (!(a <= b))
    {
        return false;
    }
    first = static_cast<uint32_t>(a);
    last = static_cast<uint32_t>(b);
    return true;
}

// Pixel range that can hold a sample within tieBand of this triangle's edges or
// covered by it, with one pixel of margin for sample offsets.
inline bool trianglePixelRange(const ScreenTriangle & tri, const Buffers & buf, uint32_t & x0, uint32_t & x1,
                               uint32_t & y0, uint32_t & y1)
{
    double minU = tri.vertex[0].u, maxU = minU;
    double minV = tri.vertex[0].v, maxV = minV;
    for (int k = 1; k < 3; ++k)
    {
        minU = std::min(minU, tri.vertex[k].u);
        maxU = std::max(maxU, tri.vertex[k].u);
        minV = std::min(minV, tri.vertex[k].v);
        maxV = std::max(maxV, tri.vertex[k].v);
    }
    const double margin = 1.0 + buf.tieBand;
    return pixelRange(minU - margin, maxU + margin, buf.width, x0, x1)
           && pixelRange(minV - margin, maxV + margin, buf.height, y0, y1);
}

inline void markEdgeAmbiguity(const ScreenTriangle & tri, Buffers & buf)
{
    uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    if (!trianglePixelRange(tri, buf, x0, x1, y0, y1))
    {
        return;
    }
    for (uint32_t j = y0; j <= y1; ++j)
    {
        for (uint32_t i = x0; i <= x1; ++i)
        {
            const size_t pixel = static_cast<size_t>(j) * buf.width + i;
            for (uint32_t k = 0; k < buf.samples && buf.ambiguous[pixel] == 0; ++k)
            {
                const SampleLocation off = sampleOffset(sampleLocationsFor(buf.samples)[k]);
                const double px = static_cast<double>(i) + off.x;
                const double py = static_cast<double>(j) + off.y;
                for (int e = 0; e < 3; ++e)
                {
                    if (segmentDistance(px, py, tri.vertex[e], tri.vertex[(e + 1) % 3]) <= buf.tieBand)
                    {
                        buf.ambiguous[pixel] = 1;
                        break;
                    }
                }
            }
        }
    }
}

inline void rasterizeTriangle(const ScreenTriangle & tri, Buffers & buf)
{
    if (!tri.shade)
    {
        return;
    }
    uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    if (!trianglePixelRange(tri, buf, x0, x1, y0, y1))
    {
        return;
    }
    const ScreenVertex & a = tri.vertex[0];
    const ScreenVertex & b = tri.vertex[1];
    const ScreenVertex & c = tri.vertex[2];
    for (uint32_t j = y0; j <= y1; ++j)
    {
        for (uint32_t i = x0; i <= x1; ++i)
        {
            const size_t pixel = static_cast<size_t>(j) * buf.width + i;
            for (uint32_t k = 0; k < buf.samples; ++k)
            {
                const SampleLocation off = sampleOffset(sampleLocationsFor(buf.samples)[k]);
                const double px = static_cast<double>(i) + off.x;
                const double py = static_cast<double>(j) + off.y;
                double w[3];
                barycentrics(tri, px, py, w);
                if (w[0] < 0.0 || w[1] < 0.0 || w[2] < 0.0)
                {
                    continue;
                }

                // 1/d is affine in screen space, so the screen barycentrics interpolate it.
                const double invDepth = w[0] * a.invDepth + w[1] * b.invDepth + w[2] * c.invDepth;
                const double z = buf.nearDepth * invDepth;
                const double u = (w[0] * a.uvOverDepth[0] + w[1] * b.uvOverDepth[0] + w[2] * c.uvOverDepth[0]) / invDepth;
                const double v = (w[0] * a.uvOverDepth[1] + w[1] * b.uvOverDepth[1] + w[2] * c.uvOverDepth[1]) / invDepth;

                float rgb[3];
                double alpha = 1.0;
                double margin = 0.0;
                shadeSample(tri, u, v, rgb, alpha, margin);
                if (tri.material->alphaMode == AlphaMode::Mask && alpha < static_cast<double>(tri.material->alphaCutoff))
                {
                    continue; // discarded before the depth write, so the sample stays uncovered by this triangle
                }

                const size_t s = pixel * buf.samples + k;
                if (buf.covered[s] != 0 && std::fabs(z - buf.zBest[s]) <= kDepthTieRelative * buf.zBest[s])
                {
                    buf.ambiguous[pixel] = 1;
                }
                if (buf.covered[s] == 0 || z > buf.zBest[s])
                {
                    buf.covered[s] = 1;
                    buf.zBest[s] = z;
                    buf.rgb[s * 3 + 0] = rgb[0];
                    buf.rgb[s * 3 + 1] = rgb[1];
                    buf.rgb[s * 3 + 2] = rgb[2];
                    buf.margin[s] = margin;
                }
            }
        }
    }
}

// Sutherland-Hodgman clip of a camera-space polygon against d >= nearDepth, where
// d = -z. A triangle yields at most four vertices.
inline int clipNearPlane(const CamVertex * in, int count, double nearDepth, CamVertex * out)
{
    int n = 0;
    for (int i = 0; i < count; ++i)
    {
        const CamVertex & a = in[i];
        const CamVertex & b = in[(i + 1) % count];
        const double fa = -a.z - nearDepth;
        const double fb = -b.z - nearDepth;
        if (fa >= 0.0)
        {
            out[n++] = a;
        }
        if ((fa >= 0.0) != (fb >= 0.0))
        {
            // Attributes are affine in camera space, so a linear blend is exact.
            const double t = fa / (fa - fb);
            CamVertex p{};
            p.x = a.x + t * (b.x - a.x);
            p.y = a.y + t * (b.y - a.y);
            p.z = a.z + t * (b.z - a.z);
            p.uv[0] = a.uv[0] + t * (b.uv[0] - a.uv[0]);
            p.uv[1] = a.uv[1] + t * (b.uv[1] - a.uv[1]);
            out[n++] = p;
        }
    }
    return n;
}

inline ScreenVertex projectVertex(const CamVertex & c, double fx, double fy, double cx, double cy)
{
    const double invD = 1.0 / -c.z;
    ScreenVertex s{};
    s.u = fx * c.x * invD + cx;
    s.v = cy - fy * c.y * invD;
    s.invDepth = invD;
    s.uvOverDepth[0] = c.uv[0] * invD;
    s.uvOverDepth[1] = c.uv[1] * invD;
    return s;
}

// Rounds one projected coordinate to the fixed-point grid, in the Vulkan frame where
// pixel centers sit at +0.5. scale is 2^subPixelBits, so both scalings are exact.
inline double snapToGrid(double value, double scale)
{
    return std::nearbyint((value + 0.5) * scale) / scale - 0.5;
}

} // namespace detail

// Rasterizes every visible, non-Blend triangle of the scene into the layer. Projected
// coordinates are snapped to 2^-subPixelBits px (see the header). Throws
// std::invalid_argument for an unsupported msaaSamples, a non-positive camera or
// near depth, a subPixelBits outside 1..16, a NaN tieBand, or a texture whose size does
// not match. A negative tieBand selects 2^-subPixelBits px.
inline CpuMeshLayer rasterizeMeshes(const MeshScene & scene, const CpuMeshCamera & camera, uint32_t msaaSamples,
                                    double nearDepth, uint32_t subPixelBits = 8, double tieBand = -1.0)
{
    if (msaaSamples != 1 && msaaSamples != 2 && msaaSamples != 4 && msaaSamples != 8)
    {
        throw std::invalid_argument("cpu_mesh_raster: msaaSamples must be 1, 2, 4 or 8");
    }
    if (camera.width == 0 || camera.height == 0 || !(camera.fx > 0.0f) || !(camera.fy > 0.0f))
    {
        throw std::invalid_argument("cpu_mesh_raster: camera needs a non-empty image and fx, fy > 0");
    }
    if (!(nearDepth > 0.0) || !std::isfinite(nearDepth))
    {
        throw std::invalid_argument("cpu_mesh_raster: nearDepth must be finite and > 0");
    }
    if (subPixelBits < 1 || subPixelBits > 16)
    {
        throw std::invalid_argument("cpu_mesh_raster: subPixelBits must be 1..16");
    }
    if (std::isnan(tieBand))
    {
        throw std::invalid_argument("cpu_mesh_raster: tieBand must not be NaN");
    }
    const double snapScale = std::ldexp(1.0, static_cast<int>(subPixelBits));
    if (tieBand < 0.0)
    {
        tieBand = 1.0 / snapScale;
    }
    for (const MeshTexture & tex : scene.textures)
    {
        const bool sizeOk = tex.width > 0 && tex.height > 0
                            && tex.rgba8.size() == static_cast<size_t>(tex.width) * tex.height * 4;
        if (!sizeOk)
        {
            throw std::invalid_argument("cpu_mesh_raster: texture size does not match rgba8");
        }
    }

    const size_t pixelCount = static_cast<size_t>(camera.width) * camera.height;
    const size_t sampleCount = pixelCount * msaaSamples;
    detail::Buffers buf;
    buf.width = camera.width;
    buf.height = camera.height;
    buf.samples = msaaSamples;
    buf.nearDepth = nearDepth;
    buf.tieBand = tieBand;
    buf.zBest.assign(sampleCount, 0.0);
    buf.rgb.assign(sampleCount * 3, 0.0f);
    buf.margin.assign(sampleCount, std::numeric_limits<double>::infinity());
    buf.covered.assign(sampleCount, 0);
    buf.ambiguous.assign(pixelCount, 0);

    const double fx = static_cast<double>(camera.fx);
    const double fy = static_cast<double>(camera.fy);
    const double cx = static_cast<double>(camera.cx);
    const double cy = static_cast<double>(camera.cy);
    const glm::dmat4 worldToCamera(camera.worldToCamera);
    // A reflecting camera transform inverts the image-space winding, as a reflecting
    // instance does.
    const bool cameraReflects = glm::determinant(glm::dmat3(worldToCamera)) < 0.0;

    for (const MeshInstance & instance : scene.instances)
    {
        if ((instance.flags & kMeshInstanceVisible) == 0)
        {
            continue;
        }
        const Mesh & mesh = scene.meshes.at(instance.mesh);
        const glm::dmat4 cameraFromObject = worldToCamera * glm::dmat4(instance.objectToWorld);
        const bool flipped = ((instance.flags & kMeshInstanceFlipWinding) != 0) != cameraReflects;

        for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
        {
            const MeshPrimitive & primitive = scene.primitives.at(mesh.firstPrimitive + p);
            const Material & material = scene.materials.at(primitive.material);
            if (material.alphaMode == AlphaMode::Blend)
            {
                continue;
            }

            detail::ScreenTriangle tri{};
            tri.material = &material;
            tri.texture = nullptr;
            if (material.baseColorTexture.texture >= 0 && material.baseColorTexture.texCoord == 0)
            {
                tri.texture = &scene.textures.at(static_cast<size_t>(material.baseColorTexture.texture));
            }
            tri.sampler = MeshSampler{};
            if (tri.texture != nullptr && tri.texture->sampler != 0xFFFFFFFFu)
            {
                tri.sampler = scene.samplers.at(tri.texture->sampler);
            }

            for (uint32_t t = 0; t + 2 < primitive.indexCount; t += 3)
            {
                detail::CamVertex corners[3];
                for (uint32_t k = 0; k < 3; ++k)
                {
                    const uint32_t index = scene.indices.at(primitive.firstIndex + t + k);
                    const MeshVertex & vertex = scene.vertices.at(static_cast<size_t>(primitive.baseVertex) + index);
                    const glm::dvec4 c = cameraFromObject
                                         * glm::dvec4(static_cast<double>(vertex.position[0]),
                                                      static_cast<double>(vertex.position[1]),
                                                      static_cast<double>(vertex.position[2]), 1.0);
                    corners[k].x = c.x;
                    corners[k].y = c.y;
                    corners[k].z = c.z;
                    corners[k].uv[0] = static_cast<double>(vertex.uv0[0]);
                    corners[k].uv[1] = static_cast<double>(vertex.uv0[1]);
                }

                detail::CamVertex polygon[4];
                const int count = detail::clipNearPlane(corners, 3, nearDepth, polygon);
                for (int k = 1; k + 1 < count; ++k)
                {
                    const detail::CamVertex fan[3] = {polygon[0], polygon[k], polygon[k + 1]};
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q] = detail::projectVertex(fan[q], fx, fy, cx, cy);
                    }
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q].u = detail::snapToGrid(tri.vertex[q].u, snapScale);
                        tri.vertex[q].v = detail::snapToGrid(tri.vertex[q].v, snapScale);
                    }
                    tri.area2 = (tri.vertex[1].u - tri.vertex[0].u) * (tri.vertex[2].v - tri.vertex[0].v)
                                - (tri.vertex[1].v - tri.vertex[0].v) * (tri.vertex[2].u - tri.vertex[0].u);
                    if (tri.area2 == 0.0 || !std::isfinite(tri.area2))
                    {
                        continue;
                    }
                    const bool frontFacing = (tri.area2 < 0.0) != flipped;
                    tri.shade = frontFacing || material.doubleSided != 0;
                    detail::markEdgeAmbiguity(tri, buf);
                    detail::rasterizeTriangle(tri, buf);
                }
            }
        }
    }

    CpuMeshLayer layer;
    layer.depth.assign(pixelCount, std::numeric_limits<double>::infinity());
    layer.coverage.assign(pixelCount, 0.0);
    layer.color.assign(pixelCount * 4, 0.0f);
    layer.ambiguous = buf.ambiguous;
    layer.texelMargin.assign(pixelCount, std::numeric_limits<double>::infinity());
    const float sampleDivisor = static_cast<float>(msaaSamples);
    for (size_t pixel = 0; pixel < pixelCount; ++pixel)
    {
        uint32_t count = 0;
        double zMax = 0.0;
        double marginMin = std::numeric_limits<double>::infinity();
        float sum[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < msaaSamples; ++k)
        {
            const size_t s = pixel * msaaSamples + k;
            if (buf.covered[s] == 0)
            {
                continue;
            }
            ++count;
            zMax = std::max(zMax, buf.zBest[s]);
            marginMin = std::min(marginMin, buf.margin[s]);
            sum[0] += buf.rgb[s * 3 + 0];
            sum[1] += buf.rgb[s * 3 + 1];
            sum[2] += buf.rgb[s * 3 + 2];
        }
        if (count == 0)
        {
            continue;
        }
        layer.texelMargin[pixel] = marginMin;
        const double coverage = static_cast<double>(count) / static_cast<double>(msaaSamples);
        layer.depth[pixel] = nearDepth / zMax;
        layer.coverage[pixel] = coverage;
        layer.color[pixel * 4 + 0] = sum[0] / sampleDivisor;
        layer.color[pixel * 4 + 1] = sum[1] / sampleDivisor;
        layer.color[pixel * 4 + 2] = sum[2] / sampleDivisor;
        layer.color[pixel * 4 + 3] = static_cast<float>(coverage);
    }
    return layer;
}

// One transparent fragment: a BLEND triangle's contribution at one pixel (plan 3.2). The
// fields are the unlit record's, plus the coverage the compositor scales alpha by (plan 5).
// Padding-free: every field is 4 B.
struct CpuFragment
{
    uint32_t x = 0;
    uint32_t y = 0;
    float depth = 0.0f;                  // linear view depth d = -z at the pixel center, rounded to fp32
    float color[3] = {0.0f, 0.0f, 0.0f}; // display color, each channel rounded through binary16
    float alpha = 0.0f;                  // baseColorFactor.a * tex.a, rounded through binary16
    float coverageFraction = 0.0f;       // covered samples of this triangle / msaaSamples (exact for N <= 8)
    uint32_t ambiguous = 0;              // 1 where 0 < cov < 1 and the depth ties dO (see rasterizeTransparentFragments)
};
static_assert(sizeof(CpuFragment) == 36, "CpuFragment must stay padding-free");

namespace detail
{

// Relative distance between a fragment depth and the opaque dO below which a partly covered
// pixel is ambiguous. The GPU stores fp32, so an exact tie cannot be decided on either side.
constexpr double kFragmentTieRelative = 1e-5;

// Same alpha skip as the splats (plan 3.1.3).
constexpr double kFragmentAlphaSkip = 1.0 / 255.0;

// Emits the fragment of one BLEND triangle at each pixel it covers, when the depth test passes.
// The color and alpha are shaded at the first covered sample, as is the depth.
inline void emitTriangleFragments(const ScreenTriangle & tri, const CpuMeshLayer & opaque, uint32_t width,
                                  uint32_t height, uint32_t samples, std::vector<CpuFragment> & out)
{
    double minU = tri.vertex[0].u, maxU = minU;
    double minV = tri.vertex[0].v, maxV = minV;
    for (int k = 1; k < 3; ++k)
    {
        minU = std::min(minU, tri.vertex[k].u);
        maxU = std::max(maxU, tri.vertex[k].u);
        minV = std::min(minV, tri.vertex[k].v);
        maxV = std::max(maxV, tri.vertex[k].v);
    }
    uint32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    if (!pixelRange(minU - 1.0, maxU + 1.0, width, x0, x1) || !pixelRange(minV - 1.0, maxV + 1.0, height, y0, y1))
    {
        return;
    }
    const ScreenVertex & a = tri.vertex[0];
    const ScreenVertex & b = tri.vertex[1];
    const ScreenVertex & c = tri.vertex[2];
    const SampleLocation * locations = sampleLocationsFor(samples);
    for (uint32_t j = y0; j <= y1; ++j)
    {
        for (uint32_t i = x0; i <= x1; ++i)
        {
            uint32_t count = 0;
            for (uint32_t k = 0; k < samples; ++k)
            {
                const SampleLocation off = sampleOffset(locations[k]);
                double w[3];
                barycentrics(tri, static_cast<double>(i) + off.x, static_cast<double>(j) + off.y, w);
                if (w[0] < 0.0 || w[1] < 0.0 || w[2] < 0.0)
                {
                    continue;
                }
                ++count;
            }
            if (count == 0)
            {
                continue;
            }

            // The fragment shader runs once per pixel (plan 5), so the fragment's depth and color
            // are interpolated at the pixel center, extrapolated when the center lies outside the
            // triangle. Evaluating them at the first covered sample instead would disagree with the
            // GPU record by up to a pixel's depth slope.
            double centre[3];
            barycentrics(tri, static_cast<double>(i), static_cast<double>(j), centre);
            const double centreInvDepth = centre[0] * a.invDepth + centre[1] * b.invDepth + centre[2] * c.invDepth;
            const double centreU =
                (centre[0] * a.uvOverDepth[0] + centre[1] * b.uvOverDepth[0] + centre[2] * c.uvOverDepth[0])
                / centreInvDepth;
            const double centreV =
                (centre[0] * a.uvOverDepth[1] + centre[1] * b.uvOverDepth[1] + centre[2] * c.uvOverDepth[1])
                / centreInvDepth;

            const size_t pixel = static_cast<size_t>(j) * width + i;
            const float depth = static_cast<float>(1.0 / centreInvDepth);
            const double cov = opaque.coverage[pixel];
            const double dO = opaque.depth[pixel];
            // The opaque layer keeps one depth per pixel. A sample the opaque pass left uncovered
            // holds the cleared far depth, so it always passes; cov < 1 says such a sample exists.
            if (!(cov < 1.0 || static_cast<double>(depth) < dO))
            {
                continue;
            }

            float rgb[3] = {0.0f, 0.0f, 0.0f};
            double alpha = 0.0;
            double margin = 0.0;
            shadeSample(tri, centreU, centreV, rgb, alpha, margin);
            const float alphaHalf = roundToHalf(alpha);
            if (static_cast<double>(alphaHalf) < kFragmentAlphaSkip)
            {
                continue;
            }

            const bool ambiguous = cov > 0.0 && cov < 1.0 && std::isfinite(dO)
                                   && std::fabs(static_cast<double>(depth) - dO) <= kFragmentTieRelative * dO;
            CpuFragment f;
            f.x = i;
            f.y = j;
            f.depth = depth;
            f.color[0] = rgb[0];
            f.color[1] = rgb[1];
            f.color[2] = rgb[2];
            f.alpha = alphaHalf;
            f.coverageFraction = static_cast<float>(count) / static_cast<float>(samples);
            f.ambiguous = ambiguous ? 1u : 0u;
            out.push_back(f);
        }
    }
}

} // namespace detail

// Rasterizes the Blend primitives of the visible instances into one transparent fragment per
// pixel per triangle (plan 3.2). Projection, near clip, snapping, culling and winding are the
// opaque rasterizer's, so a fragment exists exactly where the opaque pass would cover a sample.
// MASK and opaque primitives produce nothing here.
//
// Depth test. The GPU tests each sample against its own opaque depth. The layer holds one depth
// per pixel, so the test is per pixel: the fragment depth is the depth at the pixel center (the
// fragment shader's interpolant, plan 5), and it passes when it is nearer than dO, or when cov < 1
// (see detail::emitTriangleFragments). This is an approximation at partly covered pixels only.
// Those pixels are marked ambiguous when 0 < cov < 1 and the depth is within 1e-5 relative of dO;
// tests skip them. A fragment behind a fully covered pixel (cov == 1, depth >= dO) is excluded.
//
// Throws std::invalid_argument for an unsupported msaaSamples, a non-positive camera or near depth,
// a subPixelBits outside 1..16, a texture whose size does not match, or an opaque layer that does
// not match the camera.
inline std::vector<CpuFragment> rasterizeTransparentFragments(const MeshScene & scene,
                                                              const CpuMeshCamera & camera,
                                                              const CpuMeshLayer & opaque,
                                                              uint32_t msaaSamples, double nearDepth,
                                                              uint32_t subPixelBits = 8)
{
    if (msaaSamples != 1 && msaaSamples != 2 && msaaSamples != 4 && msaaSamples != 8)
    {
        throw std::invalid_argument("cpu_mesh_raster: msaaSamples must be 1, 2, 4 or 8");
    }
    if (camera.width == 0 || camera.height == 0 || !(camera.fx > 0.0f) || !(camera.fy > 0.0f))
    {
        throw std::invalid_argument("cpu_mesh_raster: camera needs a non-empty image and fx, fy > 0");
    }
    if (!(nearDepth > 0.0) || !std::isfinite(nearDepth))
    {
        throw std::invalid_argument("cpu_mesh_raster: nearDepth must be finite and > 0");
    }
    if (subPixelBits < 1 || subPixelBits > 16)
    {
        throw std::invalid_argument("cpu_mesh_raster: subPixelBits must be 1..16");
    }
    for (const MeshTexture & tex : scene.textures)
    {
        const bool sizeOk = tex.width > 0 && tex.height > 0
                            && tex.rgba8.size() == static_cast<size_t>(tex.width) * tex.height * 4;
        if (!sizeOk)
        {
            throw std::invalid_argument("cpu_mesh_raster: texture size does not match rgba8");
        }
    }
    const size_t pixelCount = static_cast<size_t>(camera.width) * camera.height;
    if (opaque.depth.size() != pixelCount || opaque.coverage.size() != pixelCount)
    {
        throw std::invalid_argument("cpu_mesh_raster: opaque layer does not match the camera");
    }

    const double snapScale = std::ldexp(1.0, static_cast<int>(subPixelBits));
    const double fx = static_cast<double>(camera.fx);
    const double fy = static_cast<double>(camera.fy);
    const double cx = static_cast<double>(camera.cx);
    const double cy = static_cast<double>(camera.cy);
    const glm::dmat4 worldToCamera(camera.worldToCamera);
    const bool cameraReflects = glm::determinant(glm::dmat3(worldToCamera)) < 0.0;

    std::vector<CpuFragment> out;
    for (const MeshInstance & instance : scene.instances)
    {
        if ((instance.flags & kMeshInstanceVisible) == 0)
        {
            continue;
        }
        const Mesh & mesh = scene.meshes.at(instance.mesh);
        const glm::dmat4 cameraFromObject = worldToCamera * glm::dmat4(instance.objectToWorld);
        const bool flipped = ((instance.flags & kMeshInstanceFlipWinding) != 0) != cameraReflects;

        for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
        {
            const MeshPrimitive & primitive = scene.primitives.at(mesh.firstPrimitive + p);
            const Material & material = scene.materials.at(primitive.material);
            if (material.alphaMode != AlphaMode::Blend)
            {
                continue;
            }

            detail::ScreenTriangle tri{};
            tri.material = &material;
            tri.texture = nullptr;
            if (material.baseColorTexture.texture >= 0 && material.baseColorTexture.texCoord == 0)
            {
                tri.texture = &scene.textures.at(static_cast<size_t>(material.baseColorTexture.texture));
            }
            tri.sampler = MeshSampler{};
            if (tri.texture != nullptr && tri.texture->sampler != 0xFFFFFFFFu)
            {
                tri.sampler = scene.samplers.at(tri.texture->sampler);
            }

            for (uint32_t t = 0; t + 2 < primitive.indexCount; t += 3)
            {
                detail::CamVertex corners[3];
                for (uint32_t k = 0; k < 3; ++k)
                {
                    const uint32_t index = scene.indices.at(primitive.firstIndex + t + k);
                    const MeshVertex & vertex = scene.vertices.at(static_cast<size_t>(primitive.baseVertex) + index);
                    const glm::dvec4 c = cameraFromObject
                                         * glm::dvec4(static_cast<double>(vertex.position[0]),
                                                      static_cast<double>(vertex.position[1]),
                                                      static_cast<double>(vertex.position[2]), 1.0);
                    corners[k].x = c.x;
                    corners[k].y = c.y;
                    corners[k].z = c.z;
                    corners[k].uv[0] = static_cast<double>(vertex.uv0[0]);
                    corners[k].uv[1] = static_cast<double>(vertex.uv0[1]);
                }

                detail::CamVertex polygon[4];
                const int count = detail::clipNearPlane(corners, 3, nearDepth, polygon);
                for (int k = 1; k + 1 < count; ++k)
                {
                    const detail::CamVertex fan[3] = {polygon[0], polygon[k], polygon[k + 1]};
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q] = detail::projectVertex(fan[q], fx, fy, cx, cy);
                    }
                    for (int q = 0; q < 3; ++q)
                    {
                        tri.vertex[q].u = detail::snapToGrid(tri.vertex[q].u, snapScale);
                        tri.vertex[q].v = detail::snapToGrid(tri.vertex[q].v, snapScale);
                    }
                    tri.area2 = (tri.vertex[1].u - tri.vertex[0].u) * (tri.vertex[2].v - tri.vertex[0].v)
                                - (tri.vertex[1].v - tri.vertex[0].v) * (tri.vertex[2].u - tri.vertex[0].u);
                    if (tri.area2 == 0.0 || !std::isfinite(tri.area2))
                    {
                        continue;
                    }
                    const bool frontFacing = (tri.area2 < 0.0) != flipped;
                    tri.shade = frontFacing || material.doubleSided != 0;
                    if (tri.shade)
                    {
                        detail::emitTriangleFragments(tri, opaque, camera.width, camera.height, msaaSamples, out);
                    }
                }
            }
        }
    }
    return out;
}

} // namespace sabercat::cpu
