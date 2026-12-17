// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/gltf_reader.h"

#include <glm/glm.hpp>
#include <load-spz.h>
#include <splat-types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <system_error>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "asset_path.h"
#include "gltf_common.h"
#include "image_decoder.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/logger.h"
#include "sabercat/parallel_for.h"
#include "sabercat/render_config.h"
#include "sabercat/vk_check.h"
#include "sh_rotation.h"

// glTF buffers are little-endian by definition (checked in gltf_common.cpp).

namespace sabercat
{

namespace
{

using namespace gltf;
namespace fs = std::filesystem;

// --- KHR_gaussian_splatting (ratified) ---
constexpr const char * kExtensionName = "KHR_gaussian_splatting";
constexpr const char * kAttributePrefix = "KHR_gaussian_splatting:";
constexpr const char * kShAttributePrefix = "KHR_gaussian_splatting:SH_DEGREE_";

// --- KHR_gaussian_splatting_compression_spz_2 ---
// Nested in the KHR_gaussian_splatting object's own `extensions`, not on the
// primitive: { "bufferView": n } whose bytes are one gzipped SPZ (NGSP)
// stream. It replaces every splat attribute; their accessors are then
// placeholders (typically no bufferView) whose count must match the stream.
constexpr const char * kSpzExtensionName = "KHR_gaussian_splatting_compression_spz_2";

// The extension's conformance section: pack/unpack with Left-Up-Front, the
// frame spz calls "GLB". It is spz's RUB (what SpzReader asks for) with x and
// z negated -- spz's notion, not a property of the glTF axes -- so the same
// stream reads 180 degrees about Y apart as a .spz file and inside a glTF.
constexpr spz::CoordinateSystem kSpzGltfCoordinateSystem = spz::CoordinateSystem::LUF;

// Extensions this reader can honor when a file lists them in
// extensionsRequired. KHR_mesh_quantization only widens POSITION's allowed
// component types, which the generic accessor decode already handles.
constexpr std::array<std::string_view, 3> kSplatRequiredExtensions = {
    "KHR_gaussian_splatting", "KHR_mesh_quantization", kSpzExtensionName};


constexpr int kMaxShDegree = 3; // the canonical layout holds 16 coefficients

// A float quaternion is passed through bit-exact when it is already unit
// length to within float rounding (the spec says it is), and renormalized
// otherwise. Normalized-integer quaternions are always renormalized: the
// quantization alone moves them off the unit sphere.
constexpr float kUnitQuaternionTolerance = 1e-6f;
constexpr float kMinQuaternionLengthSquared = 1e-12f;

// The spec's decomposability rule: the column-normalized upper 3x3 must have a
// determinant "close to positive one". With unit columns |det| <= 1, with
// equality only for an orthonormal basis (Hadamard), so this one number
// rejects both shear and mirroring.
constexpr double kDecomposableDeterminantTolerance = 1e-3;
// Column lengths this close count as a uniform scale, which keeps the exact
// quaternion-composition path instead of re-diagonalizing each covariance.
constexpr double kUniformScaleTolerance = 1e-6;

// The SH band rotation and the rotation math it shares with the transform
// decomposition live in sh_rotation.h (layer_transform.cpp uses them too).
using sh_rotation::BandMatrix;
using sh_rotation::Mat3;
using sh_rotation::determinant;
using sh_rotation::matrixToQuaternion;
using sh_rotation::quaternionToMatrix;
using sh_rotation::shBandRotation;

// The spec's per-attribute component-type tables.
const std::vector<AllowedFormat> kPositionFormats = {
    // Base glTF: float. KHR_mesh_quantization adds the integer types.
    {kComponentFloat, false},
    {kComponentByte, false},
    {kComponentByte, true},
    {kComponentUnsignedByte, false},
    {kComponentUnsignedByte, true},
    {kComponentShort, false},
    {kComponentShort, true},
    {kComponentUnsignedShort, false},
    {kComponentUnsignedShort, true}};
const std::vector<AllowedFormat> kRotationFormats = {
    {kComponentFloat, false}, {kComponentByte, true}, {kComponentShort, true}};
const std::vector<AllowedFormat> kScaleFormats = {{kComponentFloat, false},
                                                  {kComponentUnsignedByte, false},
                                                  {kComponentUnsignedByte, true},
                                                  {kComponentUnsignedShort, false},
                                                  {kComponentUnsignedShort, true}};
const std::vector<AllowedFormat> kOpacityFormats = {
    {kComponentFloat, false}, {kComponentUnsignedByte, true}, {kComponentUnsignedShort, true}};
const std::vector<AllowedFormat> kShFormats = {{kComponentFloat, false}};


// The splat reader names KHR_gaussian_splatting in accessor errors.
AccessorInfo inspectSplatAccessor(const Document & doc, int64_t index, const char * expectedType,
                                  const std::vector<AllowedFormat> & allowed,
                                  const std::string & semantic)
{
    return inspectAccessor(doc, index, expectedType, allowed, semantic, kExtensionName);
}

// ---------------------------------------------------------------------------
// Rotation / transform math (double; row-major Mat3)
// ---------------------------------------------------------------------------

// Symmetric 3x3 eigendecomposition by cyclic Jacobi: a = v diag(w) v^T, with
// the eigenvectors as the COLUMNS of v. Only used for non-uniformly scaled
// node transforms, where M R S no longer factors as rotation * diagonal.
void symmetricEigen(Mat3 a, Mat3 & v, std::array<double, 3> & w)
{
    v = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    constexpr int kMaxSweeps = 50;
    constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep)
    {
        const double offDiagonal = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        const double diagonal = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if (offDiagonal <= 1e-30 * diagonal || offDiagonal == 0.0)
        {
            break;
        }
        for (const auto & pair : kPairs)
        {
            const int p = pair[0];
            const int q = pair[1];
            const double apq = a[p][q];
            if (apq == 0.0)
            {
                continue;
            }
            // A' = J^T A J with J the (p,q) plane rotation that zeroes a[p][q].
            const double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            const double t =
                (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
            const double c = 1.0 / std::sqrt(t * t + 1.0);
            const double s = t * c;
            for (int k = 0; k < 3; ++k)
            {
                const double akp = a[k][p];
                const double akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; ++k)
            {
                const double apk = a[p][k];
                const double aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; ++k)
            {
                const double vkp = v[k][p];
                const double vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    w = {a[0][0], a[1][1], a[2][2]};
}

// A node's global transform, decomposed once per instance.
struct InstanceTransform
{
    std::array<BandMatrix, 3> shBands{}; // bands 1..3
    glm::dmat4 matrix{1.0};
    Mat3 linear{};   // upper 3x3 of `matrix`
    Mat3 rotation{}; // its rotation factor, exactly orthonormal
    std::array<double, 4> rotationQuaternion{0.0, 0.0, 0.0, 1.0}; // xyzw
    double uniformScale = 1.0;
    bool identity = true;
    bool uniform = true;
};

InstanceTransform decomposeTransform(const glm::dmat4 & matrix, int64_t nodeIndex,
                                     const std::string & path)
{
    InstanceTransform transform;
    transform.matrix = matrix;
    transform.identity = (matrix == glm::dmat4(1.0));
    if (transform.identity)
    {
        return transform;
    }

    const std::string where = "node " + std::to_string(nodeIndex);
    // glm is column-major: matrix[col][row].
    std::array<double, 3> lengths{};
    for (int c = 0; c < 3; ++c)
    {
        for (int r = 0; r < 3; ++r)
        {
            transform.linear[r][c] = matrix[c][r];
        }
        lengths[c] = std::sqrt(matrix[c][0] * matrix[c][0] + matrix[c][1] * matrix[c][1]
                               + matrix[c][2] * matrix[c][2]);
        if (!std::isfinite(lengths[c]) || lengths[c] <= 0.0)
        {
            fail(path,
                 where
                     + "'s global transform has a zero or non-finite scale column -- "
                       "KHR_gaussian_splatting requires finite positive column lengths");
        }
    }
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            if (!std::isfinite(matrix[i][j]))
            {
                fail(path, where + "'s global transform is not finite");
            }
        }
    }

    Mat3 normalized{};
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
        {
            normalized[r][c] = transform.linear[r][c] / lengths[c];
        }
    }
    const double det = determinant(normalized);
    if (std::abs(det - 1.0) > kDecomposableDeterminantTolerance)
    {
        fail(path,
             where
                 + "'s global transform is not decomposable into translation, rotation and "
                   "positive scale (column-normalized determinant "
                 + std::to_string(det) + (det < 0.0 ? ": a mirroring/negative scale" : ": a shear")
                 + "), which KHR_gaussian_splatting leaves undefined");
    }

    // Round-trip through a unit quaternion so `rotation` is orthonormal to
    // double precision, whatever float noise the authored matrix carried.
    transform.rotationQuaternion = matrixToQuaternion(normalized);
    const auto & q = transform.rotationQuaternion;
    transform.rotation = quaternionToMatrix(q[0], q[1], q[2], q[3]);

    const double minLength = std::min({lengths[0], lengths[1], lengths[2]});
    const double maxLength = std::max({lengths[0], lengths[1], lengths[2]});
    transform.uniform = (maxLength - minLength) <= kUniformScaleTolerance * maxLength;
    transform.uniformScale = (lengths[0] + lengths[1] + lengths[2]) / 3.0;

    for (int band = 1; band <= kMaxShDegree; ++band)
    {
        transform.shBands[band - 1] = shBandRotation(band, transform.rotation);
    }
    return transform;
}
// ---------------------------------------------------------------------------
// Planning: which primitives, under which transforms, with what data
// ---------------------------------------------------------------------------

struct SplatPrimitive
{
    // One accessor per SH coefficient, band-ascending (index 0 = DC). Empty
    // for an SPZ-compressed primitive.
    std::vector<AccessorInfo> sh;
    // KHR_gaussian_splatting_compression_spz_2: the decoded stream, already
    // in the glTF frame. Non-null means the accessors below are unused.
    std::shared_ptr<const spz::GaussianCloud> spz;
    AccessorInfo position;
    AccessorInfo rotation;
    AccessorInfo scale;
    AccessorInfo opacity;
    size_t transformIndex = 0;
    size_t first = 0; // first Gaussian index in the output cloud
    int64_t count = 0;
    int meshIndex = 0;
    int primitiveIndex = 0;
    int shDegree = 0;
};

std::string shSemantic(int degree, int coefficient)
{
    return std::string(kShAttributePrefix) + std::to_string(degree) + "_COEF_"
           + std::to_string(coefficient);
}

int64_t attributeIndex(const Json & attributes, const std::string & semantic)
{
    return attributes.contains(semantic) ? attributes.at(semantic).get<int64_t>() : -1;
}

// KHR_gaussian_splatting_compression_spz_2: decodes the primitive's SPZ
// stream now (planning needs its point count) and checks the placeholder
// accessors against it. Their type/component checks are skipped: they
// describe data this reader never reads from them.
void planSpzPrimitive(const Document & doc, const Json & spzExtension, const Json & attributes,
                      const std::string & where, SplatPrimitive & out)
{
    const std::string spzWhere = where + " " + kSpzExtensionName;
    if (!spzExtension.is_object() || !spzExtension.contains("bufferView"))
    {
        fail(doc.path, spzWhere + " has no 'bufferView' (it must name the SPZ stream's view)");
    }
    const int64_t viewIndex = spzExtension.at("bufferView").get<int64_t>();
    const ViewBytes view = resolveView(doc, viewIndex, spzWhere);

    // Like SpzReader, but from memory: loadSpz reports failure as an empty
    // cloud rather than throwing.
    spz::UnpackOptions options;
    options.to = kSpzGltfCoordinateSystem;
    auto source = std::make_shared<spz::GaussianCloud>(
        spz::loadSpz(view.data, static_cast<size_t>(view.length), options));
    if (source->numPoints <= 0)
    {
        fail(doc.path,
             spzWhere + ": bufferView " + std::to_string(viewIndex) + " ("
                 + std::to_string(view.length)
                 + " bytes) did not decode to any Gaussians -- not a gzipped SPZ (NGSP) stream, "
                   "an unsupported SPZ version, corrupt/truncated, or empty");
    }
    const size_t count = static_cast<size_t>(source->numPoints);
    const int sourceDegree = source->shDegree;
    if (sourceDegree < 0)
    {
        fail(doc.path, spzWhere + ": SPZ stream has SH degree " + std::to_string(sourceDegree));
    }

    // Guard the decode pass's indexing, as SpzReader does.
    auto checkStream = [&](const char * name, size_t got, size_t expected)
    {
        if (got != expected)
        {
            fail(doc.path,
                 spzWhere + ": decoded " + name + " stream has " + std::to_string(got)
                     + " floats, expected " + std::to_string(expected) + " for "
                     + std::to_string(count) + " Gaussians");
        }
    };
    const size_t shPerChannel =
        static_cast<size_t>((sourceDegree + 1) * (sourceDegree + 1) - 1);
    checkStream("position", source->positions.size(), count * 3);
    checkStream("scale", source->scales.size(), count * 3);
    checkStream("rotation", source->rotations.size(), count * 4);
    checkStream("alpha", source->alphas.size(), count);
    checkStream("color", source->colors.size(), count * 3);
    checkStream("SH", source->sh.size(), count * shPerChannel * 3);

    // Same truncation as SpzReader: the bands are a band-ascending prefix.
    if (sourceDegree > kMaxShDegree)
    {
        Logger::warning("GltfReader: " + spzWhere + " carries SH degree "
                        + std::to_string(sourceDegree) + "; degree "
                        + std::to_string(kMaxShDegree) + " is kept, the top band(s) dropped");
    }

    // "The accessor count must match the number of points in the compressed
    // SPZ data."
    for (const auto & item : attributes.items())
    {
        const int64_t index = item.value().get<int64_t>();
        const Json & accessor =
            arrayElement(doc, "accessors", index, "attribute '" + item.key() + "'");
        const int64_t accessorCount = accessor.at("count").get<int64_t>();
        if (accessorCount != source->numPoints)
        {
            fail(doc.path,
                 where + ": attribute '" + item.key() + "' (accessor " + std::to_string(index)
                     + ") has count " + std::to_string(accessorCount) + " but the "
                     + kSpzExtensionName + " stream holds " + std::to_string(count)
                     + " Gaussians");
        }
    }

    out.count = source->numPoints;
    out.shDegree = std::min(sourceDegree, kMaxShDegree);
    out.spz = std::move(source);
}

// Validates one primitive against the spec and resolves its accessors.
// Returns false (with no error) if the primitive does not use the extension.
bool planPrimitive(const Document & doc, const Json & primitive, int meshIndex, int primitiveIndex,
                   SplatPrimitive & out)
{
    if (!primitive.contains("extensions") || !primitive.at("extensions").contains(kExtensionName))
    {
        return false;
    }
    const std::string where =
        "mesh " + std::to_string(meshIndex) + " primitive " + std::to_string(primitiveIndex);
    const Json & extension = primitive.at("extensions").at(kExtensionName);
    const bool compressed =
        extension.contains("extensions") && extension.at("extensions").contains(kSpzExtensionName);

    // --- Extension object ---
    // SPZ-compressed glTF in the wild (Cesium's 3D Tiles output) predates the
    // ratified base spec and omits kernel/colorSpace; for those, default to
    // what the draft implied rather than refuse the whole asset.
    auto requiredOrDraftDefault = [&](const char * name, const char * draftDefault)
    {
        if (extension.contains(name))
        {
            return extension.at(name).get<std::string>();
        }
        if (!compressed)
        {
            fail(doc.path,
                 where + ": KHR_gaussian_splatting is missing its required '" + name + "'");
        }
        Logger::warning("GltfReader: " + where + " (SPZ-compressed) has no '" + name
                        + "' (pre-ratification output); assuming \"" + draftDefault + "\"");
        return std::string(draftDefault);
    };
    const std::string kernel = requiredOrDraftDefault("kernel", "ellipse");
    if (kernel != "ellipse")
    {
        // A kernel extension may redefine what the attributes mean, so
        // rendering it as an ellipse would be a plausible-but-wrong image.
        fail(
            doc.path,
            where + ": unsupported kernel '" + kernel + "' (Sabercat implements only \"ellipse\")");
    }
    const std::string colorSpace = requiredOrDraftDefault("colorSpace", "srgb_rec709_display");
    if (colorSpace == "srgb_rec709_display")
    {
        // What 3DGS trains in (sRGB-encoded photos) and what every other
        // format Sabercat loads carries -- the same treatment as a .ply.
    }
    else if (colorSpace == "lin_rec709_display")
    {
        Logger::info("GltfReader: " + where
                     + " is lin_rec709_display -- SH passed through unconverted (a transfer "
                       "function cannot be applied to SH coefficients; the spec requires "
                       "blending before any conversion)");
    }
    else
    {
        Logger::warning("GltfReader: " + where + " uses unknown colorSpace '" + colorSpace
                        + "'; SH passed through unconverted");
    }
    const std::string projection = extension.value("projection", std::string("perspective"));
    if (projection != "perspective")
    {
        fail(doc.path,
             where + ": unsupported projection '" + projection
                 + "' (Sabercat implements only \"perspective\")");
    }
    const std::string sorting = extension.value("sortingMethod", std::string("cameraDistance"));
    if (sorting != "cameraDistance")
    {
        Logger::warning("GltfReader: " + where + " requests sortingMethod '" + sorting
                        + "'; Sabercat sorts per tile by view depth regardless");
    }
    if (extension.contains("extensions") && !extension.at("extensions").empty())
    {
        // Not in extensionsRequired (that was rejected up front), so by the
        // spec's rules the base data is a valid fallback.
        for (const auto & item : extension.at("extensions").items())
        {
            if (item.key() == kSpzExtensionName)
            {
                continue;
            }
            Logger::warning("GltfReader: " + where + " extends KHR_gaussian_splatting with '"
                            + item.key() + "', which is ignored (base attributes used)");
        }
    }

    // --- Primitive ---
    const int mode = primitive.value("mode", kModeTriangles);
    if (mode != kModePoints)
    {
        fail(doc.path,
             where + ": mode is " + std::to_string(mode)
                 + "; the ellipse kernel requires POINTS (0)");
    }
    if (primitive.contains("indices"))
    {
        fail(doc.path, where + ": indexed splat primitives are not supported");
    }
    if (primitive.contains("targets"))
    {
        fail(doc.path, where + ": morph targets on a splat primitive are not supported");
    }
    if (!primitive.contains("attributes"))
    {
        fail(doc.path, where + ": primitive has no attributes");
    }
    const Json & attributes = primitive.at("attributes");

    auto require = [&](const std::string & semantic) -> int64_t
    {
        const int64_t index = attributeIndex(attributes, semantic);
        if (index < 0)
        {
            fail(doc.path, where + ": missing required attribute '" + semantic + "'");
        }
        return index;
    };

    out.meshIndex = meshIndex;
    out.primitiveIndex = primitiveIndex;
    if (compressed)
    {
        // The conformance rule: a loader that supports the extension takes
        // the data from it first, whatever the accessors carry.
        planSpzPrimitive(
            doc, extension.at("extensions").at(kSpzExtensionName), attributes, where, out);
        return true;
    }
    out.position =
        inspectSplatAccessor(doc, require("POSITION"), "VEC3", kPositionFormats, "POSITION");
    out.rotation = inspectSplatAccessor(doc,
                                   require(std::string(kAttributePrefix) + "ROTATION"),
                                   "VEC4",
                                   kRotationFormats,
                                   std::string(kAttributePrefix) + "ROTATION");
    out.scale = inspectSplatAccessor(doc,
                                require(std::string(kAttributePrefix) + "SCALE"),
                                "VEC3",
                                kScaleFormats,
                                std::string(kAttributePrefix) + "SCALE");
    out.opacity = inspectSplatAccessor(doc,
                                  require(std::string(kAttributePrefix) + "OPACITY"),
                                  "SCALAR",
                                  kOpacityFormats,
                                  std::string(kAttributePrefix) + "OPACITY");

    // --- SH: degree discovered from which bands are present, all-or-nothing ---
    out.sh.push_back(
        inspectSplatAccessor(doc, require(shSemantic(0, 0)), "VEC3", kShFormats, shSemantic(0, 0)));
    int degree = 0;
    for (int band = 1; band <= kMaxShDegree; ++band)
    {
        int present = 0;
        for (int m = 0; m < 2 * band + 1; ++m)
        {
            present += attributeIndex(attributes, shSemantic(band, m)) >= 0 ? 1 : 0;
        }
        if (present == 0)
        {
            for (int higher = band + 1; higher <= kMaxShDegree; ++higher)
            {
                if (attributeIndex(attributes, shSemantic(higher, 0)) >= 0)
                {
                    fail(doc.path,
                         where + ": SH degree " + std::to_string(higher)
                             + " is present without degree " + std::to_string(band)
                             + " (lower degrees MUST be defined)");
                }
            }
            break;
        }
        if (present != 2 * band + 1)
        {
            fail(doc.path,
                 where + ": SH degree " + std::to_string(band) + " is partially defined ("
                     + std::to_string(present) + " of " + std::to_string(2 * band + 1)
                     + " coefficients) -- the spec forbids partial degrees");
        }
        for (int m = 0; m < 2 * band + 1; ++m)
        {
            out.sh.push_back(inspectSplatAccessor(doc,
                                             attributeIndex(attributes, shSemantic(band, m)),
                                             "VEC3",
                                             kShFormats,
                                             shSemantic(band, m)));
        }
        degree = band;
    }
    out.shDegree = degree;

    // Anything else under our prefix is unknown to this version of the spec
    // (e.g. a degree-4 band): say so instead of silently dropping it.
    for (const auto & item : attributes.items())
    {
        const std::string & name = item.key();
        if (name.rfind(kAttributePrefix, 0) != 0)
        {
            continue;
        }
        bool known = name == std::string(kAttributePrefix) + "ROTATION"
                     || name == std::string(kAttributePrefix) + "SCALE"
                     || name == std::string(kAttributePrefix) + "OPACITY";
        for (int band = 0; band <= degree && !known; ++band)
        {
            for (int m = 0; m < 2 * band + 1 && !known; ++m)
            {
                known = name == shSemantic(band, m);
            }
        }
        if (!known)
        {
            Logger::warning("GltfReader: " + where + " attribute '" + name
                            + "' is not used (beyond SH degree 3 or unknown)");
        }
    }

    // --- Every attribute describes the same Gaussians ---
    out.count = out.position.count;
    auto sameCount = [&](const AccessorInfo & info, const std::string & semantic)
    {
        if (info.count != out.count)
        {
            fail(doc.path,
                 where + ": attribute '" + semantic + "' has " + std::to_string(info.count)
                     + " elements but POSITION has " + std::to_string(out.count));
        }
    };
    sameCount(out.rotation, std::string(kAttributePrefix) + "ROTATION");
    sameCount(out.scale, std::string(kAttributePrefix) + "SCALE");
    sameCount(out.opacity, std::string(kAttributePrefix) + "OPACITY");
    for (size_t k = 0; k < out.sh.size(); ++k)
    {
        sameCount(out.sh[k], "SH coefficient " + std::to_string(k));
    }
    return true;
}
// ---------------------------------------------------------------------------
// Decode pass
// ---------------------------------------------------------------------------

// SPZ fields restated as the float arrays decodeAccessor() yields for the
// equivalent uncompressed attributes (the extension's attribute mapping), so
// validation, node transform and SH rotation are shared by both paths. spz
// hands back pre-activation values, like .ply.

std::vector<float> spzScales(const spz::GaussianCloud & source)
{
    std::vector<float> values(source.scales.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        values[i] = std::exp(source.scales[i]); // log-space -> linear
    }
    return values;
}

std::vector<float> spzOpacities(const spz::GaussianCloud & source)
{
    std::vector<float> values(source.alphas.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        values[i] = 1.0f / (1.0f + std::exp(-source.alphas[i])); // pre-sigmoid -> [0,1]
    }
    return values;
}

// Coefficient k of the canonical band-ascending layout: k = 0 is `colors`
// (already the raw f_dc, which is exactly SH_DEGREE_0_COEF_0), k >= 1 reads
// spz's coefficient-major, channel-inner `sh`.
std::vector<float> spzShCoefficient(const spz::GaussianCloud & source, int k)
{
    const size_t count = static_cast<size_t>(source.numPoints);
    if (k == 0)
    {
        return source.colors;
    }
    const size_t perPoint =
        static_cast<size_t>((source.shDegree + 1) * (source.shDegree + 1) - 1) * 3;
    std::vector<float> values(count * 3);
    for (size_t i = 0; i < count; ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            values[i * 3 + c] = source.sh[i * perPoint + static_cast<size_t>(k - 1) * 3 + c];
        }
    }
    return values;
}

void decodePrimitive(const Document & doc, const SplatPrimitive & prim,
                     const InstanceTransform & transform, GaussianCloud & cloud)
{
    const std::string where = "mesh " + std::to_string(prim.meshIndex) + " primitive "
                              + std::to_string(prim.primitiveIndex);
    const size_t count = static_cast<size_t>(prim.count);
    const size_t first = prim.first;
    auto & positions = cloud.positions();
    auto & scales = cloud.scales();
    auto & rotations = cloud.rotations();
    auto & opacities = cloud.opacities();
    auto & sh = cloud.shCoefficients();
    const spz::GaussianCloud * spzSource = prim.spz.get(); // null: read the accessors

    // --- Positions ---
    {
        const std::vector<float> values =
            spzSource ? spzSource->positions : decodeAccessor(doc, prim.position, "POSITION");
        for (size_t i = 0; i < count * 3; ++i)
        {
            if (!std::isfinite(values[i]))
            {
                fail(doc.path, where + ": POSITION " + std::to_string(i / 3) + " is not finite");
            }
        }
        const glm::dmat4 & m = transform.matrix;
        const bool identity = transform.identity;
        parallelFor(count,
                    [&](size_t begin, size_t end)
                    {
                        for (size_t i = begin; i < end; ++i)
                        {
                            const float * p = &values[i * 3];
                            if (identity)
                            {
                                positions[first + i] = glm::vec4(p[0], p[1], p[2], 0.0f);
                            }
                            else
                            {
                                const glm::dvec4 world = m * glm::dvec4(p[0], p[1], p[2], 1.0);
                                positions[first + i] = glm::vec4(static_cast<float>(world.x),
                                                                 static_cast<float>(world.y),
                                                                 static_cast<float>(world.z),
                                                                 0.0f);
                            }
                        }
                    });
    }

    // --- Scale + rotation (together: a node transform mixes them) ---
    {
        const std::string scaleName = std::string(kAttributePrefix) + "SCALE";
        const std::string rotationName = std::string(kAttributePrefix) + "ROTATION";
        const std::vector<float> scaleValues =
            spzSource ? spzScales(*spzSource) : decodeAccessor(doc, prim.scale, scaleName);
        std::vector<float> rotationValues = spzSource
                                                ? spzSource->rotations
                                                : decodeAccessor(doc, prim.rotation, rotationName);
        for (size_t i = 0; i < count * 3; ++i)
        {
            // "Scale values are linear and MUST NOT be negative."
            if (!std::isfinite(scaleValues[i]) || scaleValues[i] < 0.0f)
            {
                fail(doc.path,
                     where + ": " + scaleName + " " + std::to_string(i / 3) + " is "
                         + std::to_string(scaleValues[i]) + " (must be finite and non-negative)");
            }
        }
        // SPZ's smallest-three quaternions are quantized too (as SpzReader
        // notes, the round trip does not guarantee unit length).
        const bool quantized = spzSource || prim.rotation.componentType != kComponentFloat;
        for (size_t i = 0; i < count; ++i)
        {
            float * q = &rotationValues[i * 4];
            const float lengthSquared = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            if (!std::isfinite(lengthSquared) || lengthSquared < kMinQuaternionLengthSquared)
            {
                fail(doc.path,
                     where + ": " + rotationName + " " + std::to_string(i)
                         + " is zero-length or not finite (must be a unit quaternion)");
            }
            // Bit-exact passthrough for an already-unit float quaternion, so
            // a lossless export round-trips exactly.
            if (quantized || std::abs(lengthSquared - 1.0f) > kUnitQuaternionTolerance)
            {
                const float invLength = 1.0f / std::sqrt(lengthSquared);
                for (int c = 0; c < 4; ++c)
                {
                    q[c] *= invLength;
                }
            }
        }

        const InstanceTransform & t = transform;
        parallelFor(
            count,
            [&](size_t begin, size_t end)
            {
                for (size_t i = begin; i < end; ++i)
                {
                    const float * s = &scaleValues[i * 3];
                    const float * q = &rotationValues[i * 4]; // xyzw -- already canonical order
                    if (t.identity)
                    {
                        scales[first + i] = glm::vec4(s[0], s[1], s[2], 0.0f);
                        rotations[first + i] = glm::vec4(q[0], q[1], q[2], q[3]);
                        continue;
                    }
                    if (t.uniform)
                    {
                        // M R S = (s_node R_node) R S: compose the rotations,
                        // multiply the scales. Exact, no decomposition.
                        const auto & a = t.rotationQuaternion;
                        const double bx = q[0], by = q[1], bz = q[2], bw = q[3];
                        double x = a[3] * bx + a[0] * bw + a[1] * bz - a[2] * by;
                        double y = a[3] * by - a[0] * bz + a[1] * bw + a[2] * bx;
                        double z = a[3] * bz + a[0] * by - a[1] * bx + a[2] * bw;
                        double w = a[3] * bw - a[0] * bx - a[1] * by - a[2] * bz;
                        const double inv = 1.0 / std::sqrt(x * x + y * y + z * z + w * w);
                        rotations[first + i] = glm::vec4(static_cast<float>(x * inv),
                                                         static_cast<float>(y * inv),
                                                         static_cast<float>(z * inv),
                                                         static_cast<float>(w * inv));
                        scales[first + i] = glm::vec4(static_cast<float>(t.uniformScale * s[0]),
                                                      static_cast<float>(t.uniformScale * s[1]),
                                                      static_cast<float>(t.uniformScale * s[2]),
                                                      0.0f);
                        continue;
                    }
                    // Non-uniform node scale: Sigma' = (M R S)(M R S)^T no
                    // longer factors as rotation * diagonal directly, so
                    // re-diagonalize it (the spec's Sigma = M C C^T M^T).
                    const Mat3 r = quaternionToMatrix(q[0], q[1], q[2], q[3]);
                    Mat3 a{};
                    for (int row = 0; row < 3; ++row)
                    {
                        for (int col = 0; col < 3; ++col)
                        {
                            double sum = 0.0;
                            for (int k = 0; k < 3; ++k)
                            {
                                sum += t.linear[row][k] * r[k][col];
                            }
                            a[row][col] = sum * s[col];
                        }
                    }
                    Mat3 sigma{};
                    for (int row = 0; row < 3; ++row)
                    {
                        for (int col = 0; col < 3; ++col)
                        {
                            sigma[row][col] = a[row][0] * a[col][0] + a[row][1] * a[col][1]
                                              + a[row][2] * a[col][2];
                        }
                    }
                    Mat3 v{};
                    std::array<double, 3> eigen{};
                    symmetricEigen(sigma, v, eigen);
                    if (determinant(v) < 0.0)
                    {
                        for (int row = 0; row < 3; ++row)
                        {
                            v[row][2] = -v[row][2]; // a proper rotation, not a reflection
                        }
                    }
                    const std::array<double, 4> rq = matrixToQuaternion(v);
                    rotations[first + i] = glm::vec4(static_cast<float>(rq[0]),
                                                     static_cast<float>(rq[1]),
                                                     static_cast<float>(rq[2]),
                                                     static_cast<float>(rq[3]));
                    scales[first + i] =
                        glm::vec4(static_cast<float>(std::sqrt(std::max(eigen[0], 0.0))),
                                  static_cast<float>(std::sqrt(std::max(eigen[1], 0.0))),
                                  static_cast<float>(std::sqrt(std::max(eigen[2], 0.0))),
                                  0.0f);
                }
            });
    }

    // --- Opacity: already activated, [0,1] ---
    {
        const std::string name = std::string(kAttributePrefix) + "OPACITY";
        const std::vector<float> values =
            spzSource ? spzOpacities(*spzSource) : decodeAccessor(doc, prim.opacity, name);
        for (size_t i = 0; i < count; ++i)
        {
            // "Out-of-range values are invalid." (NaN fails both comparisons.)
            if (!(values[i] >= 0.0f && values[i] <= 1.0f))
            {
                fail(doc.path,
                     where + ": " + name + " " + std::to_string(i) + " is "
                         + std::to_string(values[i]) + " (must be in [0, 1])");
            }
            opacities[first + i] = values[i];
        }
    }

    // --- SH: raw 3DGS coefficients, band-ascending, m-ascending ---
    const size_t shCoefficients = static_cast<size_t>((prim.shDegree + 1) * (prim.shDegree + 1));
    for (size_t k = 0; k < shCoefficients; ++k)
    {
        const std::vector<float> values =
            spzSource ? spzShCoefficient(*spzSource, static_cast<int>(k))
                      : decodeAccessor(doc, prim.sh[k], "SH coefficient " + std::to_string(k));
        for (size_t i = 0; i < count; ++i)
        {
            const float * c = &values[i * 3];
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]))
            {
                fail(doc.path,
                     where + ": SH coefficient " + std::to_string(k) + " of Gaussian "
                         + std::to_string(i) + " is not finite");
            }
            sh[(first + i) * kShCoefficientsPerGaussian + k] = glm::vec4(c[0], c[1], c[2], 0.0f);
        }
    }

    // --- Rotate bands 1..degree by the node's rotation ---
    // Uniform scale and translation do not change view directions, so only
    // the rotation factor matters. (Under a NON-uniform scale directions are
    // not merely rotated; the spec only asks for the rotation component, and
    // that is what is applied.)
    if (!transform.identity && prim.shDegree > 0)
    {
        parallelFor(count,
                    [&](size_t begin, size_t end)
                    {
                        for (size_t i = begin; i < end; ++i)
                        {
                            sh_rotation::rotateShCoefficients(
                                &sh[(first + i) * kShCoefficientsPerGaussian],
                                prim.shDegree,
                                transform.shBands);
                        }
                    });
    }
}

std::shared_ptr<GaussianCloud> readDocument(Device & device, Document & doc,
                                            const Container & container,
                                            const std::filesystem::path & baseDir)
{
    // --- Required extensions (the asset and version were checked by openDocument) ---
    checkRequiredExtensions(doc, kSplatRequiredExtensions);

    loadBuffers(doc, container, baseDir);

    // --- Plan: instances -> splat primitives, all validated before decoding ---
    const std::vector<Instance> instances = instantiateScene(doc);
    std::vector<InstanceTransform> transforms;
    std::vector<SplatPrimitive> primitives;
    size_t total = 0;
    int cloudDegree = 0;
    for (const Instance & instance : instances)
    {
        const Json & mesh =
            arrayElement(doc, "meshes", instance.mesh, "node " + std::to_string(instance.node));
        if (!mesh.contains("primitives"))
        {
            continue;
        }
        const Json & meshPrimitives = mesh.at("primitives");
        size_t transformIndex = transforms.size();
        bool transformMade = false;
        for (size_t p = 0; p < meshPrimitives.size(); ++p)
        {
            SplatPrimitive prim;
            if (!planPrimitive(doc,
                               meshPrimitives.at(p),
                               static_cast<int>(instance.mesh),
                               static_cast<int>(p),
                               prim))
            {
                continue;
            }
            if (!transformMade)
            {
                transforms.push_back(decomposeTransform(instance.global, instance.node, doc.path));
                transformMade = true;
            }
            prim.transformIndex = transformIndex;
            prim.first = total;
            total += static_cast<size_t>(prim.count);
            cloudDegree = std::max(cloudDegree, prim.shDegree);
            primitives.push_back(std::move(prim));
        }
    }
    if (primitives.empty())
    {
        fail(doc.path, "no KHR_gaussian_splatting primitive is instantiated by the scene");
    }

    // --- Decode ---
    auto cloud = std::make_shared<GaussianCloud>(device);
    cloud->initialize(total); // zero-fills, so lower-degree primitives stay zero-padded
    for (const SplatPrimitive & prim : primitives)
    {
        decodePrimitive(doc, prim, transforms[prim.transformIndex], *cloud);
    }

    // glTF cannot declare the dilation opacity compensation; vanilla 3DGS
    // (what the spec's kernel describes) trains without it. An SPZ stream's
    // header can, though (see SpzReader) -- honored when every primitive is
    // SPZ and agrees, since the flag is per cloud, not per Gaussian.
    const size_t flagged = static_cast<size_t>(
        std::count_if(primitives.begin(),
                      primitives.end(),
                      [](const SplatPrimitive & p) { return p.spz && p.spz->antialiased; }));
    if (flagged != 0 && flagged != primitives.size())
    {
        Logger::warning("GltfReader: " + std::to_string(flagged) + " of "
                        + std::to_string(primitives.size())
                        + " splat primitives are SPZ streams flagged antialiased; the cloud "
                          "can hold one setting, so it is loaded without the compensation");
    }
    cloud->setAntialiased(flagged == primitives.size());
    cloud->setShDegree(static_cast<uint32_t>(cloudDegree));
    cloud->computeBounds();
    return cloud;
}

// ---------------------------------------------------------------------------
// Mesh reading: triangle primitives, materials, textures and instances
// ---------------------------------------------------------------------------

// Extensions readMeshes can honor when a file requires them. KHR_materials_transmission
// is deliberately absent: a file that requires it is rejected, while a file that
// merely uses it is read with a warning.
constexpr std::array<std::string_view, 6> kMeshRequiredExtensions = {
    "KHR_gaussian_splatting",
    "KHR_mesh_quantization",
    kSpzExtensionName,
    "KHR_texture_transform",
    "KHR_materials_emissive_strength",
    "EXT_texture_webp"};

constexpr const char * kMeshRule = "the glTF triangle reader";
constexpr int64_t kNotBuilt = -2;

// The mesh reader's formats. POSITION is the splat table: float, plus the integer
// types KHR_mesh_quantization allows.
const std::vector<AllowedFormat> kMeshNormalFormats = {
    {kComponentFloat, false}, {kComponentByte, true}, {kComponentShort, true}};
const std::vector<AllowedFormat> kMeshTexCoordFormats = {
    {kComponentFloat, false}, {kComponentUnsignedByte, true}, {kComponentUnsignedShort, true}};
const std::vector<AllowedFormat> kMeshIndexFormats = {{kComponentUnsignedByte, false},
                                                      {kComponentUnsignedShort, false},
                                                      {kComponentUnsignedInt, false}};

// Per-file state of the mesh reader. Each glTF object is converted once, on first
// use, so a mesh shared by many nodes or a material shared by many primitives is
// stored once and instanced.
struct MeshContext
{
    Document & doc;
    MeshScene & scene;
    fs::path baseDir;
    std::vector<int64_t> meshes;    // glTF mesh -> MeshScene::meshes, -1 if no triangles
    std::vector<int64_t> materials; // glTF material -> MeshScene::materials
    std::vector<int64_t> textures;  // glTF texture -> MeshScene::textures, -1 if unusable
    int64_t defaultMaterial = kNotBuilt;
    uint64_t textureBytes = 0;
};

// The image types the decoder accepts, by magic bytes. Empty when unknown.
std::string sniffImageType(const uint8_t * data, size_t size)
{
    if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G')
        return "image/png";
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        return "image/jpeg";
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
        return "image/webp";
    return {};
}

// Samplers map 1:1 onto MeshScene::samplers, so MeshTexture::sampler is the glTF index.
void buildSamplers(MeshContext & ctx)
{
    if (!ctx.doc.root.contains("samplers"))
    {
        return;
    }
    constexpr int kNearest = 9728;
    constexpr int kLinear = 9729;
    constexpr int kNearestMipmapNearest = 9984;
    constexpr int kLinearMipmapNearest = 9985;
    constexpr int kLinearMipmapLinear = 9987;
    auto wrapMode = [](int wrap)
    {
        if (wrap == 33071)
            return 1u; // CLAMP_TO_EDGE
        if (wrap == 33648)
            return 2u; // MIRRORED_REPEAT
        return 0u;     // REPEAT, the default
    };
    for (const Json & sampler : ctx.doc.root.at("samplers"))
    {
        MeshSampler out;
        out.wrapS = wrapMode(sampler.value("wrapS", 10497));
        out.wrapT = wrapMode(sampler.value("wrapT", 10497));
        const int mag = sampler.value("magFilter", kLinear);
        out.magFilter = mag == kNearest ? 0u : 1u;
        const int minFilter = sampler.value("minFilter", kLinearMipmapLinear);
        // minFilter is the texel filter, mipmap says whether levels are used.
        out.minFilter = (minFilter == kLinear || minFilter == kLinearMipmapNearest
                         || minFilter == kLinearMipmapLinear)
                            ? 1u
                            : 0u;
        out.mipmap =
            (minFilter >= kNearestMipmapNearest && minFilter <= kLinearMipmapLinear) ? 1u : 0u;
        ctx.scene.samplers.push_back(out);
    }
}

// Decodes one glTF image into `decoded`. Returns false with a message when the image
// is unusable (the caller falls back to the factor). Path, limit and structural
// violations throw.
bool loadImage(MeshContext & ctx, int64_t imageIndex, DecodedImage & decoded, std::string & message)
{
    const Json & image = arrayElement(ctx.doc, "images", imageIndex, "a texture");
    const std::string where = "image " + std::to_string(imageIndex);
    std::vector<uint8_t> owned;
    const uint8_t * data = nullptr;
    size_t size = 0;
    if (image.contains("uri"))
    {
        const std::string uri = image.at("uri").get<std::string>();
        if (isDataUri(uri))
        {
            const size_t marker = uri.find(";base64,");
            if (marker == std::string::npos)
            {
                message = where + " is a data: URI that is not base64";
                return false;
            }
            std::string error;
            if (!decodeBase64(uri, marker + 8, ctx.doc.path, ctx.doc.limits.maxFileBytes, owned,
                              error))
            {
                message = where + ": " + error;
                return false;
            }
        }
        else
        {
            std::string error;
            const fs::path file = resolveAssetPath(ctx.baseDir,
                                                   uri,
                                                   ctx.doc.limits.allowPathsOutsideSceneFolder,
                                                   true,
                                                   error);
            if (file.empty())
            {
                message = where + " has a rejected uri '" + uri + "' (" + error + ")";
                return false;
            }
            std::error_code ec;
            if (!fs::is_regular_file(file, ec))
            {
                message = where + " names '" + uri + "', which was not found";
                return false;
            }
            owned = readWholeFile(file, ctx.doc.path, ctx.doc.limits.maxFileBytes);
        }
        data = owned.data();
        size = owned.size();
    }
    else if (image.contains("bufferView"))
    {
        const ViewBytes view = resolveView(ctx.doc, image.at("bufferView").get<int64_t>(), where);
        data = view.data;
        size = static_cast<size_t>(view.length);
    }
    else
    {
        message = where + " has neither uri nor bufferView";
        return false;
    }

    // The bytes decide the format. A declared mimeType that disagrees is a warning.
    const std::string detected = sniffImageType(data, size);
    const std::string declared = image.value("mimeType", std::string());
    if (!declared.empty() && declared != detected)
    {
        ctx.doc.warnings.warn("GltfReader: " + where + " declares mimeType '" + declared
                              + "' but its data is "
                              + (detected.empty() ? std::string("not a supported image") : detected)
                              + "; decoding by content");
    }
    std::string error;
    if (!decodeImageRGBA8(data, size, ctx.doc.limits, decoded, error))
    {
        message = where + " failed to decode: " + error;
        return false;
    }
    return true;
}

// The MeshScene texture for a glTF texture, or -1 when its image is unusable.
int64_t textureFor(MeshContext & ctx, int64_t textureIndex)
{
    const Json & texture = arrayElement(ctx.doc, "textures", textureIndex, "a material");
    int64_t & cached = ctx.textures[static_cast<size_t>(textureIndex)];
    if (cached != kNotBuilt)
    {
        return cached;
    }
    cached = -1;
    Json extensions = Json::object();
    if (texture.contains("extensions"))
    {
        extensions = texture.at("extensions");
    }
    for (const auto & item : extensions.items())
    {
        if (item.key() != "EXT_texture_webp")
        {
            ctx.doc.warnings.warnOnce("extension " + item.key(),
                                      "GltfReader: texture extension '" + item.key()
                                          + "' is ignored");
        }
    }

    // EXT_texture_webp names the WebP source, which this reader can decode.
    int64_t source = -1;
    if (extensions.contains("EXT_texture_webp"))
    {
        source = extensions.at("EXT_texture_webp").at("source").get<int64_t>();
    }
    else if (texture.contains("source"))
    {
        source = texture.at("source").get<int64_t>();
    }
    uint32_t sampler = 0xFFFFFFFFu; // the default sampler
    if (texture.contains("sampler"))
    {
        const int64_t s = texture.at("sampler").get<int64_t>();
        arrayElement(ctx.doc, "samplers", s, "a texture");
        sampler = static_cast<uint32_t>(s);
    }
    if (source < 0)
    {
        ctx.doc.warnings.warnOnce("texture " + std::to_string(textureIndex) + " no image",
                                  "GltfReader: texture " + std::to_string(textureIndex)
                                      + " has no image; the factor is used");
        return -1;
    }

    DecodedImage decoded;
    std::string message;
    if (!loadImage(ctx, source, decoded, message))
    {
        ctx.doc.warnings.warn("GltfReader: " + message + "; the factor is used");
        return -1;
    }
    if (static_cast<uint64_t>(ctx.scene.textures.size()) >= ctx.doc.limits.maxTextures)
    {
        fail(ctx.doc.path,
             "more than maxTextures (" + std::to_string(ctx.doc.limits.maxTextures)
                 + ") textures are used");
    }
    if (ctx.textureBytes + decoded.rgba8.size() > ctx.doc.limits.maxTotalTextureBytes)
    {
        fail(ctx.doc.path,
             "decoded textures exceed maxTotalTextureBytes ("
                 + std::to_string(ctx.doc.limits.maxTotalTextureBytes) + " bytes)");
    }
    MeshTexture out;
    out.width = decoded.width;
    out.height = decoded.height;
    out.sampler = sampler;
    out.rgba8 = std::move(decoded.rgba8);
    ctx.textureBytes += out.rgba8.size();
    cached = static_cast<int64_t>(ctx.scene.textures.size());
    ctx.scene.textures.push_back(std::move(out));
    return cached;
}

// Base color texture with KHR_texture_transform. TEXCOORD_1 (or any other set)
// is not read in 1.2: the factor is used instead, with a warning.
void readBaseColorTexture(MeshContext & ctx, const Json & info, Material & out)
{
    const int64_t texture = info.at("index").get<int64_t>();
    uint32_t texCoord = info.value("texCoord", 0u);
    TextureTransform transform;
    if (info.contains("extensions"))
    {
        for (const auto & item : info.at("extensions").items())
        {
            if (item.key() != "KHR_texture_transform")
            {
                ctx.doc.warnings.warnOnce("extension " + item.key(),
                                          "GltfReader: " + item.key() + " is ignored");
            }
        }
        if (info.at("extensions").contains("KHR_texture_transform"))
        {
            const Json & t = info.at("extensions").at("KHR_texture_transform");
            const std::vector<float> offset =
                t.value("offset", std::vector<float>{0.0f, 0.0f});
            const std::vector<float> scale = t.value("scale", std::vector<float>{1.0f, 1.0f});
            if (offset.size() != 2 || scale.size() != 2)
            {
                fail(ctx.doc.path, "KHR_texture_transform offset and scale must have 2 elements");
            }
            transform.offset[0] = offset[0];
            transform.offset[1] = offset[1];
            transform.scale[0] = scale[0];
            transform.scale[1] = scale[1];
            transform.rotation = t.value("rotation", 0.0f);
            transform.enabled = 1;
            if (t.contains("texCoord"))
            {
                texCoord = t.at("texCoord").get<uint32_t>();
            }
        }
    }
    if (texCoord != 0)
    {
        ctx.doc.warnings.warnOnce("TEXCOORD " + std::to_string(texCoord),
                                  "GltfReader: TEXCOORD_" + std::to_string(texCoord)
                                      + " is not read in 1.2; the base color factor is used");
        return;
    }
    const int64_t index = textureFor(ctx, texture);
    if (index < 0)
    {
        return;
    }
    out.baseColorTexture.texture = static_cast<int32_t>(index);
    out.baseColorTexture.texCoord = 0;
    out.baseColorTransform = transform;
}

uint32_t appendMaterial(MeshContext & ctx, Material material)
{
    if (static_cast<uint64_t>(ctx.scene.materials.size()) >= ctx.doc.limits.maxMaterials)
    {
        fail(ctx.doc.path,
             "more than maxMaterials (" + std::to_string(ctx.doc.limits.maxMaterials)
                 + ") materials are used");
    }
    ctx.scene.materials.push_back(std::move(material));
    return static_cast<uint32_t>(ctx.scene.materials.size() - 1);
}

// glTF's default material (base color 1, metallic 1, roughness 1), used by a
// primitive without a `material`.
uint32_t defaultMaterialIndex(MeshContext & ctx)
{
    if (ctx.defaultMaterial == kNotBuilt)
    {
        ctx.defaultMaterial = appendMaterial(ctx, Material{});
    }
    return static_cast<uint32_t>(ctx.defaultMaterial);
}

Material parseMaterial(MeshContext & ctx, const Json & json, int64_t index)
{
    const std::string where = "material " + std::to_string(index);
    Material out;
    out.name = json.value("name", std::string());
    const Json pbr = json.contains("pbrMetallicRoughness") ? json.at("pbrMetallicRoughness")
                                                           : Json::object();
    if (pbr.contains("baseColorFactor"))
    {
        const std::vector<float> f = pbr.at("baseColorFactor").get<std::vector<float>>();
        if (f.size() != 4)
        {
            fail(ctx.doc.path, where + ": baseColorFactor must have 4 elements");
        }
        out.baseColorFactor = glm::vec4(f[0], f[1], f[2], f[3]);
    }
    out.metallicFactor = pbr.value("metallicFactor", 1.0f);
    out.roughnessFactor = pbr.value("roughnessFactor", 1.0f);

    Json extensions = Json::object();
    if (json.contains("extensions"))
    {
        extensions = json.at("extensions");
    }
    glm::vec3 emissive(0.0f);
    if (json.contains("emissiveFactor"))
    {
        const std::vector<float> f = json.at("emissiveFactor").get<std::vector<float>>();
        if (f.size() != 3)
        {
            fail(ctx.doc.path, where + ": emissiveFactor must have 3 elements");
        }
        emissive = glm::vec3(f[0], f[1], f[2]);
    }
    float strength = 1.0f;
    if (extensions.contains("KHR_materials_emissive_strength"))
    {
        strength = extensions.at("KHR_materials_emissive_strength").value("emissiveStrength", 1.0f);
    }
    out.emissiveFactor = emissive * strength;

    const std::string alphaMode = json.value("alphaMode", std::string("OPAQUE"));
    if (alphaMode == "OPAQUE")
        out.alphaMode = AlphaMode::Opaque;
    else if (alphaMode == "MASK")
        out.alphaMode = AlphaMode::Mask;
    else if (alphaMode == "BLEND")
        out.alphaMode = AlphaMode::Blend;
    else
        fail(ctx.doc.path, where + " has alphaMode '" + alphaMode + "'");
    out.alphaCutoff = json.value("alphaCutoff", 0.5f);
    out.doubleSided = json.value("doubleSided", false) ? 1u : 0u;

    if (pbr.contains("baseColorTexture"))
    {
        readBaseColorTexture(ctx, pbr.at("baseColorTexture"), out);
    }

    // Texture slots other than base color are 1.3 work: one warning per slot per file.
    for (const char * slot : {"normalTexture", "occlusionTexture", "emissiveTexture"})
    {
        if (json.contains(slot))
        {
            ctx.doc.warnings.warnOnce(std::string("slot ") + slot,
                                      std::string("GltfReader: ") + slot
                                          + " is ignored (only the base color texture is read)");
        }
    }
    if (pbr.contains("metallicRoughnessTexture"))
    {
        ctx.doc.warnings.warnOnce("slot metallicRoughnessTexture",
                                  "GltfReader: metallicRoughnessTexture is ignored (only the "
                                  "base color texture is read)");
    }
    for (const auto & item : extensions.items())
    {
        if (item.key() == "KHR_materials_emissive_strength")
        {
            continue;
        }
        const std::string message =
            item.key() == "KHR_materials_transmission"
                ? std::string("GltfReader: KHR_materials_transmission is ignored with a warning; "
                              "the primitive renders by its alphaMode")
                : "GltfReader: " + item.key() + " is ignored";
        ctx.doc.warnings.warnOnce("extension " + item.key(), message);
    }
    return out;
}

uint32_t materialIndex(MeshContext & ctx, int64_t gltfMaterial)
{
    const Json & json = arrayElement(ctx.doc, "materials", gltfMaterial, "a primitive");
    int64_t & cached = ctx.materials[static_cast<size_t>(gltfMaterial)];
    if (cached == kNotBuilt)
    {
        cached = appendMaterial(ctx, parseMaterial(ctx, json, gltfMaterial));
    }
    return static_cast<uint32_t>(cached);
}

// Appends one triangle primitive (TRIANGLES, STRIP or FAN) of a mesh to the scene.
// Splat primitives and other modes are skipped. Those with no triangles are skipped
// with a warning.
void appendTrianglePrimitive(MeshContext & ctx, const Json & primitive, const std::string & where)
{
    Document & doc = ctx.doc;
    MeshScene & scene = ctx.scene;
    if (primitive.contains("extensions") && primitive.at("extensions").contains(kExtensionName))
    {
        return; // a splat primitive; the splat reader owns it
    }
    const int mode = primitive.value("mode", kModeTriangles);
    if (mode != kModeTriangles && mode != kModeTriangleStrip && mode != kModeTriangleFan)
    {
        doc.warnings.warnOnce("mode " + std::to_string(mode),
                              "GltfReader: primitive mode " + std::to_string(mode)
                                  + " is not a triangle mode; such primitives are skipped");
        return;
    }
    if (!primitive.contains("attributes"))
    {
        fail(doc.path, where + ": primitive has no attributes");
    }
    const Json & attributes = primitive.at("attributes");
    if (!attributes.contains("POSITION"))
    {
        fail(doc.path, where + ": missing required attribute 'POSITION'");
    }

    // --- Attributes ---
    const AccessorInfo positionInfo = inspectAccessor(doc,
                                                      attributes.at("POSITION").get<int64_t>(),
                                                      "VEC3",
                                                      kPositionFormats,
                                                      "POSITION",
                                                      kMeshRule);
    const size_t vertexCount = static_cast<size_t>(positionInfo.count);
    const std::vector<float> positions = decodeAccessor(doc, positionInfo, "POSITION of " + where);
    for (size_t i = 0; i < positions.size(); ++i)
    {
        if (!std::isfinite(positions[i]))
        {
            fail(doc.path, where + ": POSITION " + std::to_string(i / 3) + " is not finite");
        }
    }

    const bool hasNormals = attributes.contains("NORMAL");
    std::vector<float> normals;
    if (hasNormals)
    {
        const AccessorInfo info = inspectAccessor(doc,
                                                  attributes.at("NORMAL").get<int64_t>(),
                                                  "VEC3",
                                                  kMeshNormalFormats,
                                                  "NORMAL",
                                                  kMeshRule);
        if (info.count != positionInfo.count)
        {
            fail(doc.path,
                 where + ": NORMAL has " + std::to_string(info.count)
                     + " elements but POSITION has " + std::to_string(positionInfo.count));
        }
        normals = decodeAccessor(doc, info, "NORMAL of " + where);
    }

    const bool hasUv = attributes.contains("TEXCOORD_0");
    std::vector<float> uvs;
    if (hasUv)
    {
        const AccessorInfo info = inspectAccessor(doc,
                                                  attributes.at("TEXCOORD_0").get<int64_t>(),
                                                  "VEC2",
                                                  kMeshTexCoordFormats,
                                                  "TEXCOORD_0",
                                                  kMeshRule);
        if (info.count != positionInfo.count)
        {
            fail(doc.path,
                 where + ": TEXCOORD_0 has " + std::to_string(info.count)
                     + " elements but POSITION has " + std::to_string(positionInfo.count));
        }
        uvs = decodeAccessor(doc, info, "TEXCOORD_0 of " + where);
    }

    // --- Vertex indices in glTF order ---
    std::vector<uint32_t> source;
    if (primitive.contains("indices"))
    {
        const int64_t indexAccessor = primitive.at("indices").get<int64_t>();
        const AccessorInfo info = inspectAccessor(
            doc, indexAccessor, "SCALAR", kMeshIndexFormats, "indices", kMeshRule);
        if (static_cast<uint64_t>(info.count) > 3 * doc.limits.maxTriangles + 2)
        {
            fail(doc.path,
                 where + " has " + std::to_string(info.count)
                     + " indices, more than maxTriangles allows");
        }
        // glTF forbids byteStride on an index view. It is an error here rather than
        // a guess at the intended layout.
        const Json & accessor = doc.root.at("accessors").at(static_cast<size_t>(indexAccessor));
        if (accessor.contains("bufferView"))
        {
            const Json & view = arrayElement(doc,
                                             "bufferViews",
                                             accessor.at("bufferView").get<int64_t>(),
                                             where);
            if (view.contains("byteStride"))
            {
                fail(doc.path,
                     where + ": the index bufferView has a byteStride, which the glTF spec "
                             "forbids");
            }
        }
        source = decodeUnsignedAccessor(doc, info, "indices of " + where);
        for (uint32_t index : source)
        {
            if (index >= vertexCount)
            {
                fail(doc.path,
                     where + ": index " + std::to_string(index) + " is outside the "
                         + std::to_string(vertexCount) + " vertices of POSITION");
            }
        }
    }
    else
    {
        source.resize(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i)
        {
            source[i] = static_cast<uint32_t>(i);
        }
    }

    // --- Triangulate (local vertex indices) ---
    std::vector<uint32_t> triangles;
    const size_t n = source.size();
    if (mode == kModeTriangles)
    {
        if (n % 3 != 0)
        {
            doc.warnings.warn("GltfReader: " + where + " has " + std::to_string(n)
                              + " indices, not a multiple of 3; the trailing ones are dropped");
        }
        triangles.assign(source.begin(), source.begin() + static_cast<ptrdiff_t>(n / 3 * 3));
    }
    else if (mode == kModeTriangleStrip)
    {
        for (size_t k = 0; k + 2 < n; ++k)
        {
            // Every other triangle swaps its first two vertices to keep the winding.
            const bool odd = (k % 2) != 0;
            triangles.push_back(source[odd ? k + 1 : k]);
            triangles.push_back(source[odd ? k : k + 1]);
            triangles.push_back(source[k + 2]);
        }
    }
    else
    {
        for (size_t k = 1; k + 1 < n; ++k)
        {
            triangles.push_back(source[0]);
            triangles.push_back(source[k]);
            triangles.push_back(source[k + 1]);
        }
    }
    if (triangles.empty())
    {
        doc.warnings.warn("GltfReader: " + where
                          + " has fewer than 3 vertices; it has no triangles");
        return;
    }

    const uint64_t triangleCount = triangles.size() / 3;
    if (static_cast<uint64_t>(scene.indices.size()) / 3 + triangleCount > doc.limits.maxTriangles)
    {
        fail(doc.path,
             "more than maxTriangles (" + std::to_string(doc.limits.maxTriangles)
                 + ") triangles are used (at " + where + ")");
    }
    // Without normals every triangle gets its own three vertices (flat shading).
    const uint64_t addedVertices = hasNormals ? vertexCount : triangles.size();
    if (static_cast<uint64_t>(scene.vertices.size()) + addedVertices > doc.limits.maxVertices)
    {
        fail(doc.path,
             "more than maxVertices (" + std::to_string(doc.limits.maxVertices)
                 + ") vertices are used (at " + where + ")");
    }

    const uint32_t material = primitive.contains("material")
                                  ? materialIndex(ctx, primitive.at("material").get<int64_t>())
                                  : defaultMaterialIndex(ctx);

    MeshPrimitive out{};
    out.firstIndex = static_cast<uint32_t>(scene.indices.size());
    out.material = material;
    out.baseVertex = static_cast<uint32_t>(scene.vertices.size());

    auto uvAt = [&uvs, hasUv](size_t v) -> std::array<float, 2>
    {
        return hasUv ? std::array<float, 2>{uvs[v * 2], uvs[v * 2 + 1]}
                     : std::array<float, 2>{0.0f, 0.0f};
    };
    auto positionAt = [&positions](uint32_t v) -> glm::dvec3
    {
        return glm::dvec3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    };

    if (!hasNormals)
    {
        // Flat shading: the face normal is copied to each corner.
        for (size_t t = 0; t < triangles.size() / 3; ++t)
        {
            const uint32_t a = triangles[t * 3];
            const uint32_t b = triangles[t * 3 + 1];
            const uint32_t c = triangles[t * 3 + 2];
            glm::dvec3 face =
                glm::cross(positionAt(b) - positionAt(a), positionAt(c) - positionAt(a));
            const double length = glm::length(face);
            glm::vec3 normal(0.0f, 0.0f, 1.0f); // a degenerate triangle has no face normal
            if (std::isfinite(length) && length > 0.0)
            {
                normal = glm::vec3(face / length);
            }
            const uint32_t corners[3] = {a, b, c};
            for (uint32_t corner : corners)
            {
                const std::array<float, 2> uv = uvAt(corner);
                MeshVertex vertex{};
                vertex.position[0] = positions[corner * 3];
                vertex.position[1] = positions[corner * 3 + 1];
                vertex.position[2] = positions[corner * 3 + 2];
                vertex.normal[0] = normal.x;
                vertex.normal[1] = normal.y;
                vertex.normal[2] = normal.z;
                vertex.uv0[0] = uv[0];
                vertex.uv0[1] = uv[1];
                scene.vertices.push_back(vertex);
            }
        }
        out.indexCount = static_cast<uint32_t>(triangles.size());
        for (size_t i = 0; i < triangles.size(); ++i)
        {
            scene.indices.push_back(static_cast<uint32_t>(i));
        }
    }
    else
    {
        // Smooth normals: normalized when valid. A zero-length or non-finite normal is
        // repaired from the area-weighted face normals of its triangles.
        std::vector<glm::vec3> repaired(vertexCount);
        std::vector<uint8_t> bad(vertexCount, 0);
        bool anyBad = false;
        for (size_t v = 0; v < vertexCount; ++v)
        {
            const glm::vec3 n(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]);
            const float length2 = glm::dot(n, n);
            if (std::isfinite(length2) && length2 > 0.0f)
            {
                repaired[v] = glm::normalize(n);
            }
            else
            {
                bad[v] = 1;
                anyBad = true;
            }
        }
        if (anyBad)
        {
            std::vector<glm::dvec3> sums(vertexCount, glm::dvec3(0.0));
            for (size_t t = 0; t < triangles.size() / 3; ++t)
            {
                const uint32_t a = triangles[t * 3];
                const uint32_t b = triangles[t * 3 + 1];
                const uint32_t c = triangles[t * 3 + 2];
                const glm::dvec3 face =
                    glm::cross(positionAt(b) - positionAt(a), positionAt(c) - positionAt(a));
                for (uint32_t corner : {a, b, c})
                {
                    if (bad[corner])
                    {
                        sums[corner] += face;
                    }
                }
            }
            for (size_t v = 0; v < vertexCount; ++v)
            {
                if (!bad[v])
                {
                    continue;
                }
                const double length = glm::length(sums[v]);
                repaired[v] = (std::isfinite(length) && length > 0.0)
                                  ? glm::vec3(sums[v] / length)
                                  : glm::vec3(0.0f, 0.0f, 1.0f);
            }
            doc.warnings.warnOnce("repaired normals " + where,
                                  "GltfReader: " + where
                                      + " has zero-length or non-finite NORMAL values; they were "
                                        "recomputed from the faces");
        }
        scene.vertices.reserve(scene.vertices.size() + vertexCount);
        for (size_t v = 0; v < vertexCount; ++v)
        {
            const std::array<float, 2> uv = uvAt(v);
            MeshVertex vertex{};
            vertex.position[0] = positions[v * 3];
            vertex.position[1] = positions[v * 3 + 1];
            vertex.position[2] = positions[v * 3 + 2];
            vertex.normal[0] = repaired[v].x;
            vertex.normal[1] = repaired[v].y;
            vertex.normal[2] = repaired[v].z;
            vertex.uv0[0] = uv[0];
            vertex.uv0[1] = uv[1];
            scene.vertices.push_back(vertex);
        }
        out.indexCount = static_cast<uint32_t>(triangles.size());
        scene.indices.insert(scene.indices.end(), triangles.begin(), triangles.end());
    }
    scene.primitives.push_back(out);
}

// The MeshScene mesh for a glTF mesh, or -1 when it has no triangle primitives.
int64_t meshFor(MeshContext & ctx, int64_t meshIndex)
{
    const Json & mesh = arrayElement(ctx.doc, "meshes", meshIndex, "a node");
    int64_t & cached = ctx.meshes[static_cast<size_t>(meshIndex)];
    if (cached != kNotBuilt)
    {
        return cached;
    }
    cached = -1;
    const uint32_t first = static_cast<uint32_t>(ctx.scene.primitives.size());
    if (mesh.contains("primitives"))
    {
        const Json & primitives = mesh.at("primitives");
        for (size_t p = 0; p < primitives.size(); ++p)
        {
            appendTrianglePrimitive(ctx,
                                    primitives.at(p),
                                    "mesh " + std::to_string(meshIndex) + " primitive "
                                        + std::to_string(p));
        }
    }
    const uint32_t count = static_cast<uint32_t>(ctx.scene.primitives.size()) - first;
    if (count == 0)
    {
        return -1;
    }
    Mesh out;
    out.name = mesh.value("name", std::string());
    out.firstPrimitive = first;
    out.primitiveCount = count;
    cached = static_cast<int64_t>(ctx.scene.meshes.size());
    ctx.scene.meshes.push_back(out);
    return cached;
}

// Reads the triangle content of an already-opened document into `scene`.
void readMeshDocument(Document & doc, const Container & container, const fs::path & baseDir,
                      MeshScene & scene)
{
    checkRequiredExtensions(doc, kMeshRequiredExtensions);
    loadBuffers(doc, container, baseDir);

    const size_t meshCount = doc.root.contains("meshes") ? doc.root.at("meshes").size() : 0;
    const size_t materialCount =
        doc.root.contains("materials") ? doc.root.at("materials").size() : 0;
    const size_t textureCount = doc.root.contains("textures") ? doc.root.at("textures").size() : 0;
    MeshContext ctx{doc,
                    scene,
                    baseDir,
                    std::vector<int64_t>(meshCount, kNotBuilt),
                    std::vector<int64_t>(materialCount, kNotBuilt),
                    std::vector<int64_t>(textureCount, kNotBuilt)};
    buildSamplers(ctx);

    for (const Instance & instance : instantiateScene(doc))
    {
        const int64_t mesh = meshFor(ctx, instance.mesh);
        if (mesh < 0)
        {
            continue; // splat-only, or no primitives at all
        }
        for (int c = 0; c < 4; ++c)
        {
            for (int r = 0; r < 4; ++r)
            {
                if (!std::isfinite(instance.global[c][r]))
                {
                    fail(doc.path,
                         "node " + std::to_string(instance.node) + " has a non-finite transform");
                }
            }
        }
        MeshInstance out;
        out.objectToWorld = glm::mat4(instance.global);
        out.mesh = static_cast<uint32_t>(mesh);
        // Shear is allowed; a mirroring transform needs the winding flipped.
        const bool mirrored = glm::determinant(glm::dmat3(instance.global)) < 0.0;
        out.flags = kMeshInstanceVisible | (mirrored ? kMeshInstanceFlipWinding : 0u);
        scene.instances.push_back(out);
    }
}

} // namespace

std::shared_ptr<GaussianCloud> GltfReader::read(Device & device, const std::string & path)
{
    const std::filesystem::path filePath = std::filesystem::u8path(path);
    Document doc;
    doc.path = path;
    std::vector<uint8_t> file;
    Container container;
    try
    {
        openDocument(doc, filePath, file, container);
        return readDocument(device, doc, container, filePath.parent_path());
    }
    catch (const Json::exception & e)
    {
        // Wrong JSON types or missing required members surface here; name the
        // file rather than leaking a bare nlohmann message.
        fail(path, std::string("malformed glTF JSON: ") + e.what());
    }
}

std::shared_ptr<MeshScene> GltfReader::readMeshes(const std::string & path,
                                                  const MeshReadOptions & options)
{
    const std::filesystem::path filePath = std::filesystem::u8path(path);
    auto scene = std::make_shared<MeshScene>();
    Document doc;
    doc.path = path;
    doc.limits = options;
    doc.warnings = Warnings(&scene->warnings);
    std::vector<uint8_t> file;
    Container container;
    try
    {
        openDocument(doc, filePath, file, container);
        readMeshDocument(doc, container, filePath.parent_path(), *scene);
    }
    catch (const Json::exception & e)
    {
        fail(path, std::string("malformed glTF JSON: ") + e.what());
    }
    return scene;
}

SceneContents GltfReader::probeContents(const std::string & path)
{
    const std::filesystem::path filePath = std::filesystem::u8path(path);
    Document doc;
    doc.path = path;
    std::vector<uint8_t> file;
    Container container;
    SceneContents contents;
    try
    {
        // JSON only: buffers are not loaded, so this stays cheap on large files.
        openDocument(doc, filePath, file, container);
        for (const Instance & instance : instantiateScene(doc))
        {
            const Json & mesh = arrayElement(doc, "meshes", instance.mesh, "a node");
            if (!mesh.contains("primitives"))
            {
                continue;
            }
            for (const Json & primitive : mesh.at("primitives"))
            {
                if (primitive.contains("extensions")
                    && primitive.at("extensions").contains(kExtensionName))
                {
                    contents.splats = true;
                }
                else
                {
                    const int mode = primitive.value("mode", kModeTriangles);
                    if (mode == kModeTriangles || mode == kModeTriangleStrip
                        || mode == kModeTriangleFan)
                    {
                        contents.meshes = true;
                    }
                }
                if (contents.splats && contents.meshes)
                {
                    return contents;
                }
            }
        }
    }
    catch (const Json::exception & e)
    {
        fail(path, std::string("malformed glTF JSON: ") + e.what());
    }
    return contents;
}

} // namespace sabercat
