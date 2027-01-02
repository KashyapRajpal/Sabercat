// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Backward-gradient regression test.
//
// Hashes every gradient buffer the backward pass writes, probe by probe, over fixed seeded
// fixtures, and compares each row's hash with the stored constants in kExpected. It exists to prove
// that the backward gradients are bitwise unchanged across a rewrite of
// shaders/backward_rasterize.slang: run the same build with --dump under two SABERCAT_SHADER_DIR
// trees, then --compare the two directories (BIT-IDENTICAL means no bit changed).
//
// A row is one fixture and one depth mode. The row renders its fixture once with a Differentiable
// ForwardPass, then runs BackwardPass once per probe pixel. After each probe it reads back
// projectedGradients (all SABERCAT_PROJECTED_GRADIENT_FLOATS per Gaussian, pad slots included), then
// the GaussianCloud gradient streams (means, scales, rotations, opacities, SH, screenMeans), in that
// order. The probe streams are appended in probe order and hashed with FNV-1a 64.
//
// DETERMINISM ARGUMENT. The gradients are summed with fp32 atomics, which are order dependent in
// general, so every backward call here touches one pixel only:
//   - dL/dImage, and component 0 of dL/dDepth, are nonzero at exactly ONE probe pixel. Every other
//     pixel holds exactly +0.0f. Components 1..n-1 of dL/dDepth are garbage at every pixel, but
//     backward_rasterize reads component 0 only, so the garbage cannot reach a gradient.
//   - Within the probe pixel's thread each Gaussian is visited once, so it receives at most one
//     nonzero add per projectedGradients slot.
//   - Every other add is a product with an exact +0.0f, so it is +0 or -0. The buffer starts at +0
//     (vkCmdFillBuffer), and +0 + (+-0) = +0 and v + (+-0) = v, so the zero adds leave every slot
//     bitwise unchanged whatever their order.
//   - backward_project writes one Gaussian per thread from those slots, with no atomics.
// So every gradient buffer is bitwise reproducible on a given device and driver. A bit change after
// a kernel change is a change in the math or in its evaluation order.
//
// Probe pixels. F1: every 4th pixel. F2, F3 and F4a: the 16 pixels with the most contributors plus
// 64 seeded random pixels with contributors. F4b: the four stack centers plus 64 seeded random pixels
// with contributors. F5: every 4th pixel of tile 0 (64 probes, in the 16x16 row-major order, index % 4 == 0). Upstream values come from a fixed seed, drawn in
// probe order.
//
// Fixtures. The F1, F2 and F4a generators are copied from examples/backward_test/main.cpp, and the
// F3 generators from examples/forward_test/main.cpp. Draws inside one C++ expression follow the
// compiler's argument order, as backward_test does, so the stored hashes are for the reference
// toolchain. Host math is exact, or uses the exp and log that the copied sources already use.
//
// Stored hashes are checked only on the reference device (kReference). Elsewhere the determinism
// check still runs and the hash comparison is reported as [SKIP]. On a software device in an
// AddressSanitizer build only the rows in kSanitizerSubset run (each with its full two-run comparison),
// because all 50 exceed the CI timeout there.
//
// Usage:
//   sabercat_backward_regression_test                  run every row twice; check kExpected
//   sabercat_backward_regression_test --print          print the rows as kExpected entries
//   sabercat_backward_regression_test --dump DIR       write each row's float stream and index.txt
//   sabercat_backward_regression_test --compare A B    bitwise compare two --dump directories

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vulkan/vulkan.h>
#include <vma/vk_mem_alloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/backward_pass.h"
#include "sabercat/buffer.h"
#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/forward_pass.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/render_config.h"

#include "../common/cpu_splat_reference.h"
#include "../common/shader_dir.h"

using namespace sabercat;

namespace
{

using namespace sabercat::cpu_reference;

// The stored hashes. This table is the only place the expected output lives.
//
// If this test fails after an intentional change to backward numerics, re-run with --print to get the
// new hashes, update this table in the same commit, and add a 'Numerics' entry to CHANGELOG.md. A
// change that is not deliberate is a bug. A NONDETERMINISM line means two runs of the same row in one
// process disagreed, which is a driver, race or uninitialized-read problem.
constexpr const char * kPolicy =
    "If this test fails after an intentional change to backward numerics, re-run with --print to get "
    "the new hashes, update this table in the same commit, and add a 'Numerics' entry to CHANGELOG.md "
    "describing the change and its measured effect.";

struct ReferenceDevice
{
    const char * name;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t driverVersion;
};

// Recorded with --print on the reference machine (the same device as forward_regression_test).
constexpr ReferenceDevice kReference = {"NVIDIA GeForce RTX 5070 Ti", 0x10deu, 0x2c05u, 0x98960000u};

struct ExpectedHash
{
    const char * row;
    uint64_t hash;
};

// Rows in the order they run, recorded with --print on the reference device. A 0x0 entry is a placeholder
// that the test reports as a failure.
constexpr ExpectedHash kExpected[] = {
    {"f1_off_sh3.color", 0x6b33fbc2cc137247ULL},
    {"f1_off_sh3.depth1", 0x960b97c5fcbf39e7ULL},
    {"f1_off_sh3.depth2", 0x960b97c5fcbf39e7ULL},
    {"f1_off_sh3.depth4", 0x960b97c5fcbf39e7ULL},
    {"f1_off_sh3.depthonly", 0xe1abaec76ca5c590ULL},
    {"f1_aa_sh1.color", 0xbfa7a885762d16c2ULL},
    {"f1_aa_sh1.depth1", 0x1f88fae8789ecb86ULL},
    {"f1_aa_sh1.depth2", 0x1f88fae8789ecb86ULL},
    {"f1_aa_sh1.depth4", 0x1f88fae8789ecb86ULL},
    {"f1_aa_sh1.depthonly", 0x20af7350c7b13178ULL},
    {"f2_aa_sh3.color", 0x3dcb4056d557a833ULL},
    {"f2_aa_sh3.depth1", 0xf014b9a5557261cbULL},
    {"f2_aa_sh3.depth2", 0xf014b9a5557261cbULL},
    {"f2_aa_sh3.depth4", 0xf014b9a5557261cbULL},
    {"f2_aa_sh3.depthonly", 0x82745f179d6f1966ULL},
    {"f3_scatter97x61_off_sh3.color", 0x875b75e1118fef9fULL},
    {"f3_scatter97x61_off_sh3.depth1", 0x1824096fe433f843ULL},
    {"f3_scatter97x61_off_sh3.depth2", 0x1824096fe433f843ULL},
    {"f3_scatter97x61_off_sh3.depth4", 0x1824096fe433f843ULL},
    {"f3_scatter97x61_off_sh3.depthonly", 0x36cddc833ee61e8aULL},
    {"f3_scatter256_off_sh3.color", 0xb559997f5c450cd4ULL},
    {"f3_scatter256_off_sh3.depth1", 0x30c0a2e6a553405fULL},
    {"f3_scatter256_off_sh3.depth2", 0x30c0a2e6a553405fULL},
    {"f3_scatter256_off_sh3.depth4", 0x30c0a2e6a553405fULL},
    {"f3_scatter256_off_sh3.depthonly", 0x1c52be3e0ad5ca11ULL},
    {"f3_random5000_off_sh3.color", 0x23abca7274edde9dULL},
    {"f3_random5000_off_sh3.depth1", 0xb6a33c2203db8aa4ULL},
    {"f3_random5000_off_sh3.depth2", 0xb6a33c2203db8aa4ULL},
    {"f3_random5000_off_sh3.depth4", 0xb6a33c2203db8aa4ULL},
    {"f3_random5000_off_sh3.depthonly", 0x83ee280e8b83f37eULL},
    {"f3_random5000_aa_sh3.color", 0x81ae090886b7bdceULL},
    {"f3_random5000_aa_sh3.depth1", 0x093e400e6d188a02ULL},
    {"f3_random5000_aa_sh3.depth2", 0x093e400e6d188a02ULL},
    {"f3_random5000_aa_sh3.depth4", 0x093e400e6d188a02ULL},
    {"f3_random5000_aa_sh3.depthonly", 0xf2d5e80138e88c0aULL},
    {"f4a_cap_aa_sh3.color", 0x9427bc17089fa328ULL},
    {"f4a_cap_aa_sh3.depth1", 0x9931259a49678d6dULL},
    {"f4a_cap_aa_sh3.depth2", 0x9931259a49678d6dULL},
    {"f4a_cap_aa_sh3.depth4", 0x9931259a49678d6dULL},
    {"f4a_cap_aa_sh3.depthonly", 0xa1e5916ed13ee4ebULL},
    {"f4b_stack_off_sh3.color", 0x009ac407a88d0297ULL},
    {"f4b_stack_off_sh3.depth1", 0xda647aba039848caULL},
    {"f4b_stack_off_sh3.depth2", 0xda647aba039848caULL},
    {"f4b_stack_off_sh3.depth4", 0xda647aba039848caULL},
    {"f4b_stack_off_sh3.depthonly", 0x50470a1ace3a9c8eULL},
    {"f5_tile_off_sh3.color", 0x33a02ef5af3ebe2bULL},
    {"f5_tile_off_sh3.depth1", 0x7fa352e193991a0aULL},
    {"f5_tile_off_sh3.depth2", 0x7fa352e193991a0aULL},
    {"f5_tile_off_sh3.depth4", 0x7fa352e193991a0aULL},
    {"f5_tile_off_sh3.depthonly", 0x28351a817ccbb955ULL},
};

constexpr size_t kExpectedCount = sizeof(kExpected) / sizeof(kExpected[0]);

// One probe's stream: each buffer's floats for all Gaussians, in this order. perGaussian is the float
// count of one Gaussian in that buffer.
struct Segment
{
    const char * name;
    uint32_t perGaussian;
};

constexpr Segment kSegments[] = {
    {"projectedGradients", SABERCAT_PROJECTED_GRADIENT_FLOATS},
    {"means", 4},
    {"scales", 4},
    {"rotations", 4},
    {"opacities", 1},
    {"sh", static_cast<uint32_t>(4 * kShCoefficientsPerGaussian)},
    {"screenMeans", 4},
};

constexpr uint32_t floatsPerGaussian()
{
    uint32_t total = 0;
    for (const Segment & s : kSegments)
    {
        total += s.perGaussian;
    }
    return total;
}

constexpr uint32_t kFloatsPerGaussian = floatsPerGaussian();

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001b3ULL;

// FNV-1a 64 over the float bytes, least-significant byte first, so the hash does not depend on host
// byte order. Appending a block in turn gives the same value as one pass over the concatenated stream,
// so the stream never has to be held in memory (the F3 and F5 rows are ~150 MB each).
uint64_t fnv1a64Append(uint64_t hash, const float * values, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof bits);
        for (int shift = 0; shift < 32; shift += 8)
        {
            hash ^= static_cast<uint64_t>((bits >> shift) & 0xffu);
            hash *= kFnvPrime;
        }
    }
    return hash;
}

std::string hex64(uint64_t value)
{
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "0x%016llx", static_cast<unsigned long long>(value));
    return buffer;
}

// Identity of the device a pass runs on, as Vulkan reports it.
struct DeviceIdentity
{
    uint32_t vendorID = 0;
    uint32_t deviceID = 0;
    uint32_t driverVersion = 0;
    bool software = false;  // a CPU (software) Vulkan device, such as lavapipe
    std::string name;
};

DeviceIdentity identify(const Device & device)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device.physicalDevice(), &properties);
    DeviceIdentity id;
    id.vendorID = properties.vendorID;
    id.deviceID = properties.deviceID;
    id.driverVersion = properties.driverVersion;
    id.software = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    id.name = properties.deviceName;
    return id;
}

bool matchesReference(const DeviceIdentity & id)
{
    return id.vendorID == kReference.vendorID && id.deviceID == kReference.deviceID
           && id.driverVersion == kReference.driverVersion;
}

// True in an AddressSanitizer build, where the rows run an order of magnitude slower.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAddressSanitizerBuild = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kAddressSanitizerBuild = true;
#else
constexpr bool kAddressSanitizerBuild = false;
#endif
#else
constexpr bool kAddressSanitizerBuild = false;
#endif

// The rows a software device runs in a sanitizer build (the full 50 take longer than the CI timeout
// there). One row per fixture, so every fixture shape, both antialiasing settings, SH degrees 1 and 3,
// odd and large sizes, the 5000-Gaussian rotated camera, the alpha cap, the stacks and the dense tile
// (more than 1024 contributors) are covered, and the modes rotate so every depth layout (none, 1, 2, 4)
// and the depth-only mode (no color gradient) each run at least twice. Each row keeps its full
// two-run comparison. A GPU or a non-sanitizer build runs all rows.
constexpr const char * kSanitizerSubset[] = {
    "f1_off_sh3.color",
    "f1_aa_sh1.depth1",
    "f2_aa_sh3.depth2",
    "f3_scatter97x61_off_sh3.depth4",
    "f3_scatter256_off_sh3.depthonly",
    "f3_random5000_off_sh3.depth1",
    "f3_random5000_aa_sh3.depth2",
    "f4a_cap_aa_sh3.depth4",
    "f4b_stack_off_sh3.depthonly",
    "f5_tile_off_sh3.color",
};
constexpr size_t kSanitizerSubsetCount = sizeof(kSanitizerSubset) / sizeof(kSanitizerSubset[0]);

bool inSanitizerSubset(const std::string & row)
{
    for (const char * name : kSanitizerSubset)
    {
        if (row == name)
        {
            return true;
        }
    }
    return false;
}

// ---- Fixture generators ----

// keep in sync with examples/backward_test/main.cpp (Params, Lcg, quantizeToFloat, randomScene)

// Deterministic LCG in [-1, 1].
struct Lcg
{
    uint32_t state;
    double next()
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<double>(state >> 8) / 8388608.0 - 1.0;
    }
};

constexpr int kCoeffs = static_cast<int>(kShCoefficients);

struct Params
{
    glm::dvec3 position;
    glm::dvec3 scale;
    glm::dvec4 rotation; // xyzw, as stored (normalized at the base point)
    double opacity;
    glm::dvec3 sh[kCoeffs];
};

void quantizeToFloat(std::vector<Params> & params)
{
    // The GPU sees float parameters; start from the identical values.
    for (Params & p : params)
    {
        p.position = glm::dvec3(glm::vec3(p.position));
        p.scale = glm::dvec3(glm::vec3(p.scale));
        p.rotation = glm::dvec4(glm::vec4(p.rotation));
        p.opacity = static_cast<double>(static_cast<float>(p.opacity));
        for (glm::dvec3 & c : p.sh)
        {
            c = glm::dvec3(glm::vec3(c));
        }
    }
}

// keep in sync with examples/backward_test/main.cpp (randomScene)
// Scene of `count` pseudo-random Gaussians after two fixtures, placed in camera space like the
// hand-built cases. Index 0 sits just beyond kMinDepth (0.2). Index 1 is centered 0.5 in front of the
// camera with 3-sigma reaching 1.2.
std::vector<Params> randomScene(const glm::mat4 & cameraToWorld, uint32_t count, uint32_t seed)
{
    auto world = [&](double x, double y, double depth)
    {
        glm::vec4 w = cameraToWorld * glm::vec4(static_cast<float>(x), static_cast<float>(y),
                                                static_cast<float>(-depth), 1.0f);
        return glm::dvec3(w);
    };
    Lcg rng{seed};
    auto unit = [&]() { return 0.5 * (rng.next() + 1.0); }; // [0, 1)
    const glm::dvec4 identity(0.0, 0.0, 0.0, 1.0);

    std::vector<Params> params;
    params.push_back({world(0.02, 0.0, 0.25), {0.05, 0.05, 0.05}, identity, 0.5, {}});
    params.push_back({world(0.0, 0.0, 0.5), {0.4, 0.4, 0.4}, identity, 0.6, {}});
    for (uint32_t i = 0; i < count; ++i)
    {
        Params p{};
        const double depth = 1.0 + 4.0 * unit();
        const double x = depth * 0.6 * (2.0 * unit() - 1.0);
        const double y = depth * 0.45 * (2.0 * unit() - 1.0);
        p.position = world(x, y, depth);
        p.scale = glm::dvec3(0.03 + 0.25 * unit(), 0.03 + 0.25 * unit(), 0.03 + 0.25 * unit());
        p.rotation = glm::normalize(glm::dvec4(rng.next(), rng.next(), rng.next(), rng.next()));
        p.opacity = 0.1 + 0.8 * unit();
        for (int k = 0; k < kCoeffs; ++k)
        {
            const double scale = k == 0 ? 0.6 : 0.15;
            const double r = rng.next();
            const double g = rng.next();
            const double b = rng.next();
            p.sh[k] = glm::dvec3(r, g, b) * scale;
        }
        params.push_back(p);
    }
    return params;
}

// keep in sync with examples/backward_test/main.cpp (main(): the 8-Gaussian scene)
// The 8-Gaussian scene of backward_test's main(), before quantizeToFloat.
std::vector<Params> buildF1Params(const glm::mat4 & cameraToWorld)
{
    auto world = [&](double x, double y, double depth)
    {
        glm::vec4 w = cameraToWorld * glm::vec4(static_cast<float>(x), static_cast<float>(y),
                                                static_cast<float>(-depth), 1.0f);
        return glm::dvec3(w);
    };
    auto quat = [](double x, double y, double z, double w)
    { return glm::normalize(glm::dvec4(x, y, z, w)); };

    std::vector<Params> params(8);
    // 0: large, anisotropic, rotated -- the bread-and-butter case.
    params[0] = {world(0.0, 0.0, 4.0), {0.45, 0.25, 0.3}, quat(0.2, 0.3, 0.1, 0.9), 0.7, {}};
    // 1: red channel deliberately clamped high (DC red 3.0 -> raw > 1).
    params[1] = {world(0.6, 0.3, 3.2), {0.15, 0.4, 0.2}, quat(-0.3, 0.1, 0.4, 0.85), 0.6, {}};
    // 2: sub-pixel (true sigma ~0.1px).
    params[2] = {world(-0.9, -0.5, 4.5), {0.008, 0.008, 0.008}, quat(0.0, 0.0, 0.0, 1.0), 0.8, {}};
    // 3: center at x/z = 0.8 > 0.65, so the Jacobian clamp is active.
    params[3] = {world(3.2, 0.2, 4.0), {0.6, 0.35, 0.3}, quat(0.05, 0.02, 0.1, 1.0), 0.75, {}};
    // 4-7: a stack on one spot: three near-opaque (alpha clamps at 0.99) and one behind them.
    const double stackOpacity[4] = {0.999, 0.998, 0.997, 0.9};
    for (int i = 0; i < 4; ++i)
    {
        double depth = 3.6 + 0.2 * i;
        params[4 + i] = {world(-0.3 * depth + 0.01 * i, 0.225 * depth - 0.01 * i, depth),
                         {0.25 + 0.02 * i, 0.22, 0.2},
                         quat(0.1 * i, 0.05, -0.05 * i, 1.0),
                         stackOpacity[i],
                         {}};
    }
    Lcg rng{12345u};
    for (Params & p : params)
    {
        for (int k = 0; k < kCoeffs; ++k)
        {
            double scale = k == 0 ? 0.6 : 0.15; // keeps colors inside (0,1)
            p.sh[k] = glm::dvec3(rng.next(), rng.next(), rng.next()) * scale;
        }
    }
    params[1].sh[0].x = 3.0;
    return params;
}

// The float view of the double parameters, in the layout the cloud uploads.
std::vector<SyntheticGaussian> toSynthetic(const std::vector<Params> & params)
{
    std::vector<SyntheticGaussian> out;
    out.reserve(params.size());
    for (const Params & p : params)
    {
        SyntheticGaussian g;
        g.position = glm::vec3(p.position);
        g.scale = glm::vec3(p.scale);
        g.rotation = glm::vec4(p.rotation);
        g.opacity = static_cast<float>(p.opacity);
        g.sh0 = glm::vec3(p.sh[0]);
        for (int k = 1; k < kCoeffs; ++k)
        {
            g.shRest[k - 1] = glm::vec3(p.sh[k]);
        }
        out.push_back(g);
    }
    return out;
}

// keep in sync with examples/backward_test/main.cpp (the camera of main())
glm::mat4 fixtureCameraToWorld()
{
    return glm::translate(glm::mat4(1.0f), glm::vec3(0.3f, -0.2f, 2.0f))
           * glm::rotate(glm::mat4(1.0f), 0.15f, glm::vec3(0.0f, 1.0f, 0.0f))
           * glm::rotate(glm::mat4(1.0f), -0.1f, glm::vec3(1.0f, 0.0f, 0.0f));
}

// keep in sync with examples/forward_test/main.cpp (SplitMix)
// splitmix64: a fixed, compiler-independent generator.
class SplitMix
{
  public:
    explicit SplitMix(uint64_t seed) : m_state(seed) {}

    uint64_t next()
    {
        uint64_t z = (m_state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    // Uniform in [lo, hi).
    double uniform(double lo, double hi)
    {
        const double unit = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * unit;
    }

    // Log-uniform in [lo, hi).
    double logUniform(double lo, double hi)
    {
        return std::exp(uniform(std::log(lo), std::log(hi)));
    }

  private:
    uint64_t m_state;
};

// keep in sync with examples/forward_test/main.cpp (makeCamera, rigidWorldToCamera)
CpuCamera makeCamera(const glm::mat4 & worldToCamera, float fx, float fy, float cx, float cy, uint32_t width,
                     uint32_t height)
{
    CpuCamera cam;
    cam.worldToCamera = worldToCamera;
    cam.cameraPosition = glm::vec3(glm::inverse(worldToCamera) * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    cam.fx = fx;
    cam.fy = fy;
    cam.cx = cx;
    cam.cy = cy;
    cam.width = width;
    cam.height = height;
    return cam;
}

// Rigid world-to-camera transform: rotate by `angle` about `axis`, then translate.
glm::mat4 rigidWorldToCamera(const glm::vec3 & axis, float angle, const glm::vec3 & translation)
{
    const glm::mat4 rotation = glm::mat4_cast(glm::angleAxis(angle, glm::normalize(axis)));
    return glm::translate(glm::mat4(1.0f), translation) * rotation;
}

// keep in sync with examples/forward_test/main.cpp (randomUnitQuaternion, makeScatteredScene)
glm::vec4 randomUnitQuaternion(SplitMix & rng)
{
    for (;;)
    {
        const double x = rng.uniform(-1.0, 1.0);
        const double y = rng.uniform(-1.0, 1.0);
        const double z = rng.uniform(-1.0, 1.0);
        const double w = rng.uniform(-1.0, 1.0);
        const double norm2 = x * x + y * y + z * z + w * w;
        if (norm2 > 0.04 && norm2 <= 1.0)
        {
            const double norm = std::sqrt(norm2);
            return glm::vec4(static_cast<float>(x / norm), static_cast<float>(y / norm),
                             static_cast<float>(z / norm), static_cast<float>(w / norm));
        }
    }
}

// Scatters `count` Gaussians so each lands on a random pixel of `cam`. Depth is log-uniform; the
// projected sigma is log-uniform over [sigmaMinPx, sigmaMaxPx]. `randomShape` adds random rotations
// and per-axis scale factors; otherwise each Gaussian is isotropic.
std::vector<SyntheticGaussian> makeScatteredScene(SplitMix & rng, const CpuCamera & cam, uint32_t count,
                                                  double depthMin, double depthMax, double sigmaMinPx,
                                                  double sigmaMaxPx, bool randomShape)
{
    const glm::mat4 cameraToWorld = glm::inverse(cam.worldToCamera);
    std::vector<SyntheticGaussian> scene(count);
    for (SyntheticGaussian & g : scene)
    {
        const double depth = rng.logUniform(depthMin, depthMax);
        const double u = rng.uniform(-0.1 * cam.width, 1.1 * cam.width);
        const double v = rng.uniform(-0.1 * cam.height, 1.1 * cam.height);
        const glm::vec3 local(static_cast<float>((u - cam.cx) * depth / cam.fx),
                              static_cast<float>((cam.cy - v) * depth / cam.fy),
                              static_cast<float>(-depth));
        g.position = glm::vec3(cameraToWorld * glm::vec4(local, 1.0f));

        const double sigma = rng.logUniform(sigmaMinPx, sigmaMaxPx);
        const double base = sigma * depth / cam.fx;
        g.scale = glm::vec3(static_cast<float>(base));
        g.rotation = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
        if (randomShape)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                g.scale[axis] = static_cast<float>(base * rng.logUniform(0.4, 2.5));
            }
            g.rotation = randomUnitQuaternion(rng);
        }

        g.opacity = static_cast<float>(rng.uniform(0.05, 0.95));
        g.sh0 = glm::vec3(static_cast<float>(rng.uniform(-0.8, 0.8)),
                          static_cast<float>(rng.uniform(-0.8, 0.8)),
                          static_cast<float>(rng.uniform(-0.8, 0.8)));
        for (int k = 0; k < kShCoefficientsPerGaussian - 1; ++k)
        {
            g.shRest[k] = glm::vec3(static_cast<float>(rng.uniform(-0.12, 0.12)),
                                    static_cast<float>(rng.uniform(-0.12, 0.12)),
                                    static_cast<float>(rng.uniform(-0.12, 0.12)));
        }
    }
    return scene;
}

// keep in sync with examples/forward_test/main.cpp (uploadScene, makeUniforms)
// Uploads the scene and creates the gradient buffers, as backward_test's uploadParams does.
void uploadScene(GaussianCloud & cloud, const std::vector<SyntheticGaussian> & scene)
{
    cloud.initialize(scene.size());
    for (size_t i = 0; i < scene.size(); ++i)
    {
        const SyntheticGaussian & g = scene[i];
        cloud.positions()[i] = glm::vec4(g.position, 0.0f);
        cloud.scales()[i] = glm::vec4(g.scale, 0.0f);
        cloud.rotations()[i] = g.rotation;
        cloud.opacities()[i] = g.opacity;
        glm::vec3 packed[kShCoefficientsPerGaussian];
        packSHCoefficients(g, packed);
        for (int k = 0; k < kShCoefficientsPerGaussian; ++k)
        {
            cloud.shCoefficients()[i * kShCoefficientsPerGaussian + k] = glm::vec4(packed[k], 0.0f);
        }
    }
    cloud.uploadToGPU();
    cloud.ensureGradientBuffers();
}

CameraUniforms makeUniforms(const CpuCamera & cam, uint32_t gaussianCount)
{
    CameraUniforms u{};
    u.worldToCamera = cam.worldToCamera;
    u.fx = cam.fx;
    u.fy = cam.fy;
    u.cx = cam.cx;
    u.cy = cam.cy;
    u.imageWidth = cam.width;
    u.imageHeight = cam.height;
    u.tilesX = cam.tilesX();
    u.tilesY = cam.tilesY();
    u.gaussianCount = gaussianCount;
    u.shDegree = cam.shDegree;
    u.renderFlags = cam.antialiased ? kRenderFlagAntialiased : 0u;
    u.cameraPositionWorld = glm::vec4(cam.cameraPosition, 0.0f);
    return u;
}

// A camera with the fixtures' cameraToWorld (the backward_test pose), its own intrinsics and flags.
CpuCamera offsetCamera(const glm::mat4 & cameraToWorld, uint32_t width, uint32_t height, float fx, float fy,
                       float cx, float cy, bool antialiased, uint32_t shDegree)
{
    CpuCamera cam = makeCamera(glm::inverse(cameraToWorld), fx, fy, cx, cy, width, height);
    cam.cameraPosition = glm::vec3(cameraToWorld[3]);
    cam.antialiased = antialiased;
    cam.shDegree = shDegree;
    return cam;
}

// ---- Fixtures and probe plans ----

// Which pixels a row's backward calls probe. With a stride, every pixel with index % stride == 0.
// Otherwise: the `leading` pixels in order, then the topCount pixels with the most contributors
// (ties: lower index), then randomCount seeded pixels with contributors, no pixel twice.
struct ProbePlan
{
    uint32_t stride = 0;
    std::vector<uint32_t> leading;
    uint32_t topCount = 0;
    uint32_t randomCount = 0;
    uint32_t seed = 0;
};

struct Fixture
{
    const char * tag;
    CpuCamera camera;
    std::vector<SyntheticGaussian> gaussians;
    ProbePlan probes;
    bool multiContributor = false;  // some probe must have two or more contributors
    uint32_t requireMaxContrib = 0; // some probe must have more contributors than this, and one more than 1024
};

Fixture makeFixture(const char * tag, const CpuCamera & camera, std::vector<SyntheticGaussian> gaussians,
                    ProbePlan probes)
{
    Fixture f;
    f.tag = tag;
    f.camera = camera;
    f.gaussians = std::move(gaussians);
    f.probes = std::move(probes);
    return f;
}

// F4b: four stacks of three Gaussians, each stack centered on one of these pixels (u, v).
constexpr uint32_t kStackPixels[4][2] = {{16, 16}, {48, 16}, {16, 48}, {48, 48}};
constexpr uint32_t kStackWidth = 64;

std::vector<uint32_t> stackCenterPixels()
{
    std::vector<uint32_t> pixels;
    for (const auto & uv : kStackPixels)
    {
        pixels.push_back(uv[1] * kStackWidth + uv[0]);
    }
    return pixels;
}

// F4b: per stack, a translucent Gaussian at depth 3.0 and one at 3.2 in front, and a clamped one
// (opacity 0.999, above the 0.99 cap) at 3.5 behind. Each is isotropic with a projected sigma of 2 px,
// so the stacks do not overlap. Gaussian 3s and 3s+1 are the fronts, 3s+2 the behind.
std::vector<SyntheticGaussian> buildStacks()
{
    struct Layer
    {
        float depth;
        float opacity;
        glm::vec3 color;
    };
    const Layer layers[3] = {{3.0f, 0.3f, glm::vec3(0.4f, -0.2f, 0.1f)},
                             {3.2f, 0.3f, glm::vec3(-0.1f, 0.3f, 0.2f)},
                             {3.5f, 0.999f, glm::vec3(0.2f, 0.2f, -0.3f)}};
    std::vector<SyntheticGaussian> out;
    for (const auto & uv : kStackPixels)
    {
        for (const Layer & layer : layers)
        {
            SyntheticGaussian g;
            const float d = layer.depth;
            const float u = static_cast<float>(uv[0]);
            const float v = static_cast<float>(uv[1]);
            g.position = glm::vec3((u - 32.0f) * d / 64.0f, (32.0f - v) * d / 64.0f, -d);
            g.scale = glm::vec3(2.0f * d / 64.0f);
            g.rotation = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            g.opacity = layer.opacity;
            g.sh0 = layer.color;
            out.push_back(g);
        }
    }
    return out;
}

// F5: 1600 isotropic Gaussians stacked over pixel (8, 8) of a 32x32 image, at distinct depths. Each
// has a projected sigma near 25 px, so over tile 0 each has alpha of at least 1/255 and nearly every
// pixel blends all 1600. Lcg draws are separate statements, so their order is fixed.
std::vector<SyntheticGaussian> buildDenseTile()
{
    std::vector<SyntheticGaussian> out;
    Lcg rng{2026u};
    auto unit = [&]() { return 0.5 * (rng.next() + 1.0); }; // [0, 1)
    for (uint32_t i = 0; i < 1600; ++i)
    {
        const double jitterX = 0.05 * (2.0 * unit() - 1.0);
        const double jitterY = 0.05 * (2.0 * unit() - 1.0);
        const double opacity = 0.0045 + 0.001 * unit();
        const double d = 2.0 + 0.001 * static_cast<double>(i);
        const double u = 8.0 + jitterX;
        const double v = 8.0 + jitterY;
        const glm::vec3 local(static_cast<float>((u - 16.0) * d / 32.0),
                              static_cast<float>((16.0 - v) * d / 32.0), static_cast<float>(-d));
        SyntheticGaussian g;
        g.position = local;
        g.scale = glm::vec3(static_cast<float>(25.0 * d / 32.0));
        g.rotation = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
        g.opacity = static_cast<float>(opacity);
        const double r = 0.3 * (2.0 * unit() - 1.0);
        const double green = 0.3 * (2.0 * unit() - 1.0);
        const double blue = 0.3 * (2.0 * unit() - 1.0);
        g.sh0 = glm::vec3(static_cast<float>(r), static_cast<float>(green), static_cast<float>(blue));
        out.push_back(g);
    }
    return out;
}

// keep in sync with examples/forward_test/main.cpp (checkImageSizes): a scattered scene of 300
// Gaussians at size w x h, with the same seed and focal-length rule.
Fixture scatterFixture(const char * tag, uint32_t w, uint32_t h, uint32_t probeSeed)
{
    SplitMix rng(0x51CE5ull + w * 131u + h);
    const float focal = 0.9f * static_cast<float>(std::max(w, h));
    const CpuCamera cam = makeCamera(glm::mat4(1.0f), focal, focal, 0.5f * w, 0.5f * h, w, h);
    const double sigmaMax = 0.1 * std::max(w, h) + 4.0;
    const auto scene = makeScatteredScene(rng, cam, 300, 1.0, 8.0, 0.3, sigmaMax, false);
    ProbePlan plan;
    plan.topCount = 16;
    plan.randomCount = 64;
    plan.seed = probeSeed;
    return makeFixture(tag, cam, scene, plan);
}

// Every fixture, built once. The F3 random scene is shared by its two compensation settings.
std::vector<Fixture> buildFixtures()
{
    std::vector<Fixture> fixtures;
    const glm::mat4 cameraToWorld = fixtureCameraToWorld();

    // F1: the 8-Gaussian scene, 60x44. Every 4th pixel (660 probes).
    std::vector<Params> f1 = buildF1Params(cameraToWorld);
    quantizeToFloat(f1);
    const std::vector<SyntheticGaussian> f1Gaussians = toSynthetic(f1);
    ProbePlan f1Stride;
    f1Stride.stride = 4;
    fixtures.push_back(makeFixture("f1_off_sh3", offsetCamera(cameraToWorld, 60, 44, 60.0f, 58.0f, 30.0f, 22.0f,
                                                              false, kShDegree),
                                   f1Gaussians, f1Stride));
    fixtures.push_back(makeFixture("f1_aa_sh1", offsetCamera(cameraToWorld, 60, 44, 60.0f, 58.0f, 30.0f, 22.0f,
                                                             true, 1),
                                   f1Gaussians, f1Stride));

    // F2: the 202-Gaussian random scene, 60x44, compensation on, SH degree 3.
    std::vector<Params> f2 = randomScene(cameraToWorld, 200, 4242u);
    quantizeToFloat(f2);
    const std::vector<SyntheticGaussian> f2Gaussians = toSynthetic(f2);
    ProbePlan f2Plan;
    f2Plan.topCount = 16;
    f2Plan.randomCount = 64;
    f2Plan.seed = 101u;
    Fixture f2Fixture = makeFixture("f2_aa_sh3", offsetCamera(cameraToWorld, 60, 44, 60.0f, 58.0f, 30.0f, 22.0f,
                                                              true, kShDegree),
                                    f2Gaussians, f2Plan);
    f2Fixture.multiContributor = true;
    fixtures.push_back(f2Fixture);

    // F3: scattered scenes at two sizes, and the 5000-Gaussian rotated-camera scene.
    fixtures.push_back(scatterFixture("f3_scatter97x61_off_sh3", 97, 61, 103u));
    fixtures.push_back(scatterFixture("f3_scatter256_off_sh3", 256, 256, 104u));
    {
        SplitMix rng(0x5ABE12CA7ull);
        CpuCamera cam = makeCamera(rigidWorldToCamera(glm::vec3(1.0f, 2.0f, 3.0f), 0.4f,
                                                      glm::vec3(0.3f, -0.5f, 1.0f)),
                                   520.0f, 488.0f, 131.5f, 118.25f, 256, 240);
        const auto scene = makeScatteredScene(rng, cam, 5000, 1.5, 30.0, 0.3, 60.0, true);
        ProbePlan plan;
        plan.topCount = 16;
        plan.randomCount = 64;
        plan.seed = 105u;
        fixtures.push_back(makeFixture("f3_random5000_off_sh3", cam, scene, plan));
        cam.antialiased = true;
        plan.seed = 106u;
        fixtures.push_back(makeFixture("f3_random5000_aa_sh3", cam, scene, plan));
    }

    // F4a: the F2 scene with every 4th Gaussian's opacity at 0.999, above the 0.99 alpha cap.
    std::vector<SyntheticGaussian> f4a = f2Gaussians;
    for (size_t i = 0; i < f4a.size(); i += 4)
    {
        f4a[i].opacity = 0.999f;
    }
    ProbePlan f4aPlan;
    f4aPlan.topCount = 16;
    f4aPlan.randomCount = 64;
    f4aPlan.seed = 102u;
    Fixture f4aFixture = makeFixture("f4a_cap_aa_sh3", offsetCamera(cameraToWorld, 60, 44, 60.0f, 58.0f, 30.0f,
                                                                    22.0f, true, kShDegree),
                                     f4a, f4aPlan);
    f4aFixture.multiContributor = false;
    fixtures.push_back(f4aFixture);

    // F4b: the stack scene, 64x64, identity camera; the four stack centers, then 64 random pixels.
    ProbePlan stackPlan;
    stackPlan.leading = stackCenterPixels();
    stackPlan.randomCount = 64;
    stackPlan.seed = 107u;
    fixtures.push_back(makeFixture("f4b_stack_off_sh3",
                                   makeCamera(glm::mat4(1.0f), 64.0f, 64.0f, 32.0f, 32.0f, 64, 64),
                                   buildStacks(), stackPlan));

    // F5: the dense tile, 32x32, identity camera; every 4th of the 256 pixels of tile 0 (the 16x16
    // row-major index is a multiple of 4; (8, 8) is index 136, so the max nContrib check still sees it).
    ProbePlan tilePlan;
    for (uint32_t y = 0; y < 16; ++y)
    {
        for (uint32_t x = 0; x < 16; ++x)
        {
            if ((y * 16u + x) % 4u == 0)
            {
                tilePlan.leading.push_back(y * 32u + x);
            }
        }
    }
    Fixture f5Fixture = makeFixture("f5_tile_off_sh3",
                                    makeCamera(glm::mat4(1.0f), 32.0f, 32.0f, 16.0f, 16.0f, 32, 32),
                                    buildDenseTile(), tilePlan);
    f5Fixture.multiContributor = true;
    f5Fixture.requireMaxContrib = 1200;
    fixtures.push_back(f5Fixture);

    return fixtures;
}

const Fixture & findFixture(const std::vector<Fixture> & fixtures, const char * tag)
{
    for (const Fixture & f : fixtures)
    {
        if (std::strcmp(f.tag, tag) == 0)
        {
            return f;
        }
    }
    throw std::logic_error(std::string("no fixture named ") + tag);
}

// ---- Modes ----

// One row's depth mode. The layout sets the forward's depth output (and the dL/dDepth floats per
// pixel); the flags say which upstream gradients the row sends.
struct Mode
{
    const char * name;
    DepthLayout layout;
    bool rgbaGradient;
    bool depthGradient;
};

constexpr Mode kModes[] = {
    {"color", DepthLayout::None, true, false},
    {"depth1", DepthLayout::Depth, true, true},
    {"depth2", DepthLayout::DepthCoverage, true, true},
    {"depth4", DepthLayout::DepthCoverageFront, true, true},
    {"depthonly", DepthLayout::DepthCoverage, false, true},
};

// ---- Probe selection ----

std::vector<uint32_t> chooseProbes(const ProbePlan & plan, const std::vector<uint32_t> & state, uint32_t pixels)
{
    std::vector<uint32_t> out;
    if (plan.stride > 0)
    {
        for (uint32_t p = 0; p < pixels; p += plan.stride)
        {
            out.push_back(p);
        }
        return out;
    }

    out = plan.leading;
    const auto contains = [&out](uint32_t p) { return std::find(out.begin(), out.end(), p) != out.end(); };

    // Pixels with contributors, ranked by nContrib (most first), then by index.
    std::vector<uint32_t> ranked;
    for (uint32_t p = 0; p < pixels; ++p)
    {
        if (state[2 * static_cast<size_t>(p) + 1] > 0)
        {
            ranked.push_back(p);
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&state](uint32_t a, uint32_t b) { return state[2 * a + 1] > state[2 * b + 1]; });
    uint32_t added = 0;
    for (size_t i = 0; i < ranked.size() && added < plan.topCount; ++i)
    {
        if (!contains(ranked[i]))
        {
            out.push_back(ranked[i]);
            ++added;
        }
    }

    Lcg rng{plan.seed};
    added = 0;
    uint64_t attempts = 0;
    while (added < plan.randomCount)
    {
        if (++attempts > 100000000ull)
        {
            throw std::runtime_error("not enough pixels with contributors for the random probes");
        }
        const double unit = 0.5 * (rng.next() + 1.0); // [0, 1)
        const uint32_t p = std::min(static_cast<uint32_t>(unit * pixels), pixels - 1);
        if (state[2 * static_cast<size_t>(p) + 1] > 0 && !contains(p))
        {
            out.push_back(p);
            ++added;
        }
    }
    return out;
}

// ---- Passes ----

// A persistently mapped host-visible buffer that one probe's stream is copied into. One submit per
// probe then reads every gradient buffer, instead of one submit per buffer.
class StreamReadback
{
  public:
    StreamReadback(Device & device, VkDeviceSize bytes) : m_device(device), m_bytes(bytes)
    {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = bytes;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo info{};
        if (vmaCreateBuffer(device.allocator(), &bufferInfo, &allocInfo, &m_buffer, &m_allocation, &info) != VK_SUCCESS)
        {
            throw std::runtime_error("cannot create the gradient readback buffer");
        }
        m_mapped = info.pMappedData;
    }

    ~StreamReadback()
    {
        vmaDestroyBuffer(m_device.allocator(), m_buffer, m_allocation);
    }

    StreamReadback(const StreamReadback &) = delete;
    StreamReadback & operator=(const StreamReadback &) = delete;

    VkBuffer buffer() const
    {
        return m_buffer;
    }
    VkDeviceSize bytes() const
    {
        return m_bytes;
    }
    const void * mapped() const
    {
        return m_mapped;
    }
    // Makes the GPU's copy visible to the CPU before it is read.
    void invalidate() const
    {
        vmaInvalidateAllocation(m_device.allocator(), m_allocation, 0, m_bytes);
    }

  private:
    Device & m_device;
    VkDeviceSize m_bytes;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    void * m_mapped = nullptr;
};

// One forward record for one fixture and one depth layout, and the backward runs on it. The forward
// runs once here; each backwardProbe() is one backward run on that record.
class PassRig
{
  public:
    PassRig(Device & device, const Fixture & fixture, DepthLayout layout)
        : m_count(static_cast<uint32_t>(fixture.gaussians.size())),
          m_width(fixture.camera.width),
          m_height(fixture.camera.height),
          m_depthFloats(static_cast<uint32_t>(layout)),
          m_cloud(device),
          m_forward(device, fixture.camera.width, fixture.camera.height, testShaderDir(), layout),
          m_backward(device, testShaderDir()),
          m_readback(device, static_cast<VkDeviceSize>(m_count) * kFloatsPerGaussian * sizeof(float)),
          m_device(device)
    {
        uploadScene(m_cloud, fixture.gaussians);
        const size_t pixelCount = static_cast<size_t>(m_width) * m_height;
        m_rgba.assign(pixelCount * 4, 0.0f);
        m_depth.assign(pixelCount * m_depthFloats, 0.0f);
        // Components 1..n-1 of dL/dDepth: garbage at every pixel. The kernel reads component 0 only.
        Lcg garbage{77u};
        for (size_t p = 0; p < pixelCount; ++p)
        {
            for (uint32_t k = 1; k < m_depthFloats; ++k)
            {
                m_depth[p * m_depthFloats + k] = static_cast<float>(1000.0 * garbage.next());
            }
        }

        m_forward.run(m_cloud.views(), makeUniforms(fixture.camera, m_count), ForwardStage::Rasterize,
                      ForwardMode::Differentiable);
        m_state.resize(pixelCount * 2);
        m_forward.pixelState().download(m_state.data(), m_state.size() * sizeof(uint32_t));
    }

    PassRig(const PassRig &) = delete;
    PassRig & operator=(const PassRig &) = delete;

    uint32_t pixels() const
    {
        return m_width * m_height;
    }

    // (asuint(final T), nContrib) per pixel.
    const std::vector<uint32_t> & state() const
    {
        return m_state;
    }

    // One backward run with the upstream gradient nonzero at `pixel` only: rgba4 (4 floats) when
    // given, and depth1 (component 0 of dL/dDepth) when given. Nullptr means zero there. The pixel is
    // cleared afterwards, so the next call sees only its own upstream.
    void backwardProbe(uint32_t pixel, const float * rgba4, const float * depth1)
    {
        float * rgba = &m_rgba[static_cast<size_t>(pixel) * 4];
        if (rgba4 != nullptr)
        {
            std::memcpy(rgba, rgba4, 4 * sizeof(float));
        }
        if (m_depthFloats == 0)
        {
            m_backward.run(m_forward, m_rgba.data(), m_cloud.gradientViews());
        }
        else
        {
            float * depth = &m_depth[static_cast<size_t>(pixel) * m_depthFloats];
            if (depth1 != nullptr)
            {
                depth[0] = *depth1;
            }
            m_backward.run(m_forward, m_rgba.data(), m_depth.data(), m_cloud.gradientViews());
            depth[0] = 0.0f;
        }
        std::memset(rgba, 0, 4 * sizeof(float));
    }

    // The stream of the last backward run, in kSegments order: projectedGradients for all Gaussians,
    // then means, scales, rotations, opacities, sh, screenMeans. One submit copies every buffer's
    // bytes into the readback buffer; the streams are contiguous, so the bytes are the stream.
    void readStream(std::vector<float> & out)
    {
        const VkDeviceSize n = m_count;
        const CanonicalGaussianGradientViews views = m_cloud.gradientViews();
        struct Region
        {
            VkBuffer buffer;
            VkDeviceSize offset;
            VkDeviceSize bytes;
        };
        const Region regions[] = {
            {m_backward.projectedGradients().handle(), 0, n * SABERCAT_PROJECTED_GRADIENT_FLOATS * sizeof(float)},
            {views.means.buffer, views.means.offset, n * 16},
            {views.scales.buffer, views.scales.offset, n * 16},
            {views.rotations.buffer, views.rotations.offset, n * 16},
            {views.opacity.buffer, views.opacity.offset, n * 4},
            {views.shCoefficients.buffer, views.shCoefficients.offset, n * kShCoefficientsPerGaussian * 16},
            {views.screenMeans.buffer, views.screenMeans.offset, n * 16},
        };
        m_device.immediateSubmit(
            [&](VkCommandBuffer cmd)
            {
                VkDeviceSize dst = 0;
                for (const Region & region : regions)
                {
                    VkBufferCopy copy{};
                    copy.srcOffset = region.offset;
                    copy.dstOffset = dst;
                    copy.size = region.bytes;
                    vkCmdCopyBuffer(cmd, region.buffer, m_readback.buffer(), 1, &copy);
                    dst += region.bytes;
                }
            });
        m_readback.invalidate();

        out.resize(static_cast<size_t>(m_count) * kFloatsPerGaussian);
        std::memcpy(out.data(), m_readback.mapped(), out.size() * sizeof(float));
    }

    // The same stream read through GaussianCloud::downloadGradients() and Buffer::download(): one
    // submit per buffer. Slower; used once to check the fast readback.
    void readStreamReference(std::vector<float> & out)
    {
        out.resize(static_cast<size_t>(m_count) * kFloatsPerGaussian);
        float * dst = out.data();

        const size_t projected = static_cast<size_t>(m_count) * SABERCAT_PROJECTED_GRADIENT_FLOATS;
        m_backward.projectedGradients().download(dst, projected * sizeof(float));
        dst += projected;

        const GaussianGradients g = m_cloud.downloadGradients();
        dst = copyVec4(dst, g.means);
        dst = copyVec4(dst, g.scales);
        dst = copyVec4(dst, g.rotations);
        std::memcpy(dst, g.opacities.data(), g.opacities.size() * sizeof(float));
        dst += g.opacities.size();
        dst = copyVec4(dst, g.shCoefficients);
        dst = copyVec4(dst, g.screenMeans);
    }

  private:
    static float * copyVec4(float * dst, const std::vector<glm::vec4> & values)
    {
        for (const glm::vec4 & v : values)
        {
            std::memcpy(dst, &v.x, 4 * sizeof(float));
            dst += 4;
        }
        return dst;
    }

    uint32_t m_count;
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_depthFloats; // floats per pixel of the layout; 0 for DepthLayout::None
    GaussianCloud m_cloud;
    ForwardPass m_forward;
    BackwardPass m_backward;
    StreamReadback m_readback;
    Device & m_device;
    std::vector<float> m_rgba;
    std::vector<float> m_depth;
    std::vector<uint32_t> m_state;
};

// ---- Row checks ----

// What one row's streams show, accumulated over its probes.
struct StreamChecks
{
    bool anyGradient = false;   // a nonzero projectedGradients float
    bool slot9Nonzero = false;  // a nonzero dL/dDepth slot (projectedGradients slot 9)
    uint64_t nonfinite = 0;     // NaN or infinite floats in the stream
    uint32_t maxContrib = 0;    // largest nContrib over the probes
    uint32_t multiProbes = 0;   // probes whose pixel has two or more contributors
    uint32_t probesOver1024 = 0;
};

void inspectStream(const std::vector<float> & stream, uint32_t gaussians, uint32_t contributors,
                   StreamChecks & checks)
{
    for (float v : stream)
    {
        if (!std::isfinite(v))
        {
            ++checks.nonfinite;
        }
    }
    for (uint32_t g = 0; g < gaussians; ++g)
    {
        for (uint32_t slot = 0; slot < SABERCAT_PROJECTED_GRADIENT_FLOATS; ++slot)
        {
            const float v = stream[static_cast<size_t>(g) * SABERCAT_PROJECTED_GRADIENT_FLOATS + slot];
            if (v != 0.0f)
            {
                checks.anyGradient = true;
                if (slot == 9)
                {
                    checks.slot9Nonzero = true;
                }
            }
        }
    }
    checks.maxContrib = std::max(checks.maxContrib, contributors);
    if (contributors >= 2)
    {
        ++checks.multiProbes;
    }
    if (contributors > 1024)
    {
        ++checks.probesOver1024;
    }
}

struct Report
{
    bool failed = false;

    void fail(const std::string & message)
    {
        failed = true;
        std::printf("FAIL %s\n", message.c_str());
    }
};

// One row as one fresh set of passes.
struct RowRun
{
    uint64_t hash = 0;
    std::vector<uint32_t> probePixels;
    uint32_t gaussians = 0;
    uint32_t maxContrib = 0;
    uint64_t floatsPerProbe = 0;
    DeviceIdentity device;
    double seconds = 0.0;
    std::vector<std::string> failures;
};

void checkRow(const Fixture & fixture, const Mode & mode, const StreamChecks & checks,
              std::vector<std::string> & failures)
{
    if (!checks.anyGradient)
    {
        failures.push_back("no nonzero projectedGradients float: the backward pass produced no gradient");
    }
    if (!mode.depthGradient && checks.slot9Nonzero)
    {
        failures.push_back("slot 9 (dL/dDepth) is nonzero in a color-only row");
    }
    if (mode.depthGradient && !checks.slot9Nonzero)
    {
        failures.push_back("slot 9 (dL/dDepth) is zero for every probe of a depth row");
    }
    if (checks.nonfinite > 0)
    {
        failures.push_back("nonfinite gradient floats: " + std::to_string(checks.nonfinite));
    }
    if (fixture.multiContributor && checks.multiProbes == 0)
    {
        failures.push_back("no probe pixel has two or more contributors");
    }
    if (fixture.requireMaxContrib > 0)
    {
        if (checks.maxContrib <= fixture.requireMaxContrib)
        {
            failures.push_back("max nContrib " + std::to_string(checks.maxContrib) + " over the probes, expected > "
                               + std::to_string(fixture.requireMaxContrib));
        }
        if (checks.probesOver1024 == 0)
        {
            failures.push_back("no probe has more than 1024 contributors");
        }
    }
}

// Runs one row on a fresh set of passes. `dump` (may be null) receives the probe streams in order.
RowRun runRow(Device & device, const Fixture & fixture, const Mode & mode, std::FILE * dump)
{
    const auto start = std::chrono::steady_clock::now();
    PassRig rig(device, fixture, mode.layout);

    RowRun run;
    run.device = identify(device);
    run.gaussians = static_cast<uint32_t>(fixture.gaussians.size());
    run.floatsPerProbe = static_cast<uint64_t>(run.gaussians) * kFloatsPerGaussian;
    run.probePixels = chooseProbes(fixture.probes, rig.state(), rig.pixels());

    // Upstream values: one seed for the row, drawn in probe order.
    Lcg upstream{991u};
    std::vector<float> stream;
    uint64_t hash = kFnvOffsetBasis;
    StreamChecks checks;
    for (uint32_t pixel : run.probePixels)
    {
        float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float depth = 0.0f;
        if (mode.rgbaGradient)
        {
            for (float & c : rgba)
            {
                c = static_cast<float>(upstream.next());
            }
        }
        if (mode.depthGradient)
        {
            depth = static_cast<float>(upstream.next());
        }
        rig.backwardProbe(pixel, mode.rgbaGradient ? rgba : nullptr, mode.depthGradient ? &depth : nullptr);
        rig.readStream(stream);

        inspectStream(stream, run.gaussians, rig.state()[2 * static_cast<size_t>(pixel) + 1], checks);
        hash = fnv1a64Append(hash, stream.data(), stream.size());
        if (dump != nullptr)
        {
            std::fwrite(stream.data(), sizeof(float), stream.size(), dump);
        }
    }

    run.hash = hash;
    run.maxContrib = checks.maxContrib;
    checkRow(fixture, mode, checks, run.failures);
    run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return run;
}

bool bitEqual(const std::vector<float> & a, const std::vector<float> & b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The backward pass reads its forward record without changing it: a second backward call on the same
// forward gives the same bytes as the first, and as a fresh forward with the same backward call.
void checkForwardReuse(Device & device, const Fixture & fixture, Report & report)
{
    const float rgba[4] = {0.5f, -0.25f, 0.75f, 1.0f};
    const uint32_t pixelA = 1000;
    const uint32_t pixelB = 2000;

    std::vector<float> first;
    std::vector<float> reference;
    std::vector<float> other;
    std::vector<float> again;
    PassRig rig(device, fixture, DepthLayout::None);
    rig.backwardProbe(pixelA, rgba, nullptr);
    rig.readStream(first);
    rig.readStreamReference(reference);
    if (!bitEqual(first, reference))
    {
        report.fail("readback: the single-submit stream differs from the per-buffer downloads");
    }
    rig.backwardProbe(pixelB, rgba, nullptr);
    rig.readStream(other);
    rig.backwardProbe(pixelA, rgba, nullptr);
    rig.readStream(again);

    std::vector<float> fresh;
    PassRig freshRig(device, fixture, DepthLayout::None);
    freshRig.backwardProbe(pixelA, rgba, nullptr);
    freshRig.readStream(fresh);

    if (!bitEqual(first, again))
    {
        report.fail("forward reuse: a repeated backward on the same forward changed the gradient bytes");
    }
    if (!bitEqual(first, fresh))
    {
        report.fail("forward reuse: the backward on a reused forward differs from a fresh forward");
    }
    std::printf("forward record reuse: one forward, repeated backward calls %s a fresh forward (%zu floats)\n",
                bitEqual(first, again) && bitEqual(first, fresh) ? "match" : "DO NOT match", first.size());
}

// F4b: at each stack center, a dedicated single-probe backward in color mode and in the depth mode.
// The front Gaussians get alpha gradient; the clamped one gets none, but gets color (and depth).
void checkStackStructure(Device & device, const Fixture & fixture, Report & report)
{
    const float rgba[4] = {0.5f, -0.25f, 0.75f, 1.0f};
    const float depth = 0.5f;
    const std::vector<uint32_t> centers = stackCenterPixels();
    const DepthLayout layouts[2] = {DepthLayout::None, DepthLayout::DepthCoverage};

    for (DepthLayout layout : layouts)
    {
        const bool depthRun = layout != DepthLayout::None;
        const char * label = depthRun ? "depth (DepthCoverage)" : "color";
        PassRig rig(device, fixture, layout);
        std::vector<float> stream;
        for (size_t s = 0; s < centers.size(); ++s)
        {
            const uint32_t pixel = centers[s];
            const uint32_t front = static_cast<uint32_t>(3 * s);
            const uint32_t behind = front + 2;
            if (rig.state()[2 * static_cast<size_t>(pixel) + 1] != 3)
            {
                report.fail(std::string("stack ") + std::to_string(s) + " center does not have 3 contributors");
                continue;
            }
            rig.backwardProbe(pixel, rgba, depthRun ? &depth : nullptr);
            rig.readStream(stream);
            const auto slot = [&stream](uint32_t g, uint32_t k) {
                return stream[static_cast<size_t>(g) * SABERCAT_PROJECTED_GRADIENT_FLOATS + k];
            };
            const std::string where = std::string("stack ") + std::to_string(s) + " (" + label + ")";
            if (slot(front, 5) == 0.0f || slot(front + 1, 5) == 0.0f)
            {
                report.fail(where + ": a front Gaussian has no alpha gradient (slot 5 is zero)");
            }
            if (slot(behind, 5) != 0.0f)
            {
                report.fail(where + ": the clamped Gaussian has a nonzero alpha gradient (slot 5)");
            }
            if (slot(behind, 6) == 0.0f || slot(behind, 7) == 0.0f || slot(behind, 8) == 0.0f)
            {
                report.fail(where + ": the clamped Gaussian has no color gradient (slots 6-8)");
            }
            if (depthRun && slot(behind, 9) == 0.0f)
            {
                report.fail(where + ": the clamped Gaussian has no depth gradient (slot 9)");
            }
            if (!depthRun)
            {
                for (uint32_t g = 0; g < fixture.gaussians.size(); ++g)
                {
                    if (slot(g, 9) != 0.0f)
                    {
                        report.fail(where + ": slot 9 is nonzero in a color-only run");
                        break;
                    }
                }
            }
        }
    }
    std::printf("stack structure: alpha gradient on the fronts, zero on the clamped Gaussian, at all 4 stacks\n");
}

// ---- Dump and compare ----

// The index written beside a dump: one block per row.
struct IndexRow
{
    std::string name;
    uint32_t gaussians = 0;
    uint64_t probes = 0;
    uint64_t floatsPerProbe = 0;
    std::vector<uint32_t> probePixels;
    std::vector<uint64_t> segmentStart;   // float offset of each segment within a probe
    std::vector<uint32_t> segmentPerGauss;
};

void writeIndexRow(std::FILE * indexFile, const std::string & name, const RowRun & run)
{
    std::fprintf(indexFile, "row %s gaussians %u probes %zu floatsPerProbe %llu\n", name.c_str(), run.gaussians,
                 run.probePixels.size(), static_cast<unsigned long long>(run.floatsPerProbe));
    uint64_t start = 0;
    for (const Segment & s : kSegments)
    {
        std::fprintf(indexFile, "segment %s perGaussian %u start %llu\n", s.name, s.perGaussian,
                     static_cast<unsigned long long>(start));
        start += static_cast<uint64_t>(s.perGaussian) * run.gaussians;
    }
    for (size_t i = 0; i < run.probePixels.size(); ++i)
    {
        std::fprintf(indexFile, "probe %zu pixel %u offset %llu\n", i, run.probePixels[i],
                     static_cast<unsigned long long>(i * run.floatsPerProbe * sizeof(float)));
    }
}

std::vector<IndexRow> readIndex(const std::string & path)
{
    std::FILE * file = std::fopen(path.c_str(), "r");
    if (file == nullptr)
    {
        throw std::runtime_error("cannot read " + path);
    }
    std::vector<IndexRow> rows;
    char buffer[1024];
    while (std::fgets(buffer, sizeof buffer, file) != nullptr)
    {
        std::istringstream line(buffer);
        std::string key;
        line >> key;
        if (key == "row")
        {
            IndexRow row;
            std::string label;
            line >> row.name >> label >> row.gaussians >> label >> row.probes >> label >> row.floatsPerProbe;
            rows.push_back(row);
        }
        else if (key == "segment" && !rows.empty())
        {
            std::string name, label;
            uint32_t perGaussian = 0;
            uint64_t start = 0;
            line >> name >> label >> perGaussian >> label >> start;
            rows.back().segmentPerGauss.push_back(perGaussian);
            rows.back().segmentStart.push_back(start);
        }
        else if (key == "probe" && !rows.empty())
        {
            size_t probeIndex = 0;
            std::string label;
            uint32_t pixel = 0;
            line >> probeIndex >> label >> pixel;
            rows.back().probePixels.push_back(pixel);
        }
    }
    std::fclose(file);
    return rows;
}

// Maps one float of a probe to its buffer, Gaussian and slot, using the segment starts from the index.
std::string describeElement(const IndexRow & row, uint64_t local)
{
    for (size_t s = 0; s < row.segmentStart.size(); ++s)
    {
        const uint64_t begin = row.segmentStart[s];
        const uint64_t end = begin + static_cast<uint64_t>(row.segmentPerGauss[s]) * row.gaussians;
        if (local >= begin && local < end)
        {
            const uint64_t element = local - begin;
            const uint64_t gaussian = element / row.segmentPerGauss[s];
            const uint64_t slot = element % row.segmentPerGauss[s];
            return std::string(kSegments[s].name) + ", Gaussian " + std::to_string(gaussian) + ", slot "
                   + std::to_string(slot);
        }
    }
    return "unknown element";
}

float bitsToFloat(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

// Order-preserving integer key of a float's bits: -0 and +0 both map to 0, so their distance is 0.
int64_t ulpKey(uint32_t bits)
{
    const int64_t magnitude = static_cast<int64_t>(bits & 0x7fffffffu);
    return (bits & 0x80000000u) != 0 ? -magnitude : magnitude;
}

uint64_t ulpDistance(uint32_t a, uint32_t b)
{
    const int64_t d = ulpKey(a) - ulpKey(b);
    return static_cast<uint64_t>(d < 0 ? -d : d);
}

struct RowDiff
{
    bool missing = false;
    std::string error;
    uint64_t floats = 0;
    uint64_t differing = 0;
    uint64_t nonfinite = 0;
    uint64_t maxUlp = 0;
    bool hasFirst = false;
    uint64_t firstIndex = 0;
    uint32_t firstA = 0;
    uint32_t firstB = 0;
};

RowDiff compareRow(const IndexRow & row, const std::string & pathA, const std::string & pathB)
{
    RowDiff diff;
    diff.floats = row.probes * row.floatsPerProbe;
    const uint64_t expectedBytes = diff.floats * sizeof(float);
    std::error_code ec;
    const uintmax_t sizeA = std::filesystem::file_size(pathA, ec);
    if (ec)
    {
        diff.missing = true;
        diff.error = "missing " + pathA;
        return diff;
    }
    const uintmax_t sizeB = std::filesystem::file_size(pathB, ec);
    if (ec)
    {
        diff.missing = true;
        diff.error = "missing " + pathB;
        return diff;
    }
    if (sizeA != expectedBytes || sizeB != expectedBytes)
    {
        diff.error = "size mismatch: " + std::to_string(sizeA) + " and " + std::to_string(sizeB) + " bytes, index says "
                     + std::to_string(expectedBytes);
        return diff;
    }

    std::FILE * fa = std::fopen(pathA.c_str(), "rb");
    std::FILE * fb = std::fopen(pathB.c_str(), "rb");
    if (fa == nullptr || fb == nullptr)
    {
        diff.error = "cannot open " + pathA + " or " + pathB;
        if (fa != nullptr)
        {
            std::fclose(fa);
        }
        if (fb != nullptr)
        {
            std::fclose(fb);
        }
        return diff;
    }
    constexpr size_t kBlock = size_t{1} << 20;
    std::vector<uint32_t> blockA(kBlock);
    std::vector<uint32_t> blockB(kBlock);
    uint64_t done = 0;
    while (done < diff.floats)
    {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(kBlock, diff.floats - done));
        if (std::fread(blockA.data(), sizeof(uint32_t), want, fa) != want
            || std::fread(blockB.data(), sizeof(uint32_t), want, fb) != want)
        {
            diff.error = "short read";
            break;
        }
        for (size_t i = 0; i < want; ++i)
        {
            const uint32_t x = blockA[i];
            const uint32_t y = blockB[i];
            if (x == y)
            {
                continue;
            }
            ++diff.differing;
            if (!std::isfinite(bitsToFloat(x)) || !std::isfinite(bitsToFloat(y)))
            {
                ++diff.nonfinite;
            }
            else
            {
                diff.maxUlp = std::max(diff.maxUlp, ulpDistance(x, y));
            }
            if (!diff.hasFirst)
            {
                diff.hasFirst = true;
                diff.firstIndex = done + i;
                diff.firstA = x;
                diff.firstB = y;
            }
        }
        done += want;
    }
    std::fclose(fa);
    std::fclose(fb);
    return diff;
}

int compareDumps(const std::string & dirA, const std::string & dirB)
{
    const std::vector<IndexRow> rowsA = readIndex(dirA + "/index.txt");
    const std::vector<IndexRow> rowsB = readIndex(dirB + "/index.txt");
    bool different = false;
    uint64_t totalRows = 0;
    uint64_t totalFloats = 0;
    uint64_t totalDiffering = 0;

    for (const IndexRow & a : rowsA)
    {
        const IndexRow * b = nullptr;
        for (const IndexRow & candidate : rowsB)
        {
            if (candidate.name == a.name)
            {
                b = &candidate;
                break;
            }
        }
        if (b == nullptr)
        {
            std::printf("  %-34s missing from %s/index.txt\n", a.name.c_str(), dirB.c_str());
            different = true;
            continue;
        }
        if (b->gaussians != a.gaussians || b->probes != a.probes || b->floatsPerProbe != a.floatsPerProbe
            || b->probePixels != a.probePixels)
        {
            std::printf("  %-34s layout differs between the two indexes\n", a.name.c_str());
            different = true;
            continue;
        }

        const RowDiff diff = compareRow(a, dirA + "/" + a.name + ".f32", dirB + "/" + a.name + ".f32");
        ++totalRows;
        totalFloats += diff.floats;
        totalDiffering += diff.differing;
        std::printf("  %-34s probes %4llu  floats %10llu  differing %8llu  nonfinite %llu  max ULP %llu",
                    a.name.c_str(), static_cast<unsigned long long>(a.probes),
                    static_cast<unsigned long long>(diff.floats), static_cast<unsigned long long>(diff.differing),
                    static_cast<unsigned long long>(diff.nonfinite), static_cast<unsigned long long>(diff.maxUlp));
        if (diff.missing || !diff.error.empty())
        {
            std::printf("  %s\n", diff.error.c_str());
            different = true;
            continue;
        }
        if (diff.differing > 0)
        {
            different = true;
            const uint64_t probe = diff.firstIndex / a.floatsPerProbe;
            const uint64_t local = diff.firstIndex % a.floatsPerProbe;
            std::printf("  FAIL\n    first difference: probe %llu (pixel %u), %s: A 0x%08x, B 0x%08x\n",
                        static_cast<unsigned long long>(probe), a.probePixels[probe],
                        describeElement(a, local).c_str(), diff.firstA, diff.firstB);
        }
        else
        {
            std::printf("  ok\n");
        }
    }
    for (const IndexRow & b : rowsB)
    {
        bool found = false;
        for (const IndexRow & a : rowsA)
        {
            found = found || a.name == b.name;
        }
        if (!found)
        {
            std::printf("  %-34s missing from %s/index.txt\n", b.name.c_str(), dirA.c_str());
            different = true;
        }
    }

    if (different)
    {
        std::printf("DIFFERENT: %llu rows compared, %llu floats, %llu differing floats\n",
                    static_cast<unsigned long long>(totalRows), static_cast<unsigned long long>(totalFloats),
                    static_cast<unsigned long long>(totalDiffering));
        return 1;
    }
    std::printf("BIT-IDENTICAL: %llu rows, %llu floats\n", static_cast<unsigned long long>(totalRows),
                static_cast<unsigned long long>(totalFloats));
    return 0;
}

} // namespace

int main(int argc, char ** argv)
{
    enum class Action
    {
        Check,
        Print,
        Dump,
        Compare
    };
    Action action = Action::Check;
    std::string dumpDir;
    std::string compareA;
    std::string compareB;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--print")
        {
            action = Action::Print;
        }
        else if (arg == "--dump" && i + 1 < argc)
        {
            action = Action::Dump;
            dumpDir = argv[++i];
        }
        else if (arg == "--compare" && i + 2 < argc)
        {
            action = Action::Compare;
            compareA = argv[++i];
            compareB = argv[++i];
        }
        else
        {
            std::fprintf(stderr, "usage: %s [--print | --dump DIR | --compare A B]\n", argv[0]);
            return 1;
        }
    }

    try
    {
        if (action == Action::Compare)
        {
            return compareDumps(compareA, compareB);
        }

        const auto start = std::chrono::steady_clock::now();
        Device device;
        device.initialize(/*instanceExtensions=*/{}, /*enableValidation=*/true);
        const DeviceIdentity id = identify(device);
        const bool onReference = matchesReference(id);

        if (action == Action::Print)
        {
            std::printf("// Rows for kExpected (row, hash, probes, Gaussians):\n");
            std::printf("// Recorded on: %s (vendor 0x%04x, device 0x%04x, driver 0x%08x)\n", id.name.c_str(),
                        id.vendorID, id.deviceID, id.driverVersion);
            std::printf("// Paste as kReference:\n");
            std::printf("constexpr ReferenceDevice kReference = {\"%s\", 0x%04xu, 0x%04xu, 0x%08xu};\n",
                        id.name.c_str(), id.vendorID, id.deviceID, id.driverVersion);
        }
        else
        {
            std::printf("backward_regression_test: %zu rows, each run twice on fresh passes (dump and print: once)\n",
                        kExpectedCount);
            if (!onReference)
            {
                std::printf("[SKIP] hash comparison: running on %s (vendor 0x%04x, device 0x%04x, driver 0x%08x) "
                            "but the stored hashes were recorded on %s (vendor 0x%04x, device 0x%04x, driver "
                            "0x%08x); determinism checked only. Re-record with --print on the reference machine "
                            "if the reference changes.\n",
                            id.name.c_str(), id.vendorID, id.deviceID, id.driverVersion, kReference.name,
                            kReference.vendorID, kReference.deviceID, kReference.driverVersion);
            }
        }

        const std::vector<Fixture> fixtures = buildFixtures();
        const bool subset = action == Action::Check && kAddressSanitizerBuild && id.software;
        size_t subsetRan = 0;
        if (subset)
        {
            std::string names;
            for (const char * name : kSanitizerSubset)
            {
                names += names.empty() ? "" : ", ";
                names += name;
            }
            std::printf("[NOTE] software device in a sanitizer build: running %zu of %zu rows (subset: %s)\n",
                        kSanitizerSubsetCount, kExpectedCount, names.c_str());
        }
        Report report;
        checkForwardReuse(device, findFixture(fixtures, "f1_off_sh3"), report);
        checkStackStructure(device, findFixture(fixtures, "f4b_stack_off_sh3"), report);

        std::FILE * indexFile = nullptr;
        if (action == Action::Dump)
        {
            std::filesystem::create_directories(dumpDir);
            const std::string indexPath = dumpDir + "/index.txt";
            indexFile = std::fopen(indexPath.c_str(), "w");
            if (indexFile == nullptr)
            {
                throw std::runtime_error("cannot write " + indexPath);
            }
            std::fprintf(indexFile, "# backward_regression_test dump: <row>.f32 holds the probe streams in order, "
                                "little-endian float32; see the segment starts per probe.\n");
            std::fprintf(indexFile, "device %s vendor 0x%04x device 0x%04x driver 0x%08x\n", id.name.c_str(), id.vendorID,
                         id.deviceID, id.driverVersion);
        }

        std::vector<bool> seen(kExpectedCount, false);
        for (const Fixture & fixture : fixtures)
        {
            for (const Mode & mode : kModes)
            {
                const std::string row = std::string(fixture.tag) + "." + mode.name;
                if (subset)
                {
                    if (!inSanitizerSubset(row))
                    {
                        continue;
                    }
                    ++subsetRan;
                }

                if (action == Action::Dump)
                {
                    const std::string path = dumpDir + "/" + row + ".f32";
                    std::FILE * file = std::fopen(path.c_str(), "wb");
                    if (file == nullptr)
                    {
                        throw std::runtime_error("cannot write " + path);
                    }
                    const RowRun run = runRow(device, fixture, mode, file);
                    std::fclose(file);
                    writeIndexRow(indexFile, row, run);
                    for (const std::string & message : run.failures)
                    {
                        report.fail(row + ": " + message);
                    }
                    std::printf("  %-34s probes %4zu  bytes %llu\n", row.c_str(), run.probePixels.size(),
                                static_cast<unsigned long long>(run.probePixels.size() * run.floatsPerProbe
                                                                * sizeof(float)));
                    continue;
                }

                const RowRun first = runRow(device, fixture, mode, nullptr);
                for (const std::string & message : first.failures)
                {
                    report.fail(row + ": " + message);
                }

                if (action == Action::Print)
                {
                    std::printf("    {\"%s\", 0x%016llxULL},  // %zu probes, %u Gaussians, max nContrib %u\n",
                                row.c_str(), static_cast<unsigned long long>(first.hash), first.probePixels.size(),
                                first.gaussians, first.maxContrib);
                    continue;
                }

                const RowRun second = runRow(device, fixture, mode, nullptr);
                for (const std::string & message : second.failures)
                {
                    report.fail(row + ": " + message);
                }
                const double seconds = first.seconds + second.seconds;
                if (second.hash != first.hash)
                {
                    report.fail("NONDETERMINISM " + row + ": two runs gave " + hex64(first.hash) + " and "
                                + hex64(second.hash)
                                + ". A driver, race or uninitialized-read problem, not a numerics change.");
                    std::printf("  %-34s NONDETERMINISM\n", row.c_str());
                    continue;
                }

                if (!onReference)
                {
                    std::printf("  %-34s probes %4zu  hash 0x%016llx  not compared  (%.2f s for two runs)\n",
                                row.c_str(), first.probePixels.size(), static_cast<unsigned long long>(first.hash),
                                seconds);
                    continue;
                }

                const char * status = "ok";
                const ExpectedHash * expected = nullptr;
                for (size_t i = 0; i < kExpectedCount; ++i)
                {
                    if (row == kExpected[i].row)
                    {
                        expected = &kExpected[i];
                        seen[i] = true;
                        break;
                    }
                }
                if (expected == nullptr)
                {
                    report.fail("NO STORED HASH for " + row + " (actual " + hex64(first.hash) + ")");
                    status = "NO STORED HASH";
                }
                else if (expected->hash == 0)
                {
                    report.fail("PLACEHOLDER " + row + ": kExpected holds 0x0; paste the hash from --print");
                    status = "PLACEHOLDER";
                }
                else if (expected->hash != first.hash)
                {
                    report.fail("MISMATCH " + row + ": expected " + hex64(expected->hash) + ", actual "
                                + hex64(first.hash));
                    status = "MISMATCH";
                }
                std::printf("  %-34s probes %4zu  hash 0x%016llx  %s  (%.2f s for two runs)\n", row.c_str(),
                            first.probePixels.size(), static_cast<unsigned long long>(first.hash), status, seconds);
            }
        }

        if (indexFile != nullptr)
        {
            std::fclose(indexFile);
        }

        if (subset && subsetRan != kSanitizerSubsetCount)
        {
            report.fail("the sanitizer subset names a row this test does not have (ran " + std::to_string(subsetRan)
                        + " of " + std::to_string(kSanitizerSubsetCount) + ")");
        }
        if (action == Action::Check && onReference && !subset)
        {
            for (size_t i = 0; i < kExpectedCount; ++i)
            {
                if (!seen[i])
                {
                    report.fail(std::string("STALE kExpected entry '") + kExpected[i].row + "' names no row in this test");
                }
            }
        }

        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("total runtime %.2f s\n", total);
        if (action == Action::Dump)
        {
            std::printf("\nbackward_regression_test: dumped %zu rows to %s%s\n", kExpectedCount, dumpDir.c_str(),
                        report.failed ? " (with FAIL lines above)" : "");
        }
        else if (report.failed)
        {
            std::printf("\n%s\n", kPolicy);
            std::printf("\nbackward_regression_test: FAILED\n");
        }
        else if (action == Action::Print)
        {
            std::printf("\nbackward_regression_test: printed\n");
        }
        else if (onReference)
        {
            std::printf("\nbackward_regression_test: PASSED\n");
        }
        else if (subset)
        {
            std::printf("\nbackward_regression_test: PASSED (subset: %zu of %zu rows, determinism only; hashes not "
                        "compared on this device)\n",
                        kSanitizerSubsetCount, kExpectedCount);
        }
        else
        {
            std::printf("\nbackward_regression_test: PASSED (determinism only; hashes not compared on this device)\n");
        }
        return report.failed ? 1 : 0;
    }
    catch (const std::exception & e)
    {
        std::fprintf(stderr, "backward_regression_test: %s\n", e.what());
        return 1;
    }
}
