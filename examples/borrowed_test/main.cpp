// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Borrowed (application-owned) device: the application creates the Vulkan device and
// the canonical Gaussian buffers, and Sabercat renders and differentiates
// them in place.
//
// This program plays the application: it creates its own instance (with its
// own validation messenger) and device from DeviceRequirements, and its own
// parameter and gradient buffers, then checks:
//
//  1. A renderer on the borrowed device, rendering the borrowed buffers,
//     produces an image bit-identical to a model-A renderer given the same
//     Gaussians, and gradients (written straight into the application's
//     gradient buffers) equal to it up to fp32 atomic order.
//  2. Several renderers share one device and one scene: a second renderer
//     at another image size renders the SAME buffers bit-identically to the
//     model-A renderer after setImageSize() to that size; and a renderer
//     borrowing the model-A renderer's own device renders its scene.
//  3. Densification rules: setGaussianCount() moves within the borrowed
//     capacity (a prefix renders like a fresh scene of that prefix);
//     reserveGaussians() refuses; re-borrowing larger buffers advances the
//     storage generation.
//  4. The synchronization contract holds for borrowed buffers: an
//     un-waited write on the compute queue before forward() is seen.
//  5. Every requirement Sabercat checks is enforced: each malformed context
//     or scene throws std::invalid_argument and leaves the renderer as it was.
//  6. setImageSize(): new imageView handle, last forward invalidated.
//  7. Two queues of one family, presenting (needs a display; prints [SKIP] without
//     one): the compute and graphics queues are distinct VkQueue handles, and frames,
//     a double present and a resize run with no validation error.
//  8. Mixed queue families (needs a display and a second compute-capable family):
//     attachSurface() throws and leaves the surface with the caller, and headless
//     rendering still works on that device.
//
// Validation messages are logged as "[validation]"; the run must have none.

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sabercat/borrowed.h"
#include "sabercat/camera.h"
#include "sabercat/device.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/renderer.h"

#include "../../src/renderer/known_vulkan_messages.h"

#ifdef SABERCAT_BORROWED_TEST_GLFW
#include <GLFW/glfw3.h>
#endif

using namespace sabercat;

namespace
{

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 48;
constexpr uint32_t kSmallWidth = 40;
constexpr uint32_t kSmallHeight = 30;
constexpr uint32_t kTotal = 12;    // Gaussians in the scene
constexpr uint32_t kCapacity = 16; // what the application's buffers hold
constexpr uint32_t kCoeffs = 16;

int g_failures = 0;

void check(bool ok, const std::string & what)
{
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
    {
        ++g_failures;
    }
}

// Runs `fn`, expecting std::invalid_argument; returns its message (empty if
// nothing or something else was thrown).
std::string invalidArgument(const std::function<void()> & fn)
{
    try
    {
        fn();
    }
    catch (const std::invalid_argument & e)
    {
        return e.what();
    }
    catch (const std::exception & e)
    {
        return std::string("<wrong exception type: ") + e.what() + ">";
    }
    return "";
}

void expectRejected(const std::function<void()> & fn, const std::string & needle,
                    const std::string & what)
{
    const std::string message = invalidArgument(fn);
    const bool ok = !message.empty() && message.find(needle) != std::string::npos;
    check(ok, what + (ok ? "" : " (got: \"" + message + "\")"));
}

bool throwsAnything(const std::function<void()> & fn)
{
    try
    {
        fn();
    }
    catch (const std::exception &)
    {
        return true;
    }
    return false;
}

// ---- The scene (same construction as resize_test) ----

struct Scene
{
    std::vector<float> means, scales, rotations, opacities, sh;

    explicit Scene(uint32_t n)
        : means(n * 4), scales(n * 4), rotations(n * 4), opacities(n), sh(n * kCoeffs * 4)
    {
    }
};

Scene makeScene()
{
    Scene s(kTotal);
    for (uint32_t i = 0; i < kTotal; ++i)
    {
        const float t = static_cast<float>(i);
        s.means[i * 4 + 0] = -0.9f + 0.16f * t;
        s.means[i * 4 + 1] = 0.35f * std::sin(1.7f * t);
        s.means[i * 4 + 2] = -0.4f * std::cos(0.9f * t);
        s.scales[i * 4 + 0] = 0.10f + 0.02f * static_cast<float>(i % 3);
        s.scales[i * 4 + 1] = 0.07f + 0.015f * static_cast<float>(i % 4);
        s.scales[i * 4 + 2] = 0.09f;
        glm::vec4 q(0.1f * t, 0.3f, -0.2f + 0.05f * t, 1.0f);
        q = glm::normalize(q);
        std::memcpy(&s.rotations[i * 4], &q, sizeof(q));
        s.opacities[i] = 0.35f + 0.05f * static_cast<float>(i % 9);
        for (uint32_t k = 0; k < kCoeffs; ++k)
        {
            for (uint32_t c = 0; c < 3; ++c)
            {
                const float base = k == 0 ? 0.6f : 0.08f;
                s.sh[(i * kCoeffs + k) * 4 + c] =
                    base * std::sin(0.37f * t + 1.3f * static_cast<float>(k) + 2.1f * c);
            }
        }
    }
    return s;
}

GaussianHostInput prefixInput(const Scene & s, uint32_t n)
{
    GaussianHostInput in;
    in.count = n;
    in.means = s.means.data();
    in.scales = s.scales.data();
    in.rotations = s.rotations.data();
    in.opacities = s.opacities.data();
    in.shCoefficients = s.sh.data();
    in.shDegree = 3;
    return in;
}

// Intrinsics scale with the image so both sizes frame the same view.
Camera makeCamera(uint32_t width, uint32_t height)
{
    Camera c;
    c.width = width;
    c.height = height;
    c.fx = c.fy = 52.0f * static_cast<float>(width) / static_cast<float>(kWidth);
    c.cx = 0.5f * (width - 1);
    c.cy = 0.5f * (height - 1);
    c.cameraToWorld = glm::mat4(1.0f);
    c.cameraToWorld[3] = glm::vec4(0.05f, -0.02f, 3.0f, 1.0f);
    return c;
}

std::vector<float> makeImageGradient(uint32_t width, uint32_t height)
{
    std::vector<float> g(static_cast<size_t>(width) * height * 4);
    uint32_t state = 12345u;
    for (float & v : g)
    {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(state >> 8) / static_cast<float>(1u << 24) - 0.5f;
    }
    return g;
}

template <typename T>
double relativeError(const T * a, const T * b, size_t count)
{
    const float * pa = reinterpret_cast<const float *>(a);
    const float * pb = reinterpret_cast<const float *>(b);
    const size_t n = count * sizeof(T) / sizeof(float);
    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        worst = std::max(worst, std::fabs(static_cast<double>(pa[i]) - pb[i]));
        scale = std::max(scale, std::fabs(static_cast<double>(pb[i])));
    }
    return scale > 0.0 ? worst / scale : worst;
}

bool identical(const std::vector<float> & a, const std::vector<float> & b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---- The application: owns the instance, device and buffers ----

VKAPI_ATTR VkBool32 VKAPI_CALL appDebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                VkDebugUtilsMessageTypeFlagsEXT,
                                                const VkDebugUtilsMessengerCallbackDataEXT * data,
                                                void *)
{
    if (sabercat::isKnownHarmlessVulkanMessage(data ? data->pMessage : nullptr))
    {
        return VK_FALSE;
    }
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && data != nullptr && data->pMessage != nullptr)
    {
        std::printf("[validation] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

struct AppBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint8_t * mapped = nullptr;
};

// A canonical stream inside one of the application's buffers.
struct Slot
{
    VkDeviceSize offset;
    VkDeviceSize bytes;
};

class Application
{
  public:
    Application()
    {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "borrowed_test";
        appInfo.apiVersion = kRequiredVulkanApiVersion;

        const char * layer = "VK_LAYER_KHRONOS_validation";
        const char * debugExt = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        VkDebugUtilsMessengerCreateInfoEXT debugInfo{};
        debugInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                                    | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                                | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                                | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugInfo.pfnUserCallback = appDebugCallback;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &appInfo;
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = &layer;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &debugExt;
        ici.pNext = &debugInfo;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
        {
            throw std::runtime_error("app: vkCreateInstance");
        }
        auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        createMessenger(instance, &debugInfo, nullptr, &messenger);

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> gpus(count);
        vkEnumeratePhysicalDevices(instance, &count, gpus.data());
        gpu = gpus.at(0);
        for (VkPhysicalDevice candidate : gpus)
        {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            {
                gpu = candidate;
                break;
            }
        }
        vkGetPhysicalDeviceProperties(gpu, &properties);

        // The queue Sabercat will submit to: the first compute family.
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        families.resize(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
        for (uint32_t i = 0; i < count; ++i)
        {
            if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
            {
                family = i;
                break;
            }
        }

        // What Sabercat asks of the device: the helper defined below.
        requirements = std::make_unique<DeviceRequirements>(
            gpu, DeviceRequirements::Options{DeviceRequirements::Need::Required,
                                             DeviceRequirements::Need::None});
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = requirements->featureChain();
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(requirements->deviceExtensions().size());
        dci.ppEnabledExtensionNames = requirements->deviceExtensions().data();
        if (vkCreateDevice(gpu, &dci, nullptr, &device) != VK_SUCCESS)
        {
            throw std::runtime_error("app: vkCreateDevice");
        }
        vkGetDeviceQueue(device, family, 0, &queue);

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = family;
        vkCreateCommandPool(device, &pci, nullptr, &pool);
    }

    ~Application()
    {
        vkDeviceWaitIdle(device);
        for (VkFence f : fences)
        {
            vkDestroyFence(device, f, nullptr);
        }
        for (AppBuffer & b : buffers)
        {
            destroyBuffer(b);
        }
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
        auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        destroyMessenger(instance, messenger, nullptr);
        vkDestroyInstance(instance, nullptr);
    }

    VulkanContext context() const
    {
        VulkanContext c;
        c.instance = instance;
        c.physicalDevice = gpu;
        c.device = device;
        c.computeQueue = queue;
        c.computeFamily = family;
        return c; // compute only: a headless borrower
    }

    // Host-visible, coherent, so the application reads/writes it directly.
    AppBuffer * createBuffer(VkDeviceSize size)
    {
        AppBuffer b;
        b.size = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                   | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(device, &bi, nullptr, &b.buffer);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        {
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want)
            {
                type = i;
                break;
            }
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        vkAllocateMemory(device, &ai, nullptr, &b.memory);
        vkBindBufferMemory(device, b.buffer, b.memory, 0);
        void * mapped = nullptr;
        vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        b.mapped = static_cast<uint8_t *>(mapped);
        std::memset(b.mapped, 0, size);
        buffers.push_back(b);
        return &buffers.back();
    }

    // Records `fn` and submits it to the shared queue WITHOUT waiting.
    template <typename F>
    void submitUnwaited(F && fn)
    {
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        VkCommandBuffer cmd;
        vkAllocateCommandBuffers(device, &alloc, &cmd);
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);
        fn(cmd);
        vkEndCommandBuffer(cmd);
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence;
        vkCreateFence(device, &fi, nullptr, &fence);
        fences.push_back(fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    std::vector<VkQueueFamilyProperties> families;
    uint32_t family = UINT32_MAX;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::unique_ptr<DeviceRequirements> requirements;
    std::vector<VkFence> fences;
    std::vector<AppBuffer> buffers; // reserved up front so pointers stay valid

  private:
    void destroyBuffer(AppBuffer & b)
    {
        vkUnmapMemory(device, b.memory);
        vkDestroyBuffer(device, b.buffer, nullptr);
        vkFreeMemory(device, b.memory, nullptr);
    }
};

VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize a)
{
    return (v + a - 1) / a * a;
}

// Lays the five parameter streams (or six gradient streams) for `capacity`
// Gaussians out in ONE application buffer, each at an aligned offset -- the
// way an allocator-minded application packs them.
struct Layout
{
    std::vector<Slot> slots;
    VkDeviceSize total = 0;

    Layout(const std::vector<VkDeviceSize> & bytesPerGaussian, uint32_t capacity,
           VkDeviceSize alignment)
    {
        for (VkDeviceSize b : bytesPerGaussian)
        {
            slots.push_back({total, b * capacity});
            total = alignUp(total + b * capacity, alignment);
        }
    }
};

const std::vector<VkDeviceSize> kParamBytes = {16, 16, 16, 4, 16 * kCoeffs};
const std::vector<VkDeviceSize> kGradBytes = {16, 16, 16, 4, 16 * kCoeffs, 16};

BufferView viewOf(const AppBuffer & b, const Slot & s, uint32_t stride)
{
    return BufferView{b.buffer, s.offset, s.bytes, stride};
}

BorrowedGaussians describe(const AppBuffer & params, const Layout & pl, const AppBuffer * grads,
                           const Layout * gl, uint32_t count)
{
    BorrowedGaussians b;
    b.parameters.means = viewOf(params, pl.slots[0], 16);
    b.parameters.scales = viewOf(params, pl.slots[1], 16);
    b.parameters.rotations = viewOf(params, pl.slots[2], 16);
    b.parameters.opacity = viewOf(params, pl.slots[3], 4);
    b.parameters.shCoefficients = viewOf(params, pl.slots[4], 16);
    b.parameters.gaussianCount = count;
    b.parameters.shDegree = 3;
    if (grads)
    {
        b.gradients.means = viewOf(*grads, gl->slots[0], 16);
        b.gradients.scales = viewOf(*grads, gl->slots[1], 16);
        b.gradients.rotations = viewOf(*grads, gl->slots[2], 16);
        b.gradients.opacity = viewOf(*grads, gl->slots[3], 4);
        b.gradients.shCoefficients = viewOf(*grads, gl->slots[4], 16);
        b.gradients.screenMeans = viewOf(*grads, gl->slots[5], 16);
    }
    return b;
}

void writeScene(AppBuffer & params, const Layout & pl, const Scene & s, uint32_t n)
{
    std::memcpy(params.mapped + pl.slots[0].offset, s.means.data(), n * 16);
    std::memcpy(params.mapped + pl.slots[1].offset, s.scales.data(), n * 16);
    std::memcpy(params.mapped + pl.slots[2].offset, s.rotations.data(), n * 16);
    std::memcpy(params.mapped + pl.slots[3].offset, s.opacities.data(), n * 4);
    std::memcpy(params.mapped + pl.slots[4].offset, s.sh.data(), n * 16 * kCoeffs);
}

struct Result
{
    std::vector<float> image;
    GaussianGradients gradients;
};

Result renderAndDifferentiate(Renderer & r, const std::vector<float> & dLdImage)
{
    r.forward(RenderMode::Differentiable);
    Result out;
    out.image = r.readImage();
    r.backward(dLdImage.data());
    out.gradients = r.readGradients();
    return out;
}

double worstGradientError(const GaussianGradients & a, const GaussianGradients & b)
{
    return std::max({relativeError(a.means.data(), b.means.data(), a.means.size()),
                     relativeError(a.scales.data(), b.scales.data(), a.scales.size()),
                     relativeError(a.rotations.data(), b.rotations.data(), a.rotations.size()),
                     relativeError(a.opacities.data(), b.opacities.data(), a.opacities.size()),
                     relativeError(a.shCoefficients.data(), b.shCoefficients.data(),
                                   a.shCoefficients.size()),
                     relativeError(a.screenMeans.data(), b.screenMeans.data(),
                                   a.screenMeans.size())});
}

std::string fmt(const char * f, double v)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

// ---- 7. Two queues of one family, presenting ----

#ifdef SABERCAT_BORROWED_TEST_GLFW

constexpr int kWindowWidth = 320;
constexpr int kWindowHeight = 200;

// glfwInit() and glfwTerminate() as one object.
class GlfwLibrary
{
  public:
    GlfwLibrary() : m_ok(glfwInit() == GLFW_TRUE) {}
    ~GlfwLibrary()
    {
        if (m_ok)
        {
            glfwTerminate();
        }
    }
    GlfwLibrary(const GlfwLibrary &) = delete;
    GlfwLibrary & operator=(const GlfwLibrary &) = delete;

    bool ok() const
    {
        return m_ok;
    }

  private:
    bool m_ok;
};

struct WindowDeleter
{
    void operator()(GLFWwindow * window) const
    {
        glfwDestroyWindow(window);
    }
};
using WindowPtr = std::unique_ptr<GLFWwindow, WindowDeleter>;

// Destroys the window surface unless it was handed to a renderer (attachSurface
// takes over the destruction; the guard is then disowned).
struct SurfaceGuard
{
    SurfaceGuard() = default;
    ~SurfaceGuard()
    {
        if (surface != VK_NULL_HANDLE)
        {
            vkDestroySurfaceKHR(instance, surface, nullptr);
        }
    }
    SurfaceGuard(const SurfaceGuard &) = delete;
    SurfaceGuard & operator=(const SurfaceGuard &) = delete;

    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
};

// The application's own instance (with its validation messenger) and device. The
// instance comes first because the window surface needs it; the device comes after
// pickFamily() has found a family that can present to that surface. The destructor
// releases whatever was created, in dependency order.
struct OwnedVulkan
{
    explicit OwnedVulkan(const std::vector<const char *> & windowExtensions)
    {
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "borrowed_test";
        appInfo.apiVersion = kRequiredVulkanApiVersion;

        std::vector<const char *> extensions = windowExtensions;
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        const char * layer = "VK_LAYER_KHRONOS_validation";

        VkDebugUtilsMessengerCreateInfoEXT debugInfo{};
        debugInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                                    | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                                | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                                | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugInfo.pfnUserCallback = appDebugCallback;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &appInfo;
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = &layer;
        ici.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        ici.ppEnabledExtensionNames = extensions.data();
        ici.pNext = &debugInfo;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
        {
            throw std::runtime_error("two-queue host: vkCreateInstance");
        }
        const auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        if (createMessenger != nullptr)
        {
            createMessenger(instance, &debugInfo, nullptr, &messenger);
        }
    }

    ~OwnedVulkan()
    {
        if (device != VK_NULL_HANDLE)
        {
            vkDeviceWaitIdle(device);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger != VK_NULL_HANDLE)
        {
            const auto destroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            destroyMessenger(instance, messenger, nullptr);
        }
        if (instance != VK_NULL_HANDLE)
        {
            vkDestroyInstance(instance, nullptr);
        }
    }
    OwnedVulkan(const OwnedVulkan &) = delete;
    OwnedVulkan & operator=(const OwnedVulkan &) = delete;

    // The discrete GPU, as Application picks it. False when the instance has none.
    bool chooseGpu()
    {
        uint32_t gpuCount = 0;
        vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
        std::vector<VkPhysicalDevice> gpus(gpuCount);
        vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());
        if (gpus.empty())
        {
            return false;
        }
        gpu = gpus.front();
        for (VkPhysicalDevice candidate : gpus)
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            {
                gpu = candidate;
                break;
            }
        }
        return true;
    }

    // The discrete GPU (as Application picks it) and the first family with graphics
    // and compute, able to present to `surface`, that holds two queues. False when
    // there is none.
    bool pickFamily(VkSurfaceKHR surface)
    {
        if (!chooseGpu())
        {
            return false;
        }

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, families.data());
        const VkQueueFlags needed = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        for (uint32_t i = 0; i < familyCount; ++i)
        {
            VkBool32 presents = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &presents);
            if ((families[i].queueFlags & needed) == needed && presents == VK_TRUE
                && families[i].queueCount >= 2)
            {
                family = i;
                return true;
            }
        }
        return false;
    }

    // Family `family` is the first with graphics and compute that can present to
    // `surface`; family `computeFamily` is the first other family with compute. One
    // queue of each. False when there is no such pair.
    bool pickCrossFamily(VkSurfaceKHR surface)
    {
        if (!chooseGpu())
        {
            return false;
        }

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, families.data());
        const VkQueueFlags needed = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        for (uint32_t i = 0; i < familyCount; ++i)
        {
            VkBool32 presents = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &presents);
            if ((families[i].queueFlags & needed) == needed && presents == VK_TRUE
                && families[i].queueCount >= 1)
            {
                family = i;
                break;
            }
        }
        if (family == UINT32_MAX)
        {
            return false;
        }
        for (uint32_t i = 0; i < familyCount; ++i)
        {
            if (i != family && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0
                && families[i].queueCount >= 1)
            {
                computeFamily = i;
                return true;
            }
        }
        family = UINT32_MAX;
        return false;
    }

    // One queue of `family` (graphics) and one of `computeFamily` (compute), both at
    // priority 1. The requirements are the same as createDevice().
    void createCrossFamilyDevice()
    {
        DeviceRequirements requirements(
            gpu, DeviceRequirements::Options{DeviceRequirements::Need::IfSupported,
                                             DeviceRequirements::Need::Required,
                                             DeviceRequirements::Need::None,
                                             DeviceRequirements::Need::IfSupported});
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queues[2]{};
        queues[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queues[0].queueFamilyIndex = family;
        queues[0].queueCount = 1;
        queues[0].pQueuePriorities = &priority;
        queues[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queues[1].queueFamilyIndex = computeFamily;
        queues[1].queueCount = 1;
        queues[1].pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = requirements.featureChain();
        dci.queueCreateInfoCount = 2;
        dci.pQueueCreateInfos = queues;
        dci.enabledExtensionCount = static_cast<uint32_t>(requirements.deviceExtensions().size());
        dci.ppEnabledExtensionNames = requirements.deviceExtensions().data();
        if (vkCreateDevice(gpu, &dci, nullptr, &device) != VK_SUCCESS)
        {
            throw std::runtime_error("cross-family host: vkCreateDevice");
        }
        vkGetDeviceQueue(device, family, 0, &graphicsQueue);
        vkGetDeviceQueue(device, computeFamily, 0, &computeQueue);
        enabled = requirements.enabled();
    }

    // Two queues of `family`: index 0 is the compute queue, index 1 the graphics
    // queue. The requirements are the ones the borrowed app host asks for.
    void createDevice()
    {
        DeviceRequirements requirements(
            gpu, DeviceRequirements::Options{DeviceRequirements::Need::IfSupported,
                                             DeviceRequirements::Need::Required,
                                             DeviceRequirements::Need::None,
                                             DeviceRequirements::Need::IfSupported});
        const float priorities[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = family;
        qci.queueCount = 2;
        qci.pQueuePriorities = priorities;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = requirements.featureChain();
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(requirements.deviceExtensions().size());
        dci.ppEnabledExtensionNames = requirements.deviceExtensions().data();
        if (vkCreateDevice(gpu, &dci, nullptr, &device) != VK_SUCCESS)
        {
            throw std::runtime_error("two-queue host: vkCreateDevice");
        }
        vkGetDeviceQueue(device, family, 0, &computeQueue);
        vkGetDeviceQueue(device, family, 1, &graphicsQueue);
        enabled = requirements.enabled();
    }

    VulkanContext context() const
    {
        VulkanContext c;
        c.instance = instance;
        c.physicalDevice = gpu;
        c.device = device;
        c.graphicsQueue = graphicsQueue;
        c.graphicsFamily = family;
        c.computeQueue = computeQueue;
        c.computeFamily = computeFamily != UINT32_MAX ? computeFamily : family;
        return c;
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t family = UINT32_MAX;
    // Set only by pickCrossFamily(); UINT32_MAX means the compute queue shares `family`.
    uint32_t computeFamily = UINT32_MAX;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    EnabledDeviceFeatures enabled{};
};

// Polls until the framebuffer reaches (w, h) or 100 polls pass.
bool waitForFramebuffer(GLFWwindow * window, int w, int h)
{
    for (int i = 0; i < 100; ++i)
    {
        glfwWaitEventsTimeout(0.01);
        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        if (fbw == w && fbh == h)
        {
            return true;
        }
    }
    return false;
}

#endif

// The borrowed path with the graphics and compute queues on two different queues of
// one family: the renderer submits forward/backward to the compute queue and presents
// through the graphics queue. Self-contained: it makes its own instance and device,
// and its own window surface, since Application has no surface extensions.
void testTwoQueuePresent()
{
    std::printf("(7) borrowed two-queue present: one family, two queues, a hidden window\n");
#ifndef SABERCAT_BORROWED_TEST_GLFW
    std::printf("    [SKIP] built without GLFW\n");
#else
    GlfwLibrary glfw;
    if (!glfw.ok())
    {
        std::printf("    [SKIP] no display: glfwInit failed\n");
        return;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    WindowPtr window(
        glfwCreateWindow(kWindowWidth, kWindowHeight, "sabercat borrowed_test", nullptr, nullptr));
    if (!window || !glfwVulkanSupported())
    {
        std::printf("    [SKIP] no display: no hidden window with Vulkan\n");
        return;
    }

    // Declared in destruction order: the renderer goes first, then the surface guard,
    // the instance and device, the window, and finally glfwTerminate().
    uint32_t extensionCount = 0;
    const char ** extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    OwnedVulkan host(std::vector<const char *>(extensions, extensions + extensionCount));

    SurfaceGuard surface;
    surface.instance = host.instance;
    if (glfwCreateWindowSurface(host.instance, window.get(), nullptr, &surface.surface)
        != VK_SUCCESS)
    {
        throw std::runtime_error("two-queue: glfwCreateWindowSurface failed");
    }
    if (!host.pickFamily(surface.surface))
    {
        std::printf("    [SKIP] no queue family with graphics, compute and presentation that holds "
                    "two queues\n");
        return;
    }
    host.createDevice();

    Renderer r(kWidth, kHeight);
    r.initializeBorrowed(host.context(), host.enabled, SHADER_DIR);
    check(r.graphicsQueue() == host.graphicsQueue && r.computeQueue() == host.computeQueue
              && host.graphicsQueue != host.computeQueue && r.graphicsQueueFamily() == host.family
              && r.computeQueueFamily() == host.family,
          "two queues: graphics and compute are different queues of one family");

    const VkInstance instance = host.instance;
    const VkSurfaceKHR handle = surface.surface;
    r.attachSurface(handle, kWindowWidth, kWindowHeight,
                    [instance, handle]() { vkDestroySurfaceKHR(instance, handle, nullptr); });
    surface.surface = VK_NULL_HANDLE; // the renderer destroys it at shutdown()

    const Scene scene = makeScene();
    r.setGaussians(prefixInput(scene, kTotal));
    // present() returns void and throws on failure: count the throws so the test fails
    // on its own assertions, not only on validation output.
    int presentFailures = 0;
    const auto present = [&r, &presentFailures]() -> bool
    {
        try
        {
            r.present();
            return true;
        }
        catch (const std::exception & e)
        {
            ++presentFailures;
            std::printf("    present() threw: %s\n", e.what());
            return false;
        }
    };
    const auto frame = [&r, &present]() -> bool
    {
        r.setCamera(makeCamera(r.width(), r.height()));
        r.forward();
        return present();
    };

    for (int i = 0; i < 60; ++i)
    {
        glfwPollEvents();
        frame();
    }
    present(); // a second present with no forward in between
    present();

    // A UI callback that throws makes present() throw mid-recording. The next present()
    // rebuilds the swapchain and frame contexts, and frames after that render normally.
    r.setUiRenderCallback([](VkCommandBuffer) { throw std::runtime_error("injected UI failure"); });
    r.setCamera(makeCamera(r.width(), r.height()));
    r.forward();
    bool threw = false;
    try
    {
        r.present(); // not through the counting lambda: the throw is expected
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    check(threw, "present() throws for a throwing UI callback");
    r.setUiRenderCallback({});
    check(present(), "present() rebuilds and succeeds after a throwing UI callback");
    bool recovered = true;
    for (int i = 0; i < 10; ++i)
    {
        glfwPollEvents();
        recovered = frame() && recovered;
    }
    check(recovered, "each of the 10 frames after the throwing UI callback presents");
    r.forward();
    const std::vector<float> afterThrow = r.readImage();
    bool afterThrowNonZero = false;
    for (size_t i = 0; i < afterThrow.size() && !afterThrowNonZero; ++i)
    {
        afterThrowNonZero = afterThrow[i] != 0.0f;
    }
    check(afterThrowNonZero, "readImage() after a throwing UI callback is non-zero");

    // Resize: the renderer follows the window once the swapchain is rebuilt.
    const int targetW = 300, targetH = 170;
    glfwSetWindowSize(window.get(), targetW, targetH);
    const bool framebufferResized = waitForFramebuffer(window.get(), targetW, targetH);
    for (int i = 0; i < 50 && (r.width() != uint32_t(targetW) || r.height() != uint32_t(targetH));
         ++i)
    {
        glfwPollEvents();
        frame();
    }
    for (int i = 0; i < 10; ++i)
    {
        glfwPollEvents();
        frame();
    }
    r.forward();
    const std::vector<float> image = r.readImage();
    const bool followed = framebufferResized && r.width() == uint32_t(targetW)
                          && r.height() == uint32_t(targetH)
                          && image.size() == size_t(targetW) * size_t(targetH) * 4;
    bool anyNonZero = false;
    for (size_t i = 0; i < image.size() && !anyNonZero; ++i)
    {
        anyNonZero = image[i] != 0.0f;
    }

    check(presentFailures == 0, "every present() succeeded");
    check(anyNonZero, "readImage() returned an image with non-zero contents");

    r.shutdown(); // releases the surface through the callback given to attachSurface
    check(followed, "borrowed two-queue present: 60 frames, double present, resize, shutdown "
                    "without validation errors");
#endif
}

// (8) Presenting needs the graphics queue in the submit (compute) queue's family, so a
// borrowed device whose graphics and compute queues are in different families cannot
// take a surface. The refusal leaves the surface with the caller, and headless rendering
// still works. Self-contained, like testTwoQueuePresent.
void testCrossFamilyAttach()
{
    std::printf("(8) borrowed mixed families: attachSurface is refused\n");
#ifndef SABERCAT_BORROWED_TEST_GLFW
    std::printf("    [SKIP] built without GLFW\n");
#else
    GlfwLibrary glfw;
    if (!glfw.ok())
    {
        std::printf("    [SKIP] no display: glfwInit failed\n");
        return;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    WindowPtr window(
        glfwCreateWindow(kWindowWidth, kWindowHeight, "sabercat borrowed_test", nullptr, nullptr));
    if (!window || !glfwVulkanSupported())
    {
        std::printf("    [SKIP] no display: no hidden window with Vulkan\n");
        return;
    }

    // Declared in destruction order: the renderer goes first, then the release flag it
    // may reference, the surface guard, the instance and device, and the window.
    uint32_t extensionCount = 0;
    const char ** extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    OwnedVulkan host(std::vector<const char *>(extensions, extensions + extensionCount));

    SurfaceGuard surface;
    surface.instance = host.instance;
    if (glfwCreateWindowSurface(host.instance, window.get(), nullptr, &surface.surface)
        != VK_SUCCESS)
    {
        throw std::runtime_error("cross-family: glfwCreateWindowSurface failed");
    }
    if (!host.pickCrossFamily(surface.surface))
    {
        std::printf("    [SKIP] no second compute-capable queue family\n");
        return;
    }
    host.createCrossFamilyDevice();

    bool released = false;
    Renderer r(kWidth, kHeight);
    r.initializeBorrowed(host.context(), host.enabled, SHADER_DIR);

    bool refused = false;
    std::string what;
    try
    {
        r.attachSurface(surface.surface, kWindowWidth, kWindowHeight,
                        [&released]() { released = true; });
    }
    catch (const std::exception & e)
    {
        refused = true;
        what = e.what();
    }
    std::printf("    attachSurface threw: %s\n", what.c_str());
    check(refused, "attachSurface refuses mixed queue families");
    const std::string graphicsPart = "graphics queue is in family " + std::to_string(host.family);
    const std::string computePart =
        "submit (compute) queue in family " + std::to_string(host.computeFamily);
    check(what.find(graphicsPart) != std::string::npos && what.find(computePart) != std::string::npos,
          "the refusal names both queue families (" + std::to_string(host.family) + " and "
              + std::to_string(host.computeFamily) + ")");
    check(!released, "the refused surface's release callback was not called");

    // Headless rendering still works on the mixed-family device.
    const Scene scene = makeScene();
    r.setGaussians(prefixInput(scene, kTotal));
    r.setCamera(makeCamera(r.width(), r.height()));
    r.forward();
    const std::vector<float> img = r.readImage();
    bool anyNonZero = false;
    for (size_t i = 0; i < img.size() && !anyNonZero; ++i)
    {
        anyNonZero = img[i] != 0.0f;
    }
    check(!img.empty() && anyNonZero, "headless rendering works after the refused attach");

    bool presentThrew = false;
    try
    {
        r.present(); // no surface attached: a no-op, not an error
    }
    catch (const std::exception &)
    {
        presentThrew = true;
    }
    check(!presentThrew, "present() with no surface attached does not throw");
    // The renderer did not take the surface: the guard above destroys it.
#endif
}

} // namespace

int main()
{
    try
    {
        const Scene scene = makeScene();
        const std::vector<float> dLdImage = makeImageGradient(kWidth, kHeight);
        const std::vector<float> dLdSmall = makeImageGradient(kSmallWidth, kSmallHeight);

        // ---- Model A reference: Sabercat owns everything. ----
        Renderer ref(kWidth, kHeight);
        if (!ref.initialize({}, true, SHADER_DIR))
        {
            std::printf("[FAIL] reference renderer initialize\n");
            return 1;
        }
        // Section 7 owns its own instance and device, so it runs whether or not the
        // device has fp32 buffer atomics (the early return below skips the rest).
        testTwoQueuePresent();
        testCrossFamilyAttach();
        if (!ref.backwardSupported())
        {
            std::printf("[SKIP] device lacks fp32 buffer atomics\n");
            ref.shutdown();
            return g_failures == 0 ? 0 : 1;
        }
        ref.setCamera(makeCamera(kWidth, kHeight));
        ref.setGaussians(prefixInput(scene, 5));
        const Result ref5 = renderAndDifferentiate(ref, dLdImage);
        ref.setGaussians(prefixInput(scene, kTotal));
        const Result ref12 = renderAndDifferentiate(ref, dLdImage);
        check(ref.ownsDevice() && !ref.gaussiansBorrowed(), "model A: owns its device and scene");

        // ---- The application (owns the borrowed device). ----
        auto app = std::make_unique<Application>();
        app->buffers.reserve(16);
        const VkDeviceSize align =
            std::max<VkDeviceSize>(app->properties.limits.minStorageBufferOffsetAlignment, 16);
        const Layout pl(kParamBytes, kCapacity, align);
        const Layout gl(kGradBytes, kCapacity, align);
        AppBuffer & params = *app->createBuffer(pl.total);
        AppBuffer & grads = *app->createBuffer(gl.total);
        writeScene(params, pl, scene, kTotal);

        // 1. Borrowed device + borrowed buffers == Sabercat-owned device.
        {
            const EnabledDeviceFeatures enabled = app->requirements->enabled();
            check(enabled.apiVersion == kRequiredVulkanApiVersion
                      && enabled.shaderBufferFloat32AtomicAdd && !enabled.swapchain,
                  "DeviceRequirements: training enabled, no presentation, Vulkan 1.4");
            // This device asks for no mesh features, so none of the mesh bits is declared.
            check(!enabled.fragmentStoresAndAtomics && !enabled.fragmentShadingRate
                      && !enabled.sampledImageNonUniformIndexing && !enabled.samplerAnisotropy
                      && !enabled.independentBlend,
                  "meshes None: the mesh bits are not declared on the borrowed device");
            check(sizeof(EnabledDeviceFeatures) == 16, "EnabledDeviceFeatures must be 16 bytes");
            // Meshes IfSupported: independentBlend is declared exactly when the GPU has it, and the
            // chain carries it. Declaring it on a GPU that has it is accepted, so no rejection here.
            DeviceRequirements meshes(app->gpu, DeviceRequirements::Options{
                                                    DeviceRequirements::Need::None,
                                                    DeviceRequirements::Need::None,
                                                    DeviceRequirements::Need::None,
                                                    DeviceRequirements::Need::IfSupported});
            VkPhysicalDeviceFeatures core{};
            vkGetPhysicalDeviceFeatures(app->gpu, &core);
            const EnabledDeviceFeatures withMeshes = meshes.enabled();
            check(withMeshes.independentBlend == (core.independentBlend == VK_TRUE)
                      && !withMeshes.reserved0 && !withMeshes.reserved1 && !withMeshes.reserved2,
                  "meshes IfSupported declares independentBlend exactly when the GPU supports it");
            const auto * chain = static_cast<const VkPhysicalDeviceFeatures2 *>(meshes.featureChain());
            check(chain->features.independentBlend == (core.independentBlend == VK_TRUE),
                  "meshes IfSupported sets independentBlend in the chain exactly when supported");
            if (core.independentBlend == VK_TRUE)
            {
                std::printf("[SKIP] independentBlend adopt rejection: device supports independentBlend\n");
            }
        }
        Renderer b(kWidth, kHeight);
        b.initializeBorrowed(app->context(), app->requirements->enabled(), SHADER_DIR);
        check(!b.ownsDevice() && b.device() == app->device && b.computeQueue() == app->queue,
              "borrowed renderer runs on the application's device and queue");
        check(!b.deviceFeatures().hasDedicatedComputeQueue,
              "compute-only borrowed context: hasDedicatedComputeQueue is false");
        check(b.backwardSupported(), "declared fp32 atomics enable backward()");
        b.setCamera(makeCamera(kWidth, kHeight));
        b.borrowGaussians(describe(params, pl, &grads, &gl, kTotal));
        check(b.gaussiansBorrowed() && b.gaussianCount() == kTotal && b.gaussianCapacity() == kCapacity,
              "borrowGaussians: count 12, capacity 16 (what the buffers hold)");
        {
            const CanonicalGaussianBufferViews v = b.gaussianViews();
            const CanonicalGaussianGradientViews g = b.gradientViews();
            check(v.means.buffer == params.buffer && v.shCoefficients.offset == pl.slots[4].offset
                      && g.opacity.buffer == grads.buffer && g.screenMeans.offset == gl.slots[5].offset,
                  "gaussianViews()/gradientViews() are the borrowed views");
        }
        const Result got = renderAndDifferentiate(b, dLdImage);
        check(identical(got.image, ref12.image), "borrowed render bit-identical to model A");
        check(worstGradientError(got.gradients, ref12.gradients) <= 1e-5,
              "borrowed gradients match model A " + fmt("(worst rel. %.3g, tol 1e-5)",
                                                         worstGradientError(got.gradients, ref12.gradients)));
        {
            // backward() wrote straight into the application's memory.
            std::vector<float> opac(kTotal);
            std::memcpy(opac.data(), grads.mapped + gl.slots[3].offset, kTotal * 4);
            check(std::memcmp(opac.data(), got.gradients.opacities.data(), kTotal * 4) == 0,
                  "gradients land in the application's own buffer");
        }

        // 2a. A second renderer, another image size, the SAME buffers.
        Renderer small(kSmallWidth, kSmallHeight);
        small.initializeBorrowed(app->context(), app->requirements->enabled(), SHADER_DIR);
        small.setCamera(makeCamera(kSmallWidth, kSmallHeight));
        small.borrowGaussians(describe(params, pl, nullptr, nullptr, kTotal));
        small.forward(RenderMode::Differentiable);
        const std::vector<float> smallImage = small.readImage();
        // Model A at that size via setImageSize (6).
        const BufferView bigView = [&]
        {
            ref.forward(RenderMode::Differentiable);
            return ref.imageView();
        }();
        ref.setImageSize(kSmallWidth, kSmallHeight);
        check(throwsAnything([&] { ref.imageView(); }) && throwsAnything([&] { ref.readImage(); }),
              "setImageSize invalidates the last forward (imageView/readImage throw)");
        ref.setCamera(makeCamera(kSmallWidth, kSmallHeight));
        ref.forward(RenderMode::Differentiable);
        check(ref.imageView().buffer != bigView.buffer
                  && ref.imageView().size == kSmallWidth * kSmallHeight * 16ull,
              "setImageSize gives a new image view of the new size");
        check(ref.width() == kSmallWidth && ref.height() == kSmallHeight, "setImageSize updates width/height");
        check(identical(smallImage, ref.readImage()),
              "second renderer (40x30) on the same borrowed buffers == model A after setImageSize");
        {
            // Its gradients are Sabercat-allocated (none borrowed) and match.
            small.backward(dLdSmall.data());
            ref.backward(dLdSmall.data());
            const double err = worstGradientError(small.readGradients(), ref.readGradients());
            check(small.gradientViews().means.buffer != grads.buffer && err <= 1e-5,
                  "unborrowed gradients are Sabercat-allocated and match " + fmt("(%.3g)", err));
        }
        check(!throwsAnything([&] { ref.setImageSize(kSmallWidth, kSmallHeight); }),
              "setImageSize to the same size is a no-op");
        ref.setImageSize(kWidth, kHeight);
        ref.setCamera(makeCamera(kWidth, kHeight));

        // 2b. A renderer borrowing the MODEL A renderer's device and scene.
        {
            Renderer share(kWidth, kHeight);
            share.initializeBorrowed(ref.vulkanContext(), ref.enabledDeviceFeatures(), SHADER_DIR);
            share.setCamera(makeCamera(kWidth, kHeight));
            BorrowedGaussians bg;
            bg.parameters = ref.gaussianViews();
            share.borrowGaussians(bg);
            share.forward(RenderMode::Differentiable);
            check(share.device() == ref.device() && identical(share.readImage(), ref12.image),
                  "renderer on a model-A renderer's device renders its scene bit-identically");
            share.shutdown(); // before the owner's
        }

        // 2c. A borrowed renderer with a depth output, its gradients written
        // into the application's buffers, against model A with the same layout.
        {
            Renderer bd(kWidth, kHeight, DepthLayout::DepthCoverage);
            bd.initializeBorrowed(app->context(), app->requirements->enabled(), SHADER_DIR);
            bd.setCamera(makeCamera(kWidth, kHeight));
            bd.borrowGaussians(describe(params, pl, &grads, &gl, kTotal));
            bd.forward(RenderMode::Differentiable);
            const std::vector<float> image = bd.readImage();
            const std::vector<float> depth = bd.readDepth();
            bd.backward(image.data(), depth.data());
            const GaussianGradients withDepth = bd.readGradients();
            bd.backward(image.data());
            const GaussianGradients colorOnly = bd.readGradients();
            bd.shutdown(); // before the application's device goes

            Renderer refD(kWidth, kHeight, DepthLayout::DepthCoverage);
            if (!refD.initialize({}, true, SHADER_DIR))
            {
                std::printf("[FAIL] depth reference renderer initialize\n");
                return 1;
            }
            refD.setCamera(makeCamera(kWidth, kHeight));
            refD.setGaussians(prefixInput(scene, kTotal));
            refD.forward(RenderMode::Differentiable);
            const std::vector<float> refImage = refD.readImage();
            const std::vector<float> refDepth = refD.readDepth();
            refD.backward(refImage.data(), refDepth.data());
            const GaussianGradients refWithDepth = refD.readGradients();
            refD.shutdown();

            const double err = worstGradientError(withDepth, refWithDepth);
            const double depthEffect = worstGradientError(withDepth, colorOnly);
            check(identical(image, refImage) && err <= 1e-5,
                  "borrowed depth gradient == model A with DepthCoverage " + fmt("(worst rel. %.3g, tol 1e-5)", err));
            check(depthEffect > 1e-2,
                  "borrowed depth gradient differs from the color-only gradient " + fmt("(worst rel. %.3g)", depthEffect));
        }

        // 3. Densification rules on borrowed storage.
        {
            const uint64_t gen = b.storageGeneration();
            b.setGaussianCount(5);
            check(b.storageGeneration() == gen && b.gaussianViews().means.buffer == params.buffer,
                  "setGaussianCount within the borrowed capacity keeps handles and generation");
            const Result got5 = renderAndDifferentiate(b, dLdImage);
            check(identical(got5.image, ref5.image)
                      && worstGradientError(got5.gradients, ref5.gradients) <= 1e-5,
                  "count 5 over borrowed storage == fresh 5-Gaussian scene");
            check(throwsAnything([&] { b.setGaussianCount(kCapacity + 1); }),
                  "setGaussianCount beyond the borrowed capacity throws");
            check(throwsAnything([&] { b.reserveGaussians(64); }) && b.gaussianCapacity() == kCapacity,
                  "reserveGaussians refuses on borrowed storage");
            b.setGaussianCount(kTotal);

            // The owner grows: bigger buffers, copy, borrow again.
            const Layout pl2(kParamBytes, 2 * kCapacity, align);
            AppBuffer & params2 = *app->createBuffer(pl2.total);
            writeScene(params2, pl2, scene, kTotal);
            b.borrowGaussians(describe(params2, pl2, nullptr, nullptr, kTotal));
            check(b.storageGeneration() > gen && b.gaussianCapacity() == 2 * kCapacity
                      && b.gaussianViews().means.buffer == params2.buffer,
                  "re-borrowing larger buffers: new handles, capacity 32, generation advances");
            b.forward(RenderMode::Differentiable);
            check(identical(b.readImage(), ref12.image), "re-borrowed scene renders the same");
            b.borrowGaussians(describe(params, pl, &grads, &gl, kTotal));
        }

        // 4. Synchronization: the application rewrites Gaussian 0's opacity
        // on the shared queue, NOT waited on, then renders.
        {
            ref.setGaussians(prefixInput(scene, kTotal));
            Scene changed = scene;
            changed.opacities[0] = 0.95f;
            ref.setGaussians(prefixInput(changed, kTotal));
            ref.forward(RenderMode::Differentiable);
            const std::vector<float> want = ref.readImage();

            const float value = 0.95f;
            app->submitUnwaited([&](VkCommandBuffer cmd)
                                { vkCmdUpdateBuffer(cmd, params.buffer, pl.slots[3].offset, 4, &value); });
            b.forward(RenderMode::Differentiable);
            check(!identical(want, ref12.image) && identical(b.readImage(), want),
                  "an un-waited write on the compute queue is seen by the next forward()");
            std::memcpy(params.mapped + pl.slots[3].offset, scene.opacities.data(), 4);
            ref.setGaussians(prefixInput(scene, kTotal));
        }

        // 5a. Malformed scenes: rejected, and the current scene survives.
        {
            const BorrowedGaussians good = describe(params, pl, &grads, &gl, kTotal);
            const auto rejects = [&](BorrowedGaussians bad, const std::string & needle,
                                     const std::string & what)
            {
                const uint64_t gen = b.storageGeneration();
                expectRejected([&] { b.borrowGaussians(bad); }, needle, "rejects " + what);
                if (b.storageGeneration() != gen || b.gaussianViews().means.buffer != params.buffer)
                {
                    check(false, "a rejected scene changed the renderer (" + what + ")");
                }
            };
            BorrowedGaussians bad = good;
            bad.parameters.means.buffer = VK_NULL_HANDLE;
            rejects(bad, "parameters.means: buffer is VK_NULL_HANDLE", "a missing parameter stream");
            bad = good;
            bad.parameters.scales.stride = 12;
            rejects(bad, "parameters.scales: stride 12", "a non-canonical stride");
            bad = good;
            bad.parameters.opacity.offset += 4;
            bad.parameters.opacity.size -= 4;
            rejects(bad, "minStorageBufferOffsetAlignment", "a misaligned offset");
            bad = good;
            bad.parameters.shCoefficients.size = pl.total; // runs past the buffer end
            rejects(bad, "runs past the end of its buffer", "a range past the buffer's end");
            bad = good;
            bad.parameters.rotations.size = 8;
            rejects(bad, "holds no whole Gaussian", "a stream smaller than one Gaussian");
            bad = good;
            bad.parameters.gaussianCount = kCapacity + 1;
            rejects(bad, "outside [1, capacity", "a count above the capacity");
            bad = good;
            bad.parameters.gaussianCount = 0;
            rejects(bad, "outside [1, capacity", "a zero count");
            bad = good;
            bad.parameters.shDegree = 4;
            rejects(bad, "shDegree 4 exceeds 3", "SH degree 4");
            bad = good;
            bad.gradients.rotations.buffer = VK_NULL_HANDLE;
            rejects(bad, "5 of 6 streams given", "partial gradient views");
            bad = good;
            bad.gradients.opacity.size = 4 * (kCapacity - 1);
            rejects(bad, "fewer than the parameter capacity", "a gradient stream below capacity");
            bad = good;
            bad.parameters.scales.offset = bad.parameters.means.offset;
            rejects(bad, "parameters.means and parameters.scales overlap", "overlapping parameter streams");
            bad = good;
            bad.gradients.means = bad.parameters.means;
            rejects(bad, "parameters.means and gradients.means overlap",
                    "gradients aliasing parameters");
            bad = good;
            bad.parameters.confidence = BufferView{params.buffer, 0, 64, 16};
            rejects(bad, "parameters.confidence: stride 16", "a malformed optional confidence stream");
            b.forward(RenderMode::Differentiable);
            check(identical(b.readImage(), ref12.image), "after every rejection the scene still renders");
        }

        // 5b. Malformed contexts and declarations.
        {
            const VulkanContext good = app->context();
            const EnabledDeviceFeatures enabled = app->requirements->enabled();
            const auto rejects = [&](const VulkanContext & c, const EnabledDeviceFeatures & e,
                                     const std::string & needle, const std::string & what)
            {
                Renderer r(8, 8);
                expectRejected([&] { r.initializeBorrowed(c, e, SHADER_DIR); }, needle,
                               "rejects " + what);
            };
            VulkanContext c = good;
            c.device = VK_NULL_HANDLE;
            rejects(c, enabled, "device is VK_NULL_HANDLE", "a null device");
            c = good;
            c.computeQueue = VK_NULL_HANDLE;
            rejects(c, enabled, "neither a compute nor a graphics queue", "a context with no queue");
            c = good;
            c.computeFamily = static_cast<uint32_t>(app->families.size());
            rejects(c, enabled, "out of range", "a queue family out of range");
            c = good;
            c.computeFamily = UINT32_MAX;
            rejects(c, enabled, "without its family index", "a queue without its family");
            for (uint32_t f = 0; f < app->families.size(); ++f)
            {
                if (!(app->families[f].queueFlags & VK_QUEUE_COMPUTE_BIT))
                {
                    c = good;
                    c.computeFamily = f;
                    rejects(c, enabled, "lacks VK_QUEUE_COMPUTE_BIT",
                            "a compute queue on a family without compute");
                    break;
                }
            }
            EnabledDeviceFeatures e = enabled;
            e.apiVersion = VK_API_VERSION_1_2;
            rejects(good, e, "declared apiVersion 1.2 is below the required 1.4", "a declared Vulkan 1.2");
            e.apiVersion = VK_API_VERSION_1_3;
            rejects(good, e, "declared apiVersion 1.3 is below the required 1.4", "a declared Vulkan 1.3");
            e.apiVersion = VK_MAKE_API_VERSION(1, 1, 4, 0);
            rejects(good, e, "Vulkan SC variant 1 1.4", "a declared Vulkan SC variant");
            e = enabled;
            e.swapchain = true;
            rejects(good, e, "no graphics queue", "a swapchain without a graphics queue");
            // This device never enabled VK_KHR_fragment_shading_rate, so declaring it is a lie. A GPU
            // without the extension refuses the declaration earlier, with the same prefix.
            EnabledDeviceFeatures shading = enabled;
            shading.fragmentShadingRate = true;
            rejects(good, shading, "fragmentShadingRate declared enabled",
                    "a declared fragment shading rate the device has no extension for");
            c = good;
            if (app->families[app->family].queueFlags & VK_QUEUE_GRAPHICS_BIT)
            {
                c.graphicsQueue = app->queue;
                c.graphicsFamily = app->family;
                rejects(c, e, "VK_KHR_swapchain is not enabled on the device",
                        "a declared swapchain the device does not have");
            }

            // Undeclared atomics: forward works, backward refuses.
            Renderer noAtomics(kWidth, kHeight);
            e = enabled;
            e.shaderBufferFloat32AtomicAdd = false;
            noAtomics.initializeBorrowed(good, e, SHADER_DIR);
            noAtomics.setCamera(makeCamera(kWidth, kHeight));
            noAtomics.borrowGaussians(describe(params, pl, nullptr, nullptr, kTotal));
            noAtomics.forward(RenderMode::Differentiable);
            check(!noAtomics.backwardSupported() && identical(noAtomics.readImage(), ref12.image)
                      && throwsAnything([&] { noAtomics.backward(dLdImage.data()); }),
                  "undeclared fp32 atomics: forward renders, backward refuses");
            check(throwsAnything([&] { noAtomics.attachSurface(VK_NULL_HANDLE, 8, 8, [] {}); })
                      && throwsAnything([&] { noAtomics.setUiRenderCallback([](VkCommandBuffer) {}); }),
                  "headless borrowed device: attachSurface and the UI callback refuse");
            noAtomics.shutdown();
        }

        small.shutdown();
        b.shutdown();
        app.reset(); // the owner destroys its device after every borrower
        ref.shutdown();
    }
    catch (const std::exception & e)
    {
        std::printf("[FAIL] exception: %s\n", e.what());
        return 1;
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
