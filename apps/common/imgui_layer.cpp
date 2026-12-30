// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "imgui_layer.h"

#include "app_util.h"

#include "sabercat/vk_check.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <utility>

namespace
{

// Runs `undo` when it goes out of scope, unless disarm() was called first. init()
// uses one per completed setup step, so a throw undoes exactly those steps, in
// reverse order of creation.
template <typename Undo>
class ScopeGuard
{
public:
    explicit ScopeGuard(Undo undo) : m_undo(std::move(undo)) {}

    ~ScopeGuard()
    {
        if (m_armed)
        {
            m_undo();
        }
    }

    ScopeGuard(const ScopeGuard &) = delete;
    ScopeGuard & operator=(const ScopeGuard &) = delete;

    void disarm() noexcept
    {
        m_armed = false;
    }

private:
    Undo m_undo;
    bool m_armed = true;
};

} // namespace

namespace sabercat::app
{

void ImGuiLayer::init(GLFWwindow * window, Renderer & renderer)
{
    // -- Dear ImGui: the debug UI. App-level only (renderer.h has no
    // idea this exists) -- registered as a draw callback the renderer
    // invokes at the right point in present() (see setUiRenderCallback).
    // Uses dynamic rendering (vkCmdBeginRendering), not a VkRenderPass:
    // this renderer has none, being pure-compute otherwise, and
    // Device enables VK_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES
    // (core since Vulkan 1.3; Sabercat targets 1.4) specifically so a UI layer never
    // needs one.
    VkDescriptorPoolSize imguiPoolSizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
    };
    VkDescriptorPoolCreateInfo imguiPoolInfo{};
    imguiPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    imguiPoolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    imguiPoolInfo.maxSets = 8;
    imguiPoolInfo.poolSizeCount = 1;
    imguiPoolInfo.pPoolSizes = imguiPoolSizes;
    VkDescriptorPool poolHandle = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(renderer.device(), &imguiPoolInfo, nullptr, &poolHandle),
            "Failed to create Dear ImGui descriptor pool");

    // Owns the pool from here on. It is destroyed when this local goes out of
    // scope, unless it was moved into m_pool at the end of init().
    decltype(m_pool) pool(poolHandle, PoolDeleter{renderer.device()});

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ScopeGuard contextGuard([] { ImGui::DestroyContext(); });
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForVulkan(window, true);
    ScopeGuard glfwGuard([] { ImGui_ImplGlfw_Shutdown(); });

    VkFormat colorFormat = renderer.swapchainFormat();
    VkPipelineRenderingCreateInfo pipelineRenderingInfo{};
    pipelineRenderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pipelineRenderingInfo.colorAttachmentCount = 1;
    pipelineRenderingInfo.pColorAttachmentFormats = &colorFormat;

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = renderer.instance();
    initInfo.PhysicalDevice = renderer.physicalDevice();
    initInfo.Device = renderer.device();
    initInfo.QueueFamily = renderer.graphicsQueueFamily();
    initInfo.Queue = renderer.graphicsQueue();
    initInfo.DescriptorPool = pool.get();
    initInfo.MinImageCount = 2;
    initInfo.ImageCount = 2;
    initInfo.UseDynamicRendering = true;
    initInfo.PipelineRenderingCreateInfo = pipelineRenderingInfo;
    initInfo.CheckVkResultFn = checkVkResult;
    // The guard is armed before the call because ImGui_ImplVulkan_Init can throw
    // (through checkVkResult) after it has already allocated its backend data.
    // That data exists only once BackendRendererUserData is set, so the undo
    // checks it first.
    ScopeGuard vulkanGuard([]
                           {
                               if (ImGui::GetIO().BackendRendererUserData != nullptr)
                               {
                                   ImGui_ImplVulkan_Shutdown();
                               }
                           });
    ImGui_ImplVulkan_Init(&initInfo);

    renderer.setUiRenderCallback([](VkCommandBuffer cmd)
                                 { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd); });

    // Every step succeeded: keep them. Undo runs in reverse order of creation
    // on the throw paths above, and never runs from here on.
    vulkanGuard.disarm();
    glfwGuard.disarm();
    contextGuard.disarm();
    m_pool = std::move(pool);
    m_initialized = true;
}

void ImGuiLayer::beginFrame()
{
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void ImGuiLayer::shutdown(Renderer & renderer)
{
    // Clear the UI callback first, so a present() after this call draws no UI and
    // never calls into the backend torn down below. An empty function is always
    // accepted, so this runs whether or not init() completed.
    renderer.setUiRenderCallback({});

    // Dear ImGui's Vulkan backend owns real device resources (font texture,
    // pipeline) that must be destroyed before Device::shutdown() frees the
    // VmaAllocator/VkDevice they depend on -- the same ordering hazard fixed
    // in Renderer::shutdown() for its own GPU-resource-holding members.
    if (m_initialized)
    {
        vkDeviceWaitIdle(renderer.device());
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        m_initialized = false;
    }
    // Destroys the pool on the device that created it. A null pool is a no-op,
    // so a second shutdown() does nothing.
    m_pool.reset();
}

} // namespace sabercat::app
