// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Sabercat Viewer -- interactive viewer application.
//
// Demonstrates the app/library boundary: this app owns the GLFW window and
// injects the required Vulkan instance extensions; the renderer stays
// windowing-agnostic and only ever sees a VkSurfaceKHR.

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "about_logo.h"
#include "about_panel.h"
#include "app_policy.h"
#include "app_state.h"
#include "app_util.h"
#include "asset_scan.h"
#include "borrowed_vulkan_host.h"
#include "debug_gate.h"
#include "file_dialog.h"
#include "imgui_layer.h"
#include "log_files.h"
#include "orbit_camera.h"
#include "project_scene.h"
#include "relight_panel.h"
#include "shader_dir.h"
#include "system_info.h"
#include "window_icon.h"

#include "sabercat/device.h"
#include "sabercat/forward_pass.h"
#include "sabercat/gaussian_cloud.h"
#include "sabercat/lighting.h"
#include "sabercat/logger.h"
#include "sabercat/project.h"
#include "sabercat/renderer.h"
#include "sabercat/scene_loader.h"
#include "sabercat/sort_settings.h"
#include "sabercat/version.h"
#include "sabercat/vk_check.h"

using namespace sabercat;
using namespace sabercat::app;

namespace fs = std::filesystem;

// A file dropped onto the window (any format loadScene understands), picked up
// by the main loop. GLFW calls this from glfwPollEvents on the main thread.
std::string g_droppedPath;
void onDrop(GLFWwindow *, int count, const char ** paths)
{
    if (count > 0)
    {
        g_droppedPath = paths[0];
    }
}

// The last element of a scene path, for the scene list (the full path is the tooltip).
std::string sceneFileLabel(const std::string & path)
{
    const size_t lastSlash = path.find_last_of("/\\");
    return (lastSlash != std::string::npos) ? path.substr(lastSlash + 1) : path;
}

// The reason meshes cannot run on this device (Device::requireMeshRendering names the unmet
// requirement), or empty when they can.
std::string meshSupportProblem(Renderer & renderer)
{
    if (renderer.meshesSupported())
    {
        return {};
    }
    try
    {
        renderer.sabercatDevice().requireMeshRendering();
    }
    catch (const std::exception & e)
    {
        return e.what();
    }
    return "Meshes are not supported on this device.";
}

// True when `path` ends in .sabercat (the extension, case-insensitive).
bool isProjectPath(const std::string & path)
{
    const std::string extension = ".sabercat";
    if (path.size() < extension.size())
    {
        return false;
    }
    for (size_t i = 0; i < extension.size(); ++i)
    {
        const char c = path[path.size() - extension.size() + i];
        if (std::tolower(static_cast<unsigned char>(c)) != extension[i])
        {
            return false;
        }
    }
    return true;
}

// Whether a project's app-state block stores a camera. Studio writes one on every save; a
// project without one is framed like any other scene.
bool hasCameraFrame(const std::string & appStateJson)
{
    const nlohmann::json root = nlohmann::json::parse(appStateJson, nullptr, false);
    if (!root.is_object())
    {
        return false;
    }
    const auto camera = root.find("camera");
    return camera != root.end() && camera->is_object() && !camera->empty();
}

// One layer of an open project, as the Project section shows it.
struct ProjectLayerView
{
    std::string name;
    std::string problem; // why the layer is not drawn; empty when it is usable
    std::vector<std::string> warnings;
    uint64_t count = 0; // Gaussians of a splat layer, triangles of a mesh layer
    bool mesh = false;
    bool visible = true;
};

// What the Viewer shows about an open .sabercat file. It is built from the loaded project,
// which is released once applied. The Viewer never writes the file.
struct ProjectView
{
    std::string fileName;
    std::string savedWith;
    std::vector<ProjectLayerView> layers;
    int64_t formatVersion = 2;
};

// The Project section's rows. `deviceProblem` says why meshes cannot run on this device
// (empty when they can).
ProjectView describeProject(const std::string & path, const Project & project, const std::string & deviceProblem)
{
    ProjectView view;
    view.fileName = sceneFileLabel(path);
    view.savedWith = project.savedWithVersion;
    view.formatVersion = project.loadedFormatVersion;
    for (const ProjectLayer & layer : project.layers)
    {
        ProjectLayerView row;
        row.name = layer.name;
        row.visible = layer.visible;
        row.mesh = layer.isMesh();
        if (layer.isMesh())
        {
            const ProjectMeshLayer & mesh = *layer.mesh;
            if (mesh.scene)
            {
                row.count = mesh.scene->indices.size() / 3;
            }
            row.problem = mesh.problem.empty() ? deviceProblem : mesh.problem;
            row.warnings = mesh.warnings;
        }
        else if (layer.cloud)
        {
            row.count = layer.cloud->count();
        }
        view.layers.push_back(std::move(row));
    }
    return view;
}

// Labels and one-line notes for the Sort mode panel, indexed by SortMode.
constexpr size_t kSortModeCount = static_cast<size_t>(SortMode::Stochastic) + 1;
constexpr const char * kSortModeLabels[kSortModeCount] = {
    "Default",
    "Stable (sticky keys, not recommended)",
    "Tile ray depth",
    "Pixel window",
    "Hybrid (ray depth + window 8)",
    "Stochastic",
};
constexpr const char * kSortModeNotes[kSortModeCount] = {
    "Depth-sorted blending: the shipped path.",
    "Sticky depth buckets with hysteresis. Not recommended: no measured benefit (see docs/sorting-study.md).",
    "Sort keys rewritten from each tile's ray-depth form.",
    "Per-pixel window blend (16 or 32 px). Viewer only, not with Relight or visible transparent meshes.",
    "Ray-depth keys with the per-pixel window at 8 px. Viewer only, not with Relight or visible transparent meshes.",
    "Noisy while moving; converges when the camera is still. Viewer only, not with Relight.",
};

int main(int argc, char * argv[])
{
    // `--log <path>` writes the session log to <path>; `--no-log` writes none.
    // By default the log goes to %LOCALAPPDATA%\Sabercat\logs. It starts first
    // so the whole session is in it.
    std::string logPathFlag;
    bool noLogFlag = false;
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--log" && i + 1 < argc)
        {
            logPathFlag = argv[++i];
        }
        else if (std::string(argv[i]) == "--no-log")
        {
            noLogFlag = true;
        }
    }
    startSessionLog("viewer", logPathFlag, noLogFlag);

    std::cout << std::endl << "=== Sabercat Viewer Starting ===" << std::endl;
    std::cout << "CWD: " << fs::current_path().string() << std::endl;

    // Scan assets directory for available scenes
    std::cout << "Scanning for assets..." << std::endl;
    std::vector<std::string> availableScenes = scanAssetsDirectory();
    std::cout << "Asset scan complete. Found " << availableScenes.size() << " scene(s)." << std::endl
             << std::endl;

    // Load initial scene from command-line argument or leave empty for user selection
    std::string currentScenePath;
    bool borrowedDevice = false;
    bool startRelit = false; // `--relight`: start with relighting on
    bool validationFlag = false;   // `--validation`: validation in Release too
    bool noValidationFlag = false; // `--no-validation`: off even in Debug
    // Mailbox presentation can run hundreds of frames ahead of the display's
    // refresh rate. Leave time for the desktop and other GPU applications.
    double maxFps = 240.0;
    double diagnosticSeconds = 0.0;
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--borrowed")
        {
            borrowedDevice = true;
        }
        else if (std::string(argv[i]) == "--relight")
        {
            startRelit = true;
        }
        else if (std::string(argv[i]) == "--validation")
        {
            validationFlag = true;
        }
        else if (std::string(argv[i]) == "--no-validation")
        {
            noValidationFlag = true;
        }
        else if (std::string(argv[i]) == "--max-fps"
                 || std::string(argv[i]) == "--diagnostic-seconds")
        {
            const std::string option = argv[i];
            try
            {
                if (++i >= argc)
                {
                    throw std::runtime_error("missing value");
                }
                size_t consumed = 0;
                const double value = std::stod(argv[i], &consumed);
                if (consumed != std::string(argv[i]).size() || !std::isfinite(value)
                    || value < 0.0 || value > 10000.0)
                {
                    throw std::runtime_error("expected a number from 0 to 10000");
                }
                if (option == "--max-fps")
                {
                    if (value > 0.0 && value < 1.0)
                    {
                        throw std::runtime_error("expected 0 (unlimited) or at least 1 FPS");
                    }
                    maxFps = value;
                }
                else
                {
                    diagnosticSeconds = value;
                }
            }
            catch (const std::exception & e)
            {
                Logger::error(option + ": " + e.what());
                return 1;
            }
        }
        else if (std::string(argv[i]) == "--log" && i + 1 < argc)
        {
            ++i; // the path was taken above
        }
        else if (std::string(argv[i]) == "--no-log")
        {
            // taken above
        }
        else if (currentScenePath.empty())
        {
            currentScenePath = argv[i];
        }
    }
    if (currentScenePath.empty() && !availableScenes.empty())
    {
        // Auto-select first available scene if no argument given
        currentScenePath = availableScenes[0];
    }

    // App owns the window. Each start-up failure logs one named error (and the
    // same text on stderr) and exits 1. There is no dialog yet; WP-19 routes
    // these through its fatal dialog later.
    if (!glfwInit())
    {
        Logger::error("Sabercat Viewer: GLFW could not start");
        std::cerr << "Sabercat Viewer: GLFW could not start\n";
        return 1;
    }
    if (!glfwVulkanSupported())
    {
        const std::string message = "Sabercat Viewer: no Vulkan loader or driver was found "
                                    "(glfwVulkanSupported is false)";
        Logger::error(message);
        std::cerr << message << '\n';
        glfwTerminate();
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    const std::string windowTitle = std::string("Sabercat Viewer ") + sabercat::kVersionString;
    GLFWwindow * window = glfwCreateWindow(1280, 720, windowTitle.c_str(), nullptr, nullptr);
    if (window == nullptr)
    {
        Logger::error("Sabercat Viewer: the window could not be created");
        std::cerr << "Sabercat Viewer: the window could not be created\n";
        glfwTerminate();
        return 1;
    }
    setWindowIconFromResource(window);
    glfwSetDropCallback(window, onDrop);

    // App tells the renderer which instance extensions its windowing layer needs.
    uint32_t glfwExtCount = 0;
    const char ** glfwExts = glfwGetRequiredInstanceExtensions(&glfwExtCount);
    if (glfwExts == nullptr || glfwExtCount == 0)
    {
        const std::string message = "Sabercat Viewer: GLFW reports no Vulkan instance extensions for presenting";
        Logger::error(message);
        std::cerr << message << '\n';
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    std::vector<const char *> instanceExtensions(glfwExts, glfwExts + glfwExtCount);

    const std::string shaderDir = resolveShaderDir();
    const bool validation = resolveValidation(validationFlag, noValidationFlag);
    Renderer renderer(1280, 720);
    BorrowedVulkanHost host;
    bool initialized = false;
    if (borrowedDevice)
    {
        try
        {
            host.create(instanceExtensions, /*presentation=*/true, validation);
            renderer.initializeBorrowed(host.context(), host.enabled, shaderDir);
            Logger::info("Viewer running on an APP-OWNED (borrowed) Vulkan device");
            initialized = true;
        }
        catch (const std::exception & e)
        {
            Logger::error(std::string("Borrowed-device setup failed: ") + e.what());
        }
    }
    else
    {
        // Renderer::initialize logs the reason it failed (e.g. no Vulkan 1.4
        // GPU) before returning false.
        initialized = renderer.initialize(instanceExtensions, validation, shaderDir);
    }
    if (!initialized)
    {
        Logger::error("Failed to initialize renderer; see the reason above");
        renderer.shutdown();
        host.destroy();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // Help > About and the session log's system block: the device is up now.
    const SystemInfoFacts systemInfo = gatherSystemInfo("Sabercat Viewer", &renderer.sabercatDevice(),
                                                        validation);
    Logger::info(formatSystemInfo(systemInfo, Logger::logFilePath()));

    // Declared here (not inside the try) so the cleanup after it can tear
    // ImGui down regardless of whether the loop threw -- these must be
    // destroyed before renderer.shutdown() either way (see the comment
    // there), so an exception can't be allowed to skip past them.
    ImGuiLayer imgui;
    // The About logo's texture: created once ImGui is up, destroyed with ImGui.
    AboutLogo aboutLogo;

    int result = 0;
    try
    {
        // App creates the surface from the renderer's instance, then hands it
        // back. The app still owns it -- attachSurface's callback fires when
        // the renderer no longer needs it (during shutdown, before the
        // instance is destroyed), and the app destroys it there.
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        VK_CHECK(glfwCreateWindowSurface(renderer.instance(), window, nullptr, &surface),
                 "Failed to create window surface");

        try
        {
            renderer.attachSurface(surface,
                                   1280,
                                   720,
                                   [&renderer, surface]()
                                   { vkDestroySurfaceKHR(renderer.instance(), surface, nullptr); });
        }
        catch (...)
        {
            // attachSurface throws without taking the surface: destroy it here
            vkDestroySurfaceKHR(renderer.instance(), surface, nullptr);
            throw;
        }

        imgui.init(window, renderer);
        aboutLogo.create(renderer.sabercatDevice());

        // Orbit camera: pivot at the origin, far enough back to frame a
        // scene near it -- the same starting point the old fixed camera
        // used, now adjustable (left-drag orbit, right-drag pan, scroll
        // zoom, Q/E roll).
        OrbitCamera orbitCamera;
        const OrbitCamera kDefaultCamera; // for the Reset button

        // Frame whatever loaded above. Scene scale varies by orders of
        // magnitude across formats, so a fixed default distance cannot work for
        // all of them -- see OrbitCamera::frame(). Splats and visible meshes frame together.
        const auto frameLoadedScene = [&renderer, &orbitCamera]()
        {
            const SceneBounds bounds = unionBounds(renderer.sceneBounds(), renderer.meshBounds());
            if (!bounds.valid)
            {
                return;
            }
            orbitCamera.frame(bounds,
                              renderer.height(),
                              static_cast<float>(renderer.height()));
        };

        size_t debugViewIndex = 0;
        bool aboutOpen = false;
        bool vWasDown = false;
        bool flipUpAxis = false;
        double lastFrameTime = glfwGetTime();

        // Scene list: full paths, most recent first. It starts with the scanned
        // assets; Browse, a typed path and a drop add to the top for the session.
        std::vector<std::string> scenePaths = availableScenes;
        int selectedSceneIndex = -1;
        if (!currentScenePath.empty())
        {
            selectedSceneIndex = static_cast<int>(addScenePathToList(scenePaths, currentScenePath));
        }
        std::string loadErrorMessage;
        std::string pathMessage; // why a typed path was not added
        // The open .sabercat project (read only), when one is open: what the Project section shows.
        std::optional<ProjectView> projectView;

        // Max SH degree, full quality by default.
        int maxSHDegree = 3;

        // Relight window state; `--relight` starts it enabled.
        RelightPanelState relight(startRelit);

        // Mesh state (1.2). meshVisible mirrors the renderer's instance visibility, which
        // the renderer does not read back: one entry per mesh instance, kept in step by
        // every load and clear below. meshNotice holds a non-error note about the last
        // load, meshError a refused setting. meshProblem is empty when the device runs meshes.
        std::vector<uint8_t> meshVisible;
        std::string meshNotice;
        std::string meshError;
        const std::string meshProblem = meshSupportProblem(renderer);
        // False until the user picks an MSAA count: the Viewer then follows the lighting state.
        bool msaaUserChosen = false;
        const auto anyVisibleMesh = [&meshVisible]()
        {
            return std::any_of(meshVisible.begin(), meshVisible.end(), [](uint8_t v) { return v != 0; });
        };
        // The object the debug controls apply to (debug_gate.h). Selecting changes nothing in the
        // scene. meshInstanceLabels holds the list text of each mesh instance, one per instance in
        // renderer order; splatLayerLabels the names of a project's splat layers.
        ObjectSelection objectSelection;
        std::vector<std::string> meshInstanceLabels;
        std::vector<std::string> splatLayerLabels;
        // No selection and the Final view: after every successful load.
        const auto clearSelection = [&]()
        {
            objectSelection = ObjectSelection{};
            debugViewIndex = 0;
        };
        // Drops a selection the scene no longer holds (a failed load may have cleared the meshes)
        // and its debug view. Gives every instance a list text.
        const auto syncObjects = [&]()
        {
            const uint32_t instances = renderer.meshInstanceCount();
            meshInstanceLabels.resize(instances);
            for (uint32_t i = 0; i < instances; ++i)
            {
                if (meshInstanceLabels[i].empty())
                {
                    meshInstanceLabels[i] = "Instance " + std::to_string(i + 1);
                }
            }
            const ObjectSelection valid = validateSelection(objectSelection, renderer.gaussianCount() > 0, instances);
            if (valid.kind != objectSelection.kind)
            {
                clearSelection();
            }
        };
        const auto applyMeshSettings = [&renderer, &meshError](const MeshRenderSettings & settings)
        {
            try
            {
                renderer.setMeshRenderSettings(settings);
                meshError.clear();
            }
            catch (const std::invalid_argument & e)
            {
                meshError = e.what();
            }
        };

        // Opens a .sabercat project read only. Everything is read and checked before the first
        // change to the renderer, so a read error changes nothing. The splats, the meshes, the SH
        // degree, the debug view, the relight scalar settings and the camera are then applied from
        // the file, and the Project is released (its clouds are on the GPU).
        const auto openProjectFile = [&](const std::string & path)
        {
            Project project = ProjectIO::load(renderer.sabercatDevice(), path);
            const AppStateResult appState = parseAppState(project.appStateJson, "Viewer");
            const bool storesCamera = hasCameraFrame(project.appStateJson);
            ProjectView view = describeProject(path, project, meshProblem);
            const bool hasMeshLayers = std::any_of(project.layers.begin(), project.layers.end(),
                                                   [](const ProjectLayer & layer) { return layer.isMesh(); });

            // The splats first, so a merge that throws leaves the meshes of the open asset alone.
            applySplatLayers(renderer, project.layers);
            std::map<std::string, MeshLayerRange> meshRanges;
            applyMeshLayers(renderer, project.layers, meshRanges);
            // The renderer does not read visibility back, so the Meshes panel's copy is set here
            // from each layer's own visibility: a hidden layer's instances stay hidden.
            meshVisible.assign(renderer.meshInstanceCount(), static_cast<uint8_t>(1));
            meshInstanceLabels.assign(renderer.meshInstanceCount(), std::string());
            splatLayerLabels.clear();
            for (const ProjectLayer & layer : project.layers)
            {
                const std::string layerName = layer.name.empty() ? layer.id : layer.name;
                if (!layer.isMesh())
                {
                    splatLayerLabels.push_back(layer.visible ? layerName + " (merged)" : layerName + " (hidden)");
                    continue;
                }
                const auto range = meshRanges.find(layer.id);
                if (range == meshRanges.end())
                {
                    continue;
                }
                for (uint32_t k = 0; k < range->second.count; ++k)
                {
                    meshVisible[range->second.first + k] = meshInstanceVisible(layer, k) ? 1 : 0;
                    meshInstanceLabels[range->second.first + k] = layerName + " / instance " + std::to_string(k + 1);
                }
            }
            meshNotice.clear();
            if (!meshProblem.empty() && hasMeshLayers)
            {
                meshNotice = meshProblem + " The meshes in this project are not drawn; its splats are.";
            }

            // The file's SH degree, clamped to what the merged splats carry.
            maxSHDegree = std::min(appState.shDegree, static_cast<int>(renderer.sceneSHDegree()));
            renderer.setMaxSHDegree(static_cast<uint32_t>(maxSHDegree));

            // The file's debug view. Its controls belong to the splats, so a view the frame can show
            // opens with Splats selected; any other opens with nothing selected and Final.
            clearSelection();
            debugViewIndex = static_cast<size_t>(appState.debugViewIndex);
            if (debugViewIndex != 0 && renderer.gaussianCount() > 0
                && debugViewAvailable(renderer, kDebugViewCycle[debugViewIndex], anyVisibleMesh()))
            {
                objectSelection.kind = ObjectKind::Splats;
            }
            else
            {
                debugViewIndex = 0;
            }

            // The relight scalar settings. The lights are placed again from the new scene's bounds.
            const AppRelightSettings & rl = appState.relight;
            relight.enabled = rl.enabled;
            relight.output = rl.output;
            relight.exposure = rl.exposure;
            relight.environmentPreset = rl.environmentPreset;
            relight.environmentIntensity = rl.environmentIntensity;
            relight.shadowMode = rl.shadowMode;
            relight.shadowMapResolution = rl.shadowMapResolution;
            relight.raySamples = rl.raySamples;
            relight.rtQuality = rl.rtQuality;
            relight.progressiveShadows = rl.progressiveShadows;
            relight.lights.clear();
            relight.placed = false;
            relight.bakedGeneration = UINT64_MAX;
            relight.bakeStatus.clear();

            // The camera the file stores, or the framing of the scene when it stores none.
            if (storesCamera)
            {
                orbitCamera = appState.camera;
            }
            else
            {
                frameLoadedScene();
            }
            projectView = std::move(view);
        };

        // Loads a scene file the way the Viewer shows it. A .sabercat project opens read only
        // (openProjectFile). Any other file replaces the open asset: its splats and/or the meshes
        // it holds (probeSceneContents), so nothing of the previous one stays. A file that cannot
        // be read changes nothing. A mixed file on a device without mesh support loads its splats
        // and says so; a mesh-only file is refused. Errors go to the panel and the log.
        const auto loadPath = [&](const std::string & path)
        {
            try
            {
                if (isProjectPath(path))
                {
                    openProjectFile(path);
                }
                else
                {
                    const SceneContents contents = probeSceneContents(path);
                    meshNotice.clear();
                    const std::string problem = contents.meshes ? meshProblem : std::string();
                    if (!problem.empty())
                    {
                        if (!contents.splats)
                        {
                            throw std::runtime_error(problem + " The mesh file was not loaded.");
                        }
                        meshNotice = problem + " The meshes in this file were not loaded; its splats were.";
                    }
                    if (contents.splats)
                    {
                        renderer.loadScene(path.c_str()); // a failure leaves the splats as they were
                    }
                    else
                    {
                        renderer.clearScene();
                    }
                    renderer.clearMeshes();
                    meshVisible.clear();
                    meshInstanceLabels.clear();
                    splatLayerLabels.clear();
                    projectView.reset();
                    if (contents.meshes && problem.empty())
                    {
                        const MeshLoadResult added = renderer.loadMeshes(path);
                        Logger::info("Loaded " + std::to_string(added.instanceCount) + " mesh instance(s) from " + path);
                    }
                    if (contents.splats)
                    {
                        // Clamp the cap to what the new scene actually has -- switching a
                        // degree-3 .ply for a DC-only .splat must not leave SH3 selected
                        // and unreachable.
                        maxSHDegree = std::min(maxSHDegree, static_cast<int>(renderer.sceneSHDegree()));
                        renderer.setMaxSHDegree(static_cast<uint32_t>(maxSHDegree));
                    }
                    frameLoadedScene();
                    clearSelection();
                }
                loadErrorMessage.clear();
                currentScenePath = path;
            }
            catch (const std::exception & e)
            {
                loadErrorMessage = "Error: " + std::string(e.what());
                Logger::error("Scene load failed (" + path + "): " + e.what());
            }
            // Clears and loads both change the instance count; a failed load may have cleared.
            meshVisible.resize(renderer.meshInstanceCount(), 1);
            syncObjects();
        };

        char pathBuffer[1024] = "";
        // Puts a path at the top of the scene list and selects it. Does not load.
        const auto selectScenePath = [&](const std::string & path)
        {
            selectedSceneIndex = static_cast<int>(addScenePathToList(scenePaths, path));
            pathMessage.clear();
        };
        // The Browse dialog runs on a worker thread, so the window keeps
        // rendering while it is open. Declared before the loop; dialogDrain below
        // drains it before the window is destroyed.
        AsyncFileDialog openDialog;
        // Drains a pending Browse dialog when the try block ends, whether the loop
        // finished or threw. The block ends before the catch and before ImGui, the
        // renderer and the window are torn down, so the drain runs first.
        struct DialogDrain
        {
            AsyncFileDialog & dialog;
            ~DialogDrain()
            {
                try
                {
                    dialog.drain([] { glfwWaitEventsTimeout(0.05); });
                }
                catch (...)
                {
                    // Destructors do not throw; a failed drain cannot be reported from here.
                }
            }
        } dialogDrain{openDialog};

        // Diagnostic-mode state, shared by the start-up load, the frame loop and the exit
        // check after it. See the loop exit below.
        uint32_t diagnosticFrames = 0;
        bool diagnosticFailed = false;

        // Startup: the scene named on the command line, or the first asset. loadPath frames it.
        if (!currentScenePath.empty())
        {
            loadPath(currentScenePath);
            if (diagnosticSeconds > 0.0 && !loadErrorMessage.empty())
            {
                diagnosticFailed = true;
                Logger::error("Viewer diagnostic: the start-up scene did not load");
            }
        }

        // Dynamic LOD, off by default -- see LODParams' comment
        // in forward_common.slangh/forward_pass.h for why. Defaults here are
        // starting points for the sliders below, not tuned values.
        bool lodEnabled = false;
        bool appearanceLodEnabled = false;
        LODParams lodParams{};
        lodParams.nearDistance = 10.0f;
        lodParams.farDistance = 100.0f;
        lodParams.maxDropDistance = 0.5f;
        lodParams.maxDropDensity = 0.5f;
        lodParams.densityReference = 4096.0f;
        // Default the appearance thresholds ABOVE the geometry ones
        // so SH quality visibly degrades before Gaussians start disappearing
        // -- a UI default that expresses the intended "graceful falloff"
        // ordering, not a coupling enforced anywhere in the shader.
        lodParams.appearanceMaxDropDistance = 0.8f;
        lodParams.appearanceMaxDropDensity = 0.8f;
        // Band fade over the last half of each degree step: no pop at the
        // threshold, while a Gaussian keeps its full top band for the first
        // half of the step.
        lodParams.appearanceFadeWidth = 0.5f;

        // Sort mode panel state. The panel re-reads renderer.sortSettings() every
        // frame, so it always shows what the renderer holds. sortError keeps the
        // last refusal from setSortSettings on screen until a change goes through.
        std::string sortError;
        bool stageTimings = false;
        // Applies settings to the renderer. A refused value (std::invalid_argument)
        // leaves the renderer unchanged and is shown in the panel instead.
        const auto applySortSettings = [&renderer, &sortError](const SortSettings & settings)
        {
            try
            {
                renderer.setSortSettings(settings);
                sortError.clear();
            }
            catch (const std::invalid_argument & e)
            {
                sortError = e.what();
            }
        };

        Logger::info("Viewer frame limit: "
                     + (maxFps > 0.0 ? std::to_string(maxFps) + " FPS" : "unlimited"));
        const double diagnosticStart = glfwGetTime();
        double sampleStart = diagnosticStart;
        uint32_t sampleFrames = 0;
        double forwardSeconds = 0.0, presentSeconds = 0.0, maxWorkSeconds = 0.0;
        while (!glfwWindowShouldClose(window))
        {
            const auto frameStart = std::chrono::steady_clock::now();
            glfwPollEvents();

            double now = glfwGetTime();
            // On a slow software device the first frame can take seconds, so the elapsed
            // time alone is not enough: the run also needs three presented frames. The
            // hard cap ends a minimized or stuck window that never presents.
            if (diagnosticSeconds > 0.0
                && (diagnosticFailed
                    || (now - diagnosticStart >= diagnosticSeconds && diagnosticFrames >= 3)
                    || now - diagnosticStart >= diagnosticSeconds + 120.0))
            {
                break;
            }
            float deltaTime = static_cast<float>(now - lastFrameTime);
            lastFrameTime = now;

            // Minimized (zero-size framebuffer): nothing to draw, so wait for an
            // event instead of rendering frames that cannot be shown.
            int framebufferWidth = 0;
            int framebufferHeight = 0;
            glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
            if (framebufferWidth == 0 || framebufferHeight == 0)
            {
                glfwWaitEventsTimeout(0.1);
                lastFrameTime = glfwGetTime();
                continue;
            }

            // The selection the scene still holds, and the views it allows (the frame loop sets the
            // renderer's view, below).
            syncObjects();
            bool vIsDown = glfwGetKey(window, GLFW_KEY_V) == GLFW_PRESS;
            if (vIsDown && !vWasDown)
            {
                debugViewIndex = nextEnabledDebugView(
                    debugViewIndex, debugGateFor(objectSelection, debugFrameFacts(renderer, anyVisibleMesh())));
            }
            vWasDown = vIsDown;

            // A drop waits until a Browse dialog has been answered.
            if (!g_droppedPath.empty() && !openDialog.pending())
            {
                const std::string dropped = std::move(g_droppedPath);
                g_droppedPath.clear();
                std::snprintf(pathBuffer, sizeof(pathBuffer), "%s", dropped.c_str());
                selectScenePath(dropped);
                loadPath(dropped);
            }

            // A file chosen in the Browse dialog is added to the list, selected,
            // shown in the box and loaded, like a drop. A cancel changes nothing.
            if (const auto picked = openDialog.poll(); picked && *picked)
            {
                std::snprintf(pathBuffer, sizeof(pathBuffer), "%s", (*picked)->c_str());
                selectScenePath(**picked);
                loadPath(**picked);
            }

            imgui.beginFrame();

            // Camera input reads ImGuiIO's WantCaptureMouse/Keyboard (set by
            // the NewFrame calls above), so it must run after them but
            // before the debug panel below is what makes those flags
            // meaningful for THIS frame's drag -- order matters.
            updateOrbitCamera(window, orbitCamera, deltaTime);
            renderer.setCamera(orbitCamera.toCamera(renderer.width(), renderer.height()));

            ImGui::Begin("Sabercat Debug");
            ImGui::Text("%.1f FPS (%.2f ms/frame)", ImGui::GetIO().Framerate,
                       1000.0f / ImGui::GetIO().Framerate);
            ImGui::Text("Gaussians: %u", renderer.gaussianCount());
            if (maxFps > 0.0)
            {
                ImGui::Text("Frame limit: %.0f FPS", maxFps);
            }
            else
            {
                ImGui::TextUnformatted("Frame limit: unlimited");
            }
            ImGui::Separator();

            // Row 1: the scene list and the one Load button. Load is off while a
            // Browse dialog is open.
            const bool dialogOpen = openDialog.pending();
            const bool haveSelection = selectedSceneIndex >= 0
                                       && selectedSceneIndex < static_cast<int>(scenePaths.size());
            if (scenePaths.empty())
            {
#ifdef _WIN32
                ImGui::TextDisabled("No scene files in assets/. Browse for one or type a path below.");
#else
                ImGui::TextDisabled("No scene files in assets/. Type a path below, or drop a file on the window.");
#endif
            }
            // No visible labels on either row: the list and the path box fill the
            // width left after their button, so the button always stays in view.
            const ImGuiStyle & style = ImGui::GetStyle();
            const auto buttonWidth = [&style](const char * label)
            { return ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.0f; };
            ImGui::SetNextItemWidth(-(buttonWidth("Load") + style.ItemSpacing.x));
            const std::string preview = haveSelection ? sceneFileLabel(scenePaths[selectedSceneIndex])
                                                      : std::string("(none)");
            if (ImGui::BeginCombo("##scene", preview.c_str()))
            {
                for (int i = 0; i < static_cast<int>(scenePaths.size()); ++i)
                {
                    const bool selected = (i == selectedSceneIndex);
                    if (ImGui::Selectable(sceneFileLabel(scenePaths[i]).c_str(), selected))
                    {
                        selectedSceneIndex = i;
                    }
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("%s", scenePaths[i].c_str());
                    }
                    if (selected)
                    {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(dialogOpen || !haveSelection);
            if (ImGui::Button("Load"))
            {
                loadPath(scenePaths[selectedSceneIndex]);
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Load replaces the open splats and meshes. A .sabercat project opens read only.");
            }
            ImGui::EndDisabled();

            // Row 2: the path box. Enter adds the typed path to the list, selects
            // it and loads it; a missing file shows an error and loads nothing.
            // Browse (Windows only) loads the chosen file the same way. Both wait while a dialog
            // is open. Off Windows there is no Browse button, so the box takes the whole row.
#ifdef _WIN32
            ImGui::SetNextItemWidth(-(buttonWidth("Browse...") + style.ItemSpacing.x));
#else
            ImGui::SetNextItemWidth(-FLT_MIN);
#endif
#ifdef _WIN32
            const char * const pathHint = "Path to a scene file";
#else
            const char * const pathHint = "Type a path, or drop a file on the window";
#endif
            const bool enterPressed = ImGui::InputTextWithHint("##path", pathHint, pathBuffer,
                                                               sizeof(pathBuffer),
                                                               ImGuiInputTextFlags_EnterReturnsTrue);
            if (ImGui::IsItemHovered())
            {
#ifdef _WIN32
                ImGui::SetTooltip("Path to a scene file, a cloud-v1 manifest.json or a .sabercat project. "
                                  "Press Enter to load it, or use Browse... to pick a file.");
#else
                ImGui::SetTooltip("Path to a scene file, a cloud-v1 manifest.json or a .sabercat project. "
                                  "Type a path, or drop a file on the window.");
#endif
            }
#ifdef _WIN32
            ImGui::SameLine();
            ImGui::BeginDisabled(dialogOpen);
            if (ImGui::Button("Browse..."))
            {
                openDialog.startOpen(window, viewerOpenFilters(), "Open scene", "viewer.openScene");
            }
            ImGui::EndDisabled();
#endif
            if (enterPressed && !dialogOpen && pathBuffer[0] != '\0')
            {
                std::error_code ec;
                const bool exists = fs::exists(fs::u8path(pathBuffer), ec) && !ec;
                if (exists)
                {
                    selectScenePath(pathBuffer);
                    loadPath(pathBuffer);
                }
                else
                {
                    pathMessage = "No file or folder at that path.";
                }
            }
            if (!pathMessage.empty())
            {
                ImGui::TextColored(ImVec4(1.0f, 0.0f, 0.0f, 1.0f), "%s", pathMessage.c_str());
            }
            ImGui::TextDisabled(".ply .splat .spz .ksplat .sog .gltf .glb .obj, a cloud-v1 manifest.json,"
                                " a .sabercat project (read only) (or drop a file here)");

            // Load error display

            if (!loadErrorMessage.empty())
            {
                ImGui::TextColored(ImVec4(1.0f, 0.0f, 0.0f, 1.0f), "%s", loadErrorMessage.c_str());
                if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(0))
                {
                    loadErrorMessage.clear();
                }
            }
            // The open .sabercat project, read only: what the file holds. Nothing here changes it.
            if (projectView && ImGui::CollapsingHeader("Project"))
            {
                const ImVec4 problemColor(1.0f, 0.0f, 0.0f, 1.0f);
                const ImVec4 warningColor(1.0f, 0.6f, 0.0f, 1.0f);
                ImGui::Text("%s", projectView->fileName.c_str());
                ImGui::TextDisabled("Saved with Sabercat %s, format version %lld. The file as last saved.",
                                    projectView->savedWith.c_str(),
                                    static_cast<long long>(projectView->formatVersion));
                for (const ProjectLayerView & layer : projectView->layers)
                {
                    ImGui::Text("%s: %s, %llu %s, %s", layer.name.c_str(), layer.mesh ? "mesh" : "splats",
                                static_cast<unsigned long long>(layer.count),
                                layer.mesh ? "triangles" : "Gaussians", layer.visible ? "visible" : "hidden");
                    if (!layer.problem.empty())
                    {
                        ImGui::TextColored(problemColor, "%s", layer.problem.c_str());
                    }
                    for (const std::string & warning : layer.warnings)
                    {
                        ImGui::TextColored(warningColor, "%s", warning.c_str());
                    }
                }
            }
            // The objects in the scene. Selecting one picks whose debug controls are enabled; it
            // changes nothing in the scene. The eye checkboxes are the mesh instances' visibility.
            if (ImGui::CollapsingHeader("Scene objects", ImGuiTreeNodeFlags_DefaultOpen))
            {
                const bool hasSplats = renderer.gaussianCount() > 0;
                const uint32_t instanceCount = renderer.meshInstanceCount();
                if (!hasSplats && instanceCount == 0)
                {
                    ImGui::TextDisabled("No objects");
                }
                else
                {
                    ObjectSelection picked = objectSelection;
                    ImGui::BeginChild("##objects", ImVec2(0.0f, 140.0f), ImGuiChildFlags_Borders);
                    if (hasSplats)
                    {
                        char text[96];
                        std::snprintf(text, sizeof(text), "Splats (%llu Gaussians)",
                                      static_cast<unsigned long long>(renderer.gaussianCount()));
                        if (ImGui::Selectable(text, objectSelection.kind == ObjectKind::Splats))
                        {
                            picked = ObjectSelection{};
                            if (objectSelection.kind != ObjectKind::Splats)
                            {
                                picked.kind = ObjectKind::Splats;
                            }
                        }
                        if (!splatLayerLabels.empty())
                        {
                            ImGui::Indent();
                            for (const std::string & name : splatLayerLabels)
                            {
                                ImGui::TextDisabled("%s", name.c_str());
                            }
                            ImGui::Unindent();
                        }
                    }
                    for (uint32_t i = 0; i < instanceCount && i < meshVisible.size() && i < meshInstanceLabels.size();
                         ++i)
                    {
                        ImGui::PushID(static_cast<int>(i));
                        bool visible = meshVisible[i] != 0;
                        if (ImGui::Checkbox("##visible", &visible))
                        {
                            renderer.setMeshInstanceVisible(i, visible);
                            meshVisible[i] = visible ? 1 : 0;
                        }
                        ImGui::SameLine();
                        const std::string rowText = meshVisible[i] != 0 ? meshInstanceLabels[i]
                                                                        : meshInstanceLabels[i] + " (hidden)";
                        const bool rowSelected = objectSelection.kind == ObjectKind::MeshInstance
                                                 && objectSelection.meshInstance == i;
                        if (ImGui::Selectable(rowText.c_str(), rowSelected))
                        {
                            picked = ObjectSelection{};
                            if (!rowSelected)
                            {
                                picked.kind = ObjectKind::MeshInstance;
                                picked.meshInstance = i;
                            }
                        }
                        ImGui::PopID();
                    }
                    ImGui::EndChild();
                    if (picked.kind != objectSelection.kind || picked.meshInstance != objectSelection.meshInstance)
                    {
                        objectSelection = picked;
                        // A view the new selection does not allow goes back to Final.
                        debugViewIndex = settleDebugView(
                            debugViewIndex, debugGateFor(objectSelection, debugFrameFacts(renderer, anyVisibleMesh())));
                    }
                }
            }
            // What the selection enables: the debug views and the splat or mesh settings below.
            const DebugGate gate = debugGateFor(objectSelection, debugFrameFacts(renderer, anyVisibleMesh()));
            ImGui::Separator();
            ImGui::Text("Debug view (or press V to cycle):");
            for (size_t i = 0; i < kDebugViewCycle.size(); ++i)
            {
                ImGui::BeginDisabled(!gate.views[i]);
                if (ImGui::RadioButton(debugViewName(kDebugViewCycle[i]),
                                       debugViewIndex == i))
                {
                    debugViewIndex = i;
                }
                ImGui::EndDisabled();
            }
            if (objectSelection.kind == ObjectKind::None)
            {
                ImGui::TextDisabled("Select Splats or a mesh in Scene objects to change its debug settings.");
            }
            else if (objectSelection.kind == ObjectKind::MeshInstance)
            {
                ImGui::TextDisabled("Debug views apply to the splats. Meshes show the final image.");
            }
            else if (!gate.views[debugViewIndex])
            {
                ImGui::TextDisabled("%s is not available with the visible meshes: the frame shows Final.",
                                    debugViewName(kDebugViewCycle[debugViewIndex]));
            }
            ImGui::Separator();
            if (ImGui::Button("About"))
            {
                aboutOpen = true;
            }
            ImGui::Separator();
            ImGui::Text("Camera: left-drag orbit, right-drag pan,");
            ImGui::Text("scroll zoom, Q/E roll");
            if (ImGui::Button("Reset camera"))
            {
                orbitCamera = kDefaultCamera;
            }
            ImGui::SameLine();
            if (ImGui::Button("Frame scene"))
            {
                frameLoadedScene();
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Move the camera back far enough to see the whole\n"
                                  "scene. Scenes differ hugely in scale -- the .spz\n"
                                  "samples are ~500 units across, a reference .ply a\n"
                                  "few -- so 'Reset camera' returns to a fixed default\n"
                                  "that only suits small scenes.");
            }
            {
                const SceneBounds bounds = renderer.sceneBounds();
                if (bounds.valid)
                {
                    ImGui::Text("Focus radius %.2f / full %.1f (camera dist %.1f)",
                                bounds.focusRadius, bounds.radius(), orbitCamera.distance);
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("Framing targets the 90th-percentile radius, not the\n"
                                          "full bounds: outdoor captures carry a distant\n"
                                          "background shell that would otherwise push the\n"
                                          "camera far enough out to make the subject a speck.");
                    }
                }
            }
            ImGui::Separator();
            if (ImGui::Checkbox("Flip up axis", &flipUpAxis))
            {
                renderer.setFlipUpAxis(flipUpAxis);
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("For scenes authored Y-down (common COLMAP/\n"
                                  "INRIA 3DGS convention) that render upside down.");
            }
            // Global (not a splat setting): stays enabled in a mesh-only scene, where the
            // mesh stage timings below depend on it.
            if (ImGui::Checkbox("Show stage timings", &stageTimings))
            {
                renderer.setStageTimingEnabled(stageTimings);
            }
            // The settings of the splat renderer: enabled while Splats is selected.
            ImGui::BeginDisabled(!gate.splatControls);
            // A property of the loaded scene (Renderer holds it), so
            // read back every frame rather than mirrored in viewer state --
            // a new scene shows its own value without any reset logic here.
            bool antialiased = renderer.sceneAntialiased();
            if (ImGui::Checkbox("Antialiased (opacity compensation)", &antialiased))
            {
                renderer.setAntialiased(antialiased);
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Scales each Gaussian's opacity by its true/dilated\n"
                                  "footprint ratio (mip-splatting / gsplat antialiased).\n"
                                  "Set from the file for .spz; .ply/.splat default off\n"
                                  "(vanilla 3DGS trains without it). Turn on for a\n"
                                  "mip-splatting .ply that renders oversaturated.");
            }
            ImGui::Separator();
            // Degrees above what the loaded file carries are disabled rather
            // than hidden: a .splat is DC-only, and a silently dead SH slider
            // reads as a renderer bug instead of a property of the format.
            const int sceneSHDegree = static_cast<int>(renderer.sceneSHDegree());
            ImGui::Text("Max SH degree (scene carries SH%d):", sceneSHDegree);
            for (int degree = 0; degree <= 3; ++degree)
            {
                char label[16];
                std::snprintf(label, sizeof(label), "SH%d", degree);
                const bool available = degree <= sceneSHDegree;
                ImGui::BeginDisabled(!available);
                if (ImGui::RadioButton(label, maxSHDegree == degree) && available)
                {
                    maxSHDegree = degree;
                    renderer.setMaxSHDegree(static_cast<uint32_t>(maxSHDegree));
                }
                ImGui::EndDisabled();
                if (degree < 3)
                {
                    ImGui::SameLine();
                }
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("SH0 = flat color (no view-dependent shading).\n"
                                  "SH3 = full quality. Lower degrees read fewer\n"
                                  "coefficients per Gaussian. Degrees above what the\n"
                                  "loaded file stores are disabled -- .splat is DC-only.");
            }
            if (sceneSHDegree == 0)
            {
                ImGui::TextDisabled("(DC-only scene: SH degree and appearance LOD are no-ops)");
            }
            ImGui::Separator();
            ImGui::Text("Tile instances: %u (of %u Gaussians)", renderer.lastInstanceCount(),
                       renderer.gaussianCount());
            // Screen-space size cull. Off by default (0): an unconditional 2px
            // threshold was measured culling >95% of racoonfamily.spz, leaving
            // only huge background Gaussians and rendering the scene as a
            // featureless ball. Kept as a knob because it IS a real perf win
            // when a scene can afford it.
            bool lodChanged = ImGui::SliderFloat("Min screen radius (px)",
                                                 &lodParams.minScreenRadius, 0.0f, 8.0f);
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Cull Gaussians whose projected footprint is smaller\n"
                                  "than this. 0 = off (default).\n\n"
                                  "Values at or below 1.5px can never fire: the isotropic\n"
                                  "covariance dilation floors every footprint there.\n"
                                  "Raising it drops fine detail before it drops anything\n"
                                  "you would call redundant -- most Gaussians in a real\n"
                                  "scene are sub-pixel at normal viewing distances.");
            }
            lodChanged |= ImGui::Checkbox("Drop Gaussians (geometry LOD)", &lodEnabled);
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Distance + tile-density hybrid reduction.\n"
                                  "Viewer-only -- never affects a differentiable pass.");
            }
            lodChanged |= ImGui::Checkbox("Reduce SH degree (appearance LOD)",
                                          &appearanceLodEnabled);
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Steps SH degree down under the same distance/density\n"
                                  "pressure. Enable alongside geometry LOD for a\n"
                                  "graceful falloff: quality degrades before splats vanish.");
            }
            if (lodEnabled || appearanceLodEnabled)
            {
                // Shared pressure inputs -- both axes read these.
                lodChanged |= ImGui::SliderFloat("LOD near distance", &lodParams.nearDistance,
                                                 0.0f, 200.0f);
                lodChanged |= ImGui::SliderFloat("LOD far distance", &lodParams.farDistance, 0.0f,
                                                 500.0f);
                lodChanged |= ImGui::SliderFloat("Density reference",
                                                 &lodParams.densityReference, 1.0f, 16384.0f);
            }
            if (lodEnabled)
            {
                lodChanged |= ImGui::SliderFloat("Max drop (distance)",
                                                 &lodParams.maxDropDistance, 0.0f, 1.0f);
                lodChanged |= ImGui::SliderFloat("Max drop (density)",
                                                 &lodParams.maxDropDensity, 0.0f, 1.0f);
            }
            if (appearanceLodEnabled)
            {
                lodChanged |= ImGui::SliderFloat("SH falloff (distance)",
                                                 &lodParams.appearanceMaxDropDistance, 0.0f, 1.0f);
                lodChanged |= ImGui::SliderFloat("SH falloff (density)",
                                                 &lodParams.appearanceMaxDropDensity, 0.0f, 1.0f);
                lodChanged |= ImGui::SliderFloat("SH band fade width",
                                                 &lodParams.appearanceFadeWidth, 0.0f, 1.0f);
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip("Fraction of each degree step over which the top\n"
                                      "band fades out before the switch, instead of\n"
                                      "popping off at it. 0 = hard switches, 1 = fully\n"
                                      "continuous. The SHDegree debug view shows the result.");
                }
            }
            if (lodChanged)
            {
                lodParams.enabled = lodEnabled ? 1u : 0u;
                lodParams.appearanceEnabled = appearanceLodEnabled ? 1u : 0u;
                renderer.setLODParams(lodParams);
            }

            // Sort mode. Default until the user picks another mode, so an
            // untouched panel renders exactly as before.
            ImGui::Separator();
            const bool lighting = renderer.lightingEnabled();
            const bool transparentMeshes = renderer.hasVisibleTransparentMeshes();
            SortSettings sortEdit = renderer.sortSettings();
            bool sortChanged = false;
            const size_t modeIndex = static_cast<size_t>(sortEdit.mode);
            ImGui::Text("Sort mode:");
            if (ImGui::BeginCombo("##sortMode", kSortModeLabels[modeIndex]))
            {
                for (size_t i = 0; i < kSortModeCount; ++i)
                {
                    const auto mode = static_cast<SortMode>(i);
                    // Q9 (plan 3.1.2): PixelWindow and Hybrid cannot order visible transparent meshes.
                    const bool needsRelightOff = lighting && sortModeIncompatibleWithLighting(mode);
                    const bool needsNoTransparentMeshes = !sortModeCompatibleWithMeshes(mode, transparentMeshes);
                    const bool incompatible = needsRelightOff || needsNoTransparentMeshes;
                    ImGui::BeginDisabled(incompatible);
                    if (ImGui::Selectable(kSortModeLabels[i], sortEdit.mode == mode)
                        && sortEdit.mode != mode)
                    {
                        sortEdit.mode = mode;
                        sortChanged = true;
                    }
                    ImGui::EndDisabled();
                    if (incompatible && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    {
                        ImGui::SetTooltip(needsRelightOff ? "needs Relight off"
                                                          : "not with visible transparent meshes");
                    }
                    if (sortEdit.mode == mode)
                    {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::TextDisabled("%s", kSortModeNotes[modeIndex]);
            if (sortEdit.mode == SortMode::PixelWindow)
            {
                // Hybrid's window is fixed at 8, so it has no control.
                if (ImGui::RadioButton("16 px", sortEdit.pixelWindow == 16)
                    && sortEdit.pixelWindow != 16)
                {
                    sortEdit.pixelWindow = 16;
                    sortChanged = true;
                }
                ImGui::SameLine();
                if (ImGui::RadioButton("32 px", sortEdit.pixelWindow == 32)
                    && sortEdit.pixelWindow != 32)
                {
                    sortEdit.pixelWindow = 32;
                    sortChanged = true;
                }
            }
            else if (sortEdit.mode == SortMode::Stable)
            {
                int buckets = static_cast<int>(sortEdit.stableBucketsPerOctave);
                if (ImGui::SliderInt("Buckets per octave", &buckets, 64, 4096))
                {
                    sortEdit.stableBucketsPerOctave = static_cast<uint32_t>(buckets);
                    sortChanged = true;
                }
                sortChanged |= ImGui::SliderFloat("Hysteresis (buckets)", &sortEdit.stableHysteresis,
                                                  0.0f, 8.0f);
            }
            else if (sortEdit.mode == SortMode::Stochastic)
            {
                int samplesIndex = (sortEdit.stochasticSamples == 8) ? 1 : 0;
                const char * const sampleItems[] = {"4", "8"};
                if (ImGui::Combo("Samples", &samplesIndex, sampleItems, IM_ARRAYSIZE(sampleItems)))
                {
                    sortEdit.stochasticSamples = (samplesIndex == 1) ? 8u : 4u;
                    sortChanged = true;
                }
                int frames = static_cast<int>(sortEdit.temporalFrames);
                if (ImGui::SliderInt("Accumulation frames", &frames, 1, 256))
                {
                    sortEdit.temporalFrames = static_cast<uint32_t>(frames);
                    sortChanged = true;
                }
                int temporalIndex = static_cast<int>(sortEdit.temporalMode);
                const char * const temporalItems[] = {"Accumulate while static", "Exponential average"};
                if (ImGui::Combo("Temporal mode", &temporalIndex, temporalItems,
                                 IM_ARRAYSIZE(temporalItems)))
                {
                    sortEdit.temporalMode = static_cast<uint32_t>(temporalIndex);
                    sortChanged = true;
                }
                if (sortEdit.temporalMode == 1)
                {
                    sortChanged |= ImGui::SliderFloat("EMA weight", &sortEdit.temporalEmaWeight, 0.02f,
                                                      1.0f);
                }
            }
            if (sortChanged)
            {
                applySortSettings(sortEdit);
            }
            if (!sortError.empty())
            {
                ImGui::TextColored(ImVec4(1.0f, 0.0f, 0.0f, 1.0f), "%s", sortError.c_str());
            }
            if (stageTimings && renderer.lastStageTimings().valid)
            {
                const ForwardStageTimings & timings = renderer.lastStageTimings();
                if (ImGui::BeginTable("##stageTimings", 2,
                                      ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                                          | ImGuiTableFlags_SizingFixedFit))
                {
                    ImGui::TableSetupColumn("Stage");
                    ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed);
                    ImGui::TableHeadersRow();
                    const auto timingRow = [](const char * stage, float ms)
                    {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::TextUnformatted(stage);
                        ImGui::TableSetColumnIndex(1);
                        ImGui::Text("%.3f", ms);
                    };
                    timingRow("Project", timings.project);
                    timingRow("Scan", timings.scan);
                    timingRow("Binning", timings.binning);
                    timingRow("Sort keys", timings.sortKeys);
                    timingRow("Sort", timings.sort);
                    timingRow("Ranges", timings.ranges);
                    timingRow("Rasterize", timings.rasterize);
                    timingRow("Resolve", timings.resolve);
                    timingRow("Total", timings.total);
                    ImGui::EndTable();
                }
            }
            ImGui::EndDisabled();
            // Triangle meshes (1.2, plan 3.1.2, 3.6, 3.11): the settings and stats of the mesh passes.
            if (ImGui::CollapsingHeader("Meshes"))
            {
                if (!meshProblem.empty())
                {
                    ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.0f, 1.0f), "%s", meshProblem.c_str());
                    ImGui::TextDisabled("Mesh files are refused on this device. A device needs a graphics-capable "
                                        "submit queue (see docs/viewer.md).");
                }
                else
                {
                    const ImVec4 warningColor(1.0f, 0.6f, 0.0f, 1.0f);
                    const uint32_t instanceCount = renderer.meshInstanceCount();
                    uint32_t visibleCount = 0;
                    for (const uint8_t v : meshVisible)
                    {
                        visibleCount += (v != 0) ? 1u : 0u;
                    }
                    ImGui::Text("%u instances (%u visible)", instanceCount, visibleCount);
                    if (!meshNotice.empty())
                    {
                        ImGui::TextColored(warningColor, "%s", meshNotice.c_str());
                    }
                    // The instances are listed, with their visibility, under Scene objects.

                    // Settings, stats and timings: global for every mesh, enabled with a mesh selected.
                    ImGui::BeginDisabled(!gate.meshControls);
                    ImGui::TextDisabled("Applies to all meshes");
                    // Settings. The edits go through applyMeshSettings, which validates them.
                    MeshRenderSettings meshEdit = renderer.meshRenderSettings();
                    const DeviceFeatures & deviceFeatures = renderer.sabercatDevice().features();
                    // Mesh MSAA above 1x needs the depth MAX resolve, so a device without it offers 1x only.
                    const uint32_t maxSamples = deviceFeatures.depthResolveMax ? deviceFeatures.maxMsaaSamples : 1u;
                    bool meshChanged = false;
                    char msaaLabel[16];
                    std::snprintf(msaaLabel, sizeof(msaaLabel), "%ux", meshEdit.msaaSamples);
                    if (ImGui::BeginCombo("Antialiasing (MSAA)", msaaLabel))
                    {
                        for (const uint32_t samples : {1u, 2u, 4u, 8u})
                        {
                            if (samples > maxSamples)
                            {
                                break;
                            }
                            char label[16];
                            std::snprintf(label, sizeof(label), "%ux", samples);
                            if (ImGui::Selectable(label, meshEdit.msaaSamples == samples)
                                && meshEdit.msaaSamples != samples)
                            {
                                meshEdit.msaaSamples = samples;
                                msaaUserChosen = true;
                                meshChanged = true;
                            }
                        }
                        ImGui::EndCombo();
                    }
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("Hardware MSAA with a resolve. Until you pick a count the Viewer uses\n"
                                          "4x unlit and 2x with Relight. The device allows up to %ux.",
                                          maxSamples);
                    }

                    if (renderer.sabercatDevice().features().fragmentShadingRate)
                    {
                        int rate = (meshEdit.shadingRate == 1) ? 1 : 0;
                        const char * const rateItems[] = {"Off", "Adaptive"};
                        if (ImGui::Combo("Shading rate", &rate, rateItems, IM_ARRAYSIZE(rateItems)))
                        {
                            meshEdit.shadingRate = static_cast<uint32_t>(rate);
                            meshChanged = true;
                        }
                        if (ImGui::IsItemHovered())
                        {
                            ImGui::SetTooltip("Adaptive is variable rate shading (opt-in): coarser shading in flat\n"
                                              "regions. Off is the default: measured slower or neutral here\n"
                                              "(PERFORMANCE.md, Hybrid rendering). Stochastic and Differentiable\n"
                                              "frames run Off.");
                        }
                    }

                    if (ImGui::SliderFloat("Occlusion depth bias", &meshEdit.occlusionDepthBias, 0.0f, 1.0f,
                                           "%.3f"))
                    {
                        meshChanged = true;
                    }
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("A splat counts as in front of a triangle only when it is this much\n"
                                          "closer (view-space units). 0 by default.");
                    }

                    const bool oitGated = renderer.lightingEnabled();
                    const char * const transparencyItems[] = {"Sorted lists (exact)",
                                                              "Weighted OIT (unlit only, approximate)"};
                    int transparencyIndex = (meshEdit.transparencyMode == MeshTransparencyMode::WeightedOIT) ? 1 : 0;
                    ImGui::Text("Transparency:");
                    ImGui::BeginDisabled(oitGated);
                    if (ImGui::Combo("##transparency", &transparencyIndex, transparencyItems,
                                     IM_ARRAYSIZE(transparencyItems)))
                    {
                        meshEdit.transparencyMode = (transparencyIndex == 1) ? MeshTransparencyMode::WeightedOIT
                                                                              : MeshTransparencyMode::SortedLists;
                        meshChanged = true;
                    }
                    ImGui::EndDisabled();
                    if (oitGated && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    {
                        ImGui::SetTooltip("needs Relight off (WeightedOIT is unlit only in 1.2)");
                    }
                    if (meshChanged)
                    {
                        applyMeshSettings(meshEdit);
                    }
                    if (!meshError.empty())
                    {
                        ImGui::TextColored(ImVec4(1.0f, 0.0f, 0.0f, 1.0f), "%s", meshError.c_str());
                    }

                    // Stats of the last frame, and the mesh stage timings when stage timing is on.
                    if (instanceCount > 0)
                    {
                        const MeshFrameStats & stats = renderer.meshFrameStats();
                        const char * const effective = (stats.effectiveTransparencyMode == 1)
                                                           ? "WeightedOIT"
                                                           : "SortedLists";
                        if (ImGui::BeginTable("##meshStats", 2,
                                              ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                                                  | ImGuiTableFlags_SizingFixedFit))
                        {
                            ImGui::TableSetupColumn("Last frame");
                            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed);
                            ImGui::TableHeadersRow();
                            const auto statRow = [](const char * name, const char * value)
                            {
                                ImGui::TableNextRow();
                                ImGui::TableSetColumnIndex(0);
                                ImGui::TextUnformatted(name);
                                ImGui::TableSetColumnIndex(1);
                                ImGui::TextUnformatted(value);
                            };
                            char value[96];
                            std::snprintf(value, sizeof(value), "%u", stats.visibleInstances);
                            statRow("Visible instances", value);
                            std::snprintf(value, sizeof(value), "%u opaque, %u transparent", stats.opaqueDraws,
                                          stats.transparentDraws);
                            statRow("Draws", value);
                            std::snprintf(value, sizeof(value), "%u stored, %u dropped, capacity %u",
                                          stats.transparentFragments, stats.droppedFragments,
                                          stats.fragmentCapacity);
                            statRow("Fragments", value);
                            statRow("Transparency mode", effective);
                            std::snprintf(value, sizeof(value), "%s (2x2 texels %u, 4x4 texels %u)",
                                          stats.shadingRateActive ? "on" : "off", stats.coarseTexels2x2,
                                          stats.coarseTexels4x4);
                            statRow("Variable rate shading", value);
                            std::snprintf(value, sizeof(value), "%u", stats.msaaSamples);
                            statRow("MSAA samples", value);
                            ImGui::EndTable();
                        }
                        const MeshStageTimings & timings = renderer.lastMeshStageTimings();
                        if (stageTimings && timings.valid)
                        {
                            const auto timingCell = [](float ms)
                            {
                                char text[32];
                                if (std::isnan(ms))
                                {
                                    std::snprintf(text, sizeof(text), "n/a");
                                }
                                else
                                {
                                    std::snprintf(text, sizeof(text), "%.3f", ms);
                                }
                                return std::string(text);
                            };
                            if (ImGui::BeginTable("##meshTimings", 2,
                                                  ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                                                      | ImGuiTableFlags_SizingFixedFit))
                            {
                                ImGui::TableSetupColumn("Mesh stage");
                                ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed);
                                ImGui::TableHeadersRow();
                                const auto timingRow = [&timingCell](const char * stage, float ms)
                                {
                                    ImGui::TableNextRow();
                                    ImGui::TableSetColumnIndex(0);
                                    ImGui::TextUnformatted(stage);
                                    ImGui::TableSetColumnIndex(1);
                                    ImGui::TextUnformatted(timingCell(ms).c_str());
                                };
                                timingRow("Opaque", timings.opaque);
                                timingRow("Resolve", timings.resolve);
                                timingRow("Transparent", timings.transparent);
                                timingRow("Fragment binning", timings.fragmentBinning);
                                timingRow("Rate image", timings.rateImage);
                                timingRow("Color pass", timings.colorPass);
                                timingRow("Composite", timings.composite);
                                timingRow("OIT accumulate", timings.oitAccumulate);
                                timingRow("OIT composite", timings.oitComposite);
                                timingRow("Total", timings.total);
                                ImGui::EndTable();
                            }
                        }
                    }

                    ImGui::EndDisabled();

                    // Reader warnings of the last mesh load (missing textures and the like).
                    const std::vector<std::string> & warnings = renderer.lastMeshLoadWarnings();
                    if (!warnings.empty())
                    {
                        ImGui::TextColored(warningColor, "%zu warning(s) from the last mesh load:", warnings.size());
                        ImGui::BeginChild("##meshWarnings", ImVec2(0.0f, 110.0f), ImGuiChildFlags_Borders);
                        for (const std::string & warning : warnings)
                        {
                            ImGui::TextWrapped("%s", warning.c_str());
                        }
                        ImGui::EndChild();
                    }
                }
            }
            ImGui::End();

            drawRelightPanel(renderer, relight);

            // Gates that depend on the Relight panel (set inside drawRelightPanel, after the
            // sort section above was drawn) and on the transparent meshes. forward() throws for
            // a mode that cannot run, so each falls back before it runs: the sort mode to Default
            // (as the lighting gate always did), WeightedOIT to SortedLists while lighting is on.
            {
                SortSettings reset = renderer.sortSettings();
                const bool lit = renderer.lightingEnabled();
                if ((lit && sortModeIncompatibleWithLighting(reset.mode))
                    || !sortModeCompatibleWithMeshes(reset.mode, renderer.hasVisibleTransparentMeshes()))
                {
                    reset.mode = SortMode::Default;
                    applySortSettings(reset);
                }
                MeshRenderSettings meshGate = renderer.meshRenderSettings();
                if (lit && meshGate.transparencyMode == MeshTransparencyMode::WeightedOIT)
                {
                    meshGate.transparencyMode = MeshTransparencyMode::SortedLists;
                    applyMeshSettings(meshGate);
                }
                // Antialiasing follows the lighting state until the user picks a count.
                if (!msaaUserChosen)
                {
                    MeshRenderSettings current = renderer.meshRenderSettings();
                    const uint32_t wanted = defaultMsaaSamples(lit, renderer.sabercatDevice().features().maxMsaaSamples,
                                                               renderer.sabercatDevice().features().depthResolveMax);
                    if (current.msaaSamples != wanted)
                    {
                        current.msaaSamples = wanted;
                        applyMeshSettings(current);
                    }
                }
            }
            drawAboutWindow(aboutOpen, systemInfo, aboutLogo.texture());

            ImGui::Render();

            // A view the selection or the frame does not allow shows Final (see debugGateFor and
            // debugViewAvailable); the panel says so. The gate is read after the gates above, so the
            // panel and the frame agree.
            renderer.setDebugView(debugGateFor(objectSelection, debugFrameFacts(renderer, anyVisibleMesh()))
                                          .views[debugViewIndex]
                                      ? kDebugViewCycle[debugViewIndex]
                                      : DebugView::Final);

            const double forwardStart = glfwGetTime();
            renderer.forward();
            const double presentStart = glfwGetTime();
            renderer.present();
            const double workEnd = glfwGetTime();
            if (diagnosticSeconds > 0.0)
            {
                ++sampleFrames;
                ++diagnosticFrames;
                forwardSeconds += presentStart - forwardStart;
                presentSeconds += workEnd - presentStart;
                maxWorkSeconds = std::max(maxWorkSeconds, workEnd - now);
                if (workEnd - sampleStart >= 1.0)
                {
                    char sample[320];
                    std::snprintf(sample, sizeof(sample),
                                  "Frame timing: %.1f FPS, forward %.3f ms, present %.3f ms, "
                                  "max work %.3f ms, %u tile instances, relight %s",
                                  sampleFrames / (workEnd - sampleStart),
                                  1000.0 * forwardSeconds / sampleFrames,
                                  1000.0 * presentSeconds / sampleFrames,
                                  1000.0 * maxWorkSeconds, renderer.lastInstanceCount(),
                                  renderer.lightingEnabled() ? "on" : "off");
                    Logger::info(sample);
                    sampleStart = workEnd;
                    sampleFrames = 0;
                    forwardSeconds = presentSeconds = maxWorkSeconds = 0.0;
                }
            }
            if (maxFps > 0.0)
            {
                // An over-budget frame does not accumulate a catch-up burst.
                std::this_thread::sleep_until(
                    frameStart + std::chrono::duration<double>(1.0 / maxFps));
            }
        }

        if (diagnosticSeconds > 0.0 && (diagnosticFailed || diagnosticFrames < 3))
        {
            Logger::error("Viewer diagnostic FAILED: " + std::to_string(diagnosticFrames)
                          + " frames presented");
            result = 1;
        }
        else if (diagnosticSeconds > 0.0)
        {
            Logger::info("Viewer diagnostic passed: " + std::to_string(diagnosticFrames) + " frames");
        }
    }
    catch (const std::exception & e)
    {
        Logger::error(std::string("Viewer FAILED: ") + e.what());
        result = 1;
    }

    // The logo's texture is registered with ImGui's backend, so it goes first.
    aboutLogo.destroy();

    // Dear ImGui's Vulkan backend owns real device resources (font texture,
    // pipeline) that must be destroyed before Device::shutdown() frees the
    // VmaAllocator/VkDevice they depend on -- the same ordering hazard fixed
    // in Renderer::shutdown() for its own GPU-resource-holding members.
    imgui.shutdown(renderer);

    renderer.shutdown();
    host.destroy(); // no-op unless --borrowed; after every borrower
    glfwDestroyWindow(window);
    glfwTerminate();
    return result;
}
