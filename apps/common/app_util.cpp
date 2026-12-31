// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "app_util.h"

#include "app_policy.h"

#include "sabercat/logger.h"
#include "sabercat/vk_check.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace sabercat::app
{

namespace
{

bool validationLayerInstalled()
{
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    for (const VkLayerProperties & layer : layers)
    {
        if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0)
        {
            return true;
        }
    }
    return false;
}

} // namespace

bool resolveValidation(bool validationFlag, bool noValidationFlag)
{
#ifdef NDEBUG
    const bool requested = validationFlag;
#else
    const bool requested = true;
#endif
    const bool installed = validationLayerInstalled();
    switch (decideValidation(requested, noValidationFlag, installed))
    {
    case ValidationChoice::On:
        Logger::info("Validation layer on");
        return true;
    case ValidationChoice::OffByFlag:
        Logger::info("Validation layer off (--no-validation)");
        return false;
    case ValidationChoice::OffNotRequested:
        Logger::info(installed ? "Validation layer off (Release build; --validation enables it)"
                               : "Validation layer not installed; running without validation");
        return false;
    case ValidationChoice::OffNotInstalled:
        Logger::warning("Validation layer VK_LAYER_KHRONOS_validation requested but not installed; "
                        "continuing without validation");
        return false;
    }
    return false;
}

const char * debugViewName(DebugView view)
{
    switch (view)
    {
    case DebugView::Final:
        return "Final";
    case DebugView::Alpha:
        return "Alpha";
    case DebugView::Depth:
        return "Depth";
    case DebugView::TileDensity:
        return "TileDensity";
    case DebugView::SHDegree:
        return "SHDegree";
    }
    return "?";
}

const DebugViewInfo * findDebugView(const char * name)
{
    if (name == nullptr)
    {
        return nullptr;
    }
    for (const DebugViewInfo & info : kDebugViews)
    {
        if (std::strcmp(info.name, name) == 0)
        {
            return &info;
        }
    }
    return nullptr;
}

const char * debugViewKey(DebugView view)
{
    switch (view)
    {
    case DebugView::Final:
        return "final";
    case DebugView::Alpha:
        return "alpha";
    case DebugView::Depth:
        return "depth";
    case DebugView::TileDensity:
        return "tileDensity";
    case DebugView::SHDegree:
        return "shDegree";
    }
    return "?";
}

bool parseDebugViewKey(const char * key, DebugView & view)
{
    if (key == nullptr)
    {
        return false;
    }
    for (const DebugView candidate : kDebugViewCycle)
    {
        if (std::strcmp(debugViewKey(candidate), key) == 0)
        {
            view = candidate;
            return true;
        }
    }
    return false;
}

void checkVkResult(VkResult result)
{
    VK_VALIDATE(result == VK_SUCCESS, "Dear ImGui Vulkan backend call failed");
}

SceneBounds unionBounds(const SceneBounds & a, const SceneBounds & b)
{
    if (!a.valid)
    {
        return b;
    }
    if (!b.valid)
    {
        return a;
    }
    SceneBounds out;
    out.valid = true;
    out.min = glm::min(a.min, b.min);
    out.max = glm::max(a.max, b.max);
    // The smallest sphere that holds both focus spheres.
    const glm::vec3 delta = b.focusCenter - a.focusCenter;
    const float distance = glm::length(delta);
    if (distance + b.focusRadius <= a.focusRadius)
    {
        out.focusCenter = a.focusCenter;
        out.focusRadius = a.focusRadius;
    }
    else if (distance + a.focusRadius <= b.focusRadius)
    {
        out.focusCenter = b.focusCenter;
        out.focusRadius = b.focusRadius;
    }
    else if (distance > 0.0f)
    {
        out.focusRadius = 0.5f * (distance + a.focusRadius + b.focusRadius);
        out.focusCenter = a.focusCenter + delta * ((out.focusRadius - a.focusRadius) / distance);
    }
    else
    {
        out.focusCenter = a.focusCenter;
        out.focusRadius = std::max(a.focusRadius, b.focusRadius);
    }
    return out;
}

uint32_t defaultMsaaSamples(bool lighting, uint32_t maxSamples, bool depthResolveMax)
{
    if (!depthResolveMax)
    {
        return 1u;
    }
    const uint32_t wanted = lighting ? 2u : 4u;
    uint32_t chosen = 1u;
    for (const uint32_t samples : {2u, 4u, 8u})
    {
        if (samples <= wanted && samples <= maxSamples)
        {
            chosen = samples;
        }
    }
    return chosen;
}

DebugFrameFacts debugFrameFacts(const Renderer & renderer, bool visibleMeshes)
{
    DebugFrameFacts facts;
    facts.sort = renderer.sortSettings().mode;
    facts.transparency = renderer.meshRenderSettings().transparencyMode;
    facts.hasSplats = renderer.gaussianCount() > 0;
    facts.visibleMeshes = visibleMeshes;
    facts.visibleTransparentMeshes = renderer.hasVisibleTransparentMeshes();
    return facts;
}

bool debugViewAvailable(const Renderer & renderer, DebugView view, bool visibleMeshes)
{
    return debugViewAvailableFor(debugFrameFacts(renderer, visibleMeshes), view);
}

} // namespace sabercat::app
