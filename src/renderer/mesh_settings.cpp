// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/mesh.h"

#include <cmath>
#include <stdexcept>

namespace sabercat
{

// The comparisons are written as "not in range" so that NaN fails every check.
void validateMeshRenderSettings(const MeshRenderSettings & settings, uint32_t maxMsaaSamples)
{
    if (!(settings.nearDepth > 0.0f && settings.nearDepth <= 0.2f) || !std::isfinite(settings.nearDepth))
    {
        throw std::invalid_argument("MeshRenderSettings::nearDepth must be in (0, 0.2]");
    }
    if (!(settings.occlusionDepthBias >= 0.0f) || !std::isfinite(settings.occlusionDepthBias))
    {
        throw std::invalid_argument("MeshRenderSettings::occlusionDepthBias must be finite and >= 0");
    }
    if (!(settings.meshShadowBias >= 0.0f && settings.meshShadowBias <= 0.1f))
    {
        throw std::invalid_argument("MeshRenderSettings::meshShadowBias must be in [0, 0.1]");
    }
    if (!(settings.shadingRateThreshold > 0.0f && settings.shadingRateThreshold <= 1.0f))
    {
        throw std::invalid_argument("MeshRenderSettings::shadingRateThreshold must be in (0, 1]");
    }
    const uint32_t msaa = settings.msaaSamples;
    if (!(msaa == 1u || msaa == 2u || msaa == 4u || msaa == 8u))
    {
        throw std::invalid_argument("MeshRenderSettings::msaaSamples must be 1, 2, 4 or 8");
    }
    if (msaa > maxMsaaSamples)
    {
        throw std::invalid_argument("MeshRenderSettings::msaaSamples exceeds the device limit");
    }
    if (settings.shadingRate > 1u)
    {
        throw std::invalid_argument("MeshRenderSettings::shadingRate must be 0 (Off) or 1 (Adaptive)");
    }
    if (settings.maxTransparentFragments < 1u || settings.maxTransparentFragments > (1u << 28))
    {
        throw std::invalid_argument("MeshRenderSettings::maxTransparentFragments must be in [1, 2^28]");
    }
    if (static_cast<uint32_t>(settings.transparencyMode) > 1u)
    {
        throw std::invalid_argument("MeshRenderSettings::transparencyMode must be SortedLists or WeightedOIT");
    }
}

} // namespace sabercat
