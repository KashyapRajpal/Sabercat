// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The Relight window (lighting, baked visibility and teacher
// samples) as a panel any app can draw. Its state is a RelightPanelState that
// the app owns; nothing here is global.
#pragma once

#include "sabercat/lighting.h"
#include "sabercat/renderer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sabercat::app
{

// The panel's UI state, persisting across frames. Lighting on/off, what the
// lighting pass shows, exposure, an environment preset, and up to kMaxLights
// editable lights placed relative to the loaded scene's bounds. BakedSH is
// offered once THIS scene's storage has been baked (a new scene changes
// storageGeneration()).
struct RelightPanelState
{
    // startEnabled: start with relighting on (the viewer's `--relight` flag).
    explicit RelightPanelState(bool startEnabled) : enabled(startEnabled) {}

    // Grouped by size, largest first, so the struct has no interior padding.
    std::vector<Light> lights;
    // Parallel to lights (kept the same size by drawRelightPanel). 1 = a Rect light aims at
    // the scene center, as always; 0 = its axes are its own (set by the Studio gizmo's rotate).
    // Kept out of Light: its bytes are hashed into the frame cache key.
    std::vector<uint8_t> aimAtCenter;
    std::string bakeStatus;
    uint64_t bakedGeneration = UINT64_MAX; // storage generation the bake was made for

    int output = 0; // what the lighting pass shows
    float exposure = 1.0f;
    int environmentPreset = 2; // none, uniform, sky
    float environmentIntensity = 0.6f;
    int shadowMode = 0; // off, PCSS, ray traced, baked SH
    int shadowMapResolution = 1024;
    int raySamples = 4;
    int rtQuality = 0; // exact, balanced, fast
    int visibilityDebug = 0; // off, |error| vs reference, sample locations
    int bakeDirections = 256;
    int selectedLight = -1; // the light row picked in the panel (allowSelection), or -1

    bool enabled = false; // relighting on
    bool progressiveShadows = true;
    bool placed = false; // default lights placed for the current scene
};

// The bounds lights are placed in and aimed at: the loaded splats and the visible
// mesh instances together (app::unionBounds of the renderer's two bounds).
SceneBounds relightSceneBounds(const Renderer & renderer);

// Draws the Relight window and pushes its settings to the renderer. Call once
// per frame between ImGui::NewFrame() and ImGui::Render().
// allowSelection (the Studio passes true): each light row is selectable into
// selectedLight, and a Rect light shows an "Aim at scene center" checkbox. The Viewer
// keeps false: no light selection, and every Rect light aims at the scene center.
void drawRelightPanel(Renderer & renderer, RelightPanelState & state, bool allowSelection = false);

} // namespace sabercat::app
