// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The parsing half of the app-state block: the orbit camera, the SH degree, the
// debug view and the relight panel's scalar settings, as a JSON object. Studio
// and the Viewer both read it through parseAppState(); Studio applies the result
// to its own state (applyAppStateJson in studio_state.cpp). No ImGui and no window.
#pragma once

#include "orbit_camera.h"

#include "sabercat/renderer.h"

#include <cstdint>
#include <string>

namespace sabercat::app
{

// The app-state block's own version (the "version" key). Files from a newer
// build still load their known keys; they are logged once.
inline constexpr int kAppStateVersion = 1;

// The relight panel's scalar settings as the app-state block holds them. The
// lights, the bake and the panel's other state belong to a scene, not to the file.
struct AppRelightSettings
{
    float exposure = 1.0f;
    float environmentIntensity = 0.6f;
    int output = 0;
    int environmentPreset = 2;
    int shadowMode = 0;
    int shadowMapResolution = 1024;
    int raySamples = 4;
    int rtQuality = 0;
    bool enabled = false;
    bool progressiveShadows = true;
};

// Every field holds its resolved value: a key that is absent or unusable takes the
// same default the panels start with, so applying the result assigns every field.
struct AppStateResult
{
    OrbitCamera camera;
    DebugView debugView = DebugView::Final;
    int shDegree = 3;
    int debugViewIndex = 0; // the index into kDebugViewCycle that debugView came from
    AppRelightSettings relight;
};

// Parses app-state text. A missing key takes its default silently (older files
// lack newer keys). A value of the wrong type, or a non-finite or malformed one,
// takes the default. A value outside the range the panels offer is clamped to the
// nearest end. Each of those cases is one warning line on the log, prefixed with
// `owner` ("<owner>: app state ..."). Non-JSON or non-object text gives defaults.
AppStateResult parseAppState(const std::string & text, const char * owner);

} // namespace sabercat::app
