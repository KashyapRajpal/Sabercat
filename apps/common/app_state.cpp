// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "app_state.h"

#include "app_util.h"
#include "relight_panel.h"

#include "sabercat/logger.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

namespace sabercat::app
{

namespace
{

using json = nlohmann::json;

// The ranges the panels offer (apps/common/relight_panel.cpp): what the app-state
// block may hold. Values outside them are clamped on load.
constexpr int kLightingOutputCount = 8; // the "Show" list
constexpr float kExposureMin = 0.05f;   // "Exposure" slider
constexpr float kExposureMax = 8.0f;
constexpr float kEnvironmentIntensityMax = 4.0f;
constexpr int kShadowMapMin = 256;
constexpr int kShadowMapMax = 4096;
constexpr int kRaySamplesMin = 1;
constexpr int kRaySamplesMax = 16;

// --- App-state reads ------------------------------------------------------
//
// A key that is absent takes its default silently (older files lack newer
// keys). A value of the wrong type takes the default, and a value outside the
// range the panel offers is clamped; each such case is one log line. Keys the
// build does not know are ignored.

// The value at obj[key], or nullptr when obj is not an object or lacks the key.
const json * findField(const json & obj, const char * key)
{
    if (!obj.is_object())
    {
        return nullptr;
    }
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &(*it);
}

// Reads the fields of one app-state object. Each problem is one warning line,
// prefixed with the owner's name ("<owner>: app state ...").
class FieldReader
{
public:
    explicit FieldReader(const char * owner) : m_owner(owner) {}

    void report(const char * key, const std::string & problem) const
    {
        Logger::warning(std::string(m_owner) + ": app state \"" + key + "\" " + problem);
    }

    // obj[key] as an object, or an empty object when it is absent or not an object.
    json objectField(const json & obj, const char * key) const
    {
        const json * value = findField(obj, key);
        if (value == nullptr)
        {
            return json::object();
        }
        if (!value->is_object())
        {
            report(key, "is not an object; using the defaults");
            return json::object();
        }
        return *value;
    }

    bool readBool(const json & obj, const char * key, bool fallback) const
    {
        const json * value = findField(obj, key);
        if (value == nullptr)
        {
            return fallback;
        }
        if (!value->is_boolean())
        {
            report(key, "is not true or false; using the default");
            return fallback;
        }
        return value->get<bool>();
    }

    // An integer in [lo, hi]: out-of-range values are clamped to the nearest end.
    int readInt(const json & obj, const char * key, int fallback, int lo, int hi) const
    {
        const json * value = findField(obj, key);
        if (value == nullptr)
        {
            return fallback;
        }
        if (!value->is_number_integer())
        {
            report(key, "is not an integer; using the default");
            return fallback;
        }
        const double number = value->get<double>();
        if (number < lo || number > hi)
        {
            const int clamped = number < lo ? lo : hi;
            report(key, "is out of range; clamped to " + std::to_string(clamped));
            return clamped;
        }
        return static_cast<int>(number);
    }

    // A finite number in [lo, hi]: out-of-range values are clamped to the nearest end.
    float readFloat(const json & obj, const char * key, float fallback, float lo, float hi) const
    {
        const json * value = findField(obj, key);
        if (value == nullptr)
        {
            return fallback;
        }
        if (!value->is_number())
        {
            report(key, "is not a number; using the default");
            return fallback;
        }
        const double number = value->get<double>();
        if (!std::isfinite(number))
        {
            report(key, "is not finite; using the default");
            return fallback;
        }
        if (number < lo || number > hi)
        {
            const float clamped = number < lo ? lo : hi;
            report(key, "is out of range; clamped to " + std::to_string(clamped));
            return clamped;
        }
        return static_cast<float>(number);
    }

    // Reads obj[key] as N finite numbers into `out`. Returns false, leaving `out`
    // untouched, when the key is absent or the value is malformed (logged).
    template <size_t N>
    bool readFloats(const json & obj, const char * key, float (&out)[N]) const
    {
        const json * value = findField(obj, key);
        if (value == nullptr)
        {
            return false;
        }
        if (!value->is_array() || value->size() != N)
        {
            report(key, "is not an array of " + std::to_string(N) + " numbers; using the default");
            return false;
        }
        float values[N];
        for (size_t i = 0; i < N; ++i)
        {
            const json & element = (*value)[i];
            if (!element.is_number() || !std::isfinite(element.get<double>()))
            {
                report(key, "holds a value that is not a finite number; using the default");
                return false;
            }
            values[i] = element.get<float>();
        }
        std::copy(values, values + N, out);
        return true;
    }

private:
    const char * m_owner;
};

} // namespace

AppStateResult parseAppState(const std::string & text, const char * owner)
{
    const FieldReader reader(owner);

    json root = json::object();
    try
    {
        root = json::parse(text);
    }
    catch (const json::exception & e)
    {
        Logger::warning(std::string(owner) + ": app state is not JSON, using defaults: " + e.what());
        root = json::object();
    }
    if (!root.is_object())
    {
        Logger::warning(std::string(owner) + ": app state is not a JSON object, using defaults");
        root = json::object();
    }

    const int version = reader.readInt(root, "version", kAppStateVersion, 1, std::numeric_limits<int>::max());
    if (version > kAppStateVersion)
    {
        Logger::warning(std::string(owner) + ": app state version " + std::to_string(version) + " is newer than "
                        + std::to_string(kAppStateVersion) + "; reading the keys this build knows");
    }

    AppStateResult result;

    // Every field is assigned, so state from a previous project never leaks in.
    const OrbitCamera defaultCamera;
    OrbitCamera & cam = result.camera;
    const json camera = reader.objectField(root, "camera");
    float pivot[3] = {defaultCamera.pivot.x, defaultCamera.pivot.y, defaultCamera.pivot.z};
    if (reader.readFloats(camera, "pivot", pivot))
    {
        cam.pivot = glm::vec3(pivot[0], pivot[1], pivot[2]);
    }
    cam.distance = reader.readFloat(camera, "distance", defaultCamera.distance, OrbitCamera::kMinDistance,
                                    std::numeric_limits<float>::max());
    float quat[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (reader.readFloats(camera, "orientation", quat))
    {
        // Kept bit for bit when already unit length (renormalizing would
        // perturb the last bits and break the save/open round trip).
        const glm::quat q(quat[0], quat[1], quat[2], quat[3]);
        const float length = glm::length(q);
        if (length <= 1e-6f)
        {
            reader.report("camera.orientation", "is the zero quaternion; using the default");
        }
        else
        {
            if (std::fabs(length - 1.0f) >= 1e-4f)
            {
                reader.report("camera.orientation", "is not unit length; normalized");
            }
            cam.orientation = std::fabs(length - 1.0f) < 1e-4f ? q : glm::normalize(q);
        }
    }

    result.shDegree = reader.readInt(root, "shDegree", 3, 0, 3);
    result.debugViewIndex =
        reader.readInt(root, "debugView", 0, 0, static_cast<int>(kDebugViewCycle.size()) - 1);
    result.debugView = kDebugViewCycle[static_cast<size_t>(result.debugViewIndex)];

    const RelightPanelState defaults(false);
    AppRelightSettings & rl = result.relight;
    const json relight = reader.objectField(root, "relight");
    rl.enabled = reader.readBool(relight, "enabled", defaults.enabled);
    rl.output = reader.readInt(relight, "output", defaults.output, 0, kLightingOutputCount - 1);
    rl.exposure = reader.readFloat(relight, "exposure", defaults.exposure, kExposureMin, kExposureMax);
    rl.environmentPreset = reader.readInt(relight, "environmentPreset", defaults.environmentPreset, 0, 2);
    rl.environmentIntensity = reader.readFloat(relight, "environmentIntensity", defaults.environmentIntensity,
                                               0.0f, kEnvironmentIntensityMax);
    rl.shadowMode = reader.readInt(relight, "shadowMode", defaults.shadowMode, 0, 3);
    rl.shadowMapResolution = reader.readInt(relight, "shadowMapResolution", defaults.shadowMapResolution,
                                            kShadowMapMin, kShadowMapMax);
    rl.raySamples = reader.readInt(relight, "raySamples", defaults.raySamples, kRaySamplesMin, kRaySamplesMax);
    rl.rtQuality = reader.readInt(relight, "rtQuality", defaults.rtQuality, 0, 2);
    rl.progressiveShadows = reader.readBool(relight, "progressiveShadows", defaults.progressiveShadows);

    return result;
}

} // namespace sabercat::app
