// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Which debug views and control groups the apps offer for a frame. Pure decisions: no ImGui, no
// renderer object, so the CPU unit tests cover them. The Viewer's object selection picks the
// kind of object whose controls are enabled; the frame facts say which views the frame can show.
#pragma once

#include "sabercat/renderer.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace sabercat::app
{

// What the next frame contains, as far as the debug views care.
struct DebugFrameFacts
{
    SortMode sort = SortMode::Default;
    MeshTransparencyMode transparency = MeshTransparencyMode::SortedLists;
    bool hasSplats = false;
    bool visibleMeshes = false;
    bool visibleTransparentMeshes = false;
};

// Whether the renderer can present `view` for a frame with these facts. With visible triangle
// meshes some views do not exist, so the apps show Final for those frames instead.
bool debugViewAvailableFor(const DebugFrameFacts & facts, DebugView view);

enum class ObjectKind
{
    None,
    Splats,
    MeshInstance,
};

// The object the debug controls apply to. meshInstance is read only for ObjectKind::MeshInstance.
struct ObjectSelection
{
    ObjectKind kind = ObjectKind::None;
    uint32_t meshInstance = 0;
};

// The enabled debug views (indexed like kDebugViewCycle; views[0], Final, is always true) and
// the control groups that apply to the selection.
struct DebugGate
{
    std::array<bool, 5> views{true, false, false, false, false};
    bool splatControls = false;
    bool meshControls = false;
};

DebugGate debugGateFor(const ObjectSelection & selection, const DebugFrameFacts & facts);

// The selection reduced to what the scene still holds: Splats needs splats, an instance index
// must be below the instance count. Anything else becomes None.
ObjectSelection validateSelection(ObjectSelection selection, bool hasSplats, uint32_t meshInstanceCount);

// The next enabled view after `current`, wrapping. Returns `current` when no other view is enabled.
size_t nextEnabledDebugView(size_t current, const DebugGate & gate);

// `current`, or 0 (Final) when the gate disables it.
size_t settleDebugView(size_t current, const DebugGate & gate);

} // namespace sabercat::app
