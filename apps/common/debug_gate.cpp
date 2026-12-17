// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "debug_gate.h"

namespace sabercat::app
{

namespace
{

// The view order of kDebugViewCycle (app_util.h), kept here so this file needs no Vulkan header.
constexpr std::array<DebugView, 5> kGateViews = {
    DebugView::Final,
    DebugView::Alpha,
    DebugView::Depth,
    DebugView::TileDensity,
    DebugView::SHDegree,
};

} // namespace

bool debugViewAvailableFor(const DebugFrameFacts & facts, DebugView view)
{
    if (!facts.visibleMeshes)
    {
        return true;
    }
    if (!facts.hasSplats)
    {
        return view == DebugView::Final; // a mesh-only frame has only the composite
    }
    const bool blend = facts.visibleTransparentMeshes;
    // WeightedOIT frames have fragments in no list, so the fragment-based views are available.
    const bool oit = blend && facts.transparency == MeshTransparencyMode::WeightedOIT
                     && facts.sort != SortMode::Stochastic;
    if (view == DebugView::Depth)
    {
        return !oit; // a WeightedOIT frame writes no depth image
    }
    if (view == DebugView::SHDegree)
    {
        return !blend || oit; // the SHDegree walk reads Gaussian entries, not fragments
    }
    return true;
}

DebugGate debugGateFor(const ObjectSelection & selection, const DebugFrameFacts & facts)
{
    DebugGate gate;
    if (selection.kind == ObjectKind::Splats)
    {
        gate.splatControls = true;
        for (size_t i = 1; i < gate.views.size(); ++i)
        {
            gate.views[i] = debugViewAvailableFor(facts, kGateViews[i]);
        }
    }
    else if (selection.kind == ObjectKind::MeshInstance)
    {
        gate.meshControls = true;
    }
    return gate;
}

ObjectSelection validateSelection(ObjectSelection selection, bool hasSplats, uint32_t meshInstanceCount)
{
    if ((selection.kind == ObjectKind::Splats && !hasSplats)
        || (selection.kind == ObjectKind::MeshInstance && selection.meshInstance >= meshInstanceCount))
    {
        return ObjectSelection{};
    }
    return selection;
}

size_t nextEnabledDebugView(size_t current, const DebugGate & gate)
{
    const size_t count = gate.views.size();
    for (size_t step = 1; step < count; ++step)
    {
        const size_t candidate = (current + step) % count;
        if (gate.views[candidate])
        {
            return candidate;
        }
    }
    return current;
}

size_t settleDebugView(size_t current, const DebugGate & gate)
{
    return current < gate.views.size() && gate.views[current] ? current : 0;
}

} // namespace sabercat::app
