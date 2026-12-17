// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The debug-view gate (apps/common/debug_gate.h): the availability rule that used to live in
// debugViewAvailable (apps/common/app_util.cpp), the selection gate and the helpers around it.
// No device is created.
#include "unit_test.h"

#include "debug_gate.h"

namespace sabercat::unit
{

namespace
{

using app::DebugFrameFacts;
using app::DebugGate;
using app::ObjectKind;
using app::ObjectSelection;

constexpr DebugView kViews[5] = {DebugView::Final, DebugView::Alpha, DebugView::Depth, DebugView::TileDensity,
                                 DebugView::SHDegree};

// The rule as app_util.cpp debugViewAvailable had it before it moved (hasSplats stands for
// gaussianCount() > 0), written out as a reference.
bool oldRule(const DebugFrameFacts & f, DebugView view)
{
    if (!f.visibleMeshes)
    {
        return true;
    }
    if (!f.hasSplats)
    {
        return view == DebugView::Final;
    }
    const bool blend = f.visibleTransparentMeshes;
    const bool oit = blend && f.transparency == MeshTransparencyMode::WeightedOIT && f.sort != SortMode::Stochastic;
    if (view == DebugView::Depth)
    {
        return !oit;
    }
    if (view == DebugView::SHDegree)
    {
        return !blend || oit;
    }
    return true;
}

void testAvailabilityTable(Context & ctx)
{
    const SortMode sorts[] = {SortMode::Default, SortMode::Stochastic};
    const MeshTransparencyMode modes[] = {MeshTransparencyMode::SortedLists, MeshTransparencyMode::WeightedOIT};
    for (const SortMode sort : sorts)
    {
        for (const MeshTransparencyMode mode : modes)
        {
            for (int bits = 0; bits < 8; ++bits)
            {
                DebugFrameFacts f;
                f.sort = sort;
                f.transparency = mode;
                f.hasSplats = (bits & 1) != 0;
                f.visibleMeshes = (bits & 2) != 0;
                f.visibleTransparentMeshes = (bits & 4) != 0;
                for (const DebugView view : kViews)
                {
                    UNIT_CHECK(ctx, app::debugViewAvailableFor(f, view) == oldRule(f, view));
                }
            }
        }
    }

    // A few rows written out by hand.
    DebugFrameFacts none;
    for (const DebugView view : kViews)
    {
        UNIT_CHECK(ctx, app::debugViewAvailableFor(none, view)); // no meshes: every view, even with 0 Gaussians
    }
    DebugFrameFacts meshOnly;
    meshOnly.visibleMeshes = true;
    UNIT_CHECK(ctx, app::debugViewAvailableFor(meshOnly, DebugView::Final));
    UNIT_CHECK(ctx, !app::debugViewAvailableFor(meshOnly, DebugView::Alpha));
    DebugFrameFacts glass;
    glass.hasSplats = true;
    glass.visibleMeshes = true;
    glass.visibleTransparentMeshes = true;
    UNIT_CHECK(ctx, app::debugViewAvailableFor(glass, DebugView::Alpha));
    UNIT_CHECK(ctx, !app::debugViewAvailableFor(glass, DebugView::SHDegree)); // sorted lists
    glass.transparency = MeshTransparencyMode::WeightedOIT;
    UNIT_CHECK(ctx, !app::debugViewAvailableFor(glass, DebugView::Depth));
    UNIT_CHECK(ctx, app::debugViewAvailableFor(glass, DebugView::SHDegree));
    glass.sort = SortMode::Stochastic; // stochastic frames are not OIT frames
    UNIT_CHECK(ctx, app::debugViewAvailableFor(glass, DebugView::Depth));
    UNIT_CHECK(ctx, !app::debugViewAvailableFor(glass, DebugView::SHDegree));
}

void testGate(Context & ctx)
{
    DebugFrameFacts mixed;
    mixed.hasSplats = true;
    mixed.visibleMeshes = true;
    mixed.visibleTransparentMeshes = true; // sorted lists: SHDegree is unavailable

    const DebugGate none = app::debugGateFor(ObjectSelection{}, mixed);
    UNIT_CHECK(ctx, none.views[0]);
    UNIT_CHECK(ctx, !none.views[1] && !none.views[2] && !none.views[3] && !none.views[4]);
    UNIT_CHECK(ctx, !none.splatControls && !none.meshControls);

    ObjectSelection splats;
    splats.kind = ObjectKind::Splats;
    const DebugGate splatGate = app::debugGateFor(splats, mixed);
    UNIT_CHECK(ctx, splatGate.splatControls && !splatGate.meshControls);
    UNIT_CHECK(ctx, splatGate.views[0]);
    for (size_t i = 0; i < 5; ++i)
    {
        UNIT_CHECK(ctx, splatGate.views[i] == (i == 0 || app::debugViewAvailableFor(mixed, kViews[i])));
    }
    UNIT_CHECK(ctx, !splatGate.views[4]);

    DebugFrameFacts splatOnly;
    splatOnly.hasSplats = true;
    const DebugGate all = app::debugGateFor(splats, splatOnly);
    UNIT_CHECK(ctx, all.views[0] && all.views[1] && all.views[2] && all.views[3] && all.views[4]);

    ObjectSelection mesh;
    mesh.kind = ObjectKind::MeshInstance;
    mesh.meshInstance = 2;
    const DebugGate meshGate = app::debugGateFor(mesh, mixed);
    UNIT_CHECK(ctx, meshGate.meshControls && !meshGate.splatControls);
    UNIT_CHECK(ctx, meshGate.views[0]);
    UNIT_CHECK(ctx, !meshGate.views[1] && !meshGate.views[2] && !meshGate.views[3] && !meshGate.views[4]);
}

void testValidate(Context & ctx)
{
    ObjectSelection mesh;
    mesh.kind = ObjectKind::MeshInstance;
    mesh.meshInstance = 3;
    UNIT_CHECK(ctx, app::validateSelection(mesh, true, 4).kind == ObjectKind::MeshInstance);
    UNIT_CHECK(ctx, app::validateSelection(mesh, true, 4).meshInstance == 3);
    UNIT_CHECK(ctx, app::validateSelection(mesh, true, 3).kind == ObjectKind::None);
    UNIT_CHECK(ctx, app::validateSelection(mesh, true, 0).kind == ObjectKind::None);

    ObjectSelection splats;
    splats.kind = ObjectKind::Splats;
    UNIT_CHECK(ctx, app::validateSelection(splats, true, 0).kind == ObjectKind::Splats);
    UNIT_CHECK(ctx, app::validateSelection(splats, false, 5).kind == ObjectKind::None);
    UNIT_CHECK(ctx, app::validateSelection(ObjectSelection{}, true, 5).kind == ObjectKind::None);
}

void testCycle(Context & ctx)
{
    DebugGate gate;
    UNIT_CHECK(ctx, app::nextEnabledDebugView(0, gate) == 0); // only Final: nothing to do
    UNIT_CHECK(ctx, app::settleDebugView(0, gate) == 0);
    UNIT_CHECK(ctx, app::settleDebugView(3, gate) == 0);
    UNIT_CHECK(ctx, app::settleDebugView(9, gate) == 0);

    gate.views = {true, true, false, true, false};
    UNIT_CHECK(ctx, app::nextEnabledDebugView(0, gate) == 1);
    UNIT_CHECK(ctx, app::nextEnabledDebugView(1, gate) == 3); // skips Depth
    UNIT_CHECK(ctx, app::nextEnabledDebugView(3, gate) == 0); // skips SHDegree, wraps
    UNIT_CHECK(ctx, app::nextEnabledDebugView(2, gate) == 3); // from a disabled index
    UNIT_CHECK(ctx, app::settleDebugView(1, gate) == 1);
    UNIT_CHECK(ctx, app::settleDebugView(2, gate) == 0);
    UNIT_CHECK(ctx, app::settleDebugView(4, gate) == 0);

    gate.views = {true, true, true, true, true};
    UNIT_CHECK(ctx, app::nextEnabledDebugView(4, gate) == 0);
}

} // namespace

void testDebugGate(Context & ctx)
{
    testAvailabilityTable(ctx);
    testGate(ctx);
    testValidate(ctx);
    testCycle(ctx);
}

} // namespace sabercat::unit
