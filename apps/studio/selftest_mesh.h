// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The mesh and gizmo rows of the Studio self-test (docs/plans/1.2.0-studio-mesh-gizmo.md section
// 8.4 to 8.6a and edge cases E1 to E20): undo and redo bit for bit, gizmo and numeric agreement,
// the instance-editing digest, and the 1.1.0 fixture anchor. Called from runSelfTest.
#pragma once

#include <string>

namespace sabercat
{
class Renderer;
} // namespace sabercat

namespace sabercat::app
{
struct BorrowedVulkanHost;
} // namespace sabercat::app

namespace sabercat::studio
{

// Runs every row and prints one line per row. Throws std::runtime_error after all rows when any
// row failed (each failure is printed with its message). `host` owns the device the renderer
// runs on; the fixture anchor makes a second renderer on it. `outDir` is the scratch folder.
void runMeshGizmoChecks(Renderer & renderer, app::BorrowedVulkanHost & host, const std::string & outDir);

} // namespace sabercat::studio
