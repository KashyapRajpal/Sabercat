// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Project to renderer: the one place that turns a project's layers into the
// renderer's splat scene and mesh scene, so Studio and the Viewer compose them the
// same way. No ImGui and no window.
#pragma once

#include "sabercat/project.h"
#include "sabercat/renderer.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace sabercat::app
{

// The renderer's mesh instances that one mesh layer added: the first instance and
// the count, in the order the instances were appended.
struct MeshLayerRange
{
    uint32_t first = 0;
    uint32_t count = 0;
};

// Clears the renderer's meshes, then adds every mesh layer that has a scene, in list
// order, and sets each instance's transform (meshInstanceToWorld) and visibility
// (meshInstanceVisible). `ranges` is cleared and then filled with each added layer's
// range, keyed by layer id. When the device cannot render meshes (!meshesSupported()),
// nothing is added and `ranges` stays empty. The splat scene is not touched.
void applyMeshLayers(Renderer & renderer, const std::vector<ProjectLayer> & layers,
                     std::map<std::string, MeshLayerRange> & ranges);

// Sets the transform and visibility of one mesh layer's instances (those in `range`),
// after a placement, instance or visibility edit. Instances the scene does not have
// are skipped. Does not add or remove meshes.
void updateMeshLayerPlacement(Renderer & renderer, const ProjectLayer & layer, const MeshLayerRange & range);

// Makes the renderer's splat scene the merge of the visible splat layers: each one is
// made GPU resident (GaussianCloud::uploadToGPU when it has no GPU copy), the GPU merge
// runs with each layer's transform, and the scene bounds become the exact
// mergedLayerBounds() of the same layers. With no visible splat layer the scene is
// cleared (clearScene()). Mesh layers and the mesh scene are not touched. A GPU merge
// failure throws (std::exception from the renderer).
void applySplatLayers(Renderer & renderer, std::vector<ProjectLayer> & layers);

} // namespace sabercat::app
