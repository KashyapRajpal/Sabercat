// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "project_scene.h"

#include "sabercat/gaussian_cloud.h"
#include "sabercat/layer_transform.h"

#include <utility>

namespace sabercat::app
{

void applyMeshLayers(Renderer & renderer, const std::vector<ProjectLayer> & layers,
                     std::map<std::string, MeshLayerRange> & ranges)
{
    ranges.clear();
    renderer.clearMeshes();
    if (!renderer.meshesSupported())
    {
        return;
    }
    for (const ProjectLayer & layer : layers)
    {
        if (!layer.isMesh() || !layer.mesh->scene)
        {
            continue;
        }
        const MeshLoadResult added = renderer.addMeshes(*layer.mesh->scene);
        MeshLayerRange & range = ranges[layer.id];
        range.first = added.firstInstance;
        range.count = added.instanceCount;
        updateMeshLayerPlacement(renderer, layer, range);
    }
}

void updateMeshLayerPlacement(Renderer & renderer, const ProjectLayer & layer, const MeshLayerRange & range)
{
    if (!layer.isMesh() || !layer.mesh->scene)
    {
        return;
    }
    const uint32_t instances = static_cast<uint32_t>(layer.mesh->scene->instances.size());
    for (uint32_t k = 0; k < range.count && k < instances; ++k)
    {
        renderer.setMeshInstanceTransform(range.first + k, meshInstanceToWorld(*layer.mesh, k));
        renderer.setMeshInstanceVisible(range.first + k, meshInstanceVisible(layer, k));
    }
}

void applySplatLayers(Renderer & renderer, std::vector<ProjectLayer> & layers)
{
    std::vector<std::pair<const GaussianCloud *, LayerTransform>> visible;
    for (ProjectLayer & layer : layers)
    {
        if (!layer.visible || !layer.cloud)
        {
            continue;
        }
        GaussianCloud & cloud = *layer.cloud;
        if (cloud.capacity() == 0)
        {
            cloud.uploadToGPU(); // exactly count() Gaussians
        }
        visible.emplace_back(&cloud, layer.transform);
    }
    if (visible.empty())
    {
        renderer.clearScene();
        return;
    }
    renderer.mergeLayersOnGpu(visible);
    renderer.setSceneBounds(mergedLayerBounds(visible));
}

} // namespace sabercat::app
