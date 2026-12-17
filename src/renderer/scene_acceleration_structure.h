// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mesh_pass.h"
#include "mesh_shadow_layout.h"

namespace sabercat
{

class Buffer;
class Device;
class GaussianAccelerationStructure;
class MeshSet;

// The scene acceleration structure of the lit triangle path (plan 3.3, 8.9 P7): one scene TLAS
// over the Gaussian BLAS and the triangle BLASes of the visible mesh instances, traced by
// shadow_rt_mesh. Used only with meshes and ray query (C18: model-A Viewer and library hosts).
//
// Per Mesh (not per instance) there are two triangle BLASes in mesh-local space:
//   opaque      every OPAQUE primitive, geometry flag OPAQUE, TLAS mask 0x02
//   non-opaque  every MASK and BLEND primitive, flag NO_DUPLICATE_ANY_HIT (not OPAQUE),
//               TLAS mask 0x04; one geometry per primitive, in mesh order
// Both are built with compaction. They are rebuilt only when the triangle geometry changes
// (MeshSet::geometryGeneration), never on a transform change.
//
// Per visible MeshInstance the TLAS has an opaque instance (mask 0x02, custom index 0) and, when
// the mesh has MASK or BLEND primitives, a non-opaque instance (mask 0x04) whose custom index is
// the first of that instance's geometry records. The records (MeshShadowGeometryGpu, one per
// non-opaque primitive of each visible instance, in TLAS order) are what shadow_rt_mesh reads
// as geometry[custom index + CandidateGeometryIndex()]. Instance 0 is the Gaussian BLAS (mask
// 0x01, custom index 0) when splats are present. Triangle instances disable facing culls: the
// shadow queries use RAY_FLAG_NONE, and shadows come from both faces.
//
// The TLAS is rebuilt when the instance transforms or visibility change (MeshSet::meshGeneration,
// visibilityGeneration), when the Gaussian structure is built or refit (its BLAS bounds are read
// at TLAS build time), and when the triangle geometry changes. Its handle is stable across
// rebuilds unless the instance count outgrows the storage (tlasGeneration() moves then); the
// shadow passes bind it per dispatch, so a new handle is picked up.
//
// Every build is one synchronous submission on Device::submitQueue(), bracketed by
// Device::recordGlobalBarrier, as the Gaussian structure is.
class SceneAccelerationStructure
{
  public:
    // Needs DeviceFeatures::rayQuery. Throws a named error without it.
    explicit SceneAccelerationStructure(Device & device);
    ~SceneAccelerationStructure();

    SceneAccelerationStructure(const SceneAccelerationStructure &) = delete;
    SceneAccelerationStructure & operator=(const SceneAccelerationStructure &) = delete;

    // Brings every structure current with `meshSet`, which must be synced, and with the Gaussian
    // structure `gaussian` (null when the frame has no splats). `materials` is the renderer's
    // host mirror of the material alpha modes, one entry per MeshSet material.
    void update(MeshSet & meshSet, std::span<const MeshMaterialHost> materials,
                const GaussianAccelerationStructure * gaussian);

    // Destroys every structure. The next update() builds them again.
    void release();

    // False when the last update() had no instance (nothing to trace): callers skip the
    // dispatch, and the visibility they fill stays one.
    bool hasTlas() const
    {
        return m_tlas != VK_NULL_HANDLE;
    }
    VkAccelerationStructureKHR tlas() const
    {
        return m_tlas;
    }
    // MeshShadowGeometryGpu[] of the last TLAS build (at least one element, zero-filled).
    const Buffer & records() const
    {
        return *m_records;
    }
    uint32_t instanceCount() const
    {
        return m_instanceCount;
    }
    uint32_t recordCount() const
    {
        return m_recordCount;
    }
    // Triangle BLASes (opaque plus non-opaque) of the last geometry build.
    uint32_t blasCount() const
    {
        return m_blasCount;
    }
    // Moves whenever the TLAS handle changes (a new storage allocation).
    uint64_t tlasGeneration() const
    {
        return m_tlasGeneration;
    }
    // Build counts, for the frame cache and the tests.
    uint64_t blasBuilds() const
    {
        return m_blasBuilds;
    }
    uint64_t tlasBuilds() const
    {
        return m_tlasBuilds;
    }
    // Wall time of the last geometry build and of the last TLAS build, including the wait for
    // the submission, in milliseconds (0 before the first).
    double lastBlasBuildMs() const
    {
        return m_lastBlasBuildMs;
    }
    double lastTlasBuildMs() const
    {
        return m_lastTlasBuildMs;
    }

  private:
    struct MeshBlas
    {
        VkAccelerationStructureKHR opaque = VK_NULL_HANDLE;
        VkAccelerationStructureKHR nonOpaque = VK_NULL_HANDLE;
        VkDeviceAddress opaqueAddress = 0;
        VkDeviceAddress nonOpaqueAddress = 0;
        std::unique_ptr<Buffer> opaqueStorage;
        std::unique_ptr<Buffer> nonOpaqueStorage;
    };

    void buildGeometry(MeshSet & meshSet, std::span<const MeshMaterialHost> materials);
    void buildTlas(MeshSet & meshSet, std::span<const MeshMaterialHost> materials,
                   const GaussianAccelerationStructure * gaussian);
    void ensureScratch(VkDeviceSize bytes);
    VkDeviceAddress scratchAddress() const;
    void destroyAccelerationStructure(VkAccelerationStructureKHR & handle);
    void destroyBlas(MeshBlas & blas);

    Device & m_device;
    VkDevice m_vk = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkDeviceSize m_scratchAlignment = 0;

    PFN_vkCreateAccelerationStructureKHR m_createAS = nullptr;
    PFN_vkDestroyAccelerationStructureKHR m_destroyAS = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR m_getBuildSizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR m_cmdBuildAS = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR m_getASAddress = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR m_cmdCopyAS = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR m_cmdWriteProperties = nullptr;

    std::vector<MeshBlas> m_blas; // indexed by Mesh
    uint32_t m_blasCount = 0;
    uint64_t m_geometryGeneration = 0;
    bool m_geometryValid = false;

    VkAccelerationStructureKHR m_tlas = VK_NULL_HANDLE;
    std::unique_ptr<Buffer> m_tlasStorage;
    VkDeviceSize m_tlasCapacity = 0;
    std::unique_ptr<Buffer> m_instances; // VkAccelerationStructureInstanceKHR[]
    VkDeviceSize m_instanceCapacity = 0;
    std::unique_ptr<Buffer> m_records;   // MeshShadowGeometryGpu[], at least one element
    VkDeviceSize m_recordCapacity = 0;
    uint32_t m_instanceCount = 0;
    uint32_t m_recordCount = 0;
    uint64_t m_tlasGeneration = 0;

    // The inputs of the last TLAS build. Any change rebuilds it.
    bool m_tlasValid = false;
    uint64_t m_meshGeneration = 0;
    uint64_t m_visibilityGeneration = 0;
    uint64_t m_gaussianBuildGeneration = 0;
    VkDeviceAddress m_gaussianAddress = 0;
    uint32_t m_gaussianPresent = 0;

    std::unique_ptr<Buffer> m_scratch;
    VkDeviceSize m_scratchCapacity = 0;

    uint64_t m_blasBuilds = 0;
    uint64_t m_tlasBuilds = 0;
    double m_lastBlasBuildMs = 0.0;
    double m_lastTlasBuildMs = 0.0;
};

} // namespace sabercat
