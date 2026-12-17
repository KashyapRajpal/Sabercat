// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "scene_acceleration_structure.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

#include "mesh_set.h"
#include "sabercat/buffer.h"
#include "sabercat/command_buffer.h"
#include "sabercat/device.h"
#include "sabercat/gaussian_acceleration_structure.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

// The vertex format of the triangle BLASes: MeshVertex positions, 32 B stride, at offset 0.
constexpr VkFormat kPositionFormat = VK_FORMAT_R32G32B32_SFLOAT;
constexpr VkDeviceSize kVertexStride = sizeof(MeshVertex);
constexpr VkDeviceSize kIndexBytes = sizeof(uint32_t);
static_assert(sizeof(mesh_shadow::MeshShadowGeometryGpu) == 16, "record table is 16 B per geometry");
static_assert(sizeof(VkAccelerationStructureInstanceKHR) == 64, "TLAS instances are 64 B");

// Instance masks and the custom-index width (24 bits), see mesh_shadow_layout.h.
constexpr uint32_t kMaxCustomIndex = (1u << 24) - 1u;

// The alpha mode of a material, from the host mirror.
uint32_t alphaModeOf(std::span<const MeshMaterialHost> materials, uint32_t material)
{
    return materials[material].alphaMode;
}

VkDeviceAddress bufferAddress(VkDevice device, VkBuffer buffer)
{
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer;
    return vkGetBufferDeviceAddress(device, &info);
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment)
{
    return alignment > 1 ? (value + alignment - 1) / alignment * alignment : value;
}

// The geometry of one primitive of a triangle BLAS. The primitive's indices are local to its
// baseVertex (the raster's vertexOffset), so the vertex data starts at that base and the index
// data at the primitive's first index. The shader adds baseVertex back (mesh_shadow_common.slangh).
VkAccelerationStructureGeometryKHR triangleGeometry(VkDeviceAddress vertices, VkDeviceAddress indices,
                                                    uint32_t vertexCount, const MeshPrimitive & primitive,
                                                    bool opaque)
{
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // Non-opaque geometry reports every candidate once (shadow_rt_mesh's transmittance product
    // must not apply one triangle's alpha twice). Opaque geometry is committed by query 1.
    geometry.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR
                            : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    VkAccelerationStructureGeometryTrianglesDataKHR & triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = kPositionFormat;
    triangles.vertexData.deviceAddress = vertices + primitive.baseVertex * kVertexStride;
    triangles.vertexStride = kVertexStride;
    // Every index of a valid primitive is below vertexCount - baseVertex.
    triangles.maxVertex = vertexCount - 1u - primitive.baseVertex;
    triangles.indexType = VK_INDEX_TYPE_UINT32;
    triangles.indexData.deviceAddress = indices + primitive.firstIndex * kIndexBytes;
    triangles.transformData.deviceAddress = 0;
    return geometry;
}

VkAccelerationStructureBuildGeometryInfoKHR buildInfo(VkAccelerationStructureTypeKHR type,
                                                      VkBuildAccelerationStructureFlagsKHR flags,
                                                      const VkAccelerationStructureGeometryKHR * geometries,
                                                      uint32_t geometryCount)
{
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = type;
    info.flags = flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = geometryCount;
    info.pGeometries = geometries;
    return info;
}

// A BLAS to build: its geometries, their triangle counts and build ranges, and its kind.
struct BlasSpec
{
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<uint32_t> primitiveCounts;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    uint32_t mesh = 0;
    bool opaque = false;
};

} // namespace

SceneAccelerationStructure::SceneAccelerationStructure(Device & device)
    : m_device(device), m_vk(device.handle())
{
    VK_VALIDATE(device.features().rayQuery,
                "SceneAccelerationStructure needs acceleration structures + ray query + buffer "
                "device address (VK_KHR_acceleration_structure, VK_KHR_ray_query), which this "
                "device does not support or did not enable (ray-traced shadows through meshes are "
                "a model-A Viewer feature, C18); PCSS and BakedSH need no ray query");

    m_createAS = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
        vkGetDeviceProcAddr(m_vk, "vkCreateAccelerationStructureKHR"));
    m_destroyAS = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(m_vk, "vkDestroyAccelerationStructureKHR"));
    m_getBuildSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        vkGetDeviceProcAddr(m_vk, "vkGetAccelerationStructureBuildSizesKHR"));
    m_cmdBuildAS = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
        vkGetDeviceProcAddr(m_vk, "vkCmdBuildAccelerationStructuresKHR"));
    m_getASAddress = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
        vkGetDeviceProcAddr(m_vk, "vkGetAccelerationStructureDeviceAddressKHR"));
    m_cmdCopyAS = reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(
        vkGetDeviceProcAddr(m_vk, "vkCmdCopyAccelerationStructureKHR"));
    m_cmdWriteProperties = reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
        vkGetDeviceProcAddr(m_vk, "vkCmdWriteAccelerationStructuresPropertiesKHR"));
    VK_VALIDATE(m_createAS && m_destroyAS && m_getBuildSizes && m_cmdBuildAS && m_getASAddress
                    && m_cmdCopyAS && m_cmdWriteProperties,
                "SceneAccelerationStructure: VK_KHR_acceleration_structure entry points are missing "
                "although rayQuery is enabled");

    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{};
    asProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &asProps;
    vkGetPhysicalDeviceProperties2(device.physicalDevice(), &props2);
    m_scratchAlignment = asProps.minAccelerationStructureScratchOffsetAlignment;

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = device.submitQueueFamily();
    VK_CHECK(vkCreateCommandPool(m_vk, &poolInfo, nullptr, &m_commandPool),
             "Failed to create SceneAccelerationStructure command pool");

    // The record table always has one element, so the shader's binding is never empty.
    const mesh_shadow::MeshShadowGeometryGpu empty{};
    m_records = std::make_unique<Buffer>(device, sizeof(mesh_shadow::MeshShadowGeometryGpu));
    m_recordCapacity = sizeof(mesh_shadow::MeshShadowGeometryGpu);
    m_records->upload(&empty, sizeof(empty));
}

SceneAccelerationStructure::~SceneAccelerationStructure()
{
    release();
    if (m_commandPool != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(m_vk, m_commandPool, nullptr);
    }
}

void SceneAccelerationStructure::destroyAccelerationStructure(VkAccelerationStructureKHR & handle)
{
    if (handle != VK_NULL_HANDLE)
    {
        m_destroyAS(m_vk, handle, nullptr);
        handle = VK_NULL_HANDLE;
    }
}

void SceneAccelerationStructure::destroyBlas(MeshBlas & blas)
{
    destroyAccelerationStructure(blas.opaque);
    destroyAccelerationStructure(blas.nonOpaque);
    blas.opaqueStorage.reset();
    blas.nonOpaqueStorage.reset();
    blas.opaqueAddress = 0;
    blas.nonOpaqueAddress = 0;
}

void SceneAccelerationStructure::release()
{
    for (MeshBlas & blas : m_blas)
    {
        destroyBlas(blas);
    }
    m_blas.clear();
    m_blasCount = 0;
    destroyAccelerationStructure(m_tlas);
    m_tlasStorage.reset();
    m_tlasCapacity = 0;
    m_instanceCount = 0;
    m_recordCount = 0;
    m_geometryValid = false;
    m_tlasValid = false;
    m_gaussianPresent = 0;
    m_gaussianBuildGeneration = 0;
    m_gaussianAddress = 0;
    ++m_tlasGeneration;
}

void SceneAccelerationStructure::ensureScratch(VkDeviceSize bytes)
{
    const VkDeviceSize needed = bytes + m_scratchAlignment;
    if (!m_scratch || m_scratchCapacity < needed)
    {
        // Every submission is waited on, so the old scratch is never in use here.
        m_scratch.reset();
        m_scratch = std::make_unique<Buffer>(m_device, needed,
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                                 | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        m_scratchCapacity = needed;
    }
}

VkDeviceAddress SceneAccelerationStructure::scratchAddress() const
{
    return alignUp(bufferAddress(m_vk, m_scratch->handle()), m_scratchAlignment);
}

void SceneAccelerationStructure::buildGeometry(MeshSet & meshSet,
                                               std::span<const MeshMaterialHost> materials)
{
    const auto started = std::chrono::steady_clock::now();
    for (MeshBlas & blas : m_blas)
    {
        destroyBlas(blas);
    }
    m_blas.clear();
    m_blas.resize(meshSet.meshCount());
    m_blasCount = 0;

    const VkDeviceAddress vertexAddress = meshSet.vertexAddress();
    const VkDeviceAddress indexAddress = meshSet.indexAddress();
    const uint32_t vertexCount = meshSet.vertexCount();

    // One opaque and one non-opaque spec per mesh that has triangles of that kind. The
    // non-opaque spec lists its primitives in mesh order: the TLAS records follow the same order.
    std::vector<BlasSpec> specs;
    for (uint32_t mesh = 0; mesh < meshSet.meshCount(); ++mesh)
    {
        BlasSpec opaque;
        BlasSpec nonOpaque;
        opaque.mesh = nonOpaque.mesh = mesh;
        opaque.opaque = true;
        for (const MeshPrimitive & primitive : meshSet.meshPrimitives(mesh))
        {
            if (primitive.indexCount < 3)
            {
                continue;
            }
            const uint32_t triangles = primitive.indexCount / 3;
            if (alphaModeOf(materials, primitive.material) == static_cast<uint32_t>(AlphaMode::Opaque))
            {
                opaque.geometries.push_back(
                    triangleGeometry(vertexAddress, indexAddress, vertexCount, primitive, true));
                opaque.primitiveCounts.push_back(triangles);
                opaque.ranges.push_back({triangles, 0, 0, 0});
            }
            else
            {
                nonOpaque.geometries.push_back(
                    triangleGeometry(vertexAddress, indexAddress, vertexCount, primitive, false));
                nonOpaque.primitiveCounts.push_back(triangles);
                nonOpaque.ranges.push_back({triangles, 0, 0, 0});
            }
        }
        if (!opaque.geometries.empty())
        {
            specs.push_back(std::move(opaque));
        }
        if (!nonOpaque.geometries.empty())
        {
            specs.push_back(std::move(nonOpaque));
        }
    }

    if (specs.empty())
    {
        m_lastBlasBuildMs = 0.0;
        return;
    }

    // Storage for each BLAS at its uncompacted size, and the largest build scratch.
    struct Built
    {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        std::unique_ptr<Buffer> storage;
        VkDeviceSize size = 0;
    };
    std::vector<Built> built(specs.size());
    VkDeviceSize maxScratch = 0;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        const BlasSpec & spec = specs[i];
        const VkAccelerationStructureBuildGeometryInfoKHR info =
            buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                          | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
                      spec.geometries.data(), static_cast<uint32_t>(spec.geometries.size()));
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        m_getBuildSizes(m_vk, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                        spec.primitiveCounts.data(), &sizes);
        maxScratch = std::max(maxScratch, sizes.buildScratchSize);

        built[i].size = sizes.accelerationStructureSize;
        built[i].storage = std::make_unique<Buffer>(
            m_device, sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkAccelerationStructureCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        createInfo.buffer = built[i].storage->handle();
        createInfo.size = sizes.accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        VK_CHECK(m_createAS(m_vk, &createInfo, nullptr, &built[i].handle),
                 "Failed to create triangle BLAS");
    }
    ensureScratch(maxScratch);

    // Submission 1: every build in one command buffer, separated by scratch barriers, then the
    // compacted-size queries.
    VkQueryPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    poolInfo.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    poolInfo.queryCount = static_cast<uint32_t>(specs.size());
    VkQueryPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(m_vk, &poolInfo, nullptr, &pool), "Failed to create BLAS query pool");

    const VkDeviceAddress scratch = scratchAddress();
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos(specs.size());
    for (size_t i = 0; i < specs.size(); ++i)
    {
        infos[i] = buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                             VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                                 | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
                             specs[i].geometries.data(),
                             static_cast<uint32_t>(specs[i].geometries.size()));
        infos[i].dstAccelerationStructure = built[i].handle;
        infos[i].scratchData.deviceAddress = scratch;
    }
    const auto submit = [&](const char * what, const std::function<void(VkCommandBuffer)> & record)
    {
        VK_CHECK(vkResetCommandPool(m_vk, m_commandPool, 0), "Failed to reset SceneAccelerationStructure pool");
        CommandBuffer cmd(m_vk, m_commandPool);
        cmd.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        VkCommandBuffer handle = cmd.getHandle();
        Device::recordGlobalBarrier(handle); // see Device: queue contract
        record(handle);
        Device::recordGlobalBarrier(handle);
        cmd.end();

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFence(m_vk, &fenceInfo, nullptr, &fence), "Failed to create fence");
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &handle;
        VK_CHECK(vkQueueSubmit(m_device.submitQueue(), 1, &submitInfo, fence),
                 std::string("Failed to submit ") + what);
        VK_CHECK(vkWaitForFences(m_vk, 1, &fence, VK_TRUE, UINT64_MAX),
                 std::string("Failed to wait for ") + what);
        vkDestroyFence(m_vk, fence, nullptr);
    };

    submit("triangle BLAS build",
           [&](VkCommandBuffer cmd)
           {
               vkCmdResetQueryPool(cmd, pool, 0, static_cast<uint32_t>(specs.size()));
               for (size_t i = 0; i < specs.size(); ++i)
               {
                   infos[i].dstAccelerationStructure = built[i].handle;
                   const VkAccelerationStructureBuildRangeInfoKHR * ranges = specs[i].ranges.data();
                   m_cmdBuildAS(cmd, 1, &infos[i], &ranges);
                   // The next build reuses the scratch; the query reads the finished structure.
                   VkMemoryBarrier barrier{};
                   barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                   barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                   barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                                           | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1,
                                        &barrier, 0, nullptr, 0, nullptr);
               }
               for (size_t i = 0; i < specs.size(); ++i)
               {
                   m_cmdWriteProperties(cmd, 1, &built[i].handle,
                                        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, pool,
                                        static_cast<uint32_t>(i));
               }
           });

    std::vector<uint64_t> compactedSize(specs.size(), 0);
    VK_CHECK(vkGetQueryPoolResults(m_vk, pool, 0, static_cast<uint32_t>(specs.size()),
                                   specs.size() * sizeof(uint64_t), compactedSize.data(),
                                   sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "Failed to read BLAS compacted sizes");
    vkDestroyQueryPool(m_vk, pool, nullptr);

    // Submission 2: copy each BLAS into a compacted one of its measured size.
    std::vector<Built> compact(specs.size());
    for (size_t i = 0; i < specs.size(); ++i)
    {
        const VkDeviceSize size = std::max<VkDeviceSize>(compactedSize[i], 1);
        compact[i].size = size;
        compact[i].storage = std::make_unique<Buffer>(
            m_device, size,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkAccelerationStructureCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        createInfo.buffer = compact[i].storage->handle();
        createInfo.size = size;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        VK_CHECK(m_createAS(m_vk, &createInfo, nullptr, &compact[i].handle),
                 "Failed to create compacted triangle BLAS");
    }
    submit("triangle BLAS compaction",
           [&](VkCommandBuffer cmd)
           {
               for (size_t i = 0; i < specs.size(); ++i)
               {
                   VkCopyAccelerationStructureInfoKHR copy{};
                   copy.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                   copy.src = built[i].handle;
                   copy.dst = compact[i].handle;
                   copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                   m_cmdCopyAS(cmd, &copy);
               }
           });

    // Publish the compacted structures and free the uncompacted ones (the GPU is idle here).
    for (size_t i = 0; i < specs.size(); ++i)
    {
        destroyAccelerationStructure(built[i].handle);
        built[i].storage.reset();
        MeshBlas & blas = m_blas[specs[i].mesh];
        VkAccelerationStructureKHR & slot = specs[i].opaque ? blas.opaque : blas.nonOpaque;
        std::unique_ptr<Buffer> & storage = specs[i].opaque ? blas.opaqueStorage : blas.nonOpaqueStorage;
        VkDeviceAddress & address = specs[i].opaque ? blas.opaqueAddress : blas.nonOpaqueAddress;
        slot = compact[i].handle;
        compact[i].handle = VK_NULL_HANDLE;
        storage = std::move(compact[i].storage);
        VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
        addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addressInfo.accelerationStructure = slot;
        address = m_getASAddress(m_vk, &addressInfo);
        ++m_blasCount;
    }
    ++m_blasBuilds;
    const auto finished = std::chrono::steady_clock::now();
    m_lastBlasBuildMs =
        std::chrono::duration<double, std::milli>(finished - started).count();
}

void SceneAccelerationStructure::buildTlas(MeshSet & meshSet, std::span<const MeshMaterialHost> materials,
                                           const GaussianAccelerationStructure * gaussian)
{
    const auto started = std::chrono::steady_clock::now();
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    std::vector<mesh_shadow::MeshShadowGeometryGpu> records;
    instances.reserve(1 + 2 * static_cast<size_t>(meshSet.visibleCount()));

    const bool gaussianPresent = gaussian != nullptr && gaussian->built();
    if (gaussianPresent)
    {
        // Instance 0: the Gaussian BLAS, identity transform (mask 0x01, custom index 0).
        VkAccelerationStructureInstanceKHR instance{};
        instance.transform.matrix[0][0] = 1.0f;
        instance.transform.matrix[1][1] = 1.0f;
        instance.transform.matrix[2][2] = 1.0f;
        instance.instanceCustomIndex = 0;
        instance.mask = 0x01;
        instance.instanceShaderBindingTableRecordOffset = 0;
        instance.flags = 0;
        instance.accelerationStructureReference = gaussian->blasAddress();
        instances.push_back(instance);
    }

    for (uint32_t i = 0; i < meshSet.instanceCount(); ++i)
    {
        if (!meshSet.instanceVisible(i))
        {
            continue;
        }
        const uint32_t mesh = meshSet.instanceMesh(i);
        const MeshBlas & blas = m_blas[mesh];
        const glm::mat4 & objectToWorld = meshSet.instanceObjectToWorld(i);
        // VkTransformMatrixKHR is row-major 3x4: row r holds the r-th row of the affine matrix.
        VkTransformMatrixKHR transform{};
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                transform.matrix[r][c] = objectToWorld[c][r];
            }
        }
        // Shadows come from both faces, so the facing cull is off for every triangle instance.
        const auto cullOff = static_cast<uint32_t>(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR);

        if (blas.opaque != VK_NULL_HANDLE)
        {
            VkAccelerationStructureInstanceKHR instance{};
            instance.transform = transform;
            instance.instanceCustomIndex = 0;
            instance.mask = 0x02;
            instance.instanceShaderBindingTableRecordOffset = 0;
            instance.flags = static_cast<uint8_t>(cullOff);
            instance.accelerationStructureReference = blas.opaqueAddress;
            instances.push_back(instance);
        }
        if (blas.nonOpaque != VK_NULL_HANDLE)
        {
            // The records of this instance, in the geometry order of the non-opaque BLAS. The custom
            // index is the first of them; CandidateGeometryIndex() adds the position in the BLAS.
            const size_t first = records.size();
            VK_VALIDATE(first <= kMaxCustomIndex, "SceneAccelerationStructure: more than 2^24 "
                                                  "non-opaque triangle geometries in the scene");
            for (const MeshPrimitive & primitive : meshSet.meshPrimitives(mesh))
            {
                if (primitive.indexCount < 3
                    || alphaModeOf(materials, primitive.material)
                           == static_cast<uint32_t>(AlphaMode::Opaque))
                {
                    continue;
                }
                mesh_shadow::MeshShadowGeometryGpu record{};
                record.instance = i;
                record.firstIndex = primitive.firstIndex;
                record.baseVertex = primitive.baseVertex;
                record.materialId = primitive.material;
                records.push_back(record);
            }
            VkAccelerationStructureInstanceKHR instance{};
            instance.transform = transform;
            instance.instanceCustomIndex = static_cast<uint32_t>(first);
            instance.mask = 0x04;
            instance.instanceShaderBindingTableRecordOffset = 0;
            instance.flags = static_cast<uint8_t>(cullOff);
            instance.accelerationStructureReference = blas.nonOpaqueAddress;
            instances.push_back(instance);
        }
    }

    // Records: at least one element, so the binding is never empty. The placeholder is never
    // read, because no candidate can name a record when there is none.
    const auto realRecords = static_cast<uint32_t>(records.size());
    if (records.empty())
    {
        records.push_back(mesh_shadow::MeshShadowGeometryGpu{});
    }
    const VkDeviceSize recordBytes = records.size() * sizeof(mesh_shadow::MeshShadowGeometryGpu);
    if (!m_records || m_recordCapacity < recordBytes)
    {
        const VkDeviceSize capacity = std::max<VkDeviceSize>(recordBytes + recordBytes / 4, 64);
        m_records.reset();
        m_records = std::make_unique<Buffer>(m_device, capacity);
        m_recordCapacity = capacity;
    }
    m_records->upload(records.data(), recordBytes);
    m_recordCount = realRecords;

    m_instanceCount = static_cast<uint32_t>(instances.size());
    m_gaussianPresent = gaussianPresent ? 1u : 0u;
    m_gaussianBuildGeneration = gaussianPresent ? gaussian->buildGeneration() : 0;
    m_gaussianAddress = gaussianPresent ? gaussian->blasAddress() : 0;

    if (instances.empty())
    {
        // Nothing to trace: no TLAS (the dispatch is skipped and the visibility stays one).
        if (m_tlas != VK_NULL_HANDLE)
        {
            destroyAccelerationStructure(m_tlas);
            ++m_tlasGeneration;
        }
        m_tlasStorage.reset();
        m_tlasCapacity = 0;
        const auto finished = std::chrono::steady_clock::now();
        m_lastTlasBuildMs = std::chrono::duration<double, std::milli>(finished - started).count();
        return;
    }

    // Instances: uploaded, then built. Grow-only with headroom.
    const VkDeviceSize instanceBytes = instances.size() * sizeof(VkAccelerationStructureInstanceKHR);
    if (!m_instances || m_instanceCapacity < instanceBytes)
    {
        const VkDeviceSize capacity = std::max<VkDeviceSize>(instanceBytes + instanceBytes / 4, 256);
        m_instances.reset();
        m_instances = std::make_unique<Buffer>(
            m_device, capacity,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        m_instanceCapacity = capacity;
    }
    m_instances->upload(instances.data(), instanceBytes);

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress = bufferAddress(m_vk, m_instances->handle());
    const VkAccelerationStructureBuildGeometryInfoKHR info =
        buildInfo(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                  VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, &geometry, 1);
    const auto count = static_cast<uint32_t>(instances.size());
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    m_getBuildSizes(m_vk, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);

    if (m_tlas == VK_NULL_HANDLE || sizes.accelerationStructureSize > m_tlasCapacity)
    {
        destroyAccelerationStructure(m_tlas);
        m_tlasStorage.reset();
        m_tlasStorage = std::make_unique<Buffer>(
            m_device, sizes.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        VkAccelerationStructureCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        createInfo.buffer = m_tlasStorage->handle();
        createInfo.size = sizes.accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        VK_CHECK(m_createAS(m_vk, &createInfo, nullptr, &m_tlas), "Failed to create scene TLAS");
        m_tlasCapacity = sizes.accelerationStructureSize;
        ++m_tlasGeneration;
    }
    ensureScratch(sizes.buildScratchSize);

    VkAccelerationStructureBuildGeometryInfoKHR build = info;
    build.dstAccelerationStructure = m_tlas;
    build.scratchData.deviceAddress = scratchAddress();
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR * ranges = &range;

    VK_CHECK(vkResetCommandPool(m_vk, m_commandPool, 0), "Failed to reset SceneAccelerationStructure pool");
    CommandBuffer cmd(m_vk, m_commandPool);
    cmd.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    VkCommandBuffer handle = cmd.getHandle();
    Device::recordGlobalBarrier(handle); // see Device: queue contract
    m_cmdBuildAS(handle, 1, &build, &ranges);
    Device::recordGlobalBarrier(handle);
    cmd.end();

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(m_vk, &fenceInfo, nullptr, &fence), "Failed to create fence");
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &handle;
    VK_CHECK(vkQueueSubmit(m_device.submitQueue(), 1, &submitInfo, fence),
             "Failed to submit the scene TLAS build");
    VK_CHECK(vkWaitForFences(m_vk, 1, &fence, VK_TRUE, UINT64_MAX), "Failed to wait for the scene TLAS build");
    vkDestroyFence(m_vk, fence, nullptr);

    ++m_tlasBuilds;
    const auto finished = std::chrono::steady_clock::now();
    m_lastTlasBuildMs = std::chrono::duration<double, std::milli>(finished - started).count();
}

void SceneAccelerationStructure::update(MeshSet & meshSet, std::span<const MeshMaterialHost> materials,
                                        const GaussianAccelerationStructure * gaussian)
{
    const uint64_t geometry = meshSet.geometryGeneration();
    if (!m_geometryValid || geometry != m_geometryGeneration)
    {
        buildGeometry(meshSet, materials);
        m_geometryGeneration = geometry;
        m_geometryValid = true;
        m_tlasValid = false; // the TLAS points at the BLASes just replaced
    }

    const bool gaussianPresent = gaussian != nullptr && gaussian->built();
    const uint64_t gaussianGeneration = gaussianPresent ? gaussian->buildGeneration() : 0;
    const VkDeviceAddress gaussianAddress = gaussianPresent ? gaussian->blasAddress() : 0;
    const bool stale = !m_tlasValid || meshSet.meshGeneration() != m_meshGeneration
                       || meshSet.visibilityGeneration() != m_visibilityGeneration
                       || (m_gaussianPresent != 0) != gaussianPresent
                       || gaussianGeneration != m_gaussianBuildGeneration
                       || gaussianAddress != m_gaussianAddress;
    if (stale)
    {
        buildTlas(meshSet, materials, gaussian);
        m_meshGeneration = meshSet.meshGeneration();
        m_visibilityGeneration = meshSet.visibilityGeneration();
        m_tlasValid = true;
    }
}

} // namespace sabercat
