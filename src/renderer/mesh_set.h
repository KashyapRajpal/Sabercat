// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "mesh_gpu_layout.h"
#include "sabercat/buffer_view.h"
#include "sabercat/mesh.h"
#include "sabercat/scene_bounds.h"
#include "texture.h"

namespace sabercat
{

class Buffer;
class Device;
class SamplerCache;
class Texture;

// The instance range one addScene() call appended.
struct MeshSceneRange
{
    uint32_t firstInstance = 0;
    uint32_t instanceCount = 0;
};

// The merged triangle scene of one Renderer: host arrays plus the GPU mirror the
// triangle passes read. Scenes are appended with addScene(), which rebases every
// index into the merged arrays, so one draw list can cover all of them.
//
// Host state is authoritative. Edits (transforms, visibility, appends) only mark
// ranges dirty; sync() uploads them, through a staging copy that waits for the
// transfer, so the data is visible to the next submission on the device's submit
// queue. Buffers only grow: a reallocation keeps 25% headroom and re-uploads
// everything, and clear() keeps the capacity.
//
// Not thread-safe: one thread drives a MeshSet, as one thread drives its Renderer.
class MeshSet
{
  public:
    explicit MeshSet(Device & device);
    ~MeshSet();

    MeshSet(const MeshSet &) = delete;
    MeshSet & operator=(const MeshSet &) = delete;

    // Validates the whole scene before changing anything, so a rejected scene
    // leaves the set as it was. Throws std::invalid_argument naming the problem.
    // Base texture images are created on the device here (synchronous upload).
    MeshSceneRange addScene(const MeshScene & scene);

    // Removes every scene. The GPU buffers keep their capacity for the next add.
    void clear();

    uint32_t instanceCount() const
    {
        return static_cast<uint32_t>(m_instances.size());
    }
    uint32_t vertexCount() const
    {
        return static_cast<uint32_t>(m_vertices.size());
    }
    uint32_t indexCount() const
    {
        return static_cast<uint32_t>(m_indices.size());
    }
    uint32_t primitiveCount() const
    {
        return static_cast<uint32_t>(m_primitives.size());
    }
    uint32_t materialCount() const
    {
        return static_cast<uint32_t>(m_materials.size());
    }

    // Throws std::out_of_range for an instance that does not exist, and
    // std::invalid_argument for a non-finite transform. The cofactor and the
    // winding flag are recomputed on the host in double.
    void setInstanceTransform(uint32_t instance, const glm::mat4 & objectToWorld);
    void setInstanceVisible(uint32_t instance, bool visible);
    bool instanceVisible(uint32_t instance) const;

    // Both bump on every call that edits the instances (also when nothing changed:
    // a cache keyed on them can only over-invalidate). visibilityGeneration moves
    // only for visibility edits and clear().
    uint64_t meshGeneration() const
    {
        return m_meshGeneration;
    }
    uint64_t visibilityGeneration() const
    {
        return m_visibilityGeneration;
    }
    // Moves on addScene() and clear() only: the triangle geometry (vertices, indices,
    // primitives, textures) changed, so acceleration structures over it are stale. Transform
    // and visibility edits do not move it.
    uint64_t geometryGeneration() const
    {
        return m_geometryGeneration;
    }

    // Read-only records for the acceleration structures and the shadow passes. Mesh and
    // instance indices are the MeshSet's own (MeshInstance::mesh is a Mesh index).
    uint32_t meshCount() const
    {
        return static_cast<uint32_t>(m_meshes.size());
    }
    std::span<const MeshPrimitive> meshPrimitives(uint32_t mesh) const;
    uint32_t instanceMesh(uint32_t instance) const;
    const glm::mat4 & instanceObjectToWorld(uint32_t instance) const;
    // Device addresses of the mirrored vertex and index arrays (0 before the first sync that
    // had data). They need the ray-query usage flags, so they are valid only with ray query.
    VkDeviceAddress vertexAddress() const;
    VkDeviceAddress indexAddress() const;
    // The base color textures in merged order (the slot of MeshMaterialGpu::flagsAndSlot).
    uint32_t textureCount() const
    {
        return static_cast<uint32_t>(m_textures.size());
    }
    VkImageView textureView(uint32_t slot) const;
    VkSampler textureSampler(uint32_t slot);

    bool anyVisible() const
    {
        return m_visibleCount > 0;
    }
    uint32_t visibleCount() const
    {
        return m_visibleCount;
    }

    // Union over every visible instance of its mesh's local box, transformed corner
    // by corner in double and rounded outward to float. Exact for translation and
    // positive axis-aligned scale; a superset for rotations. Invalid when no instance
    // is visible. The focus fields are the box center and the radius of its bounding
    // sphere.
    SceneBounds bounds() const;

    // Uploads what changed since the last sync. Cheap when clean.
    void sync();

    // Views over the mirrored arrays, sized to the host contents as of the last
    // sync(). Invalid (default) before the first sync that had data.
    BufferView vertexView() const;   // MeshVertexGpu, stride 32
    BufferView indexView() const;    // uint32 indices, stride 4
    BufferView instanceView() const; // MeshInstanceGpu, stride 112
    BufferView materialView() const; // MeshMaterialGpu, stride 64

    // The primitives of one instance's mesh, with global indices and offsets.
    std::span<const MeshPrimitive> instancePrimitives(uint32_t instance) const;

    // The base color view of a material: its texture, or a 1x1 white texture when
    // it has none. Throws std::out_of_range for an unknown material.
    VkImageView materialTextureView(uint32_t material) const;
    // The sampler state of a material's texture (default SamplerKey when none).
    SamplerKey materialSamplerKey(uint32_t material) const;
    // The VkSampler for a key, created on first use and owned by this set.
    VkSampler sampler(const SamplerKey & key);

  private:
    // A device-local array mirrored from a host vector. Host bytes in
    // [dirtyBegin, dirtyEnd) are not yet on the device.
    struct MirroredArray
    {
        std::unique_ptr<Buffer> buffer;
        VkDeviceSize dirtyBegin = 0;
        VkDeviceSize dirtyEnd = 0;

        void markDirty(VkDeviceSize begin, VkDeviceSize end);
        void clearDirty();
    };

    void syncArray(MirroredArray & gpu, const void * host, VkDeviceSize hostBytes,
                   VkBufferUsageFlags usage);
    BufferView viewOf(const MirroredArray & gpu, VkDeviceSize hostBytes, uint32_t stride) const;
    // The mesh-local box of one mesh: the vertices its primitives reference. An empty
    // box (no referenced vertex) has lo = +inf and hi = -inf, so lo.x > hi.x.
    struct MeshLocalBox
    {
        glm::dvec3 lo{std::numeric_limits<double>::infinity()};
        glm::dvec3 hi{-std::numeric_limits<double>::infinity()};
    };

    void markInstanceDirty(uint32_t instance);
    void checkInstance(uint32_t instance, const char * what) const;
    void checkMaterial(uint32_t material, const char * what) const;

    Device & m_device;
    // SHADER_DEVICE_ADDRESS and ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY, set
    // only when ray query is enabled (setting them without it is a validation error).
    VkBufferUsageFlags m_rayQueryUsage = 0;

    // Host arrays. Indices are local to their primitive's baseVertex, so they are
    // copied without change. Everything else is rebased by addScene().
    std::vector<MeshVertex> m_vertices;
    std::vector<uint32_t> m_indices;
    std::vector<Mesh> m_meshes;
    std::vector<MeshPrimitive> m_primitives;
    std::vector<mesh_gpu::MeshInstanceGpu> m_instances;
    std::vector<mesh_gpu::MeshMaterialGpu> m_materials;

    // One texture per MeshTexture, in merged order, with its sampler key.
    std::vector<std::unique_ptr<Texture>> m_textures;
    std::vector<SamplerKey> m_textureSamplers;
    std::unique_ptr<Texture> m_defaultTexture; // 1x1 white
    std::unique_ptr<SamplerCache> m_samplers;

    MirroredArray m_vertexGpu;
    MirroredArray m_indexGpu;
    MirroredArray m_instanceGpu;
    MirroredArray m_materialGpu;

    uint64_t m_meshGeneration = 0;
    uint64_t m_visibilityGeneration = 0;
    uint64_t m_geometryGeneration = 0;
    uint32_t m_visibleCount = 0;

    // Bounds are recomputed when meshGeneration has moved since they were built.
    mutable SceneBounds m_bounds;
    mutable uint64_t m_boundsGeneration = UINT64_MAX;
    // One box per mesh, rebuilt when geometryGeneration has moved since they were built.
    mutable std::vector<MeshLocalBox> m_meshBoxes;
    mutable uint64_t m_meshBoxesGeneration = UINT64_MAX;
};

} // namespace sabercat
