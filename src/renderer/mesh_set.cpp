// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "mesh_set.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include <glm/gtc/packing.hpp>

#include "sabercat/device.h"
#include "sabercat/buffer.h"
#include "sabercat/vk_check.h"

namespace sabercat
{

namespace
{

// Buffers are never smaller than this, so an empty-to-small growth does not
// churn allocations.
constexpr VkDeviceSize kMinBufferBytes = 256;

constexpr VkBufferUsageFlags kArrayUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                           | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                           | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
// The ray-traced shadow kernels read the indices through a storage-buffer binding, so
// the index buffer carries the storage usage too (the spec requires it for that descriptor).
constexpr VkBufferUsageFlags kIndexUsage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                                           | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                           | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                           | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

constexpr uint64_t kMaxU32Total = std::numeric_limits<uint32_t>::max();

// Copies `bytes` from host memory to `dst` at `dstOffset`. The staging buffer lives
// for this one call, and immediateSubmit waits for the copy, so the data is visible
// to the next submission on the submit queue.
class StagingCopy
{
  public:
    StagingCopy(Device & device, const void * src, VkDeviceSize bytes)
        : m_allocator(device.allocator())
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                          | VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo mapped{};
        VK_CHECK(vmaCreateBuffer(m_allocator, &info, &allocInfo, &m_buffer, &m_allocation, &mapped),
                 "MeshSet: failed to create the upload staging buffer");
        std::memcpy(mapped.pMappedData, src, static_cast<size_t>(bytes));
        // Not every host-visible type is coherent; the flush orders the write before the copy.
        vmaFlushAllocation(m_allocator, m_allocation, 0, bytes);
    }
    ~StagingCopy()
    {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
    }
    StagingCopy(const StagingCopy &) = delete;
    StagingCopy & operator=(const StagingCopy &) = delete;

    VkBuffer handle() const
    {
        return m_buffer;
    }

  private:
    VmaAllocator m_allocator;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
};

void uploadBytes(Device & device, VkBuffer dst, VkDeviceSize dstOffset, const void * src,
                 VkDeviceSize bytes)
{
    StagingCopy staging(device, src, bytes);
    device.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            VkBufferCopy region{};
            region.dstOffset = dstOffset;
            region.size = bytes;
            vkCmdCopyBuffer(cmd, staging.handle(), dst, 1, &region);
        });
}

// Float bounds that contain the double they came from: rounding to nearest could
// shrink the box by half an ulp, so round outward instead.
float roundDown(double value)
{
    float result = static_cast<float>(value);
    if (static_cast<double>(result) > value)
    {
        result = std::nextafter(result, -std::numeric_limits<float>::infinity());
    }
    return result;
}

float roundUp(double value)
{
    float result = static_cast<float>(value);
    if (static_cast<double>(result) < value)
    {
        result = std::nextafter(result, std::numeric_limits<float>::infinity());
    }
    return result;
}

VkSamplerAddressMode wrapMode(uint32_t mode)
{
    switch (mode)
    {
    case 1:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case 2:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    default:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

// The key for a glTF-style sampler. mipmap 0 maps to NEAREST mip selection; the
// key has no LOD clamp, so the level is still chosen by the derivatives (documented
// in the report). Anisotropy is requested and the cache drops it when the device
// did not enable samplerAnisotropy.
SamplerKey samplerKeyOf(const MeshSampler & sampler)
{
    SamplerKey key;
    key.wrapS = wrapMode(sampler.wrapS);
    key.wrapT = wrapMode(sampler.wrapT);
    key.magFilter = sampler.magFilter != 0 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    key.minFilter = sampler.minFilter != 0 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    key.mipmapMode =
        sampler.mipmap != 0 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    key.anisotropic = 1;
    return key;
}

// Throws std::invalid_argument naming the first problem in `scene`. Every index a
// draw can read is checked here, so the GPU never sees an out-of-range reference.
void validateScene(const MeshScene & scene)
{
    const uint64_t vertexTotal = scene.vertices.size();
    for (size_t i = 0; i < scene.textures.size(); ++i)
    {
        const MeshTexture & texture = scene.textures[i];
        const std::string where = "MeshSet::addScene: texture " + std::to_string(i);
        if (texture.width == 0 || texture.height == 0)
        {
            throw std::invalid_argument(where + " has zero size");
        }
        if (texture.rgba8.size() != static_cast<uint64_t>(texture.width) * texture.height * 4)
        {
            throw std::invalid_argument(where + " does not hold width * height * 4 bytes");
        }
        if (texture.sampler != 0xFFFFFFFFu && texture.sampler >= scene.samplers.size())
        {
            throw std::invalid_argument(where + " names a sampler that does not exist");
        }
    }
    for (size_t i = 0; i < scene.samplers.size(); ++i)
    {
        const MeshSampler & sampler = scene.samplers[i];
        if (sampler.wrapS > 2 || sampler.wrapT > 2 || sampler.magFilter > 1
            || sampler.minFilter > 1 || sampler.mipmap > 1)
        {
            throw std::invalid_argument("MeshSet::addScene: sampler " + std::to_string(i)
                                        + " has an unknown wrap, filter or mipmap value");
        }
    }
    for (size_t i = 0; i < scene.materials.size(); ++i)
    {
        const Material & material = scene.materials[i];
        const std::string where = "MeshSet::addScene: material " + std::to_string(i);
        if (static_cast<uint32_t>(material.alphaMode) > static_cast<uint32_t>(AlphaMode::Blend))
        {
            throw std::invalid_argument(where + " has an unknown alpha mode");
        }
        if (material.baseColorTexture.texture < -1
            || material.baseColorTexture.texture >= static_cast<int32_t>(scene.textures.size()))
        {
            throw std::invalid_argument(where + " names a texture that does not exist");
        }
    }
    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const Mesh & mesh = scene.meshes[i];
        if (static_cast<uint64_t>(mesh.firstPrimitive) + mesh.primitiveCount
            > scene.primitives.size())
        {
            throw std::invalid_argument("MeshSet::addScene: mesh " + std::to_string(i)
                                        + " names primitives that do not exist");
        }
    }
    for (size_t i = 0; i < scene.primitives.size(); ++i)
    {
        const MeshPrimitive & primitive = scene.primitives[i];
        const std::string where = "MeshSet::addScene: primitive " + std::to_string(i);
        if (primitive.indexCount % 3 != 0)
        {
            throw std::invalid_argument(where + " is not a triangle list");
        }
        if (static_cast<uint64_t>(primitive.firstIndex) + primitive.indexCount
            > scene.indices.size())
        {
            throw std::invalid_argument(where + " reads past the index array");
        }
        if (primitive.material >= scene.materials.size())
        {
            throw std::invalid_argument(where + " names a material that does not exist");
        }
        for (uint32_t k = primitive.firstIndex; k < primitive.firstIndex + primitive.indexCount;
             ++k)
        {
            if (static_cast<uint64_t>(primitive.baseVertex) + scene.indices[k] >= vertexTotal)
            {
                throw std::invalid_argument(where + " references a vertex that does not exist");
            }
        }
    }
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        const MeshInstance & instance = scene.instances[i];
        if (instance.mesh >= scene.meshes.size())
        {
            throw std::invalid_argument("MeshSet::addScene: instance " + std::to_string(i)
                                        + " names a mesh that does not exist");
        }
        for (int c = 0; c < 4; ++c)
        {
            for (int r = 0; r < 4; ++r)
            {
                if (!std::isfinite(instance.objectToWorld[c][r]))
                {
                    throw std::invalid_argument("MeshSet::addScene: instance " + std::to_string(i)
                                                + " has a non-finite transform");
                }
            }
        }
    }
}

// The cofactor matrix of the upper 3x3 (cof = det * inverse-transpose), so a
// singular transform still has a well-defined normal matrix. Computed in double:
// the cofactors are sums of products of three floats, which float would round.
mesh_gpu::MeshInstanceGpu makeInstanceRecord(const glm::mat4 & objectToWorld, uint32_t mesh,
                                             bool visible)
{
    double m[3][3]; // m[row][column]; glm stores columns
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
        {
            m[r][c] = static_cast<double>(objectToWorld[c][r]);
        }
    }
    const double cof[3][3] = {
        {m[1][1] * m[2][2] - m[1][2] * m[2][1],
         -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
         m[1][0] * m[2][1] - m[1][1] * m[2][0]},
        {-(m[0][1] * m[2][2] - m[0][2] * m[2][1]),
         m[0][0] * m[2][2] - m[0][2] * m[2][0],
         -(m[0][0] * m[2][1] - m[0][1] * m[2][0])},
        {m[0][1] * m[1][2] - m[0][2] * m[1][1],
         -(m[0][0] * m[1][2] - m[0][2] * m[1][0]),
         m[0][0] * m[1][1] - m[0][1] * m[1][0]},
    };
    const double det = m[0][0] * cof[0][0] + m[0][1] * cof[0][1] + m[0][2] * cof[0][2];

    mesh_gpu::MeshInstanceGpu record{};
    record.objectToWorld = objectToWorld;
    record.cof00 = static_cast<float>(cof[0][0]);
    record.cof01 = static_cast<float>(cof[0][1]);
    record.cof02 = static_cast<float>(cof[0][2]);
    record.cof10 = static_cast<float>(cof[1][0]);
    record.cof11 = static_cast<float>(cof[1][1]);
    record.cof12 = static_cast<float>(cof[1][2]);
    record.cof20 = static_cast<float>(cof[2][0]);
    record.cof21 = static_cast<float>(cof[2][1]);
    record.cof22 = static_cast<float>(cof[2][2]);
    record.mesh = mesh;
    record.flags = (visible ? mesh_gpu::kMeshInstanceVisibleBit : 0u)
                   | (det < 0.0 ? mesh_gpu::kMeshInstanceFlipWindingBit : 0u);
    return record;
}

void requireFiniteTransform(const glm::mat4 & matrix, const char * what)
{
    for (int c = 0; c < 4; ++c)
    {
        for (int r = 0; r < 4; ++r)
        {
            if (!std::isfinite(matrix[c][r]))
            {
                throw std::invalid_argument(std::string(what) + ": the transform must be finite");
            }
        }
    }
}

// `textureBase` rebases the scene-local texture index into the merged list.
mesh_gpu::MeshMaterialGpu makeMaterialRecord(const Material & material, uint32_t textureBase)
{
    mesh_gpu::MeshMaterialGpu record{};
    record.baseColorFactor = material.baseColorFactor;
    record.emissiveR = material.emissiveFactor.r;
    record.emissiveG = material.emissiveFactor.g;
    record.emissiveB = material.emissiveFactor.b;
    record.alphaCutoff = material.alphaCutoff;
    record.metallicRoughnessHalf2 =
        glm::packHalf2x16(glm::vec2(material.metallicFactor, material.roughnessFactor));

    uint32_t flags =
        static_cast<uint32_t>(material.alphaMode) & mesh_gpu::kMeshMaterialAlphaModeMask;
    if (material.doubleSided != 0)
    {
        flags |= mesh_gpu::kMeshMaterialDoubleSided;
    }
    // TEXCOORD_1 is not sampled in 1.2: such a reference falls back to the factor.
    uint32_t slot = mesh_gpu::kMeshMaterialNoTextureSlot;
    if (material.baseColorTexture.texture >= 0 && material.baseColorTexture.texCoord == 0)
    {
        flags |= mesh_gpu::kMeshMaterialHasBaseTexture;
        slot = textureBase + static_cast<uint32_t>(material.baseColorTexture.texture);
    }
    record.flagsAndSlot = flags | (slot << mesh_gpu::kMeshMaterialTextureSlotShift);

    // KHR_texture_transform: scale, then rotation, then offset. With
    // R = [[c, -s], [s, c]] and S = diag(sx, sy), the affine map is
    // u' = c*sx*u - s*sy*v + ox and v' = s*sx*u + c*sy*v + oy.
    double sx = 1.0;
    double sy = 1.0;
    double ox = 0.0;
    double oy = 0.0;
    double c = 1.0;
    double s = 0.0;
    const TextureTransform & transform = material.baseColorTransform;
    if (transform.enabled != 0)
    {
        sx = transform.scale[0];
        sy = transform.scale[1];
        ox = transform.offset[0];
        oy = transform.offset[1];
        c = std::cos(static_cast<double>(transform.rotation));
        s = std::sin(static_cast<double>(transform.rotation));
    }
    record.uvA = static_cast<float>(c * sx);
    record.uvB = static_cast<float>(-s * sy);
    record.uvTx = static_cast<float>(ox);
    record.uvC = static_cast<float>(s * sx);
    record.uvD = static_cast<float>(c * sy);
    record.uvTy = static_cast<float>(oy);
    return record;
}

} // namespace

void MeshSet::MirroredArray::markDirty(VkDeviceSize begin, VkDeviceSize end)
{
    if (begin >= end)
    {
        return;
    }
    if (dirtyBegin >= dirtyEnd)
    {
        dirtyBegin = begin;
        dirtyEnd = end;
    }
    else
    {
        dirtyBegin = std::min(dirtyBegin, begin);
        dirtyEnd = std::max(dirtyEnd, end);
    }
}

void MeshSet::MirroredArray::clearDirty()
{
    dirtyBegin = 0;
    dirtyEnd = 0;
}

MeshSet::MeshSet(Device & device)
    : m_device(device),
      m_samplers(std::make_unique<SamplerCache>(device, device.enabledFeatures().samplerAnisotropy))
{
    if (device.features().rayQuery)
    {
        m_rayQueryUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                          | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    const std::array<uint8_t, 4> white{255, 255, 255, 255};
    m_defaultTexture = std::make_unique<Texture>(
        device, 1, 1, std::span<const uint8_t>(white.data(), white.size()), false);
}

MeshSet::~MeshSet() = default;

MeshSceneRange MeshSet::addScene(const MeshScene & scene)
{
    validateScene(scene);

    const uint64_t vertexBase = m_vertices.size();
    const uint64_t indexBase = m_indices.size();
    const uint64_t meshBase = m_meshes.size();
    const uint64_t primitiveBase = m_primitives.size();
    const uint64_t materialBase = m_materials.size();
    const uint64_t textureBase = m_textures.size();
    const uint64_t instanceBase = m_instances.size();

    // Every rebased offset must still fit the 32-bit fields it lands in.
    const std::array<uint64_t, 7> totals{
        vertexBase + scene.vertices.size(),
        indexBase + scene.indices.size(),
        meshBase + scene.meshes.size(),
        primitiveBase + scene.primitives.size(),
        materialBase + scene.materials.size(),
        instanceBase + scene.instances.size(),
        textureBase + scene.textures.size(),
    };
    for (const uint64_t total : totals)
    {
        if (total > kMaxU32Total)
        {
            throw std::invalid_argument(
                "MeshSet::addScene: the merged scene exceeds 32-bit indices");
        }
    }
    if (textureBase + scene.textures.size() > mesh_gpu::kMeshMaterialNoTextureSlot)
    {
        throw std::invalid_argument("MeshSet::addScene: more than 65535 textures");
    }

    // Textures are created before any host state changes, so a failed upload
    // leaves the set unchanged.
    std::vector<std::unique_ptr<Texture>> newTextures;
    std::vector<SamplerKey> newSamplerKeys;
    newTextures.reserve(scene.textures.size());
    newSamplerKeys.reserve(scene.textures.size());
    for (const MeshTexture & texture : scene.textures)
    {
        newTextures.push_back(std::make_unique<Texture>(
            m_device,
            texture.width,
            texture.height,
            std::span<const uint8_t>(texture.rgba8.data(), texture.rgba8.size())));
        newSamplerKeys.push_back(texture.sampler == 0xFFFFFFFFu
                                     ? samplerKeyOf(MeshSampler{})
                                     : samplerKeyOf(scene.samplers[texture.sampler]));
    }

    const auto vertexBase32 = static_cast<uint32_t>(vertexBase);
    const auto indexBase32 = static_cast<uint32_t>(indexBase);
    const auto meshBase32 = static_cast<uint32_t>(meshBase);
    const auto primitiveBase32 = static_cast<uint32_t>(primitiveBase);
    const auto materialBase32 = static_cast<uint32_t>(materialBase);
    const auto textureBase32 = static_cast<uint32_t>(textureBase);

    const VkDeviceSize oldVertexBytes = m_vertices.size() * sizeof(MeshVertex);
    const VkDeviceSize oldIndexBytes = m_indices.size() * sizeof(uint32_t);
    const VkDeviceSize oldMaterialBytes = m_materials.size() * sizeof(mesh_gpu::MeshMaterialGpu);
    const VkDeviceSize oldInstanceBytes = m_instances.size() * sizeof(mesh_gpu::MeshInstanceGpu);

    for (auto & texture : newTextures)
    {
        m_textures.push_back(std::move(texture));
    }
    m_textureSamplers.insert(m_textureSamplers.end(), newSamplerKeys.begin(), newSamplerKeys.end());

    m_vertices.insert(m_vertices.end(), scene.vertices.begin(), scene.vertices.end());
    m_indices.insert(m_indices.end(), scene.indices.begin(), scene.indices.end());

    for (const Mesh & mesh : scene.meshes)
    {
        Mesh rebased = mesh;
        rebased.firstPrimitive += primitiveBase32;
        m_meshes.push_back(rebased);
    }
    for (const MeshPrimitive & primitive : scene.primitives)
    {
        m_primitives.push_back(MeshPrimitive{primitive.firstIndex + indexBase32,
                                             primitive.indexCount,
                                             primitive.material + materialBase32,
                                             primitive.baseVertex + vertexBase32});
    }
    for (const Material & material : scene.materials)
    {
        m_materials.push_back(makeMaterialRecord(material, textureBase32));
    }

    uint32_t visibleAdded = 0;
    for (const MeshInstance & instance : scene.instances)
    {
        const bool visible = (instance.flags & kMeshInstanceVisible) != 0;
        m_instances.push_back(
            makeInstanceRecord(instance.objectToWorld, instance.mesh + meshBase32, visible));
        visibleAdded += visible ? 1u : 0u;
    }
    m_visibleCount += visibleAdded;

    ++m_meshGeneration;
    ++m_geometryGeneration;
    m_vertexGpu.markDirty(oldVertexBytes, m_vertices.size() * sizeof(MeshVertex));
    m_indexGpu.markDirty(oldIndexBytes, m_indices.size() * sizeof(uint32_t));
    m_materialGpu.markDirty(oldMaterialBytes,
                            m_materials.size() * sizeof(mesh_gpu::MeshMaterialGpu));
    m_instanceGpu.markDirty(oldInstanceBytes,
                            m_instances.size() * sizeof(mesh_gpu::MeshInstanceGpu));

    MeshSceneRange range;
    range.firstInstance = static_cast<uint32_t>(instanceBase);
    range.instanceCount = static_cast<uint32_t>(scene.instances.size());
    return range;
}

void MeshSet::clear()
{
    if (!m_textures.empty())
    {
        // A submitted frame may still sample these images. Waits on the submit
        // queue, where Sabercat's submitted work runs.
        vkQueueWaitIdle(m_device.submitQueue());
    }
    m_vertices.clear();
    m_indices.clear();
    m_meshes.clear();
    m_primitives.clear();
    m_instances.clear();
    m_materials.clear();
    m_textures.clear();
    m_textureSamplers.clear();
    m_visibleCount = 0;

    // Nothing is left to upload. The buffers keep their capacity.
    m_vertexGpu.clearDirty();
    m_indexGpu.clearDirty();
    m_materialGpu.clearDirty();
    m_instanceGpu.clearDirty();

    ++m_meshGeneration;
    ++m_visibilityGeneration;
    ++m_geometryGeneration;
}

void MeshSet::checkInstance(uint32_t instance, const char * what) const
{
    if (instance >= m_instances.size())
    {
        throw std::out_of_range(std::string("MeshSet::") + what + ": instance "
                                + std::to_string(instance) + " is out of range ("
                                + std::to_string(m_instances.size()) + " instances)");
    }
}

void MeshSet::checkMaterial(uint32_t material, const char * what) const
{
    if (material >= m_materials.size())
    {
        throw std::out_of_range(std::string("MeshSet::") + what + ": material "
                                + std::to_string(material) + " is out of range");
    }
}

void MeshSet::markInstanceDirty(uint32_t instance)
{
    const VkDeviceSize record = sizeof(mesh_gpu::MeshInstanceGpu);
    m_instanceGpu.markDirty(instance * record, (instance + 1ull) * record);
}

void MeshSet::setInstanceTransform(uint32_t instance, const glm::mat4 & objectToWorld)
{
    checkInstance(instance, "setInstanceTransform");
    requireFiniteTransform(objectToWorld, "MeshSet::setInstanceTransform");
    mesh_gpu::MeshInstanceGpu & record = m_instances[instance];
    const bool visible = (record.flags & mesh_gpu::kMeshInstanceVisibleBit) != 0;
    record = makeInstanceRecord(objectToWorld, record.mesh, visible);
    markInstanceDirty(instance);
    ++m_meshGeneration;
}

void MeshSet::setInstanceVisible(uint32_t instance, bool visible)
{
    checkInstance(instance, "setInstanceVisible");
    mesh_gpu::MeshInstanceGpu & record = m_instances[instance];
    const bool wasVisible = (record.flags & mesh_gpu::kMeshInstanceVisibleBit) != 0;
    if (wasVisible != visible)
    {
        m_visibleCount = visible ? m_visibleCount + 1 : m_visibleCount - 1;
    }
    record.flags = visible ? (record.flags | mesh_gpu::kMeshInstanceVisibleBit)
                           : (record.flags & ~mesh_gpu::kMeshInstanceVisibleBit);
    markInstanceDirty(instance);
    ++m_visibilityGeneration;
    ++m_meshGeneration;
}

bool MeshSet::instanceVisible(uint32_t instance) const
{
    checkInstance(instance, "instanceVisible");
    return (m_instances[instance].flags & mesh_gpu::kMeshInstanceVisibleBit) != 0;
}

SceneBounds MeshSet::bounds() const
{
    if (m_boundsGeneration == m_meshGeneration)
    {
        return m_bounds;
    }

    // The local boxes depend on the geometry only, so they are rebuilt on addScene()
    // and clear() and reused across transform and visibility edits.
    if (m_meshBoxesGeneration != m_geometryGeneration)
    {
        m_meshBoxes.assign(m_meshes.size(), MeshLocalBox{});
        for (uint32_t meshIndex = 0; meshIndex < m_meshes.size(); ++meshIndex)
        {
            const Mesh & mesh = m_meshes[meshIndex];
            MeshLocalBox & box = m_meshBoxes[meshIndex];
            for (uint32_t p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount;
                 ++p)
            {
                const MeshPrimitive & primitive = m_primitives[p];
                for (uint32_t k = primitive.firstIndex;
                     k < primitive.firstIndex + primitive.indexCount;
                     ++k)
                {
                    const MeshVertex & vertex = m_vertices[primitive.baseVertex + m_indices[k]];
                    const glm::dvec3 position(vertex.position[0], vertex.position[1],
                                              vertex.position[2]);
                    box.lo = glm::min(box.lo, position);
                    box.hi = glm::max(box.hi, position);
                }
            }
        }
        m_meshBoxesGeneration = m_geometryGeneration;
    }

    // Each visible instance contributes the eight corners of its mesh's local box,
    // transformed in double. Min and max over the corners are the box of the
    // transformed box for translation and positive axis-aligned scale.
    glm::dvec3 lo(std::numeric_limits<double>::infinity());
    glm::dvec3 hi(-std::numeric_limits<double>::infinity());
    bool any = false;
    for (const mesh_gpu::MeshInstanceGpu & instance : m_instances)
    {
        if ((instance.flags & mesh_gpu::kMeshInstanceVisibleBit) == 0)
        {
            continue;
        }
        const MeshLocalBox & box = m_meshBoxes[instance.mesh];
        if (box.lo.x > box.hi.x)
        {
            continue; // The mesh references no vertex.
        }
        const glm::dmat4 toWorld(instance.objectToWorld);
        for (uint32_t corner = 0; corner < 8; ++corner)
        {
            const glm::dvec3 local((corner & 1u) != 0 ? box.hi.x : box.lo.x,
                                   (corner & 2u) != 0 ? box.hi.y : box.lo.y,
                                   (corner & 4u) != 0 ? box.hi.z : box.lo.z);
            const glm::dvec3 world(toWorld * glm::dvec4(local, 1.0));
            lo = glm::min(lo, world);
            hi = glm::max(hi, world);
            any = true;
        }
    }

    SceneBounds result;
    result.valid = any;
    if (any)
    {
        result.min = glm::vec3(roundDown(lo.x), roundDown(lo.y), roundDown(lo.z));
        result.max = glm::vec3(roundUp(hi.x), roundUp(hi.y), roundUp(hi.z));
        result.focusCenter = result.center();
        result.focusRadius = result.radius();
    }
    m_bounds = result;
    m_boundsGeneration = m_meshGeneration;
    return result;
}

void MeshSet::syncArray(MirroredArray & gpu, const void * host, VkDeviceSize hostBytes,
                        VkBufferUsageFlags usage)
{
    if (hostBytes == 0)
    {
        gpu.clearDirty();
        return;
    }
    if (!gpu.buffer || gpu.buffer->size() < hostBytes)
    {
        if (gpu.buffer)
        {
            // A submitted frame may still read the buffer being replaced. Waits on
            // the submit queue, where Sabercat's submitted work runs.
            vkQueueWaitIdle(m_device.submitQueue());
        }
        const VkDeviceSize capacity = std::max(hostBytes + hostBytes / 4, kMinBufferBytes);
        gpu.buffer = std::make_unique<Buffer>(m_device,
                                              capacity,
                                              usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                                  | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                                  | m_rayQueryUsage);
        // The new buffer is empty, so the whole host array goes up.
        gpu.dirtyBegin = 0;
        gpu.dirtyEnd = hostBytes;
    }
    const VkDeviceSize end = std::min(gpu.dirtyEnd, hostBytes);
    if (gpu.dirtyBegin < end)
    {
        const auto * bytes = static_cast<const std::byte *>(host);
        uploadBytes(m_device, gpu.buffer->handle(), gpu.dirtyBegin, bytes + gpu.dirtyBegin,
                    end - gpu.dirtyBegin);
    }
    gpu.clearDirty();
}

void MeshSet::sync()
{
    syncArray(m_vertexGpu, m_vertices.data(), m_vertices.size() * sizeof(MeshVertex), kArrayUsage);
    syncArray(m_indexGpu, m_indices.data(), m_indices.size() * sizeof(uint32_t), kIndexUsage);
    syncArray(m_materialGpu,
              m_materials.data(),
              m_materials.size() * sizeof(mesh_gpu::MeshMaterialGpu),
              kArrayUsage);
    syncArray(m_instanceGpu,
              m_instances.data(),
              m_instances.size() * sizeof(mesh_gpu::MeshInstanceGpu),
              kArrayUsage);
}

BufferView MeshSet::viewOf(const MirroredArray & gpu, VkDeviceSize hostBytes, uint32_t stride) const
{
    if (!gpu.buffer)
    {
        return BufferView{};
    }
    return BufferView{gpu.buffer->handle(), 0, std::min(hostBytes, gpu.buffer->size()), stride};
}

BufferView MeshSet::vertexView() const
{
    return viewOf(m_vertexGpu, m_vertices.size() * sizeof(MeshVertex), sizeof(MeshVertex));
}

BufferView MeshSet::indexView() const
{
    return viewOf(m_indexGpu, m_indices.size() * sizeof(uint32_t), sizeof(uint32_t));
}

BufferView MeshSet::instanceView() const
{
    return viewOf(m_instanceGpu,
                  m_instances.size() * sizeof(mesh_gpu::MeshInstanceGpu),
                  sizeof(mesh_gpu::MeshInstanceGpu));
}

BufferView MeshSet::materialView() const
{
    return viewOf(m_materialGpu,
                  m_materials.size() * sizeof(mesh_gpu::MeshMaterialGpu),
                  sizeof(mesh_gpu::MeshMaterialGpu));
}

std::span<const MeshPrimitive> MeshSet::instancePrimitives(uint32_t instance) const
{
    checkInstance(instance, "instancePrimitives");
    const Mesh & mesh = m_meshes[m_instances[instance].mesh];
    return std::span<const MeshPrimitive>(m_primitives.data() + mesh.firstPrimitive,
                                          mesh.primitiveCount);
}

VkImageView MeshSet::materialTextureView(uint32_t material) const
{
    checkMaterial(material, "materialTextureView");
    const mesh_gpu::MeshMaterialGpu & record = m_materials[material];
    if ((record.flagsAndSlot & mesh_gpu::kMeshMaterialHasBaseTexture) == 0)
    {
        return m_defaultTexture->imageView();
    }
    const uint32_t slot = record.flagsAndSlot >> mesh_gpu::kMeshMaterialTextureSlotShift;
    return m_textures[slot]->imageView();
}

SamplerKey MeshSet::materialSamplerKey(uint32_t material) const
{
    checkMaterial(material, "materialSamplerKey");
    const mesh_gpu::MeshMaterialGpu & record = m_materials[material];
    if ((record.flagsAndSlot & mesh_gpu::kMeshMaterialHasBaseTexture) == 0)
    {
        return SamplerKey{};
    }
    const uint32_t slot = record.flagsAndSlot >> mesh_gpu::kMeshMaterialTextureSlotShift;
    return m_textureSamplers[slot];
}

VkSampler MeshSet::sampler(const SamplerKey & key)
{
    return m_samplers->get(key);
}

std::span<const MeshPrimitive> MeshSet::meshPrimitives(uint32_t mesh) const
{
    if (mesh >= m_meshes.size())
    {
        throw std::out_of_range("MeshSet::meshPrimitives: mesh " + std::to_string(mesh)
                                + " does not exist");
    }
    const Mesh & record = m_meshes[mesh];
    return std::span<const MeshPrimitive>(m_primitives.data() + record.firstPrimitive,
                                          record.primitiveCount);
}

uint32_t MeshSet::instanceMesh(uint32_t instance) const
{
    checkInstance(instance, "instanceMesh");
    return m_instances[instance].mesh;
}

const glm::mat4 & MeshSet::instanceObjectToWorld(uint32_t instance) const
{
    checkInstance(instance, "instanceObjectToWorld");
    return m_instances[instance].objectToWorld;
}

VkDeviceAddress MeshSet::vertexAddress() const
{
    if (!m_vertexGpu.buffer)
    {
        return 0;
    }
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = m_vertexGpu.buffer->handle();
    return vkGetBufferDeviceAddress(m_device.handle(), &info);
}

VkDeviceAddress MeshSet::indexAddress() const
{
    if (!m_indexGpu.buffer)
    {
        return 0;
    }
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = m_indexGpu.buffer->handle();
    return vkGetBufferDeviceAddress(m_device.handle(), &info);
}

VkImageView MeshSet::textureView(uint32_t slot) const
{
    if (slot >= m_textures.size())
    {
        throw std::out_of_range("MeshSet::textureView: slot " + std::to_string(slot)
                                + " does not exist");
    }
    return m_textures[slot]->imageView();
}

VkSampler MeshSet::textureSampler(uint32_t slot)
{
    if (slot >= m_textureSamplers.size())
    {
        throw std::out_of_range("MeshSet::textureSampler: slot " + std::to_string(slot)
                                + " does not exist");
    }
    return m_samplers->get(m_textureSamplers[slot]);
}

} // namespace sabercat
