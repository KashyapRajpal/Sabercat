// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <string>

namespace sabercat
{

// Alpha handling of a mesh material. OPAQUE ignores alpha, MASK discards below
// Material::alphaCutoff, and BLEND goes to the transparent pass.
enum class AlphaMode : uint32_t
{
    Opaque = 0,
    Mask = 1,
    Blend = 2,
};

// Reference from a material to a texture. texture indexes MeshScene::textures;
// -1 means no texture.
struct TextureRef // 8 B
{
    int32_t texture = -1;
    uint32_t texCoord = 0; // 0 only in 1.2; TEXCOORD_1 falls back to the factor
};

// KHR_texture_transform applied to a TextureRef. Identity unless enabled is set.
struct TextureTransform // 24 B
{
    float offset[2] = {0.0f, 0.0f};
    float scale[2] = {1.0f, 1.0f};
    float rotation = 0.0f;
    uint32_t enabled = 0;
};

// Minimal glTF core PBR material. 1.3 appends fields with defaults, so use member
// names, not positional aggregate initialization.
struct Material
{
    std::string name;
    glm::vec4 baseColorFactor{1.0f};
    glm::vec3 emissiveFactor{0.0f}; // already multiplied by KHR_materials_emissive_strength
    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float alphaCutoff = 0.5f;
    TextureRef baseColorTexture;    // RGB sRGB-decoded, A = alpha
    TextureTransform baseColorTransform;
    AlphaMode alphaMode = AlphaMode::Opaque;
    uint32_t doubleSided = 0;
};

static_assert(sizeof(TextureRef) == 8, "TextureRef is ABI-facing and must stay 8 B");
static_assert(sizeof(TextureTransform) == 24, "TextureTransform must stay 24 B");

} // namespace sabercat
