// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

#include "sabercat/buffer_view.h"

namespace sabercat
{

// What the splat stop needs from the triangle layer of one frame (plan 3.1.2,
// 3.1.3, 3.2, 3.11.4). Internal: ForwardPass forward-declares it, and only the renderer and
// ForwardPass see the definition. It is a non-owning view. The image and buffer views
// belong to the MeshPass, and they are valid until its next renderLayer() or
// renderTransparent() / renderTransparentOit() on new targets.
class MeshLayerInputs
{
  public:
    // `opaque` is MeshOpaqueDC (RG32F: dO, cov), read in GENERAL layout.
    // `transmittance` is Tf (R32F), written in GENERAL layout by the splat stop.
    // `occlusionDepthBias` is in view-z units: an entry is front when its depth is
    // below dO - bias. `keysMonotone` is 1 when the tile lists are sorted by center
    // depth (the Default sort), and 0 for Stable and TileRayDepth.
    // `hasFragments` is set exactly when the transparent pass ran this frame (a visible
    // BLEND primitive exists). Then `fragments` (MeshFragmentGpu[]) and `fragmentCounter`
    // (the 32 B counter block) are the pass's buffers; otherwise both are unused and may
    // be default views.
    MeshLayerInputs(VkImageView opaque, VkImageView transmittance, float occlusionDepthBias,
                    bool keysMonotone, bool hasFragments, BufferView fragments,
                    BufferView fragmentCounter)
        : m_opaque(opaque), m_transmittance(transmittance), m_fragments(fragments),
          m_fragmentCounter(fragmentCounter), m_occlusionDepthBias(occlusionDepthBias),
          m_keysMonotone(keysMonotone ? 1u : 0u), m_hasFragments(hasFragments ? 1u : 0u)
    {
    }

    // The WeightedOIT layer (plan 3.11.4): no fragment lists, and the splat stop is the
    // three-segment variant. `front`, `middle` and `behind` are the outputs out0, out1 and
    // out2 of tile_rasterize_mesh_oit, and `zNear` is the per-pixel OIT depth. All are
    // storage images in GENERAL layout.
    static MeshLayerInputs weightedOit(VkImageView opaque, VkImageView front, VkImageView middle,
                                       VkImageView behind, VkImageView zNear,
                                       float occlusionDepthBias, bool keysMonotone)
    {
        MeshLayerInputs inputs(opaque, VK_NULL_HANDLE, occlusionDepthBias, keysMonotone, false,
                               BufferView{}, BufferView{});
        inputs.m_front = front;
        inputs.m_middle = middle;
        inputs.m_behind = behind;
        inputs.m_zNear = zNear;
        inputs.m_oit = 1u;
        return inputs;
    }

    VkImageView opaque() const
    {
        return m_opaque;
    }
    VkImageView transmittance() const
    {
        return m_transmittance;
    }
    float occlusionDepthBias() const
    {
        return m_occlusionDepthBias;
    }
    bool keysMonotone() const
    {
        return m_keysMonotone != 0u;
    }
    bool hasFragments() const
    {
        return m_hasFragments != 0u;
    }
    const BufferView & fragments() const
    {
        return m_fragments;
    }
    const BufferView & fragmentCounter() const
    {
        return m_fragmentCounter;
    }
    // The tie words of the fragment records (uint per record, valid when hasFragments()).
    void setFragmentTie(BufferView fragmentTie)
    {
        m_fragmentTie = fragmentTie;
    }
    const BufferView & fragmentTie() const
    {
        return m_fragmentTie;
    }
    // True for a WeightedOIT layer, which the splat stop runs as tile_rasterize_mesh_oit.
    bool oit() const
    {
        return m_oit != 0u;
    }
    VkImageView front() const
    {
        return m_front;
    }
    VkImageView middle() const
    {
        return m_middle;
    }
    VkImageView behind() const
    {
        return m_behind;
    }
    VkImageView zNear() const
    {
        return m_zNear;
    }
    // T0, the resolved opaque color (RGBA16F, premultiplied by cov), sampled by the stochastic
    // splat stop. It is SHADER_READ_ONLY_OPTIMAL after the layer's opaque pass. Null unless the
    // caller sets it (the window kernels do not read it).
    VkImageView color() const
    {
        return m_color;
    }
    void setColor(VkImageView color)
    {
        m_color = color;
    }

    // The lit triangle layer (plan 3.3), set on lit frames only. layerB0..B2 are the RGBA32F
    // planes of mesh_resolve_lit (GENERAL), and litExtra is MeshLitExtraGpu[] at the index of
    // the fragment records (valid when hasFragments()). deferred_lighting_mesh reads the planes,
    // gbuffer_rasterize_mesh reads litExtra.
    void setLit(VkImageView b0, VkImageView b1, VkImageView b2, BufferView litExtra)
    {
        m_layerB0 = b0;
        m_layerB1 = b1;
        m_layerB2 = b2;
        m_litExtra = litExtra;
        m_lit = 1u;
    }
    bool lit() const
    {
        return m_lit != 0u;
    }
    VkImageView layerB0() const
    {
        return m_layerB0;
    }
    VkImageView layerB1() const
    {
        return m_layerB1;
    }
    VkImageView layerB2() const
    {
        return m_layerB2;
    }
    const BufferView & litExtra() const
    {
        return m_litExtra;
    }

  private:
    VkImageView m_opaque;
    VkImageView m_transmittance;
    VkImageView m_front = VK_NULL_HANDLE;  // WeightedOIT only
    VkImageView m_middle = VK_NULL_HANDLE; // WeightedOIT only
    VkImageView m_behind = VK_NULL_HANDLE; // WeightedOIT only
    VkImageView m_zNear = VK_NULL_HANDLE;  // WeightedOIT only
    VkImageView m_color = VK_NULL_HANDLE;  // stochastic splat stop only
    VkImageView m_layerB0 = VK_NULL_HANDLE; // lit only
    VkImageView m_layerB1 = VK_NULL_HANDLE; // lit only
    VkImageView m_layerB2 = VK_NULL_HANDLE; // lit only
    BufferView m_fragments;
    BufferView m_fragmentCounter;
    BufferView m_fragmentTie;
    BufferView m_litExtra; // lit only
    float m_occlusionDepthBias;
    uint32_t m_keysMonotone; // 0 or 1; words keep the class padding-free
    uint32_t m_hasFragments; // 0 or 1
    uint32_t m_oit = 0;      // 0 or 1
    uint32_t m_lit = 0;      // 0 or 1
};

} // namespace sabercat
