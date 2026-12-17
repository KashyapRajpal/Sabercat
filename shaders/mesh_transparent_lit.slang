// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Lit transparent (BLEND) fragments (plan 3.2, 3.3). This is mesh_transparent's test, coverage
// and append logic, with two records written at the same index:
//   fragments[index]   MeshFragmentGpu, the unlit 16 B record, unchanged, so fragment_dispatch,
//                      fragment_binning and the splat stops work as they do for unlit frames
//   litExtra[index]   MeshLitExtraGpu, 20 B: the lit payload (octahedral normal, linear base,
//                      roughness, metallic, emission)
//   fragmentTie[index] the tie word of the sort (meshFragmentTie in mesh_common.slangh)
// The index is the one the counter gives. A fragment is stored in both buffers only when that
// index is below the capacity, as in mesh_transparent. Built as mesh_transparent_lit.vert.spv
// and mesh_transparent_lit.frag.spv. Bindings are in mesh_lit_common.slangh.

#include "mesh_lit_common.slangh"

[[vk::binding(SABERCAT_MESH_FRAME_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLitFrameParams> frame;

[[vk::binding(SABERCAT_MESH_INSTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshInstanceGpu> instances;

[[vk::binding(SABERCAT_MESH_MATERIAL_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshMaterialGpu> materials;

[[vk::binding(SABERCAT_MESH_VERTEX_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshVertexGpu> vertices;

// Unlit record, written at the counter's index (binding 11, as mesh_transparent).
[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<MeshFragmentGpu> fragments;

// Counter block (binding 13, as mesh_transparent). Word 0 counts every fragment, word 1 is the capacity.
[[vk::binding(SABERCAT_MESH_FRAGMENT_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> fragmentCounter;

// Lit payload, written at the same index as fragments (binding 14).
[[vk::binding(SABERCAT_MESH_LIT_EXTRA_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<MeshLitExtraGpu> litExtra;

// Tie word, written at the same index as fragments (binding 15, meshFragmentTie).
[[vk::binding(SABERCAT_MESH_FRAGMENT_TIE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> fragmentTie;

// The MeshSet index buffer, fetched by the vertex stage (non-indexed draws, MeshTransparentPush).
[[vk::binding(SABERCAT_MESH_INDEX_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> indices;

// One per material. A material without a texture is bound to a 1x1 white texture.
[[vk::binding(SABERCAT_MESH_BASE_COLOR_BINDING, SABERCAT_MESH_MATERIAL_SET)]]
Sampler2D baseColorTexture;

[vk::push_constant]
ConstantBuffer<MeshTransparentPush> draw;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;        // raw TEXCOORD_0; the material transform is applied in fsMain
    float viewDepth : TEXCOORD1;  // d = -z, the linear camera depth stored in the record
    float3 normal : NORMAL0;      // world space, cofactor transform, sign-corrected for det < 0
    float3 worldPos : TEXCOORD2;  // world position, for the double-sided flip
    // The triangle index within the primitive, the same at all three corners (see mesh_transparent).
    nointerpolation uint triangle : TEXCOORD3;
};

[shader("vertex")]
VSOutput vsMain(uint vertexIndex : SV_VertexID)
{
    MeshVertexGpu v = vertices[uint(int(indices[draw.firstIndex + vertexIndex]) + draw.baseVertex)];
    MeshInstanceGpu inst = instances[draw.instance];

    VSOutput output;
    float depth;
    output.position = meshClipPosition(frame.frame, inst, v, depth);
    output.uv = float2(v.u, v.v);
    output.viewDepth = depth;
    output.normal = meshLitWorldNormal(inst, v);
    output.triangle = vertexIndex / 3u;
    output.worldPos = mul(inst.objectToWorld, float4(v.px, v.py, v.pz, 1.0)).xyz;
    return output;
}

// Depth test GREATER against the opaque depth, no depth write, per-pixel shading, as mesh_transparent.
[shader("fragment")]
[earlydepthstencil]
void fsMain(VSOutput input, uint coverageMask : SV_Coverage)
{
    MeshMaterialGpu mat = materials[draw.material];
    const uint alphaMode = (mat.flagsAndSlot & kMeshMaterialFlagsMask) & kMeshMaterialAlphaModeMask;
    // Only BLEND primitives belong to this pass.
    if (alphaMode != kMeshAlphaBlend)
    {
        return;
    }

    const float2 uv = meshMaterialUv(mat, input.uv);
    const float4 tex = baseColorTexture.SampleLevel(uv, 0.0);

    // The alpha and the MSAA coverage scale are those of mesh_transparent.
    float alpha = mat.baseColorFactor.a * tex.a;
    if (frame.frame.sampleCount > 1u)
    {
        alpha *= float(countbits(coverageMask)) / float(frame.frame.sampleCount);
    }
    if (!(alpha >= 1.0f / 255.0f))
    {
        return;
    }

    const float3 displayColor = meshDisplayColor(mat, tex);

    // Lit payload. The normal is flipped to face the camera for double-sided materials, as for
    // the opaque pass. Base color is linear, not the display value.
    const bool doubleSided = (draw.flags & kMeshDrawDoubleSided) != 0u;
    const float3 normal = meshLitShadingNormal(input.normal, input.worldPos,
                                               frame.cameraPosition.xyz, doubleSided);
    const float2 metallicRoughness = meshUnpackHalf2(mat.metallicRoughnessHalf2);
    const float3 emissive = float3(mat.emissiveR, mat.emissiveG, mat.emissiveB);
    const float3 baseColor = mat.baseColorFactor.rgb * tex.rgb;

    const uint px = uint(input.position.x);
    const uint py = uint(input.position.y);

    uint index;
    InterlockedAdd(fragmentCounter[kMeshFragmentCounterRaw], 1u, index);
    if (index < fragmentCounter[kMeshFragmentCounterCapacity])
    {
        MeshFragmentGpu record;
        record.depth = input.viewDepth;
        record.pixel = py * frame.frame.width + px;
        record.colorRG = meshPackHalf2(float2(displayColor.r, displayColor.g));
        record.colorBA = meshPackHalf2(float2(displayColor.b, alpha));
        fragments[index] = record;
        fragmentTie[index] = meshFragmentTie(draw.drawId, input.triangle);

        MeshLitExtraGpu extra;
        extra.normalOct = meshLitEncodeNormal(normal);
        extra.baseRG = meshPackHalf2(baseColor.rg);
        extra.baseBRough = meshPackHalf2(float2(baseColor.b, metallicRoughness.y));
        extra.metalEmisR = meshPackHalf2(float2(metallicRoughness.x, emissive.r));
        extra.emisGB = meshPackHalf2(emissive.gb);
        litExtra[index] = extra;
    }
}
