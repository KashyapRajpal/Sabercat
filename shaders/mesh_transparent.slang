// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Transparent (BLEND) triangles, the SortedLists path (plan 3.0 step 3, 3.2, 5). Built as
// mesh_transparent.vert.spv and mesh_transparent.frag.spv.
//
// The pass draws the visible BLEND primitives after the opaque pass. It has no color
// attachment and no depth write. It tests GREATER against the opaque depth (the LOAD
// attachment), so a fragment behind the opaque surface is dropped. Each surviving fragment
// is one record: fsMain appends it with an atomic counter, and fragment_dispatch and
// fragment_binning sort it into the tile lists later.
//
// The display color and alpha are those of mesh_opaque's fsMain (factor * texture, unlit).
// The alpha is then multiplied by the geometric coverage popcount(SV_Coverage) / sampleCount
// when the pass runs at MSAA (plan 5, A8). Coverage is the rasterizer's, not the depth
// test's: A8 holds on both target GPUs without PostDepthCoverage.
//
// Bindings and push constants: the tables in mesh_common.slangh.

#include "mesh_common.slangh"

[[vk::binding(SABERCAT_MESH_FRAME_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshFrameParams> frame;

[[vk::binding(SABERCAT_MESH_INSTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshInstanceGpu> instances;

[[vk::binding(SABERCAT_MESH_MATERIAL_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshMaterialGpu> materials;

[[vk::binding(SABERCAT_MESH_VERTEX_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshVertexGpu> vertices;

// Fragment records, written at the index the counter gives.
[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<MeshFragmentGpu> fragments;

// Counter block: word kMeshFragmentCounterRaw counts fragments, word
// kMeshFragmentCounterCapacity is the record capacity (host-written).
[[vk::binding(SABERCAT_MESH_FRAGMENT_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> fragmentCounter;

// The tie word of each record, at the record's index (meshFragmentTie in mesh_common.slangh).
[[vk::binding(SABERCAT_MESH_FRAGMENT_TIE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> fragmentTie;

// The MeshSet index buffer. The draws are not indexed: the vertex stage fetches the index itself
// (MeshTransparentPush), so the triangle of a corner is SV_VertexID / 3.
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
    float2 uv : TEXCOORD0;      // raw TEXCOORD_0; the material transform is applied in fsMain
    float viewDepth : TEXCOORD1; // d = -z, the linear camera depth stored in the record
    // The triangle index within the primitive: the same value at all three corners, so the
    // provoking vertex gives it to the fragment whatever the provoking convention.
    nointerpolation uint triangle : TEXCOORD2;
};

[shader("vertex")]
VSOutput vsMain(uint vertexIndex : SV_VertexID)
{
    // A corner of the non-indexed triangle list: its index, then the vertex that index names.
    MeshVertexGpu v = vertices[uint(int(indices[draw.firstIndex + vertexIndex]) + draw.baseVertex)];
    MeshInstanceGpu inst = instances[draw.instance];

    VSOutput output;
    float depth;
    output.position = meshClipPosition(frame, inst, v, depth);
    output.uv = float2(v.u, v.v);
    output.viewDepth = depth;
    output.triangle = vertexIndex / 3u;
    return output;
}

// Depth test GREATER against the opaque depth, and no depth write, so the early test is
// exact. Coverage is read per pixel: the shader runs once per pixel, not per sample.
[shader("fragment")]
[earlydepthstencil]
void fsMain(VSOutput input, uint coverageMask : SV_Coverage)
{
    MeshMaterialGpu mat = materials[draw.material];
    const uint alphaMode = (mat.flagsAndSlot & kMeshMaterialFlagsMask) & kMeshMaterialAlphaModeMask;
    // Only BLEND primitives belong to this pass. Opaque and MASK are drawn by mesh_opaque.
    if (alphaMode != kMeshAlphaBlend)
    {
        return;
    }

    const float2 uv = meshMaterialUv(mat, input.uv);
    const float4 tex = baseColorTexture.SampleLevel(uv, 0.0);

    // Same alpha and color operations as mesh_opaque's fsMain.
    float alpha = mat.baseColorFactor.a * tex.a;
    if (frame.sampleCount > 1u)
    {
        alpha *= float(countbits(coverageMask)) / float(frame.sampleCount);
    }
    // Alpha below 1/255 is skipped, as in the splat path (forward_common's evaluateSplat).
    if (!(alpha >= 1.0f / 255.0f))
    {
        return;
    }

    const float3 displayColor = meshDisplayColor(mat, tex);

    const uint px = uint(input.position.x);
    const uint py = uint(input.position.y);

    uint index;
    InterlockedAdd(fragmentCounter[kMeshFragmentCounterRaw], 1u, index);
    if (index < fragmentCounter[kMeshFragmentCounterCapacity])
    {
        MeshFragmentGpu record;
        record.depth = input.viewDepth;
        record.pixel = py * frame.width + px;
        record.colorRG = meshPackHalf2(float2(displayColor.r, displayColor.g));
        record.colorBA = meshPackHalf2(float2(displayColor.b, alpha));
        fragments[index] = record;
        fragmentTie[index] = meshFragmentTie(draw.drawId, input.triangle);
    }
}
