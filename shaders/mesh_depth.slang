// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Depth-only triangles from a light camera (plan 3.3, 8.9 P7): the input of shadow_map_mesh.slang.
// Built as mesh_depth.vert.spv and mesh_depth.frag.spv. The projection is mesh_common.slangh's
// meshClipPosition, the function mesh_opaque uses, so the depth matches the camera pass exactly.
//
// The frame uniform is a MeshFrameParams of the LIGHT camera: worldToCamera is the light view,
// fx, fy, cx, cy and width, height are the light camera's intrinsics and map size, and nearDepth is
// the same reversed-Z near value (so the stored value is z_ndc = nearDepth / d). Only opaque and
// MASK triangles are drawn; BLEND triangles are not (plan 3.3: transparent triangles do not cast PCSS
// shadows). A MASK fragment below its cutoff is discarded, as in mesh_opaque.
//
// The depth attachment is D32 with reversed-Z GREATER, cleared to 0, written by the hardware.
//
// Descriptor binding table (set 0, as mesh_opaque; set 1 binding 0 as mesh_opaque):
//   0  uniform buffer        MeshFrameParams (the light camera)  vert
//   1  storage buffer        MeshInstanceGpu[]                    vert
//   2  storage buffer        MeshMaterialGpu[]                    frag
//   3  storage buffer        MeshVertexGpu[]                      vert
//   set 1, binding 0  combined image sampler  base color (per material)  frag
//   push constant  MeshDrawPush, 16 B  vert | frag

#include "mesh_common.slangh"

[[vk::binding(SABERCAT_MESH_FRAME_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshFrameParams> frame;

[[vk::binding(SABERCAT_MESH_INSTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshInstanceGpu> instances;

[[vk::binding(SABERCAT_MESH_MATERIAL_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshMaterialGpu> materials;

[[vk::binding(SABERCAT_MESH_VERTEX_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshVertexGpu> vertices;

// One per material. A material without a texture is bound to a 1x1 white texture.
[[vk::binding(SABERCAT_MESH_BASE_COLOR_BINDING, SABERCAT_MESH_MATERIAL_SET)]]
Sampler2D baseColorTexture;

[vk::push_constant]
ConstantBuffer<MeshDrawPush> draw;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // raw TEXCOORD_0; the material transform is applied in fsMain
};

[shader("vertex")]
VSOutput vsMain(uint vertexIndex : SV_VertexID)
{
    // SV_VertexID already includes the draw's vertex offset (MeshPrimitive::baseVertex).
    const MeshVertexGpu v = vertices[vertexIndex];
    const MeshInstanceGpu inst = instances[draw.instance];
    float viewDepth;
    VSOutput output;
    output.position = meshClipPosition(frame, inst, v, viewDepth);
    output.uv = float2(v.u, v.v);
    return output;
}

[shader("fragment")]
void fsMain(VSOutput input)
{
    const MeshMaterialGpu mat = materials[draw.material];
    const uint alphaMode = mat.flagsAndSlot & kMeshMaterialAlphaModeMask;
    if (alphaMode != kMeshAlphaMask)
    {
        return;
    }
    const float2 uv = meshMaterialUv(mat, input.uv);
    const float alpha = mat.baseColorFactor.a * baseColorTexture.SampleLevel(uv, 0.0f).a;
    if (alpha < mat.alphaCutoff)
    {
        discard;
    }
}
