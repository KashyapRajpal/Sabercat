// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// The adaptive (VRS) prepass of the opaque and MASK triangles (plan 6 step 1, 8.10 P8). Built as
// mesh_prepass.vert.spv and mesh_prepass.frag.spv. It writes the same hardware depth as mesh_opaque
// (the vertex stage below is mesh_opaque's, expression for expression, so the depth of every sample
// is bit-identical and the EQUAL test of the color pass passes), and the same MASK discard. It
// shades nothing: the color output is (m, 0, 0, 1), where m is 1 for a MASK fragment the discard kept
// and 0 otherwise. The MSAA AVERAGE resolve of its alpha is the covered fraction, which mesh_resolve
// reads as coverage, and of its red channel the fraction of MASK samples, which the shading-rate build
// reads to force 1x1 on those texels. The color is written again by the shaded pass that follows.
//
// Layouts and bindings are those of mesh_opaque (mesh_common.slangh).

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
    MeshVertexGpu v = vertices[vertexIndex];
    MeshInstanceGpu inst = instances[draw.instance];

    // The same expressions as mesh_opaque.slang's vsMain, in the same order (the depth must match).
    float4 worldPos = mul(inst.objectToWorld, float4(v.px, v.py, v.pz, 1.0));
    float4 camPos = mul(frame.worldToCamera, worldPos);
    float x = camPos.x;
    float y = camPos.y;
    float z = camPos.z; // d = -z > 0 in front of the camera

    float W = float(frame.width);
    float H = float(frame.height);
    float4 clip;
    clip.x = (2.0 * frame.fx / W) * x - (2.0 * (frame.cx + 0.5) / W - 1.0) * z;
    clip.y = -(2.0 * frame.fy / H) * y - (2.0 * (frame.cy + 0.5) / H - 1.0) * z;
    clip.z = frame.nearDepth;
    clip.w = -z;

    VSOutput output;
    output.position = clip;
    output.uv = float2(v.u, v.v);
    return output;
}

[shader("fragment")]
float4 fsMain(VSOutput input) : SV_Target0
{
    MeshMaterialGpu mat = materials[draw.material];
    uint flags = mat.flagsAndSlot & kMeshMaterialFlagsMask;
    uint alphaMode = flags & kMeshMaterialAlphaModeMask;

    // The discard rule of mesh_opaque.slang's fsMain, with the same sampling, so the MASK
    // fragments kept here are the ones the shaded pass keeps.
    float2 uvIn = input.uv;
    float2 uv = float2(mat.uvA * uvIn.x + mat.uvB * uvIn.y + mat.uvTx,
                       mat.uvC * uvIn.x + mat.uvD * uvIn.y + mat.uvTy);
    float4 tex = baseColorTexture.SampleLevel(uv, 0.0);

    float alpha = mat.baseColorFactor.a * tex.a;
    if (alphaMode == kMeshAlphaMask && alpha < mat.alphaCutoff)
    {
        discard;
    }
    // Red marks a MASK fragment the discard kept. The rate build forces 1x1 on such texels, so the coarse
    // shaded pass never runs the discard at a different position than this pass does (plan 6, 8.10 P8).
    return float4(alphaMode == kMeshAlphaMask ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}
