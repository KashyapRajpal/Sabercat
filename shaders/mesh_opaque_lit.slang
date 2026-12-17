// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Lit opaque and MASK triangles (plan 3.0 step 1 lit branch, plan 3.3). The vertex stage is
// mesh_opaque's. The fragment stage writes the three G-buffer attachments of the lit path
// instead of the unlit color: T1 (normal, roughness), T2 (base color, metallic) and T3
// (emission, coverage). T0 is not written in lit mode. Built as mesh_opaque_lit.vert.spv and
// mesh_opaque_lit.frag.spv. Bindings, the frame record and the layer definitions are in
// mesh_lit_common.slangh.
//
// Under MSAA each attachment is AVERAGE-resolved by the hardware. The resolved values are
// therefore cov times the per-covered-sample value, and the resolved T3.a is cov. mesh_resolve_lit
// divides by cov.

#include "mesh_lit_common.slangh"

[[vk::binding(SABERCAT_MESH_FRAME_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLitFrameParams> frame;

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
    float2 uv : TEXCOORD0;        // raw TEXCOORD_0; the material transform is applied in fsMain
    float3 normal : NORMAL0;      // world space, cofactor transform, sign-corrected for det < 0
    float3 worldPos : TEXCOORD1;  // world position, for the double-sided flip
};

struct FSOutput
{
    float4 normalRoughness : SV_Target0; // T1 RGBA16F
    float4 baseMetallic : SV_Target1;    // T2 RGBA16F
    float4 emissionCoverage : SV_Target2; // T3 RGBA16F
};

[shader("vertex")]
VSOutput vsMain(uint vertexIndex : SV_VertexID)
{
    MeshVertexGpu v = vertices[vertexIndex];
    MeshInstanceGpu inst = instances[draw.instance];

    float viewDepth;
    VSOutput output;
    output.position = meshClipPosition(frame.frame, inst, v, viewDepth);
    output.uv = float2(v.u, v.v);
    output.normal = meshLitWorldNormal(inst, v);
    output.worldPos = mul(inst.objectToWorld, float4(v.px, v.py, v.pz, 1.0)).xyz;
    return output;
}

[shader("fragment")]
FSOutput fsMain(VSOutput input)
{
    MeshMaterialGpu mat = materials[draw.material];
    const uint alphaMode = (mat.flagsAndSlot & kMeshMaterialFlagsMask) & kMeshMaterialAlphaModeMask;

    // Same base sample and MASK rule as mesh_opaque. The texture is sRGB, so rgb is linear.
    const float2 uv = meshMaterialUv(mat, input.uv);
    const float4 tex = baseColorTexture.SampleLevel(uv, 0.0);
    const float alpha = mat.baseColorFactor.a * tex.a;
    if (alphaMode == kMeshAlphaMask && alpha < mat.alphaCutoff)
    {
        discard;
    }

    // The double-sided flip needs the camera position, so the normal faces the viewer.
    const bool doubleSided = (draw.flags & kMeshDrawDoubleSided) != 0u;
    const float3 normal = meshLitShadingNormal(input.normal, input.worldPos,
                                               frame.cameraPosition.xyz, doubleSided);

    const float2 metallicRoughness = meshUnpackHalf2(mat.metallicRoughnessHalf2);
    const float metallic = metallicRoughness.x;
    const float roughness = metallicRoughness.y;
    const float3 emissive = float3(mat.emissiveR, mat.emissiveG, mat.emissiveB);
    const float3 baseColor = mat.baseColorFactor.rgb * tex.rgb;

    FSOutput output;
    output.normalRoughness = float4(normal, roughness);
    output.baseMetallic = float4(baseColor, metallic);
    // T3.a = 1 per covered sample. The AVERAGE resolve turns it into the coverage.
    output.emissionCoverage = float4(emissive, 1.0);
    return output;
}
