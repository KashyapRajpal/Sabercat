// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Opaque and MASK triangles into the color attachment and the hardware depth
// buffer (plan 3.0 step 1, 3.1.1, 5). Built as mesh_opaque.vert.spv and
// mesh_opaque.frag.spv. Display color is unlit (plan 2.3, Q5). Layouts and
// bindings are in mesh_common.slangh.

#include "color_space.slangh"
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
    float2 uv : TEXCOORD0;      // raw TEXCOORD_0; the material transform is applied in fsMain
    float3 normal : NORMAL0;    // world space, unit length, sign-corrected for det < 0
};

[shader("vertex")]
VSOutput vsMain(uint vertexIndex : SV_VertexID)
{
    // SV_VertexID already includes the draw's vertex offset (MeshPrimitive::baseVertex).
    MeshVertexGpu v = vertices[vertexIndex];
    MeshInstanceGpu inst = instances[draw.instance];

    float4 worldPos = mul(inst.objectToWorld, float4(v.px, v.py, v.pz, 1.0));
    float4 camPos = mul(frame.worldToCamera, worldPos);
    float x = camPos.x;
    float y = camPos.y;
    float z = camPos.z; // d = -z > 0 in front of the camera

    // Plan 3.1.1. Pixel (i, j) is centered at integer coordinates in Sabercat,
    // so the Vulkan pixel center is +0.5. With W, H the image size, the clip
    // position is:
    //   x_clip =  (2fx/W)*x - (2(cx+0.5)/W - 1)*z
    //   y_clip = -(2fy/H)*y - (2(cy+0.5)/H - 1)*z
    //   z_clip =  nearDepth                    (reversed-Z, infinite far)
    //   w_clip = -z = d
    // Dividing gives z_ndc = nearDepth/d, which is 1 at the near plane. The
    // Vulkan clip test 0 <= z_clip <= w_clip is then the near-plane clip.
    float W = float(frame.width);
    float H = float(frame.height);
    float4 clip;
    clip.x = (2.0 * frame.fx / W) * x - (2.0 * (frame.cx + 0.5) / W - 1.0) * z;
    clip.y = -(2.0 * frame.fy / H) * y - (2.0 * (frame.cy + 0.5) / H - 1.0) * z;
    clip.z = frame.nearDepth;
    clip.w = -z;

    // Cofactor normal, then the sign that the det < 0 cofactor carries.
    float3 n = float3(v.nx, v.ny, v.nz);
    float3 nw = float3(inst.cof00 * n.x + inst.cof01 * n.y + inst.cof02 * n.z,
                       inst.cof10 * n.x + inst.cof11 * n.y + inst.cof12 * n.z,
                       inst.cof20 * n.x + inst.cof21 * n.y + inst.cof22 * n.z);
    float len2 = dot(nw, nw);
    nw = len2 > 0.0 ? nw * rsqrt(len2) : float3(0.0, 0.0, 1.0);
    if ((inst.flags & kMeshInstanceFlipWinding) != 0u)
    {
        nw = -nw;
    }

    VSOutput output;
    output.position = clip;
    output.uv = float2(v.u, v.v);
    output.normal = nw;
    return output;
}

[shader("fragment")]
float4 fsMain(VSOutput input) : SV_Target0
{
    MeshMaterialGpu mat = materials[draw.material];
    uint flags = mat.flagsAndSlot & kMeshMaterialFlagsMask;
    uint alphaMode = flags & kMeshMaterialAlphaModeMask;

    // Affine material transform, then the base texture at LOD 0. The texture is
    // R8G8B8A8_SRGB, so the sampler decodes it to linear light (mips are averaged
    // in linear light too). The rgb below is therefore already linear.
    float2 uvIn = input.uv;
    float2 uv = float2(mat.uvA * uvIn.x + mat.uvB * uvIn.y + mat.uvTx,
                       mat.uvC * uvIn.x + mat.uvD * uvIn.y + mat.uvTy);
    float4 tex = baseColorTexture.SampleLevel(uv, 0.0);

    float alpha = mat.baseColorFactor.a * tex.a;
    // MASK: alpha == cutoff is kept. The discard comes before any output.
    if (alphaMode == kMeshAlphaMask && alpha < mat.alphaCutoff)
    {
        discard;
    }

    // Plan 2.3 / Q5: linear product and emission, saturated, then sRGB encoded.
    float3 emissive = float3(mat.emissiveR, mat.emissiveG, mat.emissiveB);
    float3 linearColor = mat.baseColorFactor.rgb * tex.rgb + emissive;
    float3 displayColor = linearToSrgb(saturate(linearColor));

    // The color output is 1.0 alpha. MSAA coverage reaches the resolved alpha through
    // the hardware resolve.
    return float4(displayColor, 1.0);
}
