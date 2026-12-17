// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Weighted blended OIT accumulation for transparent (BLEND) triangles (plan 3.11.2, 3.11.5). Built
// as mesh_transparent_oit.vert.spv and mesh_transparent_oit.frag.spv. In WeightedOIT mode it replaces
// the SortedLists fragment append of mesh_transparent. The bindings, attachment formats and clear
// values are in mesh_oit_common.slangh.
//
// The pass has two color attachments and a depth attachment:
//   SV_Target0  accum      RGBA16F, blend ONE, ONE                 (c * w, w)
//   SV_Target1  revealage  R16F,    blend ZERO, ONE_MINUS_SRC_COLOR  a, so dst *= 1 - a
//   depth       D32, LOAD, test GREATER, no write, [earlydepthstencil]
// and it also does one InterlockedMin on zNear, the per-pixel minimum of asuint(z).
//
// Linear depth. gl_FragCoord.z is the reversed-Z depth nearDepth / d (plan 3.1.1), so
// z = nearDepth / gl_FragCoord.z is the camera depth d. The weight uses d (plan 3.11.3): McGuire and
// Bavoil's window-depth weight would clamp to its floor for nearly every surface here.
//
// Coverage under MSAA. The fragment is not given the coverage mask, and alpha is the plan's
// a = saturate(factor.a * tex.a) with no coverage factor. The hardware does the coverage weighting:
// the blend writes only to the samples that are covered and pass the depth test, and the AVERAGE
// resolve of accum and revealage (plan 3.11.5) turns that into the coverage weighting. The sorted path
// multiplies alpha by popcount / sampleCount because its fragment list holds one record per pixel,
// which is not the case here. Multiplying by the coverage a second time would composite a single
// fragment of coverage f as c * a * f^2 instead of c * a * f.
//
// NaN and inf guard. The guard tests the material inputs of the display color and alpha: the base
// color factor (rgb and a) and the emissive factor. A non-finite input is counted in
// kMeshOitCounterRejectedFragments and discarded, and then accum, revealage and zNear are not
// touched. The inputs are tested, not the products, because the driver on the measured device
// (RTX 5070 Ti) folds a bit test of a computed float to "finite": the input test fired on every
// NaN and inf factor in mesh_oit_test, and the test on the computed color never did. Texture samples
// are finite and in [0, 1], so a non-finite color or alpha comes only from a non-finite factor
// (inf * 0 gives NaN from an inf factor, and the factor test rejects that too). The one remaining
// case, a finite sum that overflows (emissive plus product near FLT_MAX), is clamped to 1 as the
// sorted path clamps it.
//
// Alpha below 1/255 is discarded, as in the splat path (forward_common's evaluateSplat). A
// fragment that is discarded for alpha does not reach zNear either.

#include "mesh_oit_common.slangh"

[[vk::binding(SABERCAT_MESH_FRAME_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshFrameParams> frame;

[[vk::binding(SABERCAT_MESH_INSTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshInstanceGpu> instances;

[[vk::binding(SABERCAT_MESH_MATERIAL_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshMaterialGpu> materials;

[[vk::binding(SABERCAT_MESH_VERTEX_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshVertexGpu> vertices;

[[vk::binding(SABERCAT_MESH_OIT_PARAMS_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshOitParams> oit;

// Per-pixel minimum of asuint(z) over the fragments that pass the depth test. Positive floats
// order as uints, and the minimum does not depend on the order of the fragments.
[[vk::binding(SABERCAT_MESH_OIT_TRANSPARENT_ZNEAR_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<uint> zNear;

[[vk::binding(SABERCAT_MESH_OIT_TRANSPARENT_COUNTER_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> oitCounters;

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
    MeshVertexGpu v = vertices[vertexIndex];
    MeshInstanceGpu inst = instances[draw.instance];

    float viewDepth;
    VSOutput output;
    output.position = meshClipPosition(frame, inst, v, viewDepth);
    output.uv = float2(v.u, v.v);
    return output;
}

[shader("fragment")]
[earlydepthstencil]
void fsMain(VSOutput input,
            out float4 accum : SV_Target0,
            out float revealage : SV_Target1)
{
    accum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    revealage = 0.0f;

    MeshMaterialGpu mat = materials[draw.material];
    const uint alphaMode = (mat.flagsAndSlot & kMeshMaterialFlagsMask) & kMeshMaterialAlphaModeMask;
    // Only BLEND primitives belong to this pass. Opaque and MASK are drawn by mesh_opaque.
    if (alphaMode != kMeshAlphaBlend)
    {
        discard;
    }

    const float2 uv = meshMaterialUv(mat, input.uv);
    const float4 tex = baseColorTexture.SampleLevel(uv, 0.0);

    // The guard, on the inputs (see the header). The display color is the sorted path's
    // (meshDisplayColor): its saturate is applied after this test.
    const float3 emissive = float3(mat.emissiveR, mat.emissiveG, mat.emissiveB);
    if (!(meshOitIsFinite(mat.baseColorFactor.r) && meshOitIsFinite(mat.baseColorFactor.g)
          && meshOitIsFinite(mat.baseColorFactor.b) && meshOitIsFinite(mat.baseColorFactor.a)
          && meshOitIsFinite(emissive.r) && meshOitIsFinite(emissive.g) && meshOitIsFinite(emissive.b)))
    {
        InterlockedAdd(oitCounters[kMeshOitCounterRejectedFragments], 1u);
        discard;
    }

    const float rawAlpha = mat.baseColorFactor.a * tex.a;
    const float z = oit.nearDepth / input.position.z;

    const float a = saturate(rawAlpha);
    if (!(a >= 1.0f / 255.0f))
    {
        discard;
    }
    const float3 c = saturate(meshDisplayColor(mat, tex));

    // Plan 3.11.2: w = a * max(2^-6, 256 * (1 - t)^3), with t the normalized linear depth.
    const float t = saturate((z - oit.zLo) * oit.invRange);
    const float u = 1.0f - t;
    const float w = a * max(1.0f / 64.0f, 256.0f * u * u * u);

    accum = float4(c * w, w);
    revealage = a;

    const uint2 pixel = uint2(input.position.xy);
    InterlockedMin(zNear[pixel], asuint(z));
}
