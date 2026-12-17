// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Ray-traced shadows of the two-layer path, with triangles as blockers and receivers (plan 3.3,
// 8.9 P7). The mesh counterpart of shadow_rt.slang, with the same light, emitter grid, progressive
// and downsampled contract, so the host drives it the same way.
//
// Per emitter sample, two queries on one TLAS (the instance masks are in plan 3.3):
//   1. Mask 0x02, the opaque triangle BLAS: SKIP_PROCEDURAL_PRIMITIVES and ACCEPT_FIRST_HIT_AND_END_SEARCH.
//      A committed hit means the sample is blocked (transmittance 0). Nothing else is read.
//   2. Mask 0x05, the Gaussian BLAS (0x01) and the non-opaque triangle BLAS (0x04): the existing
//      transmittance loop. Gaussian candidates use the unchanged gaussian_ray.slangh peak model.
//      Triangle candidates (MASK and BLEND) take alpha = factor * base texture (LOD 0, the texture
//      only in the MESH_SHADOW_TEXTURED variant), then BLEND does T *= 1 - alpha and MASK does
//      alpha >= cutoff => T = 0. Nothing is committed, and the product is order-independent.
// The sample's transmittance is the Gaussian product, or 0 when query 1 hit.
//
// Receivers (push constant `layer`, see mesh_shadow_common.slangh): 0 = the G-buffer receiver,
// 1 = dO of opaqueDC with the normal of layer B0. The host binds the output, progressive accumulator
// and downsampled buffers of the receiver layer: visibility for A (or B), accum and lowRes likewise.
//
// Variants (shaders/CMakeLists.txt, both RAYQUERY):
//   shadow_rt_mesh      MESH_SHADOW_TEXTURED undefined: triangle alpha = factor alpha only.
//   shadow_rt_mesh_tex  MESH_SHADOW_TEXTURED=1: alpha = factor * texture alpha through a runtime
//                       array of Sampler2D (set 1, binding 0), indexed with NonUniformResourceIndex.
//                       Needs runtimeDescriptorArray and shaderSampledImageArrayNonUniformIndexing.
//
// Descriptor binding table (set 0 unless stated). Visibility outputs are [light][pixel] floats.
//   0   acceleration structure    scene TLAS (mask 0x01, 0x02, 0x04 instances)
//   1   storage buffer float4     means[]        Gaussian centers
//   2   storage buffer float4     scales[]
//   3   storage buffer float4     rotations[]
//   4   storage buffer float      opacities[]
//   5   storage buffer float4     gNormalDepth[] layer 0 receiver
//   6   storage buffer float4     gMetalAmbientCoverage[] layer 0 receiver (coverage in .z)
//   7   storage image RG32F       opaqueDC       layer 1 receiver (read with [], GENERAL)
//   8   storage image RGBA32F     layer B0       layer 1 receiver normal (read with [], GENERAL)
//   9   storage buffer           RayShadowMeshParams[1]
//   10  storage buffer RW        visibility     float [light][pixel] (or downsampled grid)
//   11  storage buffer RW        accum          float [light][pixel], progressive running sum
//   12  storage buffer RW        lowRes         float [light][lw x lh], downsample > 1
//   13  storage buffer           MeshShadowGeometryGpu[]
//   14  storage buffer           uint[] global index buffer
//   15  storage buffer           MeshVertexGpu[]
//   16  storage buffer           MeshMaterialGpu[]
//   set 1, binding 0  combined image sampler array (MESH_SHADOW_TEXTURED only), variable count
//                     material base textures, indexed by the flagsAndSlot texture slot
//   push constant  MeshShadowLayerPush, 4 B: layer (0 = A, 1 = B)
//
// Dispatch: one thread per traced receiver, SABERCAT_TILE_SIZE^2 groups over ceil(width / s) x
// ceil(height / s), s = downsample.

#include "light_visibility.slangh"
#include "mesh_shadow_common.slangh"

// Mirrors the host RayShadowMeshParams in src/renderer/mesh_shadow_layout.h. 208 B.
struct RayShadowMeshParams
{
    float4x4 receiverCameraToWorld; // 0
    float4 receiverIntrinsics;      // 64: fx, fy, cx, cy
    float4 lightPositionType;       // 80: xyz position; w = type (0 dir, 1 point, 2 rect)
    float4 lightDirection;          // 96: xyz direction the light travels (Directional)
    float4 lightAxisX;              // 112: xyz axisX * halfWidth (Rect)
    float4 lightAxisY;              // 128: xyz axisY * halfHeight (Rect)
    uint width;                     // 144
    uint height;                    // 148
    uint lightLayer;                // 152: visibility layer of the light ([light][pixel] index)
    uint samplesPerAxis;            // 156
    float lightSize;                // 160: Point: disk radius; Directional: tan(angular radius)
    float normalOffset;             // 164: world units
    float rayLength;                // 168: world units, Directional only
    uint firstSample;               // 172: progressive, first grid sample of this dispatch
    uint sampleCount;               // 176: progressive, how many (n * n = everything)
    float minAlpha;                 // 180: RayCutoffs.minAlpha
    float minTransmittance;         // 184: RayCutoffs.minTransmittance
    uint downsample;                // 188: 1 = every pixel; s = one receiver per s x s block
    float meshShadowBias;           // 192: layer 1 normal offset, relative to dO
    uint pad0;                      // 196
    uint pad1;                      // 200
    uint pad2;                      // 204
};

// Push constant, 4 B.
struct MeshShadowLayerPush
{
    uint layer; // 0: receiver layer A, 1: receiver layer B
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure tlas;
[[vk::binding(1, 0)]] StructuredBuffer<float4> means;
[[vk::binding(2, 0)]] StructuredBuffer<float4> scales;
[[vk::binding(3, 0)]] StructuredBuffer<float4> rotations;
[[vk::binding(4, 0)]] StructuredBuffer<float> opacities;
[[vk::binding(5, 0)]] StructuredBuffer<float4> gNormalDepth;
[[vk::binding(6, 0)]] StructuredBuffer<float4> gMetalAmbientCoverage;
[[vk::binding(7, 0)]] RWTexture2D<float2> opaqueDC;
[[vk::binding(8, 0)]] RWTexture2D<float4> layerB0;
[[vk::binding(9, 0)]] StructuredBuffer<RayShadowMeshParams> paramsBuffer;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> accum;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> lowRes;
[[vk::binding(13, 0)]] StructuredBuffer<MeshShadowGeometryGpu> geometry;
[[vk::binding(14, 0)]] StructuredBuffer<uint> indices;
[[vk::binding(15, 0)]] StructuredBuffer<MeshVertexGpu> vertices;
[[vk::binding(16, 0)]] StructuredBuffer<MeshMaterialGpu> materials;

#ifdef MESH_SHADOW_TEXTURED
[[vk::binding(0, 1)]] Sampler2D meshBaseTextures[];
#endif

[vk::push_constant]
ConstantBuffer<MeshShadowLayerPush> layerPush;

// Alpha of a non-opaque triangle at the material uv (before the alpha mode test). The factor alpha
// times the base texture alpha when the textured variant is built; a material without a texture
// keeps the factor alone.
float meshShadowTriangleAlpha(MeshMaterialGpu mat, float2 uvIn)
{
    float alpha = mat.baseColorFactor.a;
#ifdef MESH_SHADOW_TEXTURED
    if ((mat.flagsAndSlot & kMeshMaterialHasBaseTexture) != 0u)
    {
        const uint slot = mat.flagsAndSlot >> kMeshMaterialTextureSlotShift;
        const float2 uv = meshMaterialUv(mat, uvIn);
        alpha *= meshBaseTextures[NonUniformResourceIndex(slot)].SampleLevel(uv, 0.0f).a;
    }
#endif
    return saturate(alpha);
}

// Direction and length of the ray to emitter sample s of the n x n grid, as emitterSampleTransmittance
// in light_visibility.slangh (the same arithmetic, so the Gaussian-only result matches shadow_rt).
void meshShadowEmitterRay(TraceLight light, float3 P, uint s, uint n, out float3 dir, out float tMax)
{
    const uint type = uint(light.positionType.w + 0.5f);
    const float lightSize = light.sizeLength.x;
    const uint sx = s % n;
    const uint sy = s / n;
    const float u = (float(sx) + 0.5f) / float(n) * 2.0f - 1.0f;
    const float v = (float(sy) + 0.5f) / float(n) * 2.0f - 1.0f;
    if (type == 0u)
    {
        const float3 toLight = -normalize(light.direction.xyz);
        float3 t, b;
        tangentFrame(toLight, t, b);
        dir = normalize(toLight + (u * t + v * b) * lightSize * 0.8862f);
        tMax = light.sizeLength.y;
    }
    else
    {
        float3 S;
        if (type == 1u)
        {
            const float3 toCenter = normalize(light.positionType.xyz - P);
            float3 t, b;
            tangentFrame(toCenter, t, b);
            S = light.positionType.xyz + (u * t + v * b) * lightSize * 0.8862f;
        }
        else
        {
            S = light.positionType.xyz + u * light.axisX.xyz + v * light.axisY.xyz;
        }
        const float3 toS = S - P;
        const float dist = length(toS);
        dir = toS / max(dist, 1e-8f);
        tMax = dist;
    }
}

// Transmittance of the segment P + t dir, t in [0, tMax], through the Gaussians and the non-opaque
// triangles (query 2 of the header comment). tMin is 0, as in shadow_rt.
float meshShadowTransmittance(float3 P, float3 dir, float tMax, RayCutoffs cutoffs)
{
    RayDesc ray;
    ray.Origin = P;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0x05, ray);

    float transmittance = 1.0f;
    while (query.Proceed())
    {
        const uint candidate = query.CandidateType();
        if (candidate == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            const uint i = query.CandidatePrimitiveIndex();
            GaussianRayFrame frame;
            float tPeak, alpha;
            if (!gaussianRayFrame(means[i].xyz, scales[i].xyz, rotations[i], opacities[i], frame)
                || !gaussianRayPeak(frame, P, dir, cutoffs.minAlpha, tPeak, alpha) || tPeak < 0.0f
                || tPeak > tMax)
            {
                continue;
            }
            transmittance *= 1.0f - alpha;
        }
        else if (candidate == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            // The custom index of the instance plus the geometry index picks the record.
            const uint recordIndex = query.CandidateInstanceID() + query.CandidateGeometryIndex();
            const MeshShadowGeometryGpu g = geometry[recordIndex];
            const MeshMaterialGpu mat = materials[g.materialId];
            const uint alphaMode = mat.flagsAndSlot & kMeshMaterialAlphaModeMask;
            if (alphaMode != kMeshAlphaMask && alphaMode != kMeshAlphaBlend)
            {
                continue;
            }
            const float2 uv = meshShadowTriangleUv(indices, vertices, g, query.CandidatePrimitiveIndex(),
                                                   query.CandidateTriangleBarycentrics());
            const float alpha = meshShadowTriangleAlpha(mat, uv);
            if (alphaMode == kMeshAlphaMask)
            {
                if (alpha >= mat.alphaCutoff)
                {
                    transmittance = 0.0f;
                }
            }
            else
            {
                if (alpha < SABERCAT_RAY_MIN_ALPHA)
                {
                    continue;
                }
                transmittance *= 1.0f - alpha;
            }
        }
        else
        {
            continue;
        }
        if (transmittance < cutoffs.minTransmittance)
        {
            transmittance = 0.0f;
            query.Abort();
        }
    }
    return transmittance;
}

// Visibility of emitter sample s from P: query 1 (opaque triangles), then query 2.
float meshShadowSampleVisibility(TraceLight light, float3 P, uint s, uint n, RayCutoffs cutoffs)
{
    float3 dir;
    float tMax;
    meshShadowEmitterRay(light, P, s, n, dir, tMax);

    RayDesc ray;
    ray.Origin = P;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> opaqueQuery;
    opaqueQuery.TraceRayInline(tlas, RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                               0x02, ray);
    while (opaqueQuery.Proceed())
    {
    }
    if (opaqueQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        return 0.0f;
    }
    return meshShadowTransmittance(P, dir, tMax, cutoffs);
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const RayShadowMeshParams p = paramsBuffer[0];
    const uint s = max(p.downsample, 1u);
    const uint lw = (p.width + s - 1u) / s;
    const uint lh = (p.height + s - 1u) / s;
    if (id.x >= lw || id.y >= lh)
    {
        return;
    }
    const uint x = id.x * s;
    const uint y = id.y * s;
    const uint pixelIndex = y * p.width + x;
    const uint index = s == 1u ? p.lightLayer * p.width * p.height + pixelIndex
                               : p.lightLayer * lw * lh + id.y * lw + id.x;
    float result = 1.0f;

    float3 position, N;
    float depth;
    bool valid;
    if (layerPush.layer == 0u)
    {
        valid = meshShadowReceiverA(gNormalDepth[pixelIndex], gMetalAmbientCoverage[pixelIndex].z, x, y,
                                    p.receiverCameraToWorld, p.receiverIntrinsics, position, N, depth);
    }
    else
    {
        valid = meshShadowReceiverB(opaqueDC[int2(x, y)], layerB0[int2(x, y)], x, y, p.receiverCameraToWorld,
                                    p.receiverIntrinsics, position, N, depth);
    }

    if (valid)
    {
        TraceLight light;
        light.positionType = p.lightPositionType;
        light.direction = p.lightDirection;
        light.axisX = p.lightAxisX;
        light.axisY = p.lightAxisY;
        light.sizeLength = float4(p.lightSize, p.rayLength, 0.0f, 0.0f);
        RayCutoffs cutoffs = exactRayCutoffs();
        cutoffs.minAlpha = p.minAlpha;
        cutoffs.minTransmittance = p.minTransmittance;
        const uint n = max(p.samplesPerAxis, 1u);
        const float offset = meshShadowNormalOffset(layerPush.layer, depth, p.normalOffset, p.meshShadowBias);
        const float3 origin = position + N * offset;
        float sum = p.firstSample == 0u ? 0.0f : accum[index];
        for (uint k = p.firstSample; k < p.firstSample + p.sampleCount; ++k)
        {
            sum += meshShadowSampleVisibility(light, origin, k, n, cutoffs);
        }
        accum[index] = sum;
        result = sum / float(p.firstSample + p.sampleCount);
    }
    if (s == 1u)
    {
        visibility[index] = result;
    }
    else
    {
        lowRes[index] = result;
    }
}
