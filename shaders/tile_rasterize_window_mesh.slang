// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Window rasterizer with a triangle layer (PixelWindow and Hybrid, plan 3.1.2,
// 3.1.3): the mesh-aware variant of tile_rasterize_window.slang. The legacy
// kernel is not edited; this file is a copy that adds the opaque stop.
//
// Each entry is classified per pixel by its t* at arrival, the depth the window
// orders by (plan 3.1.2). An entry is front when t* < dO - bias (dO is the
// opaque depth of the pixel, bias the occlusion bias), otherwise behind; a tie
// counts as behind, and with cov = 0 every entry is front.
//   front:  the window of the legacy kernel, unchanged: arrivals insert in
//           (t*, Gaussian index) order, a full window pops its smallest entry
//           and blends it. Once the front walk is done (T < 1e-4), later front
//           entries are ignored and the window is abandoned, not flushed.
//   behind (only when 0 < cov < 1): blended in arrival (list) order, outside the
//           window, with the behind transmittance Tb and weight (1 - cov). The
//           behind walk has its own early-out, so an open behind walk keeps
//           reading the list after the front walk has finished.
// The outputs are, as in tile_rasterize_mesh,
//     S   = C + T*(1-cov)*Cb
//     aS  = (1-T) + T*(1-cov)*(1-Tb)
// written to outputImage (S, aS) and outputDepth (the front depth: the first
// blended front contributor in blend order, else dO where cov > 0, else 0), and
// T to Tf (transmittanceImage). mesh_composite then adds T*O_premul.
//
// Fragments are never staged: Q9 (plan 3.2) refuses the window modes while a
// visible BLEND primitive exists, so the tile lists hold no fragment entries
// (bit 31 of a value word is clear) and this kernel has no fragment binding.
// The host must not run it on a frame whose list has fragment entries.
//
// cov = 0 everywhere (no layer, or an uncovered tile) gives every entry the
// front role, and the behind walk is never run, so the operations are those of
// tile_rasterize_window.slang and S = C, aS = 1 - T, Tf = T.
//
// Shared memory: the legacy window arrays and doneCount, 20484 B, the same for
// every K. The behind blend reads the color of an entry from projected[] on
// the rare edge pixels, so no color is staged.
//
// One workgroup per 16x16 tile, one thread per pixel, as in
// tile_rasterize_window.slang. SABERCAT_SORT_WINDOW is K, one compiled variant
// per window size (tile_rasterize_window_mesh_k8/_k16/_k32).

#include "sort_common.slangh"
#include "mesh_sort_modes_common.slangh"

#ifndef SABERCAT_SORT_WINDOW
#error "tile_rasterize_window_mesh.slang needs -DSABERCAT_SORT_WINDOW=<K>; build it through the sabercat_add_shader_variant calls in shaders/CMakeLists.txt"
#endif

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> sortedValues;   // Gaussian index, tile-major, default order
[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint2> tileRanges;    // per tile: (firstInstance, lastInstance)
// SABERCAT_RAY_FORM_FLOATS floats per Gaussian, indexed index * 12 + k.
[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<float> rayForm;

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

// S and aS, and the front depth. Same encoding as tile_rasterize_window.
[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outputImage;
[[vk::binding(5, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> outputDepth;

// The splat-stop occlusion parameters (MeshLayerParams, 16 B, uniform).
[[vk::binding(SABERCAT_WINDOW_MESH_LAYER_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLayerParams> layer;

// MeshOpaqueDC: x = dO (+inf where nothing is covered), y = cov. Load only, GENERAL layout.
[[vk::binding(SABERCAT_WINDOW_MESH_OPAQUE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

// Front-walk transmittance T per pixel, consumed by mesh_composite.
[[vk::binding(SABERCAT_WINDOW_MESH_TRANSMITTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> transmittanceImage;

// One batch of the tile's candidates, staged cooperatively by the workgroup.
// Only what the contributor test and the ray depth need is staged: the blend
// of a popped or flushed entry re-reads its ProjectedGaussian, which keeps
// the shared-memory footprint near 20 KB for a 256-thread group.
groupshared uint batchIndex[SABERCAT_TILE_THREADS];
groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
// The 12 ray-form floats, as three float4 per Gaussian:
//   batchForm0 = f0..f3, batchForm1 = f4..f7, batchForm2 = f8..f11
// (see rayDepthFromStaged for the unpacking).
groupshared float4 batchForm0[SABERCAT_TILE_THREADS];
groupshared float4 batchForm1[SABERCAT_TILE_THREADS];
groupshared float4 batchForm2[SABERCAT_TILE_THREADS];
// Threads whose front and behind walks are both finished (or that lie outside the
// image). Once every thread has, no later batch can change the output.
groupshared uint doneCount;

// +infinity as a float, without a built-in, so the value is exact in every compiler.
static const float kInfiniteDepth = asfloat(0x7F800000u);

// Strict total order on window entries: t* first, then the Gaussian index as
// the tie-break, so two entries never compare equal and the window order is
// well defined. Matches the reference's (t*, Gaussian index) sort.
bool keyLess(float ta, uint ga, float tb, uint gb)
{
    return ta < tb || (ta == tb && ga < gb);
}

// Peak depth along the pixel ray for the staged Gaussian i. This repeats the
// arithmetic of rayDepthAlongRay (sort_common.slangh) operation for operation,
// because that function reads an SSBO and this one reads the shared copy; the
// two must stay in step, since the sort keys and the window must agree on t*.
float rayDepthFromStaged(uint i, float2 dxdy)
{
    float3 c0 = batchForm0[i].xyz;
    float3 c1 = float3(batchForm0[i].w, batchForm1[i].x, batchForm1[i].y);
    float3 c2 = float3(batchForm1[i].z, batchForm1[i].w, batchForm2[i].x);
    float3 u = batchForm2[i].yzw;

    float3 dp = c0 * dxdy.x + c1 * dxdy.y - c2;
    float dd = dot(dp, dp);
    // Degenerate form (all zeros, or non-finite): the Gaussian's center depth,
    // exactly as rayDepthAlongRay falls back.
    if (!(dd > 0.0f) || !isfinite(dd))
    {
        return batchDepth[i];
    }
    float t = dot(u, dp) / dd;
    return isfinite(t) ? t : batchDepth[i];
}

// Blend one front Gaussian into the pixel's front walk. Called for the popped
// entries and for the final flush; the candidate test already ran on the staged
// copy, and evaluateSplat is deterministic, so a popped entry that contributed at
// arrival contributes again here. Returns true when the front walk is done
// (transmittance below the threshold after this blend).
bool blendGaussian(uint g, float2 pixelPosition, inout float3 accumulated,
                   inout float transmittance, inout float frontDepth, inout bool hasFrontDepth)
{
    ProjectedGaussian splat = projected[g];
    float alpha = 0.0f;
    float gaussian = 0.0f;
    bool clamped = false;
    if (evaluateSplat(pixelPosition, splat.center, splat.conic, splat.alpha, alpha, gaussian, clamped))
    {
        if (!hasFrontDepth)
        {
            frontDepth = splat.depth;
            hasFrontDepth = true;
        }
        accumulated += transmittance * alpha * splat.color;
        transmittance *= (1.0f - alpha);
    }
    return transmittance < 1e-4f;
}

// Blend one behind Gaussian into the behind walk (plan 3.1.3). The alpha is the
// one the contributor test gave on the staged copy, which equals the value
// evaluateSplat gives on projected[g].
void blendBehind(uint g, float alpha, inout float3 behindColor, inout float behindTransmittance,
                 inout bool behindDone)
{
    behindColor += behindTransmittance * alpha * projected[g].color;
    behindTransmittance *= (1.0f - alpha);
    if (behindTransmittance < 1e-4f)
    {
        behindDone = true;
    }
}

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    uint tileId = groupId.y * camera.tilesX + groupId.x;
    uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                        groupId.y * SABERCAT_TILE_SIZE + localId.y);
    const bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    // Pixel centers at integer coordinates, as in tile_rasterize.slang.
    float2 pixelPosition = float2(pixel);
    // Camera-space ray through this pixel, (dx, dy) of d = (dx, dy, -1) --
    // the same parameterization the reference and the sort keys use.
    float2 dxdy = float2((pixelPosition.x - camera.cx) / camera.fx,
                         -(pixelPosition.y - camera.cy) / camera.fy);

    // Opaque layer at this pixel. Outside the image the values are never used.
    float opaqueDepth = kInfiniteDepth;
    float coverage = 0.0f;
    if (inside)
    {
        const float2 opaque = opaqueDC[pixel];
        opaqueDepth = opaque.x;
        coverage = opaque.y;
    }
    // An entry is front when t* < dO - bias (plan 3.1.2). A tie is behind.
    const float frontLimit = opaqueDepth - layer.occlusionDepthBias;
    // The behind walk is needed only for 0 < cov < 1 (plan 3.1.3): with cov = 0 no
    // entry is behind, and with cov = 1 the behind term has weight zero.
    const bool behindNeeded = coverage > 0.0f && coverage < 1.0f;

    uint2 range = tileRanges[tileId];
    uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    // The window: entries sorted ascending by (t*, Gaussian index). Element 0
    // is the smallest, so the pop removes it and a flush walks front to back.
    float bufT[SABERCAT_SORT_WINDOW];
    uint bufG[SABERCAT_SORT_WINDOW];
    uint bufCount = 0;
    for (uint j = 0; j < SABERCAT_SORT_WINDOW; ++j)
    {
        bufT[j] = 0.0f;
        bufG[j] = 0u;
    }

    float3 accumulated = float3(0.0f, 0.0f, 0.0f);   // C
    float transmittance = 1.0f;                      // T
    float frontDepth = 0.0f;
    bool hasFrontDepth = false;
    float3 behindColor = float3(0.0f, 0.0f, 0.0f);   // Cb
    float behindTransmittance = 1.0f;                // Tb
    // Outside the image both walks count as finished.
    bool frontDone = !inside;
    bool behindDone = !inside || !behindNeeded;
    bool reportedDone = false;

    if (linearThread == 0)
    {
        doneCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    if (frontDone && behindDone)
    {
        InterlockedAdd(doneCount, 1);
        reportedDone = true;
    }

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        // Cooperative load: one candidate per thread.
        if (linearThread < batchSize)
        {
            uint g = sortedValues[batchStart + linearThread];
            ProjectedGaussian splat = projected[g];
            batchIndex[linearThread] = g;
            batchCenter[linearThread] = splat.center;
            batchConic[linearThread] = splat.conic;
            batchAlpha[linearThread] = splat.alpha;
            batchDepth[linearThread] = splat.depth;

            uint base = g * SABERCAT_RAY_FORM_FLOATS;
            batchForm0[linearThread] = float4(rayForm[base + 0], rayForm[base + 1],
                                              rayForm[base + 2], rayForm[base + 3]);
            batchForm1[linearThread] = float4(rayForm[base + 4], rayForm[base + 5],
                                              rayForm[base + 6], rayForm[base + 7]);
            batchForm2[linearThread] = float4(rayForm[base + 8], rayForm[base + 9],
                                              rayForm[base + 10], rayForm[base + 11]);
        }
        GroupMemoryBarrierWithGroupSync();

        // A finished pixel never touches its window or its behind walk again. It still
        // reaches the barriers below, so the whole group stays in step.
        if (!(frontDone && behindDone))
        {
            for (uint i = 0; i < batchSize; ++i)
            {
                // Same contributor test as tile_rasterize: non-contributors
                // are skipped and do not enter the window or the behind walk.
                float alpha = 0.0f;
                float gaussian = 0.0f;
                bool clamped = false;
                if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                   alpha, gaussian, clamped))
                {
                    continue;
                }

                float t = rayDepthFromStaged(i, dxdy);
                uint g = batchIndex[i];

                // With cov = 0 every entry is front (plan 3.1.2). Otherwise the
                // classification is the per-pixel t* against dO - bias.
                const bool front = !(coverage > 0.0f) || t < frontLimit;
                if (front)
                {
                    if (!frontDone)
                    {
                        // A full window pops its smallest entry first and blends it,
                        // then the arriving contributor is inserted. Popping before the
                        // insert is what the model does, so the arrival can never pop
                        // itself.
                        if (bufCount == SABERCAT_SORT_WINDOW)
                        {
                            uint popped = bufG[0];
                            for (uint j = 0; j + 1 < bufCount; ++j)
                            {
                                bufT[j] = bufT[j + 1];
                                bufG[j] = bufG[j + 1];
                            }
                            bufCount -= 1;

                            // Done: the window is abandoned, not flushed, and the arriving
                            // entry is not inserted.
                            frontDone = blendGaussian(popped, pixelPosition, accumulated,
                                                      transmittance, frontDepth, hasFrontDepth);
                        }

                        if (!frontDone)
                        {
                            // Insert in ascending order: the new entry goes before the first
                            // entry that compares greater. bufCount < K here, so the shift
                            // below stays in range.
                            uint slot = bufCount;
                            for (uint j = 0; j < bufCount; ++j)
                            {
                                if (keyLess(t, g, bufT[j], bufG[j]))
                                {
                                    slot = j;
                                    break;
                                }
                            }
                            for (uint j = bufCount; j > slot; --j)
                            {
                                bufT[j] = bufT[j - 1];
                                bufG[j] = bufG[j - 1];
                            }
                            bufT[slot] = t;
                            bufG[slot] = g;
                            bufCount += 1;
                        }
                    }
                }
                else if (behindNeeded && !behindDone)
                {
                    blendBehind(g, alpha, behindColor, behindTransmittance, behindDone);
                }

                if (frontDone && behindDone)
                {
                    break;
                }
            }

            if (frontDone && behindDone && !reportedDone)
            {
                InterlockedAdd(doneCount, 1);
                reportedDone = true;
            }
        }

        // Every thread reaches this barrier before the next batch overwrites
        // shared memory, including threads that finished early.
        GroupMemoryBarrierWithGroupSync();

        // The whole tile has collapsed: no later batch can change the output.
        // Every in-image pixel is done here, so no flush is owed either.
        if (doneCount == SABERCAT_TILE_THREADS)
        {
            break;
        }
    }

    // The candidate list ended with the front walk open: flush the window in
    // ascending order, with the same early-out as the pop.
    if (!frontDone)
    {
        for (uint j = 0; j < bufCount; ++j)
        {
            if (blendGaussian(bufG[j], pixelPosition, accumulated, transmittance,
                              frontDepth, hasFrontDepth))
            {
                break;
            }
        }
    }

    if (inside)
    {
        // S and aS (plan 3.1.3). With cov = 0 the behind terms are exact zeros, so these
        // reduce to C and 1 - T.
        const float3 splatColor = accumulated + transmittance * (1.0f - coverage) * behindColor;
        const float splatAlpha = (1.0f - transmittance)
                                 + transmittance * (1.0f - coverage) * (1.0f - behindTransmittance);

        // The front contributor, else dO where something is covered (plan 3.1.3).
        const float layerFrontDepth = hasFrontDepth ? frontDepth
                                      : (coverage > 0.0f ? opaqueDepth : 0.0f);

        outputImage[pixel] = float4(splatColor, splatAlpha);
        outputDepth[pixel] = layerFrontDepth;
        transmittanceImage[pixel] = transmittance;
    }
}
