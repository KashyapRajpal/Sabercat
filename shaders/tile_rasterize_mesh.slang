// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

// Forward splat rasterizer with a triangle layer (plan 3.1.2, 3.1.3): the mesh-aware
// variant of tile_rasterize.slang, used by the Default, Stable and TileRayDepth sort modes
// when a visible mesh layer exists. The structure, bindings 0-8 and the CameraUniforms push
// constant are those of tile_rasterize.slang. The only changes are the two walks and the
// bindings 9-12 below. The legacy kernel is not edited and its SPIR-V is unchanged.
//
// Each entry is front (depth < dO - bias) or behind (otherwise). dO and cov come from the
// opaque layer (opaqueDC, written by mesh_resolve). The walks are:
//     front:  T = 1, C = 0; over front entries; C += T*a*c; T *= 1-a; stop when T < 1e-4
//     behind (only if 0 < cov < 1): Tb = 1, Cb = 0; over behind entries, stop when Tb < 1e-4
// and the outputs are
//     S  = C + T*(1-cov)*Cb
//     aS = (1-T) + T*(1-cov)*(1-Tb)
// S and aS are written to outputImage (and outputBuffer and the depth buffer under
// SAVE_BACKWARD_STATE), in the encoding tile_rasterize uses. T goes to Tf (binding 12).
// mesh_composite then adds T*O_premul, see mesh_composite.slang.
//
// Thread done: frontDone && behindDone. A walk is done when T (or Tb) is below 1e-4, or when
// it is not needed: the behind walk is not needed when cov is 0 or 1. Monotone lists
// (keysMonotone = 1, Default) also end the front walk at the first behind entry, since no
// front entry can follow it. A group that is all done leaves the batch loop, as in
// tile_rasterize.
//
// With cov = 0 everywhere (dO = +inf, the mesh_resolve invariant) every entry is front and
// the behind walk is skipped. The arithmetic and the early-out are then those of
// tile_rasterize, so S = C, aS = 1 - T and Tf = T for every pixel.
//
// Tiles with no covered pixel take that legacy-shaped loop as a whole (a group-uniform flag,
// fast path below): the per-entry depth test, which costs a shared-memory read and two
// branches per entry, is skipped there. That is what keeps the cost of a visible but empty
// mesh at tile_rasterize's cost. Tiles with any coverage run the general walk.
//
// Differentiable state (pixelState, nContrib) follows the front walk only. Backward is
// refused with meshes (plan 3.8). The depth layouts follow plan 3.1.3: n = 1 writes
// D = sum_front T*a*z + T*cov*dO + T*(1-cov)*sum_behind Tb*a*z (unnormalized). n = 2 adds
// the final coverage out.a = aS + T*cov. n = 4 adds frontDepth and 0.
//
// Fragments (P5, plan 3.2). A tile entry whose value word has bit 31 set is a transparent
// fragment, and its low 31 bits index the record buffer (binding 11). A fragment is a
// single-pixel contributor. Its pixel is staged in batchPixel as the tile-local index, and
// only the thread of that pixel applies it. The classification, the walks, the early-outs and
// the outputs are those of the splats, with the fragment's color, alpha and depth
// (z = depth, a = alpha). A fragment is skipped below alpha 1/255, as a splat is.
//
// A frame with no fragments (kMeshLayerHasFragments clear) takes the same code as P4 on every
// tile without coverage. A frame that may have fragments sends such tiles through the general
// loop, which applies a fragment only on its own pixel. Gaussian entries run the same
// operations in both loops.
//
// Shared memory: the P4 arrays (10248 B) plus batchPixel[256] (1024 B), 11272 B in total.

#include "forward_common.slangh"
#include "mesh_common.slangh"

// batchPixel sentinel for a Gaussian entry. A fragment entry stores its tile-local pixel index,
// which is below SABERCAT_TILE_THREADS.
static const uint kMeshSplatEntry = 0xFFFFFFFFu;

[[vk::binding(0, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<ProjectedGaussian> projected;
[[vk::binding(1, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint> sortedValues;   // Gaussian index, tile-major/depth-sorted
[[vk::binding(2, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<uint2> tileRanges;    // per tile: (firstInstance, lastInstance)

[vk::push_constant]
ConstantBuffer<CameraUniforms> camera;

// S and aS. Same encoding as tile_rasterize's outputImage.
[[vk::binding(3, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float4> outputImage;
// frontDepth, as in tile_rasterize (a debug channel).
[[vk::binding(4, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> outputDepth;
// Verification only, as in tile_rasterize.
[[vk::binding(5, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint> batchesFetched;
// (asuint(front T), nContrib), where nContrib counts the front walk only. Written under
// SAVE_BACKWARD_STATE.
[[vk::binding(6, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<uint2> pixelState;
// S and aS as float4, row-major. Written under SAVE_BACKWARD_STATE, as in tile_rasterize.
[[vk::binding(7, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float4> outputBuffer;
// Depth layout of tile_rasterize (n = 1, 2 or 4 floats per pixel), see the header.
[[vk::binding(8, SABERCAT_MESH_FRAME_SET)]]
RWStructuredBuffer<float> outputDepthBuffer;

[[vk::binding(SABERCAT_MESH_RASTER_LAYER_BINDING, SABERCAT_MESH_FRAME_SET)]]
ConstantBuffer<MeshLayerParams> layer;

// MeshOpaqueDC: x = dO (linear view depth, +inf where nothing is covered), y = cov.
// Read with Load only, as a storage image in GENERAL layout, the layout mesh_resolve leaves
// it in. A sampled view would need a usage flag and a layout change on the host.
[[vk::binding(SABERCAT_MESH_RASTER_OPAQUE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float2> opaqueDC;

// Front-walk transmittance T per pixel, consumed by mesh_composite.
[[vk::binding(SABERCAT_MESH_RASTER_TRANSMITTANCE_BINDING, SABERCAT_MESH_FRAME_SET)]]
RWTexture2D<float> transmittanceImage;

// Transparent fragment records (read only), see MeshFragmentGpu in mesh_common.slangh.
[[vk::binding(SABERCAT_MESH_FRAGMENT_BINDING, SABERCAT_MESH_FRAME_SET)]]
StructuredBuffer<MeshFragmentGpu> fragments;

// One batch of Gaussians staged cooperatively by the whole workgroup. For a fragment entry,
// batchColor, batchAlpha and batchDepth hold the fragment's values and batchPixel its
// tile-local pixel. batchCenter and batchConic are not written for it.
groupshared float2 batchCenter[SABERCAT_TILE_THREADS];
groupshared float3 batchConic[SABERCAT_TILE_THREADS];
groupshared float3 batchColor[SABERCAT_TILE_THREADS];
groupshared float batchAlpha[SABERCAT_TILE_THREADS];
groupshared float batchDepth[SABERCAT_TILE_THREADS];
groupshared uint batchPixel[SABERCAT_TILE_THREADS];
// Threads whose walks are finished (or that lie outside the image). Once every thread has
// reported, no later batch can change the tile, so the batch loop stops.
groupshared uint doneCount;
// Nonzero when some pixel of the tile is covered or has a finite dO. Written before the first
// batch barrier and read only after it, so it is group-uniform in the batch loop.
groupshared uint tileHasCoverage;

// +infinity as a float, without a built-in, so the value is exact in every compiler.
static const float kInfiniteDepth = asfloat(0x7F800000u);

[shader("compute")]
[numthreads(SABERCAT_TILE_SIZE, SABERCAT_TILE_SIZE, 1)]
void main(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    uint tileId = groupId.y * camera.tilesX + groupId.x;
    uint2 pixel = uint2(groupId.x * SABERCAT_TILE_SIZE + localId.x,
                        groupId.y * SABERCAT_TILE_SIZE + localId.y);

    // Pixel centers are at integer coordinates, matching the reference
    // rasterizer's grid (NOT offset by half a pixel).
    float2 pixelPosition = float2(pixel);

    uint2 range = tileRanges[tileId];
    uint linearThread = localId.y * SABERCAT_TILE_SIZE + localId.x;

    const bool inside = pixel.x < camera.imageWidth && pixel.y < camera.imageHeight;

    // Opaque layer at this pixel. Outside the image the values are never used.
    float opaqueDepth = kInfiniteDepth;
    float coverage = 0.0f;
    if (inside)
    {
        const float2 opaque = opaqueDC[pixel];
        opaqueDepth = opaque.x;
        coverage = opaque.y;
    }
    // An entry is front when depth < dO - bias (plan 3.1.2). A tie is behind.
    const float frontLimit = opaqueDepth - layer.occlusionDepthBias;
    const bool monotone = layer.keysMonotone != 0u;
    // Group-uniform (a layer parameter): tiles of a frame with fragments take the general loop.
    const bool hasFragments = (layer.flags & kMeshLayerHasFragments) != 0u;
    // The behind walk is needed only for 0 < cov < 1. cov == 0 implies dO == +inf, so no
    // entry is behind when cov == 0. That is why the splat-only result and early-out
    // match tile_rasterize.
    const bool behindNeeded = coverage > 0.0f && coverage < 1.0f;

    float3 accumulated = float3(0.0f, 0.0f, 0.0f);   // C
    float frontDepthSum = 0.0f;                      // sum over front of T*a*z
    float transmittance = 1.0f;                      // T
    float3 behindColor = float3(0.0f, 0.0f, 0.0f);   // Cb
    float behindDepthSum = 0.0f;                     // sum over behind of Tb*a*z
    float behindTransmittance = 1.0f;                // Tb
    float frontDepth = 0.0f;
    bool hasFrontDepth = false;
    uint contributorCount = 0; // nContrib over the front walk, see pixelState
    // Outside the image both walks count as finished.
    bool frontDone = !inside;
    bool behindDone = !inside || !behindNeeded;
    bool reportedDone = false;

    if (linearThread == 0)
    {
        doneCount = 0;
        tileHasCoverage = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // Group-uniform: is any pixel of this tile covered or has a finite dO? Set before the first
    // batch barrier, so every thread sees the final value in the batch loop. If not, every entry
    // is front and no walk needs classifying, so the tile takes the legacy-shaped loop below.
    // This is a separate word rather than a bit of doneCount: a plain read of doneCount in
    // the batch loop would race with its atomic adds.
    if (coverage > 0.0f || opaqueDepth < kInfiniteDepth)
    {
        InterlockedOr(tileHasCoverage, 1u);
    }

    if (frontDone && behindDone)
    {
        InterlockedAdd(doneCount, 1);
        reportedDone = true;
    }

    for (uint batchStart = range.x; batchStart < range.y; batchStart += SABERCAT_TILE_THREADS)
    {
        uint batchSize = min(SABERCAT_TILE_THREADS, range.y - batchStart);

        if (linearThread == 0)
        {
            InterlockedAdd(batchesFetched[tileId], 1);
        }

        // Cooperative load: one entry per thread, a Gaussian or a transparent fragment.
        if (linearThread < batchSize)
        {
            const uint value = sortedValues[batchStart + linearThread];
            if ((value & kMeshFragmentValueBit) != 0u)
            {
                const MeshFragmentGpu f = fragments[value & kMeshFragmentIndexMask];
                const uint pixelIndex = f.pixel;
                const uint fx = pixelIndex % camera.imageWidth;
                const uint fy = pixelIndex / camera.imageWidth;
                batchPixel[linearThread] = (fy & (SABERCAT_TILE_SIZE - 1)) * SABERCAT_TILE_SIZE
                                           + (fx & (SABERCAT_TILE_SIZE - 1));
                batchColor[linearThread] = meshFragmentRgb(f);
                batchAlpha[linearThread] = meshFragmentAlpha(f);
                batchDepth[linearThread] = f.depth;
            }
            else
            {
                ProjectedGaussian g = projected[value];
                batchPixel[linearThread] = kMeshSplatEntry;
                batchCenter[linearThread] = g.center;
                batchConic[linearThread] = g.conic;
                batchColor[linearThread] = g.color;
                batchAlpha[linearThread] = g.alpha;
                batchDepth[linearThread] = g.depth;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (!(frontDone && behindDone))
        {
            // Fast path, only for frames without fragments (see the kMeshLayerHasFragments note).
            if (tileHasCoverage == 0u && !hasFragments)
            {
                // Fast path: no pixel of the tile is covered (cov 0 and dO +inf everywhere), so
                // every entry is front: depth < +inf holds for every projected entry, which
                // forward_common's depth test (depth > SABERCAT_MIN_DEPTH) guarantees for finite
                // scenes. The classification, the monotone test and the behind walk cannot
                // change anything here, so the loop is tile_rasterize's, operation for
                // operation, and its output is bit-identical to it. The per-entry depth read
                // and the extra checks are what make the general loop slower.
                for (uint i = 0; i < batchSize; ++i)
                {
                    float alpha = 0.0f;
                    float gaussian = 0.0f;
                    bool clamped = false;
                    if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                       alpha, gaussian, clamped))
                    {
                        continue;
                    }
                    contributorCount = batchStart - range.x + i + 1;

                    if (!hasFrontDepth)
                    {
                        frontDepth = batchDepth[i];
                        hasFrontDepth = true;
                    }

                    accumulated += transmittance * alpha * batchColor[i];
                    frontDepthSum += transmittance * alpha * batchDepth[i];
                    transmittance *= (1.0f - alpha);

                    if (transmittance < 1e-4f)
                    {
                        frontDone = true;
                        break;
                    }
                }
            }
            else
            {
                for (uint i = 0; i < batchSize; ++i)
                {
                    // Monotone lists: once an entry is behind, every later entry is too, so the
                    // front walk is finished even if its T is still above the threshold.
                    const bool front = batchDepth[i] < frontLimit;
                    if (monotone && !front)
                    {
                        frontDone = true;
                    }
                    if (frontDone && behindDone)
                    {
                        break;
                    }

                    // A Gaussian is evaluated by evaluateSplat, shared with backward_rasterize
                    // (forward_common.slangh), so both passes skip exactly the same (pixel, Gaussian)
                    // pairs. A fragment is evaluated at its own pixel only, with its stored alpha.
                    float alpha = 0.0f;
                    const uint entryPixel = batchPixel[i];
                    if (entryPixel == kMeshSplatEntry)
                    {
                        float gaussian = 0.0f;
                        bool clamped = false;
                        if (!evaluateSplat(pixelPosition, batchCenter[i], batchConic[i], batchAlpha[i],
                                           alpha, gaussian, clamped))
                        {
                            continue;
                        }
                    }
                    else
                    {
                        if (entryPixel != linearThread)
                        {
                            continue;
                        }
                        alpha = batchAlpha[i];
                        if (!(alpha >= 1.0f / 255.0f))
                        {
                            continue;
                        }
                    }

                    if (front)
                    {
                        if (!frontDone)
                        {
                            contributorCount = batchStart - range.x + i + 1;

                            if (!hasFrontDepth)
                            {
                                frontDepth = batchDepth[i];
                                hasFrontDepth = true;
                            }

                            accumulated += transmittance * alpha * batchColor[i];
                            frontDepthSum += transmittance * alpha * batchDepth[i];
                            transmittance *= (1.0f - alpha);

                            if (transmittance < 1e-4f)
                            {
                                frontDone = true;
                            }
                        }
                    }
                    else if (!behindDone)
                    {
                        behindColor += behindTransmittance * alpha * batchColor[i];
                        behindDepthSum += behindTransmittance * alpha * batchDepth[i];
                        behindTransmittance *= (1.0f - alpha);

                        if (behindTransmittance < 1e-4f)
                        {
                            behindDone = true;
                        }
                    }

                    if (frontDone && behindDone)
                    {
                        break;
                    }
                }
            }

            if (frontDone && behindDone && !reportedDone)
            {
                InterlockedAdd(doneCount, 1);
                reportedDone = true;
            }
        }

        // Every thread must reach this barrier before the next batch overwrites shared memory.
        GroupMemoryBarrierWithGroupSync();

        // Every thread's doneCount report for this batch is visible past the barrier above.
        if (doneCount == SABERCAT_TILE_THREADS)
        {
            break;
        }
    }

    if (inside)
    {
        // S and aS (plan 3.1.3). With cov = 0 the behind terms are exact zeros, so these
        // reduce to C and 1 - T bit for bit.
        const float3 splatColor = accumulated + transmittance * (1.0f - coverage) * behindColor;
        const float splatAlpha = (1.0f - transmittance)
                                 + transmittance * (1.0f - coverage) * (1.0f - behindTransmittance);

        // The front contributor, else dO where something is covered. With cov = 0 and no front
        // contributor there is no behind contributor either, so the result is 0.
        const float layerFrontDepth = hasFrontDepth ? frontDepth
                                      : (coverage > 0.0f ? opaqueDepth : 0.0f);

        // D (plan 3.1.3). The dO term is skipped when cov = 0 so that +inf never multiplies 0.
        float depthOut = frontDepthSum;
        if (coverage > 0.0f)
        {
            depthOut += transmittance * coverage * opaqueDepth;
        }
        if (behindNeeded)
        {
            depthOut += transmittance * (1.0f - coverage) * behindDepthSum;
        }

        const float4 color = float4(splatColor, splatAlpha);
        outputImage[pixel] = color;
        outputDepth[pixel] = layerFrontDepth;
        transmittanceImage[pixel] = transmittance;

        if ((camera.renderFlags & SABERCAT_RENDER_FLAG_SAVE_BACKWARD_STATE) != 0)
        {
            const uint pixelIndex = pixel.y * camera.imageWidth + pixel.x;
            pixelState[pixelIndex] = uint2(asuint(transmittance), contributorCount);
            outputBuffer[pixelIndex] = color;

            const uint depthFloats = (camera.renderFlags >> SABERCAT_RENDER_FLAG_DEPTH_FLOATS_SHIFT)
                                     & SABERCAT_RENDER_FLAG_DEPTH_FLOATS_MASK;
            if (depthFloats > 0)
            {
                // Final coverage out.a = aS + T*cov, which mesh_composite produces in the
                // buffer (plan 3.1.3). It is written here so the depth layout matches.
                const float finalAlpha = splatAlpha + transmittance * coverage;
                const uint base = pixelIndex * depthFloats;
                outputDepthBuffer[base] = depthOut;
                if (depthFloats >= 2)
                {
                    outputDepthBuffer[base + 1] = finalAlpha;
                }
                if (depthFloats == 4)
                {
                    outputDepthBuffer[base + 2] = layerFrontDepth;
                    outputDepthBuffer[base + 3] = 0.0f;
                }
            }
        }
    }
}
