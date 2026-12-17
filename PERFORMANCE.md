# Performance

This document lists the design decisions that shape Sabercat's performance.
For each one it states what the code does now. Where the code does not follow
a rule yet, the entry says so.

The hot paths are the forward rasterizer, the radix sort and the backward
gradient pass. They are GPU compute bound. The module-level details are in
[docs/architecture.md](docs/architecture.md).

---

## Design rules

### 1. Struct-of-arrays data

**Rule.** Large datasets are stored as one buffer or vector per attribute. Both
GPU streams and host arrays follow this rule.

**Status: implemented.** `GaussianCloud` keeps parallel vectors (positions,
scales, rotations, SH, opacities, optional relight streams). Each GPU stream is
its own buffer, and each kernel binds one storage buffer per stream.

### 2. Forward and backward are pure operations

**Rule.** `forward()` and `backward()` read and write GPU buffers. They keep no
training state, and the library contains no loss, optimizer or densification.

**Status: implemented.** `Renderer::forward()` and `Renderer::backward()` take
buffers or handles. The C ABI (`sabercat_c`) exposes the same operations.

### 3. Per-frame resources are duplicated per frame in flight

**Rule.** Command buffers, semaphores and fences are duplicated so the CPU can
record one frame while the GPU runs the previous one.

**Status: implemented for the window path.** `Renderer` keeps two
`FrameContext` entries, each with a command pool, a command buffer, a pair of
semaphores and a fence. The debug visualizer keeps one output image per frame
in flight. `ForwardPass` submits and waits inside each call, so it does not
need duplicating.

### 4. Command recording on multiple threads

**Rule.** Command pools are not shared between threads. Large passes record
in parallel.

**Status: not implemented.** Recording happens on the calling thread, from one
pool per frame in flight. There are no secondary command buffers and no job
system. CPU parallelism is in the loaders and in the layer transform, through
`parallelFor()` (`include/sabercat/parallel_for.h`).

### 5. Async compute on a separate queue

**Rule.** Independent GPU work runs on a separate queue. Synchronization uses
timeline semaphores.

**Status: partly implemented.**

- Every compute pass runs on `Device::submitQueue()`, which is a dedicated
  compute queue when the GPU has one. Only presentation uses the graphics
  queue.
- Synchronization uses fences for host waits and binary semaphores for the
  swapchain. Timeline semaphores are not used.
- Work on the compute queue is ordered by global barriers, not by semaphores
  (see architecture.md, section 10).

### 6. Capability detection and gating

**Rule.** The device reports the performance-relevant features it has. Kernels
and host code choose their path from those reports. Cooperative matrix and
vector support is detected for later use. Calls to Vulkan stay behind a thin
seam, so another graphics API could be added later.

**Status: partly implemented.** `DeviceFeatures` reports subgroup size and
operations, the 16-bit and int8 features, buffer device address, and the
cooperative extensions. The cooperative extensions are detected only.
There is no RHI seam. The passes call Vulkan directly.

### 7. Precision and atomics

**Rule.** Choose the storage precision for each buffer. Gradient accumulation
uses fp32 atomics.

**Status: partly implemented.** All stored values are fp32. Gradient
accumulation uses plain fp32 `InterlockedAdd`, nine (ten with a depth
gradient) per (pixel, Gaussian) pair. The fp16 features are enabled when supported, but no kernel uses fp16
storage.

### 8. Reserved temporal dimension

**Rule.** The Gaussian schema reserves room for per-Gaussian time, so 4D
Gaussians can be added without changing buffer layouts.

**Status: partly implemented.** `GaussianCloud::times()` is reserved. It is
not uploaded to the GPU, and no kernel reads time.

### 9. Central launch configuration

**Rule.** Tile size, workgroup size, radix digit width and similar constants
are defined once, for both host and shader code.

**Status: implemented.** `shaders/config.slangh` holds the constants and
`include/sabercat/render_config.h` exports them to C++. Stream strides are
defined there as well.

### 10. Memory

**Rule.** Allocations are sub-allocated from pooled blocks. Streaming uploads
reuse a persistent staging ring. Buffer device addresses are enabled.

**Status: partly implemented.**

- VMA sub-allocates every buffer and image (`Device::allocator()`).
- There is no persistent staging ring. `Buffer::upload()` creates a temporary
  staging buffer for each call. Uploads happen at load time or when a parameter
  changes, not per frame.
- Buffer device address is enabled when the GPU supports it. Ray tracing requires it. Bindless
  descriptors are not used.

### 11. Borrowed device and buffers

**Rule.** Passes take buffer views and a context view. They never take
ownership. A host can own the device and the Gaussian buffers and lend them to
the renderer.

**Status: implemented.** `DeviceRequirements` and `Device::adopt()` support
the borrowed model. `Renderer::borrowGaussians()` takes host buffers. All
passes bind views with their offsets. Only `Device` calls `vkCreateInstance`
and `vkCreateDevice`.

---

## Priority

| Lever | Impact here | Status |
| --- | --- | --- |
| Subgroup ops and shared memory in the sort and tile blending | High | Shared memory used. Subgroup operations are not used yet |
| Struct-of-arrays with coalesced access | High | Implemented |
| Frames in flight and async compute | Medium | Frames in flight implemented. Compute queue used for all work |
| CPU job system and per-thread pools | Medium | Not implemented. Loaders use `parallelFor()` |
| fp16 storage and fp32 atomic gradients | Medium | fp32 atomics implemented. fp16 not used |
| Cooperative vector and matrix | Low for the core | Detected only |
| CPU SIMD for parsing | Low to medium | SSE2 quaternion normalization. The rest is scalar |

Design rules 1 to 6 and 11 are the ones that force a rewrite when they are
missing. Rules 7 to 10 are cheap to add later.

---

## Measured results

Hardware: NVIDIA RTX 5070 Ti, Windows, Release build unless stated. The
sections of [docs/architecture.md](docs/architecture.md) give the method and
the context for each number.

| Operation | Scene | Result |
| --- | --- | --- |
| Forward pass, 1280x720 | bonsai-7k.ply, 1.16M Gaussians | 8.6-8.8 ms mean (median 8.5 ms, p95 about 11.7 ms); rasterization 6.4 ms of that |
| Forward pass before the single-submission change | same | 33-139 ms |
| Radix digit-offset scan before the change | same | about 117 ms per frame |
| PLY parse | 300k synthetic Gaussians | about 33 ms |
| PLY upload | 300k synthetic Gaussians | about 29 ms |
| Lit frame, PCSS and ray-traced shadows | bonsai-7k.ply, 96x96 | 70 ms and 54 ms |
| Ray-traced shadows, full frame | cluster XXL, 3.51M Gaussians, two lights, 4x4 rays | about 1.3-1.5 s (was 2.7 s) |
| Ray-traced shadows, unchanged frame | same | 43 ms |
| Ray-traced shadows, progressive | same | 95-120 ms per frame for 16 frames |
| Ray-traced shadows, fast setting | same | 6.8-8.6 times faster, mean error 0.085 |
| Acceleration structure build and refit | bonsai, 1M Gaussians | build 3-7 ms, refit about 1 ms |
| Ray throughput | bonsai; XXL | 35-57 Mrays/s on bonsai; 5-7 Mrays/s on XXL before the structure reuse and frame cache |
| Baked visibility | bonsai-7k.ply, 256 directions | 9.9 s, 36 submissions of about 276 ms |
| Project save and load | cluster XXL | 1.01 s and 1.23 s |
| PLY export | cluster XXL | 0.63 s |
| GLB export | cluster XXL | 1.29 s |
| Scene rebuild from layers | cluster XXL | 765 ms |

Measured and not adopted:

- An occlusion cull based on the previous frame. Only 3.5% of instances are
  cullable, so the gain is about 0.06 ms per frame.
- Oriented octahedron proxies for ray-traced shadows. They were 2.4 to 5 times
  slower to trace and 3 to 10 times slower to build.

## Hybrid rendering (1.2.0)

Variable rate shading (`MeshRenderSettings::shadingRate`, plan 6 and 8.10 P8), for lit and unlit frames
and for SortedLists and WeightedOIT frames. Hardware: NVIDIA GeForce RTX 5070 Ti (`vendor 0x10de, device
0x2c05, driver 0x98960000`, as the benchmark prints it), Windows 11, Release build, 1920x1080. Each row is
200 measured frames after 10 warm-up frames, from three fresh processes; within each process the Off and
Adaptive runs alternate. The table gives the median of the three process medians, and the range (the lowest
and highest of the three process medians) in brackets. All times are milliseconds.

Commands (from the worktree root, `build` configured for Release), each with `--size 1920x1080 --frames 200
--warmup 10`:

```
sabercat_hybrid_bench --mesh generated:grid:1000000 --msaa 1 [--lit] --vrs off      --tau 0.05
sabercat_hybrid_bench --mesh generated:grid:1000000 --msaa 1 [--lit] --vrs adaptive --tau 0.05
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --mesh generated:grid:1000000 --msaa 1 [--lit] --vrs off      --tau 0.05
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --mesh generated:grid:1000000 --msaa 1 [--lit] --vrs adaptive --tau 0.05
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --mesh generated:grid:1000000 --msaa 4 [--lit] --vrs off      --tau 0.05
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --mesh generated:grid:1000000 --msaa 4 [--lit] --vrs adaptive --tau 0.05
```

The mesh is a closed UV sphere of 1,000,000 triangles (500 rings, 1000 segments). Its first half is textured
with a 256 by 256 checker of one-texel cells, repeated 64 times around the sphere, and its second half is
flat; all its materials are opaque, so the benchmark has no MASK surface. `--lit` lights it with one
directional sun (intensity 2) and the sky SH environment, Lit output, and shadows off, so the timed passes
are the color passes and not the shadow passes. Alone, the sphere sits at the origin with radius 1. Inside
the fog it sits at the focus center of bonsai-7k with 0.35 of the focus radius.

| Benchmark | Light | Adaptive | colorPass | rateImage | total (GPU sum) | wall (CPU) |
| --- | --- | --- | --- | --- | --- | --- |
| Alone, 1x | unlit | off | 0.0613 [0.0611-0.0615] | - | 0.1082 [0.1076-0.1086] | 0.3080 [0.3073-0.3141] |
| Alone, 1x | unlit | tau 0.05 | 0.0538 [0.0530-0.0542] | 0.0249 | 0.1869 [0.1868-0.1872] | 0.6673 [0.6401-0.6856] |
| Alone, 1x | lit | off | 0.1643 [0.1637-0.1643] | - | 0.1352 [0.1348-0.1354] | 1.1614 [1.1511-1.1854] |
| Alone, 1x | lit | tau 0.05 | 0.1532 [0.1532-0.1536] | 0.0250 | 0.3122 [0.3120-0.3130] | 1.5868 [1.5727-1.6233] |
| Fog, 1x | unlit | off | 0.0582 [0.0581-0.0583] | - | 0.1601 [0.1597-0.1609] | 5.0564 [5.0438-5.1593] |
| Fog, 1x | unlit | tau 0.05 | 0.0519 [0.0518-0.0519] | 0.0581 | 0.2432 [0.2423-0.2433] | 5.4484 [5.4339-5.5345] |
| Fog, 1x | lit | off | 0.1095 [0.1094-0.1096] | - | 0.1606 [0.1600-0.1609] | 8.1381 [8.1197-8.2912] |
| Fog, 1x | lit | tau 0.05 | 0.1014 [0.1013-0.1018] | 0.0581 | 0.3152 [0.3139-0.3152] | 8.8299 [8.7640-8.8599] |
| Fog, 4x | unlit | off | 0.1011 [0.1010-0.1011] | - | 0.2026 [0.2021-0.2026] | 5.1730 [5.0848-5.1939] |
| Fog, 4x | unlit | tau 0.05 | 0.0836 [0.0835-0.0838] | 0.0582 | 0.3093 [0.3089-0.3097] | 5.6162 [5.5161-5.6457] |
| Fog, 4x | lit | off | 0.2871 [0.2867-0.2873] | - | 0.2030 [0.2029-0.2030] | 8.5163 [8.4517-8.5332] |
| Fog, 4x | lit | tau 0.05 | 0.2549 [0.2538-0.2549] | 0.0582 | 0.5015 [0.4985-0.5017] | 9.0467 [9.0259-9.1044] |

In an Off frame the total leaves out the color pass (it would repeat the opaque draw), so for the lit Off rows
the GPU sum does not include the lit opaque draw. colorPass is the comparable figure: the unlit and lit color
draws of the frame. The unlit Off rows reproduce the earlier unlit measurement within 1% (alone colorPass
0.0607 then, 0.0613 now; fog 4x 0.1007 then, 0.1011 now).

Changes against Off (medians):

- Color pass: -12.2% (alone, unlit), -6.8% (alone, lit), -10.8% (fog 1x, unlit), -7.4% (fog 1x, lit),
  -17.3% (fog 4x, unlit), -11.2% (fog 4x, lit).
- Wall time per frame: +117% (alone, unlit), +37% (alone, lit), +7.8% (fog 1x, unlit), +8.5% (fog 1x,
  lit), +8.6% (fog 4x, unlit), +6.2% (fog 4x, lit).
- Rate texels of the last Adaptive frame (8160 at 16x16): alone, 3280 at 4x4 and none at 2x2 (lit and unlit);
  fog 1x, 7667 at 4x4 and 12 at 2x2 (lit and unlit); fog 4x, 7678 at 2x2 and none at 4x4 (lit and unlit).

Gates (plan section 6):

- G1 correctness: PASSED. `mesh_vrs_test` has 261 checks and 0 failures in Debug (0 `[validation]` lines)
  and in Release. Adaptive at tau 1e-6 is bit-identical to Off for the image (unlit and lit, WeightedOIT,
  MSAA 1 and 4, resize, a BLEND pane, and a MASK surface with holes), the lit layer B planes, emission and
  Tf are identical, the opaque depth and coverage match Off for every tau, and the max error is within tau
  (unlit and WeightedOIT) and within tau + 1e-3 (lit). The largest errors measured at tau 1.0 on the textured
  background are 0.699 (unlit, bound 1.00) and 0.418 (lit, bound 1.001); with fog at tau 0.02 the lit error
  is 3.0e-5 to 3.5e-5 (bound 0.021).
- G2 benefit: NOT MET on any of the six rows. The largest color-pass drop is 17.3% (fog 4x, unlit), below the
  20% bar, and no row is 5% or more faster in the whole frame: the wall time is 6% to 117% higher and the
  GPU sum is higher as well.
- G3 Viewer default: NOT MET (G2 holds on 0 of 3 benchmarks). The Viewer default stays Off. Adaptive stays an
  opt-in feature, measured slower or neutral on these benchmarks.

Where the rate image coarsens lit texels. The weight of a covered texel is Tf times cov, and the opaque
color enters the composite only through that weight. Where the mesh is seen through nothing (Tf = 1), every
covered texel has weight 1 and stays 1x1: the alone rows coarsen no covered texel at tau 0.05, and their
3280 4x4 texels are uncovered background. Where splats lie in front and make Tf small, covered texels coarsen
(fog rows). The counter does not separate covered texels from uncovered ones, so the covered count was not
measured separately. A texel where the prepass kept a MASK fragment is always 1x1, whatever its weight, so a
MASK discard is decided at the same pixel as in the prepass (no MASK surface is in these benchmarks, so the
rule costs nothing here). The lit error stayed inside the bound at every tau tested, so no lit restriction on
coarsening was needed.

Why it does not pay off in 1.2. Adaptive adds a prepass, the rate build (0.025 ms alone, 0.058 ms with fog),
a second draw of every triangle (the shaded pass, and for a lit frame the lit shaded pass) and the lit
resolve. Each pass is its own waited submission. The coarse texels save fragment work only where the mesh is
covered and the splat transmittance is small, which is a small part of the color pass. The wall time is
larger than the GPU stage sum: the alone unlit case adds 0.36 ms to the wall time but 0.08 ms to the GPU sum,
and the lit alone case adds 0.42 ms to the wall time and 0.18 ms to the GPU sum. The rest is CPU recording
and the submit and wait overhead, which the stage timers do not cover, and it was not measured separately.
The color pass itself (about 0.06 ms unlit and 0.16 ms lit, alone) was not split into vertex and fragment
cost.

WeightedOIT and Adaptive are measured for correctness only (G1). The Stochastic sort and a Differentiable
forward stay Off in 1.2 and report shadingRateActive 0. The rate image of a WeightedOIT frame uses Tf times
R times Tm times cov, where R is the resolved revealage and Tm the middle transmittance.

### Splat-only regression check (1.2.0)

Question: does the 1.2 splat forward pass, with no meshes loaded, cost the same as 1.1.0 (plan 9.2: at most 1%
slower). Hardware: NVIDIA GeForce RTX 5070 Ti (`vendor 0x10de, device 0x2c05, driver 0x98960000`), Windows 11,
Release. Scene: `assets/bonsai-7k.ply` (1,157,141 Gaussians), Default sort, 200 measured frames after 10 warm-up,
five fresh processes per size. Commands (the 1.2 tree is the worktree build; the 1.1.0 tree is `git archive
f3ade96` extracted out of tree and built with the same bench source, its mesh mode removed, which does not touch
the splat path):

```
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --size 1280x720 --frames 200 --warmup 10 --sort default --json <out>
sabercat_hybrid_bench --scene assets/bonsai-7k.ply --size 1920x1080 --frames 200 --warmup 10 --sort default --json <out>
```

Each cell is the median of the five per-process means, with the min to max of the five in brackets (ms):

| Size | Tree | total | wall (CPU) | rasterize | sort | project |
| --- | --- | --- | --- | --- | --- | --- |
| 1280x720 | 1.2.0 | 7.700 [7.680-7.709] | 8.288 [8.267-8.333] | 5.536 [5.519-5.542] | 1.425 [1.425-1.429] | 0.558 [0.558-0.560] |
| 1280x720 | 1.1.0 | 7.701 [7.694-7.708] | 8.302 [8.270-8.308] | 5.539 [5.532-5.545] | 1.427 [1.424-1.427] | 0.557 [0.556-0.559] |
| 1920x1080 | 1.2.0 | 6.637 [6.629-6.643] | 7.184 [7.148-7.221] | 4.014 [4.006-4.019] | 1.840 [1.840-1.842] | 0.562 [0.560-0.563] |
| 1920x1080 | 1.1.0 | 6.629 [6.619-6.656] | 7.212 [7.180-7.249] | 4.010 [3.997-4.034] | 1.839 [1.839-1.841] | 0.560 [0.560-0.563] |

Result: 1.2.0 is within the 1% criterion. The median total differs by -0.01% at 1280x720 and +0.12% at 1920x1080;
the median wall time differs by -0.17% and -0.39%. Run-to-run spread of the total mean across the five fresh
processes is 0.4% at 1280x720 and 0.2% at 1920x1080 (the P0 first-run variance of 7.5% did not recur). The
1.1.0 binary measured today gives 8.30 ms wall at 1280x720, not the 8.6-8.8 ms recorded in the table above, so
that figure is not reproduced by either tree; the comparison above is between the two trees on this machine.
The 1920x1080 splat forward measured faster than 1280x720 on both trees; the cause was not investigated.

### Plan 9.2 performance targets (1.2.0)

Mesh rows: the generated UV sphere of 1,000,000 triangles (half of it checker-textured; the bench has no
untextured-only option), the mesh alone with no splats, `hybrid_bench --mesh generated:grid:1000000 --msaa N
[--lit] --size WxH --frames 200 --warmup 10`, three fresh processes, median of the three per-process medians,
[range] the lowest and highest of those medians, times in ms. Rows marked ledger are the values recorded
earlier in this section or in the plan ledger and were not re-measured in P12.

| Item (plan 9.2) | Size | Measured | Target | Result |
| --- | --- | --- | --- | --- |
| Opaque pass, 1M triangles, unlit, 1x (`opaque`) | 960x540 | 0.0427 [0.0427-0.0427] | <= 0.6 | pass |
| | 1920x1080 | 0.0611 [0.0610-0.0613] | <= 1.0 | pass |
| Opaque pass, 1M triangles, unlit, 4x MSAA (`opaque`) | 960x540 | 0.0661 [0.0661-0.0661] | <= 0.9 | pass |
| | 1920x1080 | 0.1543 [0.1540-0.1544] | <= 1.6 | pass |
| Lit G-buffer with base texture, 1x (`colorPass`) | 960x540 | 0.0942 [0.0941-0.0943] | <= 0.9 | pass |
| | 1920x1080 | 0.1636 [0.1636-0.1637] | <= 1.6 | pass |
| `mesh_resolve` plus `mesh_composite`, unlit 1x (`resolve` + `composite`) | 960x540 | 0.0069 + 0.0111 = 0.018 | <= 0.1 | pass |
| | 1920x1080 | 0.0192 + 0.0291 = 0.048 | <= 0.3 | pass |
| Splat rasterize, 50% occluded by a front mesh, Default (ratio to splat-only) | 1280x720 | 0.621 (ledger, P4) | <= 0.65 | pass |
| | 1920x1080 | not measured | same | not measured |
| Transparent merge, 0.5M fragments (ledger, P8-C) | 960x540 | 1.17-1.23 ms per 1M at 1080p, so about 0.6 ms for 0.5M (estimate) | <= 1.2 | pass (estimate) |
| Transparent merge, 2M fragments (ledger, P8-C) | 1920x1080 | 2.44-2.56 | <= 4 | pass |
| WeightedOIT, 2M fragments (ledger, P5b) | 1920x1080 | 0.062 | <= 1.5 | pass |
| WeightedOIT, 0.5M fragments | 960x540 | not measured | <= 0.6 | not measured |
| Splat-only forward with meshes not loaded (vs 1.1.0) | 1280x720 / 1920x1080 | -0.01% / +0.12% (total, medians) | <= 1% slower | pass |
| BLAS build, 1M triangles (ledger, P7, Release wall clock) | - | 4.16-4.37 | <= 10 | pass |
| TLAS rebuild, 6 instances (ledger, P7) | - | 0.73-0.81 wall; 0.255 internal GPU build time (P7-V, Debug host) | <= 0.1 | MISS, 7-8x on wall, 2.5x on the internal figure. The wall time includes host submission and the wait; the TLAS build has no GPU timestamp hook, so the GPU time was not re-measured in P12 |
| OBJ parse, 1M triangles (`sabercat_mesh_io_test` Release) | - | 0.306 s | <= 1.5 s | pass |
| GLB read, 1M triangles (`sabercat_mesh_io_test` Release) | - | 0.072 s | <= 0.3 s | pass |

Only the TLAS rebuild misses its target by more than 1.5x. Every other row with a measured value is within its
target. The opaque figures are the GPU timestamp intervals the bench reports (about 23 billion triangles per
second at 960x540 with back faces culled); they were not cross-checked by a second timing method.