# Testing

This page covers the wider scene suite: a test that runs your own captures and meshes through
the Viewer path. The other tests are described in [building.md](building.md#tests).

## The scene suite

`examples/scene_suite_test` (the `scene_suite_test` entry in ctest, label `gpu`) runs a suite of
scenes that you supply. The repository holds no scene content: `assets/` is git-ignored, and a
suite is not committed or redistributed. Without a suite the test prints `[SKIP] no scene suite`
and exits with code 77, which ctest reports as skipped.

### Where the suite is

The program looks for the suite in this order:

1. `SABERCAT_SCENE_SUITE`: the path to a `suite.json`, or a folder that holds one. An empty
   value counts as unset. A path that does not exist fails the run.
2. `assets/scene-suite/suite.json` under the repository root.

Relative paths in `suite.json` are relative to the folder that holds the file.

### Running it

Build the examples as usual (see [building.md](building.md)), then:

```sh
ctest --test-dir build -C Debug -L gpu -R scene_suite_test --output-on-failure
```

or run the program directly from the repository root, with the suite supplied through the
environment:

```sh
SABERCAT_SCENE_SUITE=/path/to/suite build/examples/scene_suite_test/Debug/sabercat_scene_suite_test
```

Options:

| Option | Meaning |
|---|---|
| `--record` | Writes `baseline.json` beside the suite (see the baseline workflow below). |
| `--report <path>` | Where the JSON timing report goes. The default is `scene_suite_report.json` in the current directory. Under ctest the report goes to `<build>/tests/scene_suite/report.json`. |

Exit codes: 0 when every check passes, 1 when any check fails, 77 when no suite is supplied.

The Debug run must print no `[validation]` lines. ctest enforces this with
`FAIL_REGULAR_EXPRESSION`, as it does for every gpu test. The program does not read the
validation output itself.

Under ctest the test runs with a timeout of 900 seconds, which is the same limit the other gpu
tests use.

## The suite file

`suite.json` is either an array of scene entries, or an object with a `scenes` array:

```json
{
  "scenes": [
    {
      "name": "garden_capture",
      "path": "captures/garden.spz",
      "sizes": [[960, 540], [1920, 1080]],
      "poses": 8,
      "sortModes": ["Default"],
      "lit": false,
      "frames": 20
    },
    {
      "name": "bench_with_mesh",
      "path": "captures/bench.ply",
      "meshes": [
        {
          "path": "meshes/table.glb",
          "transform": [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0.5, 0, -1.2, 1]
        },
        "meshes/cup.obj"
      ],
      "lit": true,
      "frames": 10
    }
  ]
}
```

### Field reference

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | required | The scene's name. Unique within the suite. It is the first part of every baseline key and of every drift message. |
| `path` | string | required | The splat scene. Any splat format `loadScene` reads: `.ply`, `.splat`, `.spz`, `.gltf` or `.glb` (KHR_gaussian_splatting), cloud-v1 `manifest.json`, `.ksplat` and `.sog`. A missing file fails the run and names the path. |
| `meshes` | array | none | Triangle meshes placed with the scene. Each item is a path string, or an object with `path` and an optional `transform`. Paths are `.obj` (with its MTL and textures), `.gltf` or `.glb`. A missing mesh file fails the run. |
| `meshes[].transform` | array of 16 numbers | identity | A 4x4 matrix, column-major (the first four numbers are the first column). It is applied on top of each instance's own transform, so a glTF node transform is kept. Every number must be finite. |
| `sizes` | array of `[width, height]` | `[[960, 540], [1920, 1080]]` | Image sizes to render. Each value is a positive integer. |
| `poses` | integer | `8` | The number of orbit poses. Pose k sits at yaw `2 pi k / poses`, at 15 degrees of elevation, 1.8 focus radii from the scene's focus center. The focal length is 0.9 times the image height. The poses are derived from the bounds, so no scene-specific camera is needed. An explicit camera list is not supported. |
| `sortModes` | array of names | `["Default"]` | Sort modes to run: `Default`, `Stable`, `TileRayDepth`, `PixelWindow`, `Hybrid`, `Stochastic`. Names match without regard to case and ignore `-`, `_` and spaces, so `tile-ray-depth` is accepted. A combination the renderer refuses is reported as `[SKIP]`, not failed. Examples: a non-default sort on a lit scene, and `PixelWindow` or `Hybrid` with a visible transparent mesh. |
| `lit` | boolean | `false` | When true, the scene is lit with one sun and the sky SH environment, using Lit output and no shadows. The hash is then taken of `readLitImage()` instead of `readImage()`. |
| `frames` | integer | `20` | The number of forwards used for the stage-timing means. |

Unknown fields are ignored. A malformed field fails the run and names the entry and the field.

## What the test checks

For every scene, size, pose and sort mode:

1. **Load.** The scene loads with a splat count above zero and finite bounds. Each mesh file
   adds at least one instance.
2. **Determinism and finiteness.** Two Viewer forwards of the same frame give identical bytes.
   Every output value is finite, and some pixel is covered.
3. **The opaque-box invariant.** An opaque box is added at the bounds center, with a side equal
   to 20% of the bounds diameter (two focus radii), and is hidden in every other check.
   - Pixels the opaque layer does not cover must equal the splat-only frame, which is the same
     frame with every mesh hidden. The comparison is bit for bit. If it is not, the largest
     difference must be at most 1e-6, and the run reports that the fallback was needed. A larger
     difference fails.
   - Pixels the opaque layer fully covers must have alpha exactly 1.
   - The box must cover at least one pixel, or the check is not tested.
4. **Stage timings.** The means of `ForwardStageTimings` and `MeshStageTimings` over `frames`
   forwards are written to the report. A stage that did not run reports `null`.
5. **Hash.** The FNV-1a hash of the output bytes is the key of the baseline comparison.

A combination the renderer does not support is reported as `[SKIP]` and is not counted as a
failure.

## Output

The console prints one line per scene, size, pose and sort mode, with the hash, the box result
and the forward total. The last line gives the check, failure and skip counts.

The JSON report has the device name, the driver version, the counts, and one entry per scene
with its `gaussians` and `meshInstances` counts and, for each entry, its size, pose, sort mode,
hash, timing means (`forwardMs`, `meshMs`) and box result.

## The baseline

The baseline checks that the numerics have not changed on one device and driver. It is local to
one machine. It is never committed.

1. Record it on a machine whose numerics you trust:

   ```sh
   SABERCAT_SCENE_SUITE=/path/to/suite build/examples/scene_suite_test/Debug/sabercat_scene_suite_test --record
   ```

   This writes `baseline.json` beside `suite.json`, with the device name, the driver version and
   one hash per scene, size, pose, sort mode and lit flag. It writes nothing when any check fails.
2. Later runs on the same device name and driver version compare each hash. A change fails with
   `numerics changed since baseline`, and the message names the scene and the entry.
3. A run on a different device or driver prints a `[SKIP]` note and does not compare. The
   checks in the list above still run.
4. A baseline entry that the run did not produce, or a run entry with no baseline entry, prints a
   `[NOTE]`.

After an intended change to the numerics, run `--record` again. The baseline is a record of one
machine's output, so do not copy it between machines.

`assets/` is git-ignored, so a suite there, with its `baseline.json`, stays out of the repository.
If you keep a suite anywhere else, keep it out of git yourself. The repository's `.gitignore` does
not cover other folders.

## The backward regression test

`examples/backward_regression_test` (the `backward_regression_test` entry in ctest, label `gpu`)
hashes every gradient buffer of the backward pass, probe by probe, over seeded fixtures. Each of
its 50 rows (fixture and depth mode) runs twice on fresh passes, and the two runs must agree bit for
bit. On the reference device the hashes are also compared with `kExpected` in `main.cpp`. A row
with the placeholder 0x0 fails until its hash is recorded with `--print` on that device.

`--dump DIR` writes each row's raw float streams and an `index.txt`. `--compare A B` checks two
dumps bit for bit and reports the first differing probe, buffer, Gaussian and slot. Use the pair to
prove that a backward kernel change leaves every gradient unchanged: dump with the old and the new
`SABERCAT_SHADER_DIR`, then compare.

The F5 fixture (a dense 1600-Gaussian tile) probes every 4th pixel of tile 0 (64 probes): the full 256 would take the test past its time budget.

## Tests on CPU devices and under the sanitizers

CI runs the GPU tests on Mesa lavapipe, a CPU (software) Vulkan device. The sanitizer jobs
run every test, the apps' self-tests and the Viewer smoke tests included: `tests/sanitizer-excluded.txt` lists no test. `compare_selftest` runs in the Windows job only (Compare is Windows-only). A test that needs something the
device lacks skips that case and says so, instead of failing:

- **Depth MAX resolve.** MSAA above 1x needs it. The mesh tests probe the capability once and skip
  the MSAA cases on a device without it (software devices such as lavapipe lack it). MSAA 1x always
  runs.
- **Compute dispatch limit.** `compute_test` splits its 4 Mi element run into consecutive
  dispatches when one dispatch would exceed `maxComputeWorkGroupCount`.
- **Allocation limit.** The large case in `edit_test` skips when its single buffer exceeds the
  device's single-allocation limit or its largest memory heap.
- **Shading rate.** `device_test` expects `VK_KHR_fragment_shading_rate` only when the GPU offers
  the attachment bit, and skips the checks that need it otherwise.
- **Timing bounds.** The 1M-triangle BLAS bound in `mesh_shadow_test` and the transparent-merge
  gate in `mesh_glass_test` are skipped on a CPU device and in an AddressSanitizer build. The
  measurement still runs and prints.
- **Numeric bounds.** `mesh_render_test` (depth bounds) and `mesh_oit_test` (nearest-depth bounds)
  use looser, per-case bounds on a CPU device, because software rasterization differs from a
  hardware GPU in the last bits. A hardware GPU keeps the tight bounds.

A skipped case prints a `[SKIP]` line with its reason. A test that passes with some cases
skipped says so in its result line, for example
`[PASS] MSAA 4 (partial: 2 sub-case(s) skipped, no depth MAX resolve)`, so a partial pass is
not mistaken for a full one. A skip is not a failure and does not change the exit code.

To run a sanitizer build locally, see [Sanitizer builds](building.md#sanitizer-builds).

**Apps under the sanitizers.** Studio and Compare run their `--selftest` under the sanitizers. The Viewer runs `--diagnostic-seconds` through `viewer_smoke` and `viewer_smoke_mesh`, which exit 1 on a start-up load error, a frame error or no presented frame. The GUI loops of Studio and Compare are not covered yet (planned for 1.3.1). Compare is Windows-only, so it gets AddressSanitizer and no UBSan or LeakSanitizer. MSVC AddressSanitizer does not support OpenMP, so Compare's FLIP loops run on one thread there.

## Synchronization validation runs

Two ctest entries, `borrowed_test_syncval` and `renderer_test_syncval` (labels `gpu` and
`syncval`), run the borrowed and renderer checks again with the Khronos validation layer's
synchronization validation switched on through `VK_LAYER_ENABLES`. The layer reads that variable
when the instance is created, so the owned and the borrowed instance are both covered. A run fails
on any `[validation]` line or any `SYNC-HAZARD` message. Select them with `ctest -L syncval`, and
exclude them with `ctest -LE syncval` on hosts without the validation layer.

The borrowed test also has a two-queue present case (section 7): the program makes its own
instance, device and hidden window, and puts the graphics and compute queues on two queues of one
family. It prints `[SKIP]` without a display, or when no family with graphics, compute and
presentation holds two queues. Section 7 now runs even when the device lacks fp32 atomics, because
it does not depend on the reference renderer.
