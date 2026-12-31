# Building Sabercat

This guide covers building the library, the applications and the tests
from source on Windows. For using the built library in your own project, see
[consuming.md](consuming.md).

## Requirements

| Item | Version or detail |
|------|-------------------|
| OS | Windows 10 or 11, x64 |
| Compiler | Visual Studio 2022 (MSVC, C++20) |
| CMake | 3.22 or newer |
| Vulkan SDK | 1.4.303 or newer. 1.4.309.0 is the tested version. |
| GPU | Vulkan 1.4, see [GPU requirements](#gpu-requirements) |
| Git | With submodule support. The repository has one submodule, `external/spz`. |
| Network | Needed the first time you configure. CMake downloads dependencies (see below). |

The Vulkan SDK provides two things:

- `slangc`, the Slang shader compiler. It is needed at build time only.
  CMake finds it through the `VULKAN_SDK` environment variable (`Bin` or
  `bin` under that folder). If it is missing, configuration stops with an
  error that names `slangc`.
- The `VK_LAYER_KHRONOS_validation` layer. It is optional at run time. See
  [Validation layer](#validation-layer).

### GPU requirements

The device must offer these. The library checks them at start-up and reports
the first one that is missing.

| Requirement | Why |
|-------------|-----|
| Vulkan 1.4 | Core API version the library requires. |
| 256 or more compute invocations per workgroup | Shader workgroup size. |
| 32-bit float buffer atomics (`VK_EXT_shader_atomic_float`) | Needed for the backward pass (training). The viewer and Studio do not need it. |
| Ray query (acceleration structures, `rayQuery` and buffer device address) | Optional. It is used for ray-traced shadows and visibility baking. Without it, those options are disabled. |
| Swapchain and dynamic rendering | Needed by the viewer and Studio to show a window. |

## Get the source

```powershell
git clone --recurse-submodules https://github.com/KashyapRajpal/Sabercat.git
cd Sabercat
```

If you cloned without `--recurse-submodules`, run this inside the clone:

```powershell
git submodule update --init --recursive
```

## Configure

Use the Visual Studio 2022 generator. It is a multi-config generator, so
Debug and Release are both chosen at build time:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
```

The first configure downloads these dependencies. Later configures reuse
them:

| Dependency | Source | Used by |
|------------|--------|---------|
| GLFW 3.4 | Fetched only if no system `glfw3` is found, and only when the apps, examples or tests are built. A library-only build (`sabercat_c` alone) does not fetch it | Viewer, Studio, Compare and the examples |
| Dear ImGui 1.91.5 | Fetched | Viewer and Studio |
| GLM 1.0.1 | Installed package or the Vulkan SDK if present, otherwise fetched (pinned) | Library |
| VMA 3.2.1 | The Vulkan SDK if it ships VMA, otherwise fetched (pinned) | Library |
| spz | Submodule `external/spz` | Library (`.spz` reader) |
| zlib 1.3.1 | Fetched (pinned by SHA-256) | Library (`.spz`, `.sog`) |
| libwebp 1.6.0 | Fetched (pinned by SHA-256) | Library (`.sog`, and glTF `EXT_texture_webp` textures), sabercat_compare (`.webp` input) |
| stb_image (commit 6b5799b) | Fetched (pinned by commit and SHA-256) | Library (PNG and JPEG textures of meshes, `src/renderer/stb_image_impl.cpp`) |
| nlohmann/json 3.12.0 | Fetched (pinned by SHA-256) | Library (glTF, `.sog`, project files) |
| NVlabs FLIP (pinned commit d3ab02a) | Fetched (pinned by SHA-256) | sabercat_compare |
| tinyexr 3.4.0 (with its bundled miniz) | Fetched (pinned by SHA-256) | sabercat_compare (`.exr` input) |

### CMake options

| Option | Default | Effect |
|--------|---------|--------|
| `SABERCAT_BUILD_APPS` | `ON` when Sabercat is the top-level project | Builds `sabercat_viewer`, `sabercat_studio` and `sabercat_compare`. |
| `SABERCAT_BUILD_EXAMPLES` | `ON` when Sabercat is the top-level project | Builds the programs in `examples/`, including the `*_test` programs. |
| `SABERCAT_BUILD_TESTS` | `ON` when Sabercat is the top-level project | Builds the tests and registers them with CTest. |
| `SABERCAT_FETCH_HEADER_DEPS` | `OFF` | Fetches the pinned GLM and VMA even when an installed package (GLM) or the Vulkan SDK provides them. Use it for reproducible builds. |
| `SABERCAT_STUDIO_INSTANCE_EDITING` | `ON` | Studio only. `ON` builds the editing of single mesh instances: the instance list's transform and visibility fields, Reset to file, and their undo steps. `OFF` removes that UI and those commands from Studio. Projects with instance edits still load, render and save with the edits kept. The Viewer and the library do not read this option. |
| `SABERCAT_SANITIZE` | empty (off) | Builds with sanitizers, for local diagnosis and CI. See [Sanitizer builds](#sanitizer-builds). |

To build only the library, for example:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DSABERCAT_BUILD_APPS=OFF -DSABERCAT_BUILD_EXAMPLES=OFF -DSABERCAT_BUILD_TESTS=OFF
```

## Build

```powershell
cmake --build build --config Release --parallel
cmake --build build --config Debug --parallel
```

Build outputs go to the default Visual Studio folders. For example:

| Program | Path |
|---------|------|
| Viewer | `build\apps\viewer\Release\sabercat_viewer.exe` |
| Studio | `build\apps\studio\Release\sabercat_studio.exe` |
| Compare | `build\apps\compare\Release\sabercat_compare.exe` |

The build copies `zlib` next to every executable that needs it, so the
programs run from their build folder without extra steps.

The compiled compare shaders come from the `sabercat_compare_shaders` target,
which `sabercat_compare` depends on.

You can also open the folder in Visual Studio (File, Open, CMake). Or open
the generated `build\Sabercat.sln`.

## Install

```powershell
cmake --install build --config Release --prefix <prefix>
```

The install tree has this layout:

| Path under `<prefix>` | Contents |
|-----------------------|----------|
| `include\sabercat\` | Public headers, including `version.h` and `shaders\config.slangh` |
| `lib\<Config>\` | `sabercat.lib`, `sabercat_c.lib`, and the vendored libraries |
| `bin\<Config>\` | `sabercat_c.dll`, `sabercat_viewer.exe`, `sabercat_studio.exe`, `sabercat_compare.exe`, `zlib` DLL |
| `share\sabercat\shaders\` | Compiled shaders (`*.spv`) |
| `lib\cmake\Sabercat\` | CMake package files |

Debug and Release share one prefix. Each configuration has its own `lib` and
`bin` subfolder, because MSVC cannot mix the two runtimes.

The installed viewer and Studio find their shaders in
`share\sabercat\shaders`, relative to the executable.

## Shader lookup

The apps find the compiled shaders in this order:

1. The folder named by the `SABERCAT_SHADER_DIR` environment variable.
2. `..\..\share\sabercat\shaders` relative to the executable (the install
   layout).
3. The shader folder in the build tree, compiled into the app.

To run an app against a different shader build, set `SABERCAT_SHADER_DIR`
before starting it.

## Validation layer

The Vulkan validation layer (`VK_LAYER_KHRONOS_validation`) is set like this:

| Build or flag | Result |
|---------------|--------|
| Debug build | On |
| Release build | Off |
| `--validation` on the command line | On, also in Release |
| `--no-validation` on the command line | Off, also in Debug |

If the layer is not installed, the app logs a warning and runs without it.
Install the layer from the Vulkan SDK to use it. The flags are accepted by
`sabercat_viewer`, `sabercat_studio` and `sabercat_compare` (window only).

## Sanitizer builds

`SABERCAT_SANITIZE` builds the library, the apps and the tests with sanitizers, to
find memory errors and undefined behavior. It is empty (off) by default, and then it
changes nothing. Set it when you configure a fresh build folder:

- GCC and Clang: `address`, `undefined` or `address,undefined`.
- MSVC: `address` only. MSVC has no UndefinedBehaviorSanitizer or LeakSanitizer.

```powershell
cmake -S . -B build-asan -G "Visual Studio 17 2022" -A x64 -DSABERCAT_SANITIZE=address
cmake --build build-asan --config RelWithDebInfo
```

A sanitizer build is for diagnosis and CI only, never for packages: `cmake --install`
refuses it. On Windows, the executables also need the ASan runtime on `PATH` (see below).
CI runs both builds on Mesa lavapipe. The sanitizer jobs run every test, the apps' self-tests and
the Viewer smoke tests included: `tests/sanitizer-excluded.txt` lists no test, and the cases that
lavapipe cannot run skip themselves (see
[testing.md](testing.md#tests-on-cpu-devices-and-under-the-sanitizers)). `compare_selftest` runs on
Windows only, because Compare is Windows-only.

On Windows, an ASan executable needs `clang_rt.asan_dynamic-x86_64.dll` from the MSVC toolset that built
it. Without it the loader raises a "System Error" dialog for every test executable. Find it through
`vswhere` and `Microsoft.VCToolsVersion.default.txt` and prepend it to `PATH` for the current session only.
This is the same as the CI step:

```powershell
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$install = & $vswhere -latest -property installationPath
$version = (Get-Content (Join-Path $install 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt') -TotalCount 1).Trim()
$env:PATH = (Join-Path $install "VC\Tools\MSVC\$version\bin\Hostx64\x64") + ";$env:PATH"
where.exe clang_rt.asan_dynamic-x86_64.dll   # must print the path before you run anything
```

Do not add the folder to the permanent `PATH`: it is tied to the toolset version, and LLVM ships a DLL with the
same name.

## Tests

CTest is the single test list. Two labels split it:

- `cpu` (`tests/unit`): CPU-only unit tests for the apps' GPU-free logic
  (orbit camera, Studio project model, app-state JSON, app policy). No Vulkan
  device is needed. CI runs these after every build.
- `gpu` (`tests/integration`): the `*_test` programs in `examples/`, plus
  `studio_selftest`, `compare_selftest`, the Viewer smoke tests and the syncval runs. They need a Vulkan 1.4 device.

```powershell
ctest --test-dir build -C Release -L cpu --output-on-failure
ctest --test-dir build -C Release -L gpu --output-on-failure
```

The continuous integration workflow (`.github/workflows/build.yml`) builds the
project, runs the `cpu` tests and checks the install step. It runs every `gpu` test on Mesa lavapipe (software Vulkan 1.4) under the sanitizers. The regression hashes and timing bounds are compared only on the reference GPU.
Run the `gpu` tests on a machine with a GPU
before you change the renderer, the readers or the writers, and before a release.

The tests use their own fixtures. A few also run an extra check on a local
scene under `assets\` when one is present, and skip it otherwise.

## SPIR-V manifests per platform

`tests/spirv/manifest-sdk-<ver>.txt` holds the SHA-256 of every shipped kernel
for one Vulkan SDK. It is the Windows build. Linux uses the same file: the CI
Linux job runs `spirv_manifest_test` against it and passes, so its kernels are
byte-identical to the base. `spirv_manifest_test` (`cpu` label) checks each
kernel against the base and fails on drift.

A platform whose compiler output differs has an overlay,
`tests/spirv/manifest-sdk-<ver>.<platform>.txt`. It uses the same line format
and lists only the kernels whose hash differs on that platform. An overlay hash
replaces the base hash (or the `new-in-1.2.txt` hash) for that kernel. Every
other kernel keeps its base hash. A platform with no overlay is checked against
the base alone. An overlay name must be in the base or in `new-in-1.2.txt`, and
its `optional` marker must match that entry.

The platform key is `windows`, `linux` or `macos`. The unit test derives it from
`CMAKE_SYSTEM_NAME` (`Windows`, `Linux`, `Darwin` as `macos`, anything else in
lowercase). Set `SABERCAT_SPIRV_MANIFEST_PLATFORM` to override it. Overlays are
per platform, not per architecture: x64 and arm64 macOS produce identical bytes,
so one `macos` overlay serves both. If an architecture ever differs, add a
`<platform>-<arch>` key in the same way.

To record an overlay, build the shaders on that platform with the same SDK, then
run the script with `RECORD_OVERLAY`:

```sh
cmake -DRECORD_OVERLAY=1 -DPLATFORM=macos -DSDK_VERSION=1.4.309.0 \
      -DSABERCAT_SHADER_DIR=build/shaders -DMANIFEST_DIR=tests/spirv \
      -DSLANGC=<path to slangc> -P tests/spirv/check_spirv_manifest.cmake
```

`RECORD_OVERLAY` never edits the base, and it ignores `RECORD`. It writes only the
kernels that differ from the base. With no difference it writes no file and says
so, and the base applies. Check the file, then commit it with the base untouched.

To add a platform, such as Android:

1. Build the shaders on that platform with SDK 1.4.309.0 (or the SDK of the
   manifest in use).
2. Run the `RECORD_OVERLAY` command above with `-DPLATFORM=android`. If the
   platform matches the base, no file is written and nothing needs committing.
3. If `CMAKE_SYSTEM_NAME` does not give the key you want, add the mapping in
   `tests/unit/CMakeLists.txt` (the block that sets `spirvManifestPlatform`).
   The default is the lowercase system name, so `Android` already gives `android`.
4. Commit `manifest-sdk-<ver>.android.txt` and run `ctest -L cpu` on that
   platform to confirm the check passes.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| Configure stops with `slangc` not found | Install the Vulkan SDK and set `VULKAN_SDK`, or add its `Bin` folder to the search path. |
| Configure fails while downloading | No network, or a proxy blocks GitHub or storage.googleapis.com. Configure again once the download works. |
| `external/spz` is empty | The submodule was not cloned. Run `git submodule update --init --recursive`. |
| The zlib DLL cannot be found at start-up | Run the program from its build or install `bin` folder, where the DLL is copied. |
| Start-up error about the device or a Vulkan feature | The GPU or driver does not meet the requirements above. Update the driver or use a GPU that supports Vulkan 1.4. |
| Start-up error about 256 compute invocations | The GPU reports fewer than 256 invocations per workgroup. It is not supported. |
| A build folder with a non-ASCII name fails while compiling shaders | `/utf-8` (MSVC) makes the compiler targets handle such a path, but `slangc` cannot write its output into a non-ASCII folder. This predates the `/utf-8` option. Build in a folder with an ASCII name. |
| Many `[validation]` lines | Expected only with the validation layer on. Read the first message; it names the object and the call. |

A start-up or device message from the `VK_LAYER_AMD_switchable_graphics` layer that says it is "older than the application specified API version" is harmless. The layer is implicit on AMD systems and warns when the app requests Vulkan 1.4. The validation callback in `src/renderer/device.cpp` drops this one message, so it is not printed as a `[validation]` line. Other messages from that layer are still printed.
