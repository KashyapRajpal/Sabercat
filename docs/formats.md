# File formats

This document describes every file format Sabercat reads or writes:

- the scene inputs that `loadScene()` accepts,
- the cloud-v1 directory (`sabercat.cloud-v1`) and its relight sidecar (`sabercat.relight-v1`),
- the project file (`.sabercat`),
- the PLY, glTF and SPZ exports.

Use it to check what a file must contain, what a loader does to it, and what a writer produces.

- [library.md](library.md) covers the C++ calls that read and write these formats.
- [studio.md](studio.md) covers the Studio menu items that use them.

## Summary

| Format | Direction | Identified by | Section |
| --- | --- | --- | --- |
| `.ply` (3DGS, and SuperSplat compressed) | read, write (3DGS only) | `ply` magic and extension | [PLY](#ply) |
| `.splat` | read | extension only (headerless) | [.splat](#splat) |
| `.spz` | read, write | extension and container | [.spz](#spz), [SPZ export](#spz-export) |
| `.ksplat` | read | extension | [.ksplat](#ksplat) |
| `.sog` or `meta.json` | read | extension or file name | [.sog](#sog) |
| `.gltf`, `.glb` (`KHR_gaussian_splatting`) | read, write (`.glb`) | extension and binary magic | [glTF](#gltf-export) |
| `.gltf`, `.glb` (triangle meshes) | read | extension and JSON or GLB magic | [glTF triangle meshes](#gltf-triangle-meshes) |
| `.obj` with its `.mtl` (triangle meshes) | read | extension | [OBJ](#obj) |
| cloud-v1 directory | read, write | `manifest.json` schema | [cloud-v1](#cloud-v1) |
| relight sidecar | read, write | `manifest.json` schema | [Relight sidecar](#relight-sidecar) |
| `.sabercat` project | read, write | `project.json` format | [Project file](#project-file) |

Input files that name a COLMAP or SfM `input.ply` are rejected with a message that says so. That file holds point positions and colors only, not Gaussians.

---

## Canonical contract

Every loader produces the same in-memory layout, whatever the file stores:

| Field | Canonical form |
| --- | --- |
| `opacity` | sigmoid-activated, in `[0, 1]` |
| `scale` | exp-activated, linear standard deviation |
| `rotation` | normalized, `xyzw` order |
| SH coefficient 0 | raw DC term (`f_dc`), not display RGB |
| SH coefficients 1..15 | band-ascending; unused slots are exactly zero |
| SH degree | taken from the file, never hard-coded |
| positions | passed through, no reordering |

Storage is structure-of-arrays with 16-byte strides for vector streams (see `include/sabercat/render_config.h` and `shaders/config.slangh`). The canonical SH layout holds 16 coefficients per Gaussian, which is degree 3.

Degree-0 color is reconstructed as `rgb = sh0 * SH_C0 + 0.5`, with `SH_C0 = 0.28209479177387814`. That color is display-referred: 3DGS is trained on sRGB photographs, so the value is sRGB-encoded, not linear. The forward color inherits it (see `docs/library.md`, "Color spaces").

A loader never allocates a GPU resource. `Renderer::loadScene` uploads the host data.

Covariance is not stored. The GPU derives it from scale and rotation.

---

## Input formats

### Differences between formats

Each format stores some fields differently. A loader that copies another loader's behavior gives a wrong result without an error. Check every row when you add or change a loader.

| | `.ply` | `.splat` | `.spz` |
| --- | --- | --- | --- |
| scale stored as | log | linear | log |
| loader does | `exp()` | nothing | `exp()` |
| opacity stored as | pre-sigmoid | activated u8 | pre-sigmoid |
| loader does | `sigmoid()` | `b / 255` | `sigmoid()` |
| SH DC stored as | raw `f_dc` | display RGB u8 | raw `f_dc` |
| loader does | nothing | invert | nothing |
| quaternion order | `wxyz` | `wxyz` | `xyzw` |
| loader does | reorder | reorder | nothing |
| quaternion normalized in file | no | no | effectively |
| loader does | normalize | normalize | normalize (defensive) |
| higher SH layout | channel-major | absent | coefficient-major, RGB interleaved |
| max SH degree | 3 | 0 | 4 (truncated to 3) |
| coordinate system | RDF | RDF-like | RUB |
| needs `setFlipUpAxis` | usually | usually | no |

| | glTF `KHR_gaussian_splatting` | cloud-v1 | `.ksplat` | `.sog` |
| --- | --- | --- | --- | --- |
| scale stored as | linear | linear | linear (f32 or f16) | log, codebook |
| loader does | nothing | nothing | nothing | `exp()` |
| opacity stored as | activated (f32, normalized u8 or u16) | activated | activated u8 | activated u8 |
| loader does | decode, reject outside `[0, 1]` | nothing | `b / 255` | `b / 255` |
| SH DC stored as | raw | raw (`sh0`) | display RGB u8 | raw `f_dc` (codebook) |
| loader does | nothing | nothing | invert | nothing |
| quaternion order | `xyzw` | `xyzw` | `wxyz` | `wxyz`, smallest-three |
| loader does | nothing (renormalize integers) | nothing | reorder | reorder |
| higher SH | one VEC3 accessor per coefficient | `sh_rest` `[N, K, 3]` | per band, channel-major | palette texels |
| max SH degree | 3 | 3 (higher truncated) | 2 | 3 |
| coordinates | right-handed, +Y up (no flip) | right-handed, +Y up (no flip) | as the source `.ply` | as the source `.ply` |

### PLY

Reference 3DGS `.ply` files. Only `binary_little_endian` is supported.

`PLYReader` also reads the SuperSplat (PlayCanvas) compressed PLY layout. A file with a `chunk` element is read as compressed. Splats come in chunks of 256 that share float bounds, and each splat packs its position, rotation, scale and color into four `uint32` fields. An optional `sh` element holds the higher SH bands (1 to 3) as bytes. Any other element is refused.

Properties read: `x y z`, `f_dc_0..2`, `f_rest_*`, `opacity`, `scale_0..2`, `rot_0..3`.

- `scale` is `exp(raw)` per axis.
- `opacity` is `sigmoid(raw)`.
- `rot_0` is `w`. The stored quaternion is `(w, x, y, z)`, unnormalized. The loader reorders it to `xyzw` and normalizes it.
- `f_rest` is channel-major: all R coefficients, then all G, then all B. It is not interleaved per coefficient.
- The SH degree comes from the number of `f_rest_N` properties: 0, 3, 8 or 15 per channel gives degree 0, 1, 2 or 3.
- Property offsets are resolved once per file, not once per vertex.

The loader also reads the relightable (R3DG) attributes. See [PLY export](#ply-export) for the inverse mapping.

### .splat

A headerless file of back-to-back 32-byte records. It has no magic bytes, so it can only be rejected by its contents.

```
offset  size  field
0       12    position  3 x f32
12      12    scale     3 x f32   (already linear)
24       4    color     4 x u8    RGBA, display space, DC only
28       4    rotation  4 x u8    wxyz, (b - 128) / 128
```

- `scale` is already linear. Do not apply `exp()`.
- `color` is `round((f_dc * SH_C0 + 0.5) * 255)`. Invert it to recover `f_dc`.
- `alpha` is `round(sigmoid(opacity) * 255)`. Invert it with `b / 255`.
- The rotation bytes are `wxyz`. The decoded quaternion is not unit length, so normalize it.
- Only degree-0 color is stored. Coefficients 1..15 are zero, and `shDegree()` returns 0.

Because a `.splat` has only DC color, SH degree and appearance LOD have no effect on it. The viewer disables SH degrees above the degree the scene carries.

The loader checks the first 64 decoded records for finite positions and positive scales. A file of the wrong type whose size divides by 32 fails here instead of rendering as noise.

### .spz

Sabercat does not parse the `.spz` container. The `spz` library (vendored at `external/spz`, pinned to v3.0.0) decodes it. `spz_reader.cpp` only adapts the decoded values.

The adapter receives unpacked floats in the pre-activation form, the same shape as `.ply`:

| spz field | form | adapter does |
| --- | --- | --- |
| positions | xyz | passed through |
| scales | xyz, log | `exp()` |
| rotations | `xyzw` | renormalized, no reorder |
| alphas | pre-sigmoid | `sigmoid()` |
| colors | raw SH DC | coefficient 0 |
| sh | coefficient-major, RGB inner (`sh[k*3 + c]`) | re-laid out to one vec4 per coefficient |

- The coordinate system is requested as RUB, which matches this renderer's +Y up and -Z forward. No `setFlipUpAxis()` is needed.
- Degree 4 input is truncated to degree 3 with a warning. The first 16 coefficients are kept.
- A decode failure returns zero points from the library. The adapter turns that into a validation error.

### .ksplat

Read from the layout used by GaussianSplats3D (`SplatBuffer.js`). That code is the only reference for the format.

- A 4096-byte file header, then 1024-byte section headers.
- Sections hold bucket lengths, bucket centers, and fixed-size records.
- Compression levels 0 (f32), 1 (u16 bucket-relative centers, f16 values) and 2 (as level 1, with u8 SH over a header min/max range).
- Degree 3 is rejected because the reference does not define a record layout for it. The maximum accepted degree is 2.

### .sog

A SOG bundle: lossless WebP images plus `meta.json` version 2. The input is a zip archive (stored or deflated, CRC checked) or an unbundled `meta.json` with its images beside it.

- Positions are 16-bit codes in log space.
- Quaternions are smallest-three, with the dropped component index in the tag byte.
- Scales and DC color use codebooks. Higher SH uses a k-means palette.
- `meta.json` version 1 is refused.
- A streamed SOG (`lod-meta.json`) is refused by name.

### glTF `KHR_gaussian_splatting`

Reads `.gltf` and `.glb` files that use the ratified `KHR_gaussian_splatting` extension. The reader checks:

- Accessors: component types, normalized integers, `byteStride`, sparse accessors, `.glb` chunks, data URIs and external files.
- Node transforms. Positions take the full affine transform. Covariances compose exactly under uniform scale and are re-diagonalized under non-uniform scale. SH bands 1 to 3 are rotated to match the transform.
- The `ellipse` kernel is the only kernel accepted.
- `colorSpace` is `srgb_rec709_display` or `lin_rec709_display`. SH is passed through unconverted in both cases. Other values are read with a warning.
- Shear and mirroring are rejected. Unknown required extensions and partial SH degrees are rejected.
- `KHR_gaussian_splatting_compression_spz_2` is decoded through the same `spz` library. It is the only compression extension accepted.

For files from a draft of the spec that omit `kernel` and `colorSpace`, the reader uses `ellipse` and `srgb_rec709_display` and logs a warning. The defaults apply to SPZ-compressed primitives only.

### OBJ

Reads Wavefront `.obj` files with their `.mtl` file. An OBJ file holds meshes
only. `loadScene()` refuses it, and `Renderer::loadMeshes()` or `ObjReader` reads
it. The reader is host-only and fills a `MeshScene` (see [library.md](library.md#triangle-meshes)).

Coordinates are taken as stored: right-handed, +Y up, counter-clockwise front
faces, as in glTF. A Z-up file needs an instance transform. Faces may have three
or more corners, up to `maxPolygonVertices` (1024). Negative indices are relative
to the current end of the list. Faces may use `v`, `v/vt`, `v/vt/vn` or `v//vn`.

Statements:

- Read: `v`, `vt`, `vn`, `f`, `o`, `g`, `s`, `usemtl` and `mtllib`.
- `v` with a `w` other than 1 is read with a warning, and `w` is ignored.
  Vertex colors (`v x y z r g b`) are read as positions, with a warning.
- Ignored with a warning: `l`, `p`, `vp`, and the curve and surface statements
  (`cstype`, `curv`, `curv2`, `surf`, `parm`, `trim`, `hole`, `end`, `mg`, `bevel`,
  `lod`, `shadow_obj` and `trace_obj`). Any other unknown keyword is ignored with
  a warning. Each keyword warns once.

MTL files:

- Read: `newmtl`, `Kd` (base color), `Ke` (emissive), `d` and `Tr` (alpha, where
  `Tr` is `1 - d`), `map_Kd` (base color texture), `map_d` (alpha texture),
  `Pm` (metallic), `Pr` (roughness) and `Ns` (shininess). When `Pr` is missing, the
  roughness is `sqrt(2 / (Ns + 2))`.
- With both `map_Kd` and `map_d`, the luminance of `map_d` (Rec. 601) multiplies
  the alpha of the base color texture.
- Ignored, reported once per file: `Ka`, `Ks`, `illum`, `map_Ks` and the other
  keys. Texture options such as `-clamp` and `-s` are skipped with a warning, and
  their effect is not applied.
- An MTL file over 64 MiB is skipped with a warning. A missing MTL file or texture
  is a warning, and the material uses the defaults.

Names of MTL files and textures are resolved under the asset path rules below.

### glTF triangle meshes

The same `.gltf` and `.glb` files that hold splats can hold triangles. The
triangle reader reads every mesh primitive that is not a splat, and it
instances nodes as the splat reader does. A mesh shared by many nodes is stored
once. A primitive with `KHR_gaussian_splatting` is a splat and is skipped here.

- **Modes.** `TRIANGLES`, `TRIANGLE_STRIP` and `TRIANGLE_FAN` are read, the last
  two converted to lists. Other modes are skipped, with one warning per mode.
- **Accessors.** `POSITION` is float, or an integer type with
  `KHR_mesh_quantization`. `NORMAL` is float, or a normalized byte or short.
  `TEXCOORD_0` is float, or a normalized unsigned byte or short. Indices are
  unsigned byte, short or int. Sparse accessors are read.
- **Normals.** A primitive without `NORMAL` is shaded flat, and its vertices are
  expanded so that each triangle has its own.
- **Node transforms.** Matrices and TRS are read. A mirroring transform flips the
  winding of its instance.
- **Materials.** The core PBR subset: `baseColorFactor`, `baseColorTexture`
  (`TEXCOORD_0` only, and `TEXCOORD_1` falls back to the factor with a warning),
  `metallicFactor`, `roughnessFactor`, `emissiveFactor`, `alphaMode`,
  `alphaCutoff` (default 0.5) and `doubleSided`.
- **Extensions read.** `KHR_materials_emissive_strength` (multiplies the emissive
  factor), `KHR_texture_transform` (on the base color texture only) and
  `EXT_texture_webp` (base color textures in WebP). `KHR_mesh_quantization` is read
  when the file requires it. A file that requires an extension the reader does not
  honor is rejected.
- **Ignored with a warning, once per slot or extension.** The normal, occlusion,
  metallic-roughness and emissive textures, and `KHR_materials_transmission`. A
  file that requires transmission is rejected.
- **Textures.** PNG or JPEG are decoded by content (magic bytes), and WebP is
  decoded through `EXT_texture_webp`. Textures over `maxTextureDimension` or
  `maxTexturePixels`, and images that do not decode, fall back to the material
  factor with a warning. Sampler wrap and filter modes are read.
- **Buffers and images.** Data URIs and local files are read. Remote URIs are
  rejected. A local reference follows the asset path rules below.
- **Limits.** Files over 4 GiB and node hierarchies deeper than 256 levels are
  rejected, as for splat glTF files.

### Asset paths

These rules apply to MTL files, OBJ and glTF textures, glTF images and glTF
external buffers. They are checked before a file is opened.

- Always rejected: absolute and rooted paths, drive letters, UNC and device or
  namespace prefixes, a `:` anywhere in the name (drive letters and alternate data
  streams), URL schemes, empty names and components, NUL bytes, and reserved device
  names (CON, PRN, AUX, NUL, COM1 to COM9, LPT1 to LPT9) in any component.
- Paths in glTF URIs are percent-decoded (RFC 3986) before the check. OBJ names are
  not decoded.
- MTL files, textures and glTF images must stay inside the scene folder. A
  reference that leaves it, lexically or through a symbolic link or junction, is
  rejected, unless `MeshReadOptions::allowPathsOutsideSceneFolder` is set. A
  rejected MTL file or texture is a warning.
- glTF external buffers follow the same name rules, and a rejected name is an error
  that names the file. A `..` that leaves the scene folder is read anyway, with a
  warning. This rule also applies to splat glTF files.

### cloud-v1 directory

A cloud-v1 directory is also an input. See [cloud-v1](#cloud-v1).

---

## Canonical in-memory layout and limits

| Limit | Value |
| --- | --- |
| SH degree | 0 to 3 |
| SH coefficients per Gaussian | 16 |
| Relight visibility coefficients per Gaussian | 16 (mono SH, degree 3) |

Degree above 3 is truncated when a file is read. The cloud-v1 and PLY writers refuse a cloud with degree above 3. The glTF writer truncates it to 3.

---

## cloud-v1

cloud-v1 is the uncompressed, documented interchange form of a `GaussianCloud`. The schema id is `sabercat.cloud-v1`.

### Directory layout

```
<directory>/
  manifest.json
  means.f32le.bin
  scales.f32le.bin
  rotations.f32le.bin
  opacities.f32le.bin
  sh0.f32le.bin
  sh_rest.f32le.bin        (only when shDegree > 0)
```

`CloudV1Reader::read` takes either the directory or the path to its `manifest.json`.

### Manifest

| Key | Value written | Checked on read |
| --- | --- | --- |
| `schema` | `sabercat.cloud-v1` | `sabercat.cloud-v1` |
| `count` | number of Gaussians | 1 to 2^28 |
| `coordinateSystem` | `right-handed-y-up-camera-minus-z` | must match |
| `quaternionOrder` | `xyzw` | must match |
| `colorSpace` | `linear-srgb` | a different value is read with a warning |
| `shDegree` | 0 to 3 | negative is an error, above 3 is truncated with a warning |
| `shLayout` | `splat-major-coefficient-major-rgb` | must match |
| `streams` | object, one entry per stream | see below |

Each stream entry has these keys:

| Key | Meaning |
| --- | --- |
| `file` | file name, relative to the manifest |
| `shape` | array shape, leading dimension is `count` |
| `scalarType` | `float32-little-endian` |
| `elementStrideBytes` | bytes of one leading element |
| `byteLength` | total bytes in the file |

### Streams

| Stream | Shape | Contents |
| --- | --- | --- |
| `means` | `[N, 4]` | position `xyz`, pad lane 0 |
| `scales` | `[N, 4]` | linear standard deviation `xyz`, pad lane 0 |
| `rotations` | `[N, 4]` | quaternion `xyzw` |
| `opacities` | `[N]` | activated opacity |
| `sh0` | `[N, 4]` | SH coefficient 0 (raw DC), pad lane 0 |
| `sh_rest` | `[N, K, 3]` | coefficients 1..K, RGB inner, `K = (shDegree + 1)^2 - 1` |

All values are little-endian `float32`. The writer writes host memory directly, so the file matches the in-memory layout.

A `confidence` stream is accepted on read and ignored, with a log message. The writer does not write it.

Unknown stream names are ignored with a warning.

### Reader checks

The reader rejects a file that would change the meaning of the data:

- A missing required stream, or a stream with a different scalar type, shape, stride or byte length.
- A file size that differs from the manifest.
- A non-finite position, SH value or opacity.
- A scale that is not positive and finite.
- An opacity outside `[0, 1]`.
- A zero-length or non-finite quaternion.
- `sh_rest` present when `shDegree` is 0.

A quaternion that is more than 1e-6 away from unit length is renormalized. A quaternion within that tolerance is kept bit for bit. Pad lanes are zeroed on read.

### Round trip

`CloudV1Writer` and `CloudV1Reader` are exact inverses. The round trip reproduces every stream bit for bit.

`CloudV1Writer::encode` returns the files in memory. `CloudV1Writer::write` writes them to a directory and creates the directory if needed.

Cloud-v1 has no antialiasing flag. The reader sets `antialiased` to false. The project file stores the flag per layer (see [Project file](#project-file)).

---

## Relight sidecar

Relight data is not part of cloud-v1. It is stored in a separate sidecar so that cloud-v1 keeps its definition. The schema id is `sabercat.relight-v1`.

### Layout

`RelightSidecar::encode` returns the files in memory. `RelightSidecar::decode` reads them into an existing cloud. The caller chooses where the files go. In a project, they go in `layers/<id>/relight/` (see [Project file](#project-file)).

### Manifest

| Key | Value |
| --- | --- |
| `schema` | `sabercat.relight-v1` |
| `count` | must equal the cloud's Gaussian count |
| `streams` | object with the streams the cloud has |

Each stream uses the same entry keys as cloud-v1. All four streams are optional. A stream the cloud does not have is not written.

| Stream | Shape | Contents |
| --- | --- | --- |
| `normals` | `[N, 4]` | unit normal `xyz`, pad lane |
| `base_color_roughness` | `[N, 4]` | linear RGB, roughness in `w` |
| `metallic` | `[N]` | metallic amount, 0 to 1 |
| `visibility` | `[N, 16]` | mono SH (degree 3) of ambient visibility |

When a stream is absent, the lighting pass uses a default:

| Stream absent | Default |
| --- | --- |
| `normals` | the shortest ellipsoid axis, facing the camera |
| `base_color_roughness` | the SH DC color, clamped and sRGB-decoded to linear, roughness 0.8 |
| `metallic` | 0 |
| `visibility` | fully visible |

`decode` checks the schema, the count, each shape, byte length and scalar type. It reads every stream into temporary storage first. A rejected sidecar leaves the cloud unchanged.

---

## Project file

A `.sabercat` file is a zip archive. It holds one project: its layers, their placement, and the application's state. A layer is either a splat layer, which holds a Gaussian cloud inside the archive, or a mesh layer, which refers to a triangle mesh file by path.

### Archive contents

```
project.json                 format, version, layers, application state
layers/<id>/                 a splat layer's cloud-v1 directory, as files
layers/<id>/relight/         the splat layer's relight sidecar, if the cloud has relight data
```

A mesh layer has no entries in the archive. Its record in `project.json` names its source file.

The archive uses stored (uncompressed) entries. The reader also accepts deflated entries.

Zip64 is read and written. The writer uses it only when a classic zip cannot hold the project: an entry or the archive is over 4 GiB, or there are more than 65,534 entries.

Entries the format does not name are skipped with a warning. This lets a newer writer add entries without breaking this reader.

### project.json

```json
{
  "format": "sabercat.project",
  "formatVersion": 2,
  "savedWith": { "sabercat": "1.2.0" },
  "layers": [
    {
      "id": "L1",
      "name": "Background",
      "visible": true,
      "locked": false,
      "antialiased": false,
      "transform": {
        "translation": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": 1.0
      }
    },
    {
      "id": "M1",
      "kind": "mesh",
      "name": "chair",
      "visible": true,
      "locked": false,
      "placement": {
        "translation": [0.5, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 2.0, 1.0]
      },
      "source": {
        "type": "file",
        "path": "../assets/chair.glb",
        "bytes": 1234567,
        "instanceCount": 3
      },
      "instances": [
        { "index": 1, "objectToLayer": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0.2,0,0,1] },
        { "index": 2, "hidden": true }
      ]
    }
  ],
  "app": { }
}
```

| Key | Meaning |
| --- | --- |
| `format` | `sabercat.project`, required |
| `formatVersion` | `2` in every file that Sabercat 1.2.0 writes. An absent key means version 1. Versions 1 and 2 are read. A value of 3 or higher is refused, as is a value below 1 or one that is not an integer. |
| `savedWith.sabercat` | the Sabercat version that wrote the file |
| `layers` | array of layer objects, in draw order |
| `app` | the application's state, a JSON object. Sabercat stores it but does not read it. |

Each layer object has these keys:

| Key | Meaning |
| --- | --- |
| `kind` | `mesh` for a mesh layer. `splats`, or no key, for a splat layer. A version 1 file cannot have it. Any other value refuses the project. |
| `id` | unique, 1 to 64 characters of `A-Z a-z 0-9 _ -`. For a splat layer it names the folder `layers/<id>/`. |
| `name` | display name, any UTF-8 text |
| `visible`, `locked` | flags |
| `antialiased` | splat layers only: the cloud's antialiasing flag, which cloud-v1 does not store |
| `transform` | splat layers only: `translation`, `rotation` and `scale` as below |
| `placement` | mesh layers only: the layer's placement, as below |
| `source` | mesh layers only: the source file, as below |
| `instances` | mesh layers only, optional: per-instance edits, as below |

For a splat layer, `transform` has:

| Key | Meaning |
| --- | --- |
| `transform.translation` | `[x, y, z]` |
| `transform.rotation` | quaternion `[x, y, z, w]`, unit length within 1e-4 |
| `transform.scale` | uniform scale, greater than 0 |

### Mesh layers

A mesh layer's record has `kind` set to `mesh`, a `placement`, a `source` and optional `instances`. It has no `antialiased` or `transform` key, and no archive entries.

`placement` is the layer's placement, the product T * R * S:

| Key | Meaning |
| --- | --- |
| `translation` | `[x, y, z]` |
| `rotation` | quaternion `[x, y, z, w]`, unit length within 1e-4 |
| `scale` | `[x, y, z]`, each finite and greater than 0. The scale is per axis. |

`source` describes the file the layer's triangles come from:

| Key | Meaning |
| --- | --- |
| `type` | `file`. Any other type keeps the record unchanged, and the layer is unavailable with the message *source type '<type>' needs a newer Sabercat*. |
| `path` | the file's path, with `/` separators. It is relative to the folder that holds the `.sabercat` file, or absolute when no relative path exists (for example, a file on another drive). |
| `bytes` | the file's size when it was last read or saved. A different size on load adds a warning. The layer still loads. |
| `instanceCount` | the number of instances in the file when it was last read or saved. A different count on load adds a warning. The layer still loads. |

On load, a relative `path` is resolved against the folder of the `.sabercat` file. These paths are refused, and the layer is unavailable with the message *unsafe path (<reason>)*:

- UNC and device paths: `\\server\share`, `//server/share`, `\\?\` and `\\.\`.
- Rooted paths with no drive: `\folder`.
- Drive-relative paths: `C:folder`.
- URL schemes, such as `file://` or `http://`.
- NTFS alternate data streams: `name:stream`.
- An empty path.

Relative paths, including those with `..`, and absolute local paths on a drive are read. A project may come from anywhere, and opening a UNC path from an untrusted file can send Windows credentials to a remote server, so those paths are refused.

A source that is missing or unreadable leaves the layer unavailable with the message *file not found: <path>*, or the reader's message. The project still loads, and the layer is not drawn until its source is found.

`instances` is an array of per-instance edits, sorted by `index`, with no repeated index. Each entry has:

| Key | Meaning |
| --- | --- |
| `index` | the instance's position in the file's instance list, a non-negative integer |
| `objectToLayer` | optional. Sixteen numbers in column-major order, all finite. They replace the file's matrix for that instance. |
| `hidden` | optional. `true` hides the instance. |

An entry with neither `objectToLayer` nor `hidden` is not written.

### Saving and loading

- `ProjectIO::save` builds and checks the whole project in memory first. An invalid project throws before any file is written. For a mesh layer this includes the placement (finite, a unit rotation, a scale above 0 on each axis) and the instance edits.
- `save` always writes `"formatVersion": 2`, including for a project with splat layers only.
- The file is written to `<path>.tmp` and then renamed over `<path>`. A failed save leaves an existing file unchanged.
- `ProjectIO::load` returns the clouds as host data. It does not upload them. It reads each mesh layer's source file with the mesh reader, and keeps the reader's warnings on the layer.
- A file with no `formatVersion` key loads as version 1. Its splat layers load as they did in 1.1, and `Project::loadedFormatVersion` reports 1. Saving it again writes version 2. Its splat layer records are unchanged, so only `formatVersion` and `savedWith` differ.
- A round trip is bit exact for every host stream, the SH degree, the antialiasing flag, the transform, the placement, the instance edits, flags, ids and names.

---

## PLY export

`PLYWriter::write` writes a 3DGS `.ply` that `PLYReader` reads back.

- The file is `binary_little_endian 1.0`.
- Every property is `float32`. There is no quantization.
- The header has a comment line `Written by Sabercat PLYWriter`.
- The file is written to `<path>.tmp` and then renamed over `<path>`.

### Properties

| Properties | Contents |
| --- | --- |
| `x y z` | position, as stored |
| `nx ny nz` | normals, or zeros when the cloud has no normals |
| `f_dc_0..2` | SH coefficient 0 |
| `f_rest_0..` | coefficients 1 and up, channel-major (all R, then G, then B) |
| `opacity` | `logit(opacity)` |
| `scale_0..2` | `log(scale)` |
| `rot_0..3` | quaternion `(w, x, y, z)` |

With relight data, the file also contains:

| Properties | Contents |
| --- | --- |
| `base_color_0..2`, `roughness` | inverse of the reader's `sigmoid * 0.77 + 0.03` and `sigmoid * 0.9 + 0.09` |
| `visibility_dc_0`, `visibility_rest_0..14` | raw visibility coefficients |
| `metallic` | raw value |

### Rules and clamps

- `opacity`, base color and roughness go through `logit()`, which is infinite at 0 and 1. Each value is clamped to `[1e-6, 1 - 1e-6]` (`PLYWriter::kLogitEpsilon`) before the inverse. An opacity of 0 is written as `logit(1e-6)` and read back as `1e-6`.
- The number of base-color and roughness values that were clamped is logged once as a warning.
- A relight attribute is written only when the cloud has base color and roughness. `PLYReader` uses that attribute to recognize relightable files.
- Normals or visibility without base color are refused. `PLYReader` would ignore them.
- `metallic` is written whenever the cloud has it.
- A scale that is not positive and finite is refused, and the error names the Gaussian.
- A non-finite value is refused.
- An empty cloud is refused.
- SH degree above 3 is refused.
- The host vectors must be populated. Call `downloadFromGPU()` first if the host copy was dropped.

---

## glTF export

`GLTFWriter::writeGLB` writes one binary glTF file (`.glb`) with the `KHR_gaussian_splatting` extension. It writes float32 accessors only. Nothing is quantized. The writer refuses any rotation, per Gaussian or on a layer transform, that is not unit length to the project tolerance (1e-4), and it names the layer and the Gaussian.

### Structure

- One mesh and one node per layer. The mesh name and the node name are both the layer name.
- The node's translation, rotation and scale are the layer's transform. The rotation is `xyzw`. The uniform scale is repeated in all three components.
- The scene contains all the nodes.
- Each mesh has one `POINTS` primitive.
- `asset.version` is `2.0`. `asset.generator` is `Sabercat` followed by the library version.
- `extensionsUsed` lists `KHR_gaussian_splatting`.
- `extensionsRequired` is not written. The ratified spec allows a loader that does not know the extension to fall back to the plain point cloud.

### Primitive attributes

| Attribute | Type | Contents |
| --- | --- | --- |
| `POSITION` | VEC3 | position (with min and max) |
| `KHR_gaussian_splatting:ROTATION` | VEC4 | quaternion `xyzw` |
| `KHR_gaussian_splatting:SCALE` | VEC3 | linear standard deviation |
| `KHR_gaussian_splatting:OPACITY` | SCALAR | activated opacity |
| `KHR_gaussian_splatting:SH_DEGREE_l_COEF_m` | VEC3 | raw SH coefficient, for `l` = 0 to the layer's degree |

The extension object on the primitive has `kernel` set to `ellipse` and `colorSpace` set to `srgb_rec709_display`.

The SH degree of each layer is `min(shDegree, 3)`. A layer of degree 0 writes only `SH_DEGREE_0_COEF_0`.

### Limits

- The writer refuses an empty layer list and a layer with no Gaussians.
- It refuses non-finite values, an opacity outside `[0, 1]`, a non-positive scale and a zero-length rotation.
- Relight data is not exported.
- The file is written to a temporary file and then renamed over the target.

### Studio exports

Studio exports the visible layers. The layer transforms are applied by the export.

- **PLY** merges the visible layers into one cloud with `mergeLayers` and writes it with `PLYWriter`. The SH degree of the merged cloud is the highest degree of the inputs. A relight stream is kept only when every visible layer has it. A stream that only some layers have is dropped with a warning.
- **glTF** writes one node per visible layer with `GLTFWriter`. Relight data is not exported.
- **SPZ** merges the visible layers with `mergeLayers` and writes the result with `SPZWriter` at the default version. Relight data is not exported.

---

## SPZ export

`SPZWriter::write` writes a `.spz` file that `SpzReader` reads back. The default container is version 3 (gzip). Version 4 (zstd, NGSP) is also accepted. Apart from the quantization below, the writer is the exact inverse of the reader.

Each value is quantized to a fixed width. The table gives the range the writer accepts.

| Field | Stored as | Range and policy |
| --- | --- | --- |
| position | 24-bit fixed point, 12 fractional bits | About +-2048. Outside that range the write is refused. The step is 1/4096. |
| scale | 1 byte, log scale | `ln s` in [-10, 5.94]. Outside that range it is clamped. |
| rotation | 4 bytes, smallest-three | Normalized before encoding. A zero quaternion becomes the identity. |
| opacity | 1 byte, sigmoid | Outside the representable range it is clamped. |
| DC color | 1 byte | About +-3.33. Beyond that it saturates (clamped). |
| SH | 1 byte per coefficient: 5 bits for degree 1, 4 bits for degrees 2 and 3 | [-1, 127/128]. Beyond that it saturates (clamped). |

- A position outside the range is refused, not clamped. A clamp would move the Gaussian.
- A non-finite position, scale, rotation, opacity or SH value is refused. The error names the Gaussian.
- Out-of-range scale, opacity, DC color and SH values are clamped. The writer logs one warning per write, not one per value.
- An empty cloud is refused. So is a cloud with more than `SPZWriter::kMaxGaussians` (`INT32_MAX / 72`, about 29.8 million) Gaussians.
- SH degree above 3 is refused. The degree is written from the cloud's `shDegree()`.
- The antialiased flag is written. Relight streams, time data and layer transforms are not.
- The host vectors must be populated. Call `downloadFromGPU()` first if the host copy was dropped.

---

## Adding an input format

1. Add a `SceneFormat` value and an extension case in `detectFormat()`. The extension decides. Magic bytes can reject a file.
2. Add `<name>_reader.h` and `<name>_reader.cpp` with a `static read(Device &, path)` function. Add the `.cpp` to `add_library(sabercat ...)` in `CMakeLists.txt`, or it will not be built.
3. Work out every row of the traps table for the new format before writing the conversion. Do not assume that it matches an existing loader.
4. The loader must not allocate GPU resources. `GaussianCloud` owns the host data and the buffers.
5. Call `cloud->setShDegree(...)` with the degree the file actually carries.
6. If the format is a versioned or compressed container, consider using a vendored decoder instead of a hand parser, as `.spz` does.
7. Add fixtures with checks that reject wrong values, and confirm that each check fails when its conversion is broken.
8. Run the forward and gaussian-cloud tests after any change to shared loader code.
9. Check the numbers from a headless program. Screen capture of Vulkan output is not a reliable check.

## Known gaps

- `.splatv` (animated or 4D Gaussians) is not supported.
- `.ksplat` files with SH degree 3 are not supported.
- SOG `meta.json` version 1 and streamed SOG (`lod-meta.json`) are not supported.
- glTF compression extensions other than `KHR_gaussian_splatting_compression_spz_2` are not supported.
- The glTF export has no relight data, and the cloud-v1 format has no antialiasing flag. The project file stores that flag.
- Triangle meshes have no writer. Studio adds them as mesh layers that refer to the source file (see [Mesh layers](#mesh-layers) above).
- Mesh materials read only the base color texture. Other textures are ignored with a warning, and the material model beyond the glTF core subset is not read.
- OBJ curves, surfaces, points and lines are ignored with a warning.
