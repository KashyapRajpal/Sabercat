// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sabercat/mesh.h"

#include <memory>
#include <string>

namespace sabercat
{

class Device;
class GaussianCloud;

// File format detected by extension and magic bytes.
enum class SceneFormat
{
    PLY,   // 3DGS reference format (.ply)
    SPLAT, // antimatter15 splat format (.splat)
    SPZ,   // Niantic compressed format (.spz)
    GLTF,     // glTF 2.0 + KHR_gaussian_splatting (.gltf, .glb)
    CLOUD_V1, // Sabercat cloud-v1 (manifest.json, or its directory)
    KSPLAT, // mkkellogg GaussianSplats3D (.ksplat)
    SOG,    // PlayCanvas SOG: a .sog ZIP bundle, or an unbundled meta.json
    OBJ,    // Wavefront OBJ, meshes only (.obj)
};

// Detect scene format from file path.
// Extension is the primary signal; magic bytes can veto (e.g., a file with
// the wrong extension is rejected).
SceneFormat detectFormat(const std::string & path);

// Load a Gaussian cloud from a file in any supported format.
// Throws std::runtime_error if the format is unsupported or the file is invalid.
// An OBJ file holds meshes and is refused by name; use the mesh loaders instead.
std::shared_ptr<GaussianCloud> loadScene(Device & device, const std::string & path);

// Reports what a scene file holds without loading its Gaussians or triangles. Host
// only, no Device. glTF is judged from its JSON (GltfReader::probeContents); OBJ
// holds meshes; every other splat format is reported as splats without parsing.
// Throws like detectFormat() for an unknown extension.
SceneContents probeSceneContents(const std::string & path);

// Reads the triangles of a mesh file, by extension: .obj (ObjReader::read) or .gltf and
// .glb (GltfReader::readMeshes). Host only, no Device. The reader warnings stay in
// MeshScene::warnings. Throws std::runtime_error for any other extension, and whatever
// the reader throws for a bad file.
std::shared_ptr<MeshScene> readMeshes(const std::string & path, const MeshReadOptions & options = {});

} // namespace sabercat
