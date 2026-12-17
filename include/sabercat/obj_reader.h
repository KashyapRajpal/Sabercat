// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sabercat/mesh.h"

namespace sabercat
{

// Supplies a file named relative to the scene folder, used for MTL files and
// textures. Returns false when the file is missing or its name is rejected. The
// reader turns either case into a warning, never an error.
using ObjFileLoader =
    std::function<bool(const std::string & relativeName, std::vector<uint8_t> & bytes)>;

// Wavefront OBJ reader with MTL materials. Host-only: it fills a MeshScene and
// touches no GPU state.
//
// Coordinates are taken as stored: right-handed, +Y up, counter-clockwise front
// faces, as glTF. A Z-up file needs an instance transform, which the caller sets.
//
// Every error is a std::runtime_error whose message names the line (when there is
// one) and the path. Missing or rejected MTL files and textures are warnings in
// MeshScene::warnings.
class ObjReader
{
  public:
    static std::shared_ptr<MeshScene> read(const std::string & path,
                                           const MeshReadOptions & options = {});

    // Parses OBJ text already in memory. Names are resolved through loader; an
    // empty loader leaves every MTL file and texture missing (warnings only).
    static std::shared_ptr<MeshScene> readFromMemory(std::string_view text,
                                                     const ObjFileLoader & loader,
                                                     const MeshReadOptions & options = {});

  private:
    ObjReader() = delete;
};

} // namespace sabercat
