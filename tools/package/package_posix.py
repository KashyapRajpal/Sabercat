#!/usr/bin/env python3
# Copyright 2026 Kashyap Rajpal
# SPDX-License-Identifier: Apache-2.0

"""Pack an installed POSIX Sabercat tree into a deterministic .tar.gz.

Usage:
    python3 tools/package/package_posix.py --staging DIR --out FILE.tar.gz --name NAME

--staging is the prefix that `cmake --install` filled. Every file under it goes
under one top folder named by --name, next to a manifest.json that lists each
file with its size and sha256 (symlinks are listed with their target). The
version comes from the project() call in CMakeLists.txt at the repository root.
Each "<version>" token in --name and --out is replaced with that version.

The output is reproducible: entries are sorted, owned by uid and gid 0 with no
user or group names, every mtime is 0, and the gzip header has no name or time.
The same staging tree always produces the same bytes.

Standard library only, so it runs on any Python 3 that the runners provide.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
VERSION_RE = re.compile(r"project\(\s*Sabercat\s+VERSION\s+(\d+\.\d+\.\d+)", re.IGNORECASE)
VERSION_TOKEN = "<version>"


def fail(message):
    sys.exit("package_posix: " + message)


def read_version(cmake_lists):
    with open(cmake_lists, encoding="utf-8") as handle:
        match = VERSION_RE.search(handle.read())
    if match is None:
        fail("no project(Sabercat VERSION x.y.z) in " + cmake_lists)
    return match.group(1)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(staging):
    """Return sorted (posix relative path, absolute path) for each file and symlink."""
    entries = []
    for root, dirs, files in os.walk(staging):
        dirs.sort()
        for name in sorted(files + dirs):
            full = os.path.join(root, name)
            # A symlink to a directory shows up in dirs and is not descended into.
            if os.path.islink(full) or os.path.isfile(full):
                rel = os.path.relpath(full, staging).replace(os.sep, "/")
                entries.append((rel, full))
    entries.sort()
    return entries


def manifest_for(top, version, entries):
    files = []
    for rel, full in entries:
        if os.path.islink(full):
            files.append({"path": rel, "symlink": os.readlink(full)})
        else:
            files.append({"path": rel, "size": os.path.getsize(full), "sha256": sha256_of(full)})
    manifest = {"name": top, "version": version, "file_count": len(files), "files": files}
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def normalize(info, mode):
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = mode
    return info


def add_entry(tar, arcname, full):
    info = tar.gettarinfo(full, arcname)
    if info.issym():
        tar.addfile(normalize(info, 0o777))
        return
    mode = 0o755 if os.stat(full).st_mode & 0o111 else 0o644
    with open(full, "rb") as handle:
        tar.addfile(normalize(info, mode), handle)


def add_bytes(tar, arcname, data, mode):
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    tar.addfile(normalize(info, mode), io.BytesIO(data))


def write_archive(out_path, top, entries, manifest_bytes):
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as raw:
        # filename="" and mtime=0 keep the gzip header free of the output name and time.
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar:
                top_info = tarfile.TarInfo(top)
                top_info.type = tarfile.DIRTYPE
                tar.addfile(normalize(top_info, 0o755))
                for rel, full in entries:
                    add_entry(tar, top + "/" + rel, full)
                add_bytes(tar, top + "/manifest.json", manifest_bytes, 0o644)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pack an installed POSIX Sabercat tree.")
    parser.add_argument("--staging", required=True, help="prefix written by cmake --install")
    parser.add_argument("--out", required=True, help="output .tar.gz path")
    parser.add_argument("--name", required=True, help="top folder name, e.g. sabercat-<version>-linux-x64")
    args = parser.parse_args(argv)

    version = read_version(os.path.join(REPO_ROOT, "CMakeLists.txt"))
    top = args.name.replace(VERSION_TOKEN, version)
    out_path = args.out.replace(VERSION_TOKEN, version)
    if not top or top in (".", "..") or "/" in top or "\\" in top:
        fail("bad top folder name: " + top)

    staging = os.path.abspath(args.staging)
    if not os.path.isdir(staging):
        fail("staging directory not found: " + staging)
    entries = collect(staging)
    if not entries:
        fail("staging directory is empty: " + staging)

    manifest_bytes = manifest_for(top, version, entries)
    write_archive(out_path, top, entries, manifest_bytes)

    total = sum(os.path.getsize(full) for _, full in entries if not os.path.islink(full))
    print("package_posix: %s" % os.path.abspath(out_path))
    print("  top folder: %s (version %s)" % (top, version))
    print("  files: %d, payload bytes: %d" % (len(entries), total))
    print("  archive sha256: %s" % sha256_of(out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
