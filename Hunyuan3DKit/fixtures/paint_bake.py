#!/usr/bin/env python3
"""Prepare six Quality view pairs and check a Swift Paint bake on CPU."""
import argparse
import io
import json
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from paint_denoise import sha256


# tools/quality_demo/run_mlx_end_to_end.py, in generated_0..5 and generated_6..11 order.
CAMERAS = {
    "elevations": [0, 0, 0, 0, 90, -90],
    "azimuths": [0, 90, 180, 270, 0, 180],
    "bake_weights": [1.0, 0.1, 0.5, 0.1, 0.05, 0.05],
}
MESH = {"vertices.f32": ("<f4", 3), "faces.i32": ("<i4", 3), "uv.f32": ("<f4", 2)}
FILES = (*MESH, "cameras.json", *(f"view_{i}.rgb8" for i in range(12)))


def validate(vertices, faces, uv):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or uv.shape != (len(vertices), 2)
            or not np.all((uv >= 0) & (uv <= 1))):
        raise ValueError("Expected finite XYZ vertices and one UV in [0, 1] per vertex")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices) or faces.max() > np.iinfo(np.int32).max):
        raise ValueError("Expected indexed triangles within the vertex array")


def glb(path, *, textures=False):
    """Read the single untransformed, tightly packed mesh emitted by the two exporters."""
    data = path.read_bytes()
    magic, version, total, size, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected GLB 2.0 with a JSON chunk")
    doc = json.loads(data[20:20 + size])
    length, tag = struct.unpack_from("<I4s", data, 20 + size)
    binary = memoryview(data)[28 + size:]
    buffer, = doc["buffers"]
    if (tag != b"BIN\0" or length != len(binary) or "uri" in buffer
            or not 0 <= length - buffer["byteLength"] <= 3 or doc["asset"]["version"] != "2.0"):
        raise ValueError("Invalid embedded GLB buffer")
    mesh, = doc["meshes"]
    primitive, = mesh["primitives"]
    if (primitive.get("mode", 4) != 4 or [n["mesh"] for n in doc["nodes"] if "mesh" in n] != [0]
            or any({"matrix", "rotation", "scale", "translation"} & n.keys() for n in doc["nodes"])):
        raise ValueError("Expected one triangle mesh without node transforms")

    def lookup(key, index):
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid {key} index")
        return doc[key][index]

    def view(index):
        item = lookup("bufferViews", index)
        start = item.get("byteOffset", 0)
        end = start + item["byteLength"]
        if item["buffer"] != 0 or "byteStride" in item or not 0 <= start < end <= buffer["byteLength"]:
            raise ValueError("Invalid packed buffer view")
        return binary[start:end]

    def accessor(index, kind, width):
        entry = lookup("accessors", index)
        component, dtype = (5125, "<u4") if width == 1 else (5126, "<f4")
        if (entry["componentType"] != component or entry["type"] != kind
                or entry.get("byteOffset", 0) or "sparse" in entry or entry["count"] <= 0):
            raise ValueError(f"Expected packed {kind} accessor")
        return np.frombuffer(view(entry["bufferView"]), dtype).reshape(entry["count"], width)

    attrs = primitive["attributes"]
    vertices = accessor(attrs["POSITION"], "VEC3", 3)
    uv = accessor(attrs["TEXCOORD_0"], "VEC2", 2)
    faces = accessor(primitive["indices"], "SCALAR", 1).reshape(-1, 3)
    validate(vertices, faces, uv)
    if not textures:
        return vertices, faces, uv

    normals = accessor(attrs["NORMAL"], "VEC3", 3)
    if normals.shape != vertices.shape or not np.isfinite(normals).all():
        raise ValueError("Expected one finite normal per vertex")
    pbr = lookup("materials", primitive["material"])["pbrMetallicRoughness"]
    if pbr.get("metallicFactor", 1) != 1 or pbr.get("roughnessFactor", 1) != 1:
        raise ValueError("Expected unit metallic and roughness factors")
    images = []
    for key in ("baseColorTexture", "metallicRoughnessTexture"):
        texture = lookup("textures", pbr[key]["index"])
        image = lookup("images", texture["source"])
        with Image.open(io.BytesIO(view(image["bufferView"]))) as decoded:
            if (image["mimeType"] != "image/png" or decoded.format != "PNG"
                    or decoded.mode != "RGB" or decoded.size != (1024, 1024)):
                raise ValueError(f"Expected embedded 1024x1024 RGB PNG for {key}")
            images.append(np.asarray(decoded))
    return vertices, faces, uv, images


def flip_v(uv):
    result = uv.copy()
    result[:, 1] = 1 - result[:, 1]
    return result


def check_output(quality, output):
    root = Path(__file__).resolve().parents[2] / "artifacts"
    assets = Path(os.environ.get("HUNYUAN3D_ARTIFACTS_ROOT", root))
    bundles = Path(os.environ.get("HUNYUAN3D_MLX_BUNDLES", assets / "mlx-bundles"))
    target = output.resolve()
    if output.is_symlink() or target.exists():
        raise ValueError("Fixture directory must be new")
    for path in (root, assets, bundles, quality):
        path = path.resolve()
        if target.is_relative_to(path) or (path.exists() and any(path.samefile(p) for p in target.parents)):
            raise ValueError("Choose a new directory outside the input and model trees")


def load_uv(uv_path):
    with np.load(uv_path, allow_pickle=False) as source:
        vertices, faces, uv = source["vertices"].astype("<f4"), source["faces"], source["uv"].astype("<f4")
    validate(vertices, faces, uv)
    return vertices, faces, uv


def write_mesh(output, vertices, faces, uv):
    output.mkdir()
    vertices.tofile(output / "vertices.f32")
    faces.astype("<i4").tofile(output / "faces.i32")
    uv.tofile(output / "uv.f32")
    (output / "cameras.json").write_text(json.dumps(CAMERAS, indent=2) + "\n")


def prepare(quality, output, uv_path):
    check_output(quality, output)
    if uv_path:
        vertices, faces, uv = load_uv(uv_path)
    else:
        vertices, faces, gltf_uv = glb(quality / "textured_mlx_torchfree.glb")
        uv = flip_v(gltf_uv)
    views = []
    for i in range(12):
        with Image.open(quality / "paint_views" / f"generated_{i}.png") as image:
            if image.mode != "RGB" or image.size != (512, 512):
                raise ValueError(f"Expected 512x512 RGB view {i}")
            views.append(image.tobytes())
    write_mesh(output, vertices, faces, uv)
    for i, pixels in enumerate(views):
        (output / f"view_{i}.rgb8").write_bytes(pixels)
    receipt = {
        "mesh_sha256": sha256(uv_path or quality / "textured_mlx_torchfree.glb"),
        "fixture_sha256": {name: sha256(output / name) for name in FILES},
    }
    (output / "fixture.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return {"passed": True, "vertices": len(vertices), "faces": len(faces), **receipt}


def coverage(path):
    mask = np.fromfile(path, np.uint8).reshape(2048, 2048)
    if not mask.any() or not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Expected nonempty binary coverage (0/255)")
    return mask > 0


def verify(fixture, swift, reference, *, files=FILES):
    receipt = json.loads((fixture / "fixture.json").read_text())
    if {name: sha256(fixture / name) for name in files} != receipt["fixture_sha256"]:
        raise ValueError("Fixture checksum mismatch")
    vertices, faces, uv = (np.fromfile(fixture / name, dtype).reshape(-1, width)
                           for name, (dtype, width) in MESH.items())
    validate(vertices, faces, uv)
    path = swift / "paint.glb"
    points, indices, gltf_uv, (albedo, packed) = glb(path, textures=True)
    color = np.fromfile(swift / "albedo.rgb8", np.uint8).reshape(1024, 1024, 3)
    mr = np.fromfile(swift / "material.rgb8", np.uint8).reshape(1024, 1024, 3)
    mask = coverage(swift / "coverage.u8")
    checks = {
        "ordered_geometry_exact": np.array_equal(vertices[faces], points[indices]),
        "ordered_uv_exact": np.array_equal(flip_v(uv)[faces], gltf_uv[indices]),
        "embedded_albedo_exact": np.array_equal(color, albedo),
        "embedded_mr_exact": (not packed[..., 0].any() and np.array_equal(mr[..., 1], packed[..., 1])
                              and np.array_equal(mr[..., 0], packed[..., 2])),
    }
    summary = {"scope": "structure", "glb_sha256": sha256(path), "coverage_fraction": float(mask.mean())}
    if reference:
        if reference.samefile(swift / "coverage.u8"):
            raise ValueError("Use an independent reference coverage mask")
        expected = coverage(reference)
        iou = np.count_nonzero(mask & expected) / np.count_nonzero(mask | expected)
        summary["coverage_iou"] = iou
        checks["coverage_passed"] = iou >= 0.995
    return {"passed": all(checks.values()), **checks, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("quality", type=Path, help="Quality output containing paint_views and textured_mlx_torchfree.glb")
    make.add_argument("fixture", type=Path)
    make.add_argument("--uv", type=Path, help="Use original vertices/faces/uv NPZ to avoid OBJ export rounding")
    check = commands.add_parser("verify")
    check.add_argument("fixture", type=Path)
    check.add_argument("swift", type=Path)
    check.add_argument("--reference-coverage", type=Path, help="Independent 2048x2048 0/255 mask for IoU >= 0.995")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            report = prepare(args.quality, args.fixture, args.uv)
        else:
            report = verify(args.fixture, args.swift, args.reference_coverage)
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error) as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
