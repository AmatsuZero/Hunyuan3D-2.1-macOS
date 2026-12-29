#!/usr/bin/env python3
"""Pack a fixed UV mesh and RGBA foreground and check Swift against Quality captures."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.numpy import load_file

from paint_bake import MESH, check_output, load_uv, write_mesh
from paint_conditions import ROTARY_LENGTHS
from paint_denoise import sha256, tensor


def prepare(source, output):
    check_output(source, output)
    mesh = source / "uv.npz"
    foreground = source / "foreground.png"
    with Image.open(foreground) as image:
        if image.mode != "RGBA" or max(image.size) > 4096:
            raise ValueError("Expected an RGBA foreground up to 4096 pixels per axis")
        size = {"width": image.width, "height": image.height}
        rgba = image.tobytes()
    write_mesh(output, *load_uv(mesh))
    (output / "foreground-size.json").write_text(json.dumps(size, indent=2) + "\n")
    (output / "foreground.rgba8").write_bytes(rgba)
    files = (*MESH, "cameras.json", "foreground-size.json", "foreground.rgba8")
    receipt = {
        "mesh_sha256": sha256(mesh),
        "foreground_sha256": sha256(foreground),
        "fixture_sha256": {name: sha256(output / name) for name in files},
    }
    (output / "fixture.json").write_text(json.dumps(receipt, indent=2) + "\n")


def checked_capture(directory, name):
    receipt = json.loads((directory / "capture.json").read_text())
    path = directory / name
    if sha256(path) != receipt[name]:
        raise ValueError(f"Changed Quality capture: {name}")
    return path


def compare(vae, denoise, swift):
    images = checked_capture(vae, "images.safetensors")
    conditions = checked_capture(denoise, "conditions.safetensors")
    trajectory = json.loads((vae / "capture.json").read_text())["trajectory"]
    if trajectory != json.loads((denoise / "capture.json").read_text())["python-output.safetensors"]:
        raise ValueError("Expected VAE and denoising captures from the same trajectory")
    candidate = load_file(swift)
    keys = {f"{axis}_{length}" for length in ROTARY_LENGTHS for axis in ("cos", "sin")}
    if set(candidate) != keys | {"rgb"}:
        raise ValueError("Expected reference and geometry RGB8 plus four rotary pairs")
    shape = (13, 512, 512, 3)
    reference = tensor(load_file(images), "rgb", shape, np.uint8)
    actual = tensor(candidate, "rgb", shape, np.uint8)
    channels = np.count_nonzero(reference != actual, axis=(1, 2, 3)).tolist()
    exact = {}
    with safe_open(conditions, framework="numpy") as capture:
        for key in sorted(keys):
            shape = (6, int(key.split("_")[1]), 64)
            expected = tensor({key: capture.get_tensor(key)}, key, shape, np.float32)
            values = tensor(candidate, key, shape, np.float32)
            exact[key] = expected.tobytes() == values.tobytes()
    return {
        "passed": not any(channels) and all(exact.values()),
        "changed_rgb_channels_per_view": channels, "rotary_bitwise": exact,
        "images_sha256": sha256(images), "conditions_sha256": sha256(conditions), "swift_sha256": sha256(swift),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("prepare")
    pack.add_argument("source", type=Path, help="Directory containing uv.npz and foreground.png")
    pack.add_argument("output", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("vae", type=Path)
    check.add_argument("denoise", type=Path)
    check.add_argument("swift", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
        return 0
    report = compare(args.vae, args.denoise, args.swift)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
