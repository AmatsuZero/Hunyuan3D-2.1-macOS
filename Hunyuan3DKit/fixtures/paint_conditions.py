#!/usr/bin/env python3
"""Replace selected native Paint inputs with Quality tensors for paired replay."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load_file, save_file

from paint_denoise import sha256, tensor


ROTARY_LENGTHS = (384, 1536, 6144, 24576)
REFERENCE_LEVELS = ((4096, 320), (1024, 640), (256, 1280))
GROUPS = ("geometry", "reference", "dino", "rotary")


def reference_shapes():
    shapes = {"mid_0_0": (3, 64, 1280)}
    for level, (length, width) in enumerate(REFERENCE_LEVELS):
        for layer in range(2):
            shapes[f"down_{level}_{layer}_0"] = (3, length, width)
        for layer in range(3):
            shapes[f"up_{3 - level}_{layer}_0"] = (3, length, width)
    return shapes


def validate(arrays):
    tensor(arrays, "model_input", (36, 12, 64, 64), np.float16)
    tensor(arrays, "paint_text", (36, 77, 1024), np.float16)
    tensor(arrays, "paint_dino", (3, 1028, 1024), np.float16)
    for key, shape in reference_shapes().items():
        tensor(arrays, key, shape, np.float16)
    for length in ROTARY_LENGTHS:
        for axis in ("cos", "sin"):
            tensor(arrays, f"{axis}_{length}", (6, length, 64), np.float32)
    if len(arrays) != 27:
        raise ValueError("Unexpected extra tensors in Paint conditions")


def mix(native, quality, groups):
    """Keep the initial latent and text fixed across all substitutions."""
    validate(native)
    validate(quality)
    if native["model_input"][:, :4].tobytes() != quality["model_input"][:, :4].tobytes():
        raise ValueError("Different initial latents")
    if native["paint_text"].tobytes() != quality["paint_text"].tobytes():
        raise ValueError("Different text conditions")

    result = native.copy()
    if "geometry" in groups:
        hybrid = native["model_input"].copy()
        hybrid[:, 4:] = quality["model_input"][:, 4:]
        result["model_input"] = hybrid
    if "dino" in groups:
        result["paint_dino"] = quality["paint_dino"]
    if "reference" in groups:
        for key in reference_shapes():
            result[key] = quality[key]
    if "rotary" in groups:
        for key in quality:
            if key.startswith(("cos_", "sin_")):
                result[key] = quality[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("output", type=Path, help="New directory for conditions.safetensors")
    parser.add_argument("--replace", choices=GROUPS, nargs="+", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    artifacts = Path(os.environ.get("HUNYUAN3D_ARTIFACTS_ROOT", root / "artifacts")).resolve()
    bundles = Path(os.environ.get("HUNYUAN3D_MLX_BUNDLES", artifacts / "mlx-bundles")).resolve()
    output = args.output.resolve()
    if args.output.is_symlink() or output.exists() or any(output.is_relative_to(p) for p in (artifacts, bundles)):
        parser.error("choose a fresh output directory outside the model tree")
    if len(set(args.replace)) != len(args.replace):
        parser.error("specify each group once")
    try:
        if args.native.samefile(args.quality):
            parser.error("choose distinct input files")
        native = load_file(args.native)
        result = mix(native, load_file(args.quality), args.replace)
    except (OSError, SafetensorError, ValueError) as error:
        parser.error(str(error))
    changed = sorted(k for k, value in result.items() if value.tobytes() != native[k].tobytes())
    if not changed:
        parser.error("the substitution changed no tensors")
    output.mkdir()
    path = output / "conditions.safetensors"
    save_file(result, path)
    print(json.dumps({
        "native_sha256": sha256(args.native),
        "quality_sha256": sha256(args.quality),
        "output_sha256": sha256(path),
        "replace": args.replace,
        "changed_keys": changed,
    }, indent=2))


if __name__ == "__main__":
    main()
