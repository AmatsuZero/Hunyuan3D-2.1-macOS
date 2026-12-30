#!/usr/bin/env python3
"""Create/check local block parity fixtures. Source weights are opened read-only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "hy3dshape"), str(ROOT)]


def select(path, prefix):
    params = mx.load(str(path))
    return {name.removeprefix(prefix): value for name, value in params.items()
            if name.startswith(prefix)}


def create(target):
    from hy3dshape.mlx_dit import HunYuanDiTBlock
    from hy3dpaint.mlx_unet import Basic2p5DTransformerBlock, get_3d_rotary_pos_embed

    target.mkdir(exist_ok=False)
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(42)

    def normal(*shape):
        return mx.array(rng.standard_normal(shape).astype(np.float16))

    root = ROOT / "artifacts" / "mlx-bundles"
    shape_weights = select(root / "shape" / "shape-dit-float16.safetensors", "blocks.15.")
    paint_weights = select(root / "paint" / "paint-inner-unet-fp16.safetensors",
                           "down_block_0.attentions.0.transformer_blocks.0.")
    shape = HunYuanDiTBlock(2048, 16, 1024, qk_norm=True, skip_connection=True, use_moe=True)
    shape.load_weights(list(shape_weights.items()), strict=True)
    paint = Basic2p5DTransformerBlock(320, 5, 1024)
    paint.load_weights(list(paint_weights.items()), strict=True)
    voxels = mx.array(rng.integers(0, 16, (1, 16, 3), dtype=np.int32))
    cos, sin = get_3d_rotary_pos_embed(mx.repeat(voxels, 2, axis=0), 64, 16)
    inputs = {
        "shape_input": normal(1, 20, 2048), "shape_condition": normal(1, 18, 1024),
        "shape_skip": normal(1, 20, 2048), "paint_input": normal(4, 8, 320),
        "paint_text": normal(4, 9, 1024), "paint_reference": normal(1, 16, 320),
        "paint_dino": normal(1, 6, 1024), "paint_cos": cos, "paint_sin": sin,
    }
    expected = {
        "shape": shape(inputs["shape_input"], inputs["shape_condition"], inputs["shape_skip"]),
        "paint": paint(inputs["paint_input"], inputs["paint_text"], 2, inputs["paint_reference"],
                       inputs["paint_dino"], {16: {"voxel_indices": voxels, "voxel_resolution": 16}},
                       ref_scale=0.8, mva_scale=0.7),
    }
    mx.eval(expected)
    for name, arrays in (("shape-weights", shape_weights), ("paint-weights", paint_weights),
                         ("input", inputs), ("python-output", expected)):
        mx.save_safetensors(str(target / f"{name}.safetensors"), arrays)
    print(json.dumps({"shape_weight_tensors": len(shape_weights), "paint_weight_tensors": len(paint_weights),
                      "outputs": {key: list(value.shape) for key, value in expected.items()}}, indent=2))


def compare(target):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    baseline = target / "python-output.safetensors"
    candidate = target / "swift-output.safetensors"
    a, b = mx.load(str(baseline)), mx.load(str(candidate))
    result = {"python_sha256": digest(baseline), "swift_sha256": digest(candidate), "metrics": {}}
    for name in ("shape", "paint"):
        left, right = np.asarray(a[name]).astype(np.float64), np.asarray(b[name]).astype(np.float64)
        if left.shape != right.shape or not np.isfinite(right).all():
            raise ValueError(f"invalid Swift result {name}")
        delta = right - left
        result["metrics"][name] = {
            "shape": list(left.shape), "max_abs": float(np.max(np.abs(delta))),
            "nrmse": float(np.linalg.norm(delta) / np.linalg.norm(left)),
            "cosine": float(np.vdot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))),
        }
    limit = 0.01
    result["nrmse_limit"] = limit
    result["passed"] = all(row["nrmse"] <= limit for row in result["metrics"].values())
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "compare"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    target = args.directory.resolve()
    if target == (ROOT / "artifacts").resolve() or (ROOT / "artifacts").resolve() in target.parents:
        parser.error("the fixture directory must be outside the artifact tree")
    if args.action == "create":
        return create(target)
    return compare(target)


if __name__ == "__main__":
    sys.exit(main())
