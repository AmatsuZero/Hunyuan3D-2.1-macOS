#!/usr/bin/env python3
"""Build and check Swift parity fixtures from the exact Bundle v2 packed tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hy3dshape"), str(ROOT)]
from hy3dshape.mlx_dit import HunYuanDiTBlock, MLXHunYuanDiTPlain

COMPONENT = "shape-dit-q8-blocks-only"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed_weights(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["schema"] != "hunyuan3d.mobile.model-bundle" or manifest["version"] != 2:
        raise ValueError("expected Bundle v2")
    if manifest["compatibility"]["optional_quantization"] != "mlx-affine-v1":
        raise ValueError("unexpected packed weight format")
    component = next(row for row in manifest["components"] if row["id"] == COMPONENT)
    payload = component["payload"]
    source = bundle / f"{COMPONENT}.safetensors"
    quant = component["quantization"]
    if (source.name != payload["file"] or source.stat().st_size != payload["bytes"]
            or (quant["scheme"], quant["bits"], quant["group_size"], quant["packed_weight"])
            != ("affine", 8, 64, "uint32") or digest(source) != payload["sha256"]):
        raise ValueError("unexpected or corrupt q8 payload")
    weights = mx.load(str(source))
    packed = {key.removesuffix(".scales") for key in weights if key.endswith(".scales")}
    if packed != set(quant["module_paths"]) or not packed:
        raise ValueError("q8 layer coverage differs from Bundle v2 manifest")
    return source, weights, payload["sha256"]


def load_q8_model(model, weights):
    selected = {key.removesuffix(".scales") for key in weights if key.endswith(".scales")}
    nn.quantize(model, group_size=64, bits=8,
                class_predicate=lambda name, module: name in selected)
    model.load_weights(list(weights.items()), strict=True)
    return model


def block_fixture(source, directory, block_inputs):
    _, weights, sha = packed_weights(source)
    prefix = "blocks.15."
    block_weights = {key.removeprefix(prefix): tensor for key, tensor in weights.items()
                     if key.startswith(prefix)}
    inputs = {key: tensor for key, tensor in mx.load(str(block_inputs)).items()
              if key.startswith("shape_")}
    block = load_q8_model(HunYuanDiTBlock(2048, 16, 1024, qk_norm=True, skip_connection=True,
                                         use_moe=True), block_weights)
    prediction = block(inputs["shape_input"], inputs["shape_condition"], inputs["shape_skip"])
    mx.eval(prediction)
    mx.save_safetensors(str(directory / "shape-q8-block.safetensors"), block_weights)
    return inputs, prediction, sha


def prediction_fixture(source, directory, foreground, native_image_library):
    from PIL import Image

    sys.path.insert(0, str(ROOT / "tools/quality_demo"))
    from run_mlx_end_to_end import NativeImageOps
    from hy3dshape.mlx_shape_pipeline import recenter_image_v2
    from hy3dpaint.mlx_dinov2 import MLXDinoV2, preprocess_for_shape

    checkpoint = ROOT / "artifacts/mlx-bundles/shape/shape-conditioner-dinov2l-float16.safetensors"
    weights, metadata = mx.load(str(checkpoint), return_metadata=True)
    dino = MLXDinoV2(weights, json.loads(metadata["dinov2_config_json"]), mx.float16)
    native = NativeImageOps(native_image_library) if native_image_library else None
    with Image.open(foreground) as image:
        recentered = recenter_image_v2(image, image_ops=native)
    pixels = preprocess_for_shape(recentered, image_ops=native)
    condition = dino.forward_pixel_values(pixels)
    mx.eval(condition)
    del dino, weights
    mx.clear_cache()
    path, weights, sha = packed_weights(source)
    latent = mx.array(np.random.default_rng(42).standard_normal((1, 4096, 64)).astype(np.float16))
    model = load_q8_model(MLXHunYuanDiTPlain(), weights)
    prediction = model(latent, mx.zeros((1,), dtype=mx.float16), condition)
    mx.eval(prediction)
    (directory / path.name).symlink_to(path.resolve())
    return {"latent": latent, "condition": condition}, prediction, sha


def compare(directory, limit):
    reference = directory / "python-output.safetensors"
    candidate = directory / "swift-output.safetensors"
    a, b = (np.asarray(mx.load(str(path))["prediction"]).astype(np.float64)
            for path in (reference, candidate))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid Swift comparison output")
    delta = b - a
    nrmse = np.linalg.norm(delta) / np.linalg.norm(a)
    print(json.dumps({"shape": list(a.shape), "python_sha256": digest(reference),
                      "swift_sha256": digest(candidate), "max_abs": float(np.max(np.abs(delta))),
                      "nrmse": float(nrmse), "threshold": limit, "passed": bool(nrmse <= limit)},
                     indent=2, allow_nan=False))
    return 0 if nrmse <= limit else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("block", "prediction", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--block-input", type=Path)
    parser.add_argument("--foreground", type=Path)
    parser.add_argument("--native-image-library", type=Path)
    parser.add_argument("--limit", type=float, default=0.01)
    args = parser.parse_args()
    directory = args.directory.resolve()
    artifacts = (ROOT / "artifacts").resolve()
    if directory.is_relative_to(artifacts):
        parser.error("fixture output must be outside the shared artifact tree")
    if args.action == "compare":
        return compare(directory, args.limit)
    if not args.bundle or (args.action == "block" and not args.block_input) or (
            args.action == "prediction" and not args.foreground):
        parser.error("provide --bundle and the applicable --block-input or --foreground")
    directory.mkdir()
    mx.set_cache_limit(64 * 1024 * 1024)
    if args.action == "block":
        mx.set_default_device(mx.cpu)
        inputs, expected, sha = block_fixture(args.bundle, directory, args.block_input)
    else:
        mx.set_default_device(mx.gpu)
        inputs, expected, sha = prediction_fixture(args.bundle, directory, args.foreground,
                                                   args.native_image_library)
    mx.save_safetensors(str(directory / "input.safetensors"), inputs)
    mx.save_safetensors(str(directory / "python-output.safetensors"), {"prediction": expected})
    print(json.dumps({"stage": args.action, "payload_sha256": sha, "shape": list(expected.shape),
                      "oracle": "python-mlx-cpu" if args.action == "block" else "python-mlx-metal",
                      "mlx_peak_bytes": mx.get_peak_memory()}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
