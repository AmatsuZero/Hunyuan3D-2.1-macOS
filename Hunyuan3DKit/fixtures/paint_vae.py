#!/usr/bin/env python3
"""Prepare the two Paint VAE boundaries and compare independent Swift outputs."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from capture_paint_denoise import AZIMUTHS, ROOT, rgb
from paint_denoise import STEPS, metrics, sha256, tensor

VIEWS = 2 * len(AZIMUTHS)
PIXELS = (VIEWS, 512, 512, 3)
LATENTS = (VIEWS, 4, 64, 64)


def prepare(images, trajectory, weights, config, output):
    import mlx.core as mx

    from hy3dpaint.mlx_paint_pipeline import _pil_list_to_01_nhwc, _postprocess_nhwc_to_pil
    from hy3dpaint.mlx_paint_vae import load_vae

    artifacts = Path(os.environ.get("HUNYUAN3D_ARTIFACTS_ROOT", ROOT / "artifacts"))
    bundles = Path(os.environ.get("HUNYUAN3D_MLX_BUNDLES", artifacts / "mlx-bundles"))
    protected = (images, weights.parent, config.parent, artifacts, bundles)
    if output.is_symlink() or output.exists() or any(output.resolve().is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Choose a fresh directory outside the image and model trees")

    camera_file = images / "cameras.json"
    if camera_file.exists():
        cameras = json.loads(camera_file.read_text())
        if cameras["azimuths"] != AZIMUTHS or cameras["elevations"] != [0, 0, 0, 0, 90, -90]:
            raise ValueError("Unexpected Paint camera order")
    names = ["reference", *(f"{kind}_{i}" for kind in ("normal", "position") for i in range(len(AZIMUTHS)))]
    views = [rgb(images / f"{name}.png") for name in names]
    with safe_open(trajectory, framework="numpy") as capture:
        latents = {"latent": capture.get_tensor(f"latent_{STEPS - 1}")}
    final = tensor(latents, "latent", LATENTS, np.float16)

    mx.set_cache_limit(64 * 1024 * 1024)
    vae = load_vae(weights, config, expected_dtype="float16")
    encoded = vae.encode((_pil_list_to_01_nhwc(views) - 0.5) * 2, deterministic=True, scale=True, chunk_size=1)
    latent = np.ascontiguousarray(np.asarray(encoded.transpose(0, 3, 1, 2).astype(mx.float16)))
    unscaled = (mx.array(final) / vae.decoder.scaling_factor).transpose(0, 2, 3, 1)
    decoded = np.ascontiguousarray(np.asarray(vae.decode(unscaled, chunk_size=1)))
    pixels = np.stack([np.asarray(image) for image in _postprocess_nhwc_to_pil(decoded)])
    oracle = {"latent": latent, "decoded": decoded, "rgb": pixels}
    tensor(oracle, "latent", (VIEWS + 1, *LATENTS[1:]), np.float16)
    tensor(oracle, "decoded", PIXELS, np.float16)
    tensor(oracle, "rgb", PIXELS, np.uint8)

    output.mkdir()
    save_file({"rgb": np.stack([np.asarray(image) for image in views])}, output / "images.safetensors")
    save_file(latents, output / "latents.safetensors")
    save_file(oracle, output / "python.safetensors")
    report = {p.name: sha256(p) for p in output.glob("*.safetensors")}
    report.update(weights=sha256(weights), config=sha256(config), trajectory=sha256(trajectory))
    (output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")


def compare(directory, encoded, decoded):
    oracle = directory / "python.safetensors"
    receipt = json.loads((directory / "capture.json").read_text())
    for name in ("images.safetensors", "latents.safetensors", oracle.name):
        if sha256(directory / name) != receipt[name]:
            raise ValueError(f"Paint VAE capture changed: {name}")
    if oracle.samefile(encoded) or oracle.samefile(decoded):
        raise ValueError("Expected the original Python capture and independent Swift outputs")
    expected, encoder, decoder = map(load_file, (oracle, encoded, decoded))
    if set(encoder) != {"latent"} or set(decoder) != {"decoded", "rgb"}:
        raise ValueError("Unexpected Paint VAE output tensors")
    actual = encoder | decoder
    results = {}
    for key, shape in (("latent", (VIEWS + 1, *LATENTS[1:])), ("decoded", PIXELS)):
        reference = tensor(expected, key, shape, np.float16)
        candidate = tensor(actual, key, shape, np.float16)
        results[key] = [metrics(a, b) for a, b in zip(reference, candidate, strict=True)]

    reference_rgb = tensor(expected, "rgb", PIXELS, np.uint8)
    actual_rgb = tensor(actual, "rgb", PIXELS, np.uint8)
    normalized = actual["decoded"].astype(np.float32) / 2 + 0.5
    converted = np.round(np.clip(normalized, 0, 1) * 255).astype(np.uint8)
    for index, row in enumerate(results["decoded"]):
        row["rgb8_mae"] = float(np.abs(actual_rgb[index].astype(np.int16) - reference_rgb[index]).mean())
        row["postprocess_exact"] = bool(np.array_equal(converted[index], actual_rgb[index]))
        row["passed"] &= row["postprocess_exact"]
    passed = all(row["passed"] for group in results.values() for row in group)
    return {"passed": passed, "metrics": results, "encoded_sha256": sha256(encoded),
            "decoded_sha256": sha256(decoded), "oracle_sha256": receipt[oracle.name]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("prepare")
    for name in ("images", "trajectory", "weights", "config", "output"):
        capture.add_argument(name, type=Path)
    check = commands.add_parser("compare")
    for name in ("directory", "encoded", "decoded"):
        check.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.images, args.trajectory, args.weights, args.config, args.output)
        return 0
    report = compare(args.directory, args.encoded, args.decoded)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
