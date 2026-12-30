#!/usr/bin/env python3
"""Prepare isolated Swift Shape Only fixtures and inspect exported GLBs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import mlx.core as mx
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
SHAPE = ROOT / "artifacts/mlx-bundles/shape"
sys.path[:0] = [str(ROOT / "hy3dshape"), str(ROOT / "tools/quality_demo"), str(ROOT)]


def prepare(args):
    out = args.directory.resolve()
    if out.is_relative_to(SHAPE.parent.parent.resolve()):
        raise ValueError("fixture output must be outside the shared artifact tree")
    out.mkdir()
    (out / "settings.json").write_text(json.dumps({"resolution": args.resolution, "steps": args.steps,
                                                   "seed": 42}, indent=2) + "\n")
    for name in ("shape-vae-decoder-float16.safetensors", "shape-conditioner-dinov2l-float16.safetensors"):
        (out / name).symlink_to((SHAPE / name).resolve(strict=True))
    if args.bundle:
        name = "shape-dit-q8-blocks-only.safetensors"
        (out / name).symlink_to((args.bundle / name).resolve(strict=True))
    if args.latents:
        latent = np.load(args.latents, allow_pickle=False)
        if latent.shape != (1, 4096, 64) or latent.dtype != np.float16:
            raise ValueError("expected an FP16 [1,4096,64] latent")
        mx.save_safetensors(str(out / "input.safetensors"), {"latent": mx.array(latent)})
    if args.foreground:
        shutil.copyfile(args.foreground, out / "foreground.png")


def nrmse(reference, candidate):
    a, b = (np.asarray(value, dtype=np.float64) for value in (reference, candidate))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid parity tensors")
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def condition(directory, native_library):
    from hy3dpaint.mlx_dinov2 import MLXDinoV2, preprocess_for_shape
    from hy3dshape.mlx_shape_pipeline import recenter_image_v2
    from run_mlx_end_to_end import NativeImageOps

    weights, info = mx.load(str(directory / "shape-conditioner-dinov2l-float16.safetensors"),
                            return_metadata=True)
    model = MLXDinoV2(weights, json.loads(info["dinov2_config_json"]), mx.float16)
    native = NativeImageOps(native_library)
    with Image.open(directory / "foreground.png") as image:
        recentered = recenter_image_v2(image, image_ops=native)
    pixels = preprocess_for_shape(recentered, image_ops=native)
    swift = mx.load(str(directory / "swift-condition.safetensors"))
    same_pixels = model(swift["pixels"])
    python = model(pixels)

    result = {
        "pixels_nrmse": nrmse(pixels, swift["pixels"]),
        "same_pixels_condition_nrmse": nrmse(same_pixels, swift["condition"]),
        "foreground_condition_nrmse": nrmse(python, swift["condition"]),
        "condition_shape": list(swift["condition"].shape),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["same_pixels_condition_nrmse"] <= 0.01 else 1


def vae_parity(directory):
    from hy3dshape.mlx_shape_vae import MLXShapeVAE

    latent = mx.load(str(directory / "input.safetensors"))["latent"]
    weights = mx.load(str(directory / "shape-vae-decoder-float16.safetensors"))
    model = MLXShapeVAE()
    weights.setdefault("geo_decoder.fourier_embedder.frequencies", model.geo_decoder.fourier_embedder.frequencies)
    model.load_weights(list(weights.items()), strict=True)
    swift = mx.load(str(directory / "swift-vae.safetensors"))
    decoded = model.decode_latents(latent)
    model.geo_decoder.cache_kv(decoded)
    logits = model.geo_decoder(swift["points"])
    mx.eval(logits)
    result = {
        "decoded_shape": list(decoded.shape),
        "query_count": logits.shape[1],
        "decoded_nrmse": nrmse(decoded, swift["decoded"]),
        "logits_nrmse": nrmse(logits, swift["logits"]),
        "sign_agreement": float(np.mean((np.asarray(logits) > 0) == (np.asarray(swift["logits"]) > 0))),
        "threshold": 0.01,
    }
    result["passed"] = max(result["decoded_nrmse"], result["logits_nrmse"]) <= result["threshold"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


def geometry(source):
    mesh = trimesh.load(source, force="mesh", process=False)
    with source.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "sha256": sha, "vertices": len(mesh.vertices), "faces": len(mesh.faces),
        "finite": bool(np.isfinite(mesh.vertices).all()), "watertight": bool(mesh.is_watertight),
        "consistent_winding": bool(mesh.is_winding_consistent), "euler": int(mesh.euler_number),
        "volume": float(mesh.volume), "bounds": mesh.bounds.tolist(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if (result["faces"] > 0 and result["finite"] and result["watertight"]
                 and result["consistent_winding"] and result["volume"] > 0) else 1


def summarize_device(source, settings):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    settings = json.loads(settings.read_text())
    stages = {row["label"]: row for row in rows}
    expected = [f"dit_{step}_{branch}_{block}" for step in range(settings["steps"])
                for branch in range(2) for block in range(21)]
    observed = [row["label"] for row in rows if row["label"].startswith("dit_")]
    result = {
        "settings": settings,
        "final": rows[-1]["label"],
        "samples": len(rows),
        "elapsed_s": rows[-1]["elapsedSeconds"],
        "dit_block_samples": len(observed),
        "dit_block_sequence_complete": observed == expected,
        "peak_sampled_physical_mib": max(row["physFootprintMiB"] for row in rows),
        "mlx_peak_mib": max(row["mlxPeakBytes"] for row in rows) / (1024 ** 2),
        "min_available_mib": min(row["osProcAvailableMiB"] for row in rows),
        "thermal_states": sorted({row["thermalState"] for row in rows}),
        "increased_memory_limit_requested": rows[0]["increasedLimitRequested"],
        "stage_elapsed_s": {name: stages[name]["elapsedSeconds"]
                            for name in ("conditioning_start", "conditioning_done", "denoise_done",
                                         "vae_start", "volume_start", "shape_generation_complete") if name in stages},
        "dit_step_end_s": [stages[label]["elapsedSeconds"] for label in expected[41::42] if label in stages],
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    point_count = (settings["resolution"] + 1) ** 3
    final_volume = f"volume_{point_count}_{point_count}"
    passed = result["final"] == "shape_generation_complete" and expected == observed and final_volume in stages
    return 0 if passed else 1


def review(reference, candidate, target, native_library):
    from PIL import ImageDraw
    from run_mlx_end_to_end import MLXMeshRender, NativeImageOps

    sys.path.insert(0, str(ROOT / "experiments/apple-mobile-runtime/round2-low-memory"))
    from compare import CAMERAS, pair_meshes

    result = pair_meshes([reference, candidate])
    native = NativeImageOps(native_library)
    sheet = Image.new("RGB", (1024, 556), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    masks = []
    for row, (label, source) in enumerate((("Python macOS baseline", reference), ("Swift Shape Only", candidate))):
        mesh = trimesh.load(source, force="mesh", process=False)
        render = MLXMeshRender(default_resolution=256, texture_size=256, image_ops=native)
        render.load_mesh(mesh=mesh)
        row_masks = []
        top = row * 278
        draw.text((10, top + 5), label, fill=(25, 25, 25))
        for view, (elevation, azimuth) in enumerate(CAMERAS):
            frame = render.render_normal(elevation, azimuth, use_abs_coor=True, return_type="pl").convert("RGB")
            sheet.paste(frame, (view * 256, top + 22))
            row_masks.append(render.render_alpha(elevation, azimuth)[0, ..., 0] > 0)
        masks.append(row_masks)
    result["silhouette_cameras_elevation_azimuth_degrees"] = CAMERAS
    result["silhouette_normalization"] = "each mesh centered and scaled by the renderer"
    result["surface_distance_coordinates"] = "original GLB coordinates"
    result["silhouette_iou_4_views"] = [float((a & b).sum() / (a | b).sum()) if (a | b).any() else None
                                        for a, b in zip(*masks)]
    with target.open("xb") as output:
        sheet.save(output, format="PNG")
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    fixtures = subparsers.add_parser("prepare")
    fixtures.add_argument("directory", type=Path)
    fixtures.add_argument("--bundle", type=Path)
    fixtures.add_argument("--foreground", type=Path)
    fixtures.add_argument("--latents", type=Path)
    fixtures.add_argument("--resolution", type=int, default=32)
    fixtures.add_argument("--steps", type=int, default=15)
    conditioning = subparsers.add_parser("compare-condition")
    conditioning.add_argument("directory", type=Path)
    conditioning.add_argument("--native-library", type=Path, required=True)
    vae = subparsers.add_parser("compare-vae")
    vae.add_argument("directory", type=Path)
    mesh = subparsers.add_parser("check-glb")
    mesh.add_argument("source", type=Path)
    mobile = subparsers.add_parser("summarize-device")
    mobile.add_argument("source", type=Path)
    mobile.add_argument("settings", type=Path)
    comparison = subparsers.add_parser("review-glb")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("preview", type=Path)
    comparison.add_argument("--native-library", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        return prepare(args)
    if args.action == "compare-condition":
        return condition(args.directory, args.native_library)
    if args.action == "compare-vae":
        return vae_parity(args.directory)
    if args.action == "summarize-device":
        return summarize_device(args.source, args.settings)
    if args.action == "review-glb":
        return review(args.reference, args.candidate, args.preview, args.native_library)
    return geometry(args.source)


if __name__ == "__main__":
    sys.exit(main())
