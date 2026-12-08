#!/usr/bin/env python3
"""R4 cumulative Torch-free MLX paint diffusion validation (VAE + DINOv2 + UNet + CFG + UniPC).

Forbids importing torch, torchvision, diffusers, and transformers at runtime.
Runs fixed512, reference384, and a repeat fixed512 call on the same instance
to verify quality, timing, peak memory, and zero cross-request cache leakage.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image


class _BlockTorchStack:
    _BLOCKED = ("torch", "torchvision", "diffusers", "transformers")

    def find_spec(self, fullname, path, target=None):
        for prefix in self._BLOCKED:
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ImportError(f"Blocked import in Torch-free R4 paint mode: {fullname}")
        return None


sys.meta_path.insert(0, _BlockTorchStack())

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))

import mlx.core as mx  # noqa: E402
from hy3dpaint.mlx_paint_pipeline import MLXPaintPipeline  # noqa: E402


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_diff(ref_rgb: np.ndarray, cand_rgb: np.ndarray) -> dict:
    delta = np.abs(cand_rgb.astype(np.int16) - ref_rgb.astype(np.int16))
    px = delta.max(axis=-1)
    idx, y, x = np.unravel_index(px.argmax(), px.shape)
    return {
        "mean_abs_255": float(delta.mean()),
        "max_abs_255": int(px.max()),
        "peak_view": int(idx),
        "peak_xy": [int(x), int(y)],
        "pixels_above_32": int((px > 32).sum()),
        "per_image_max_255": px.max(axis=(1, 2)).tolist(),
        "image5_max_255": int(px[5].max()),
        "image11_max_255": int(px[11].max()),
    }


def load_fixture_inputs(fixtures_dir: Path):
    meta = json.loads((fixtures_dir / "fixtures.json").read_text())
    ref = Image.open(fixtures_dir / "reference.png").convert("RGB")
    normals = [Image.open(fixtures_dir / f"normal_{i}.png").convert("RGB") for i in range(6)]
    positions = [Image.open(fixtures_dir / f"position_{i}.png").convert("RGB") for i in range(6)]
    azims = meta["cameras"]["azims"]
    return ref, normals, positions, azims


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-dir", type=Path, required=True)
    parser.add_argument("--vae-bundle", type=Path, required=True)
    parser.add_argument("--condition-bundle", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dino-dir", type=Path, required=True)
    parser.add_argument("--evidence-20261208", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    pipe = MLXPaintPipeline(
        vae_bundle=args.vae_bundle,
        vae_config=args.model_dir / "vae" / "config.json",
        dino_dir=args.dino_dir,
        condition_bundle=args.condition_bundle,
        inner_unet_bundle=args.bundles_dir / "paint-inner-unet-fp16.safetensors",
        reference_unet_bundle=args.bundles_dir / "paint-reference-unet-fp32.safetensors",
        scheduler_config=args.model_dir / "scheduler" / "scheduler_config.json",
        vae_decode_chunk_size=2,
        rowwise_reference_linear2=True,
        cache_limit_mib=1024,
    )

    init_latents = np.load(args.evidence_20261208 / "initial-noise-torch251-seed0.npy", allow_pickle=False)
    cases_spec = [
        ("fixed512", args.evidence_20261208 / "fixtures-base", args.evidence_20261208 / "fixed512-torch"),
        ("reference384", args.evidence_20261208 / "fixtures-384", args.evidence_20261208 / "reference384-torch"),
        ("fixed512_repeat", args.evidence_20261208 / "fixtures-base", args.evidence_20261208 / "fixed512-torch"),
    ]

    results = {}
    saved_rgb = {}
    for name, fixtures_dir, torch_ref_dir in cases_spec:
        ref, normals, positions, azims = load_fixture_inputs(fixtures_dir)
        out = pipe.generate(
            ref,
            normals,
            positions,
            camera_azims=azims,
            num_inference_steps=15,
            guidance_scale=3.0,
            reference_scale=1.0,
            mva_scale=1.0,
            width=512,
            height=512,
            initial_latents_nchw=init_latents,
            deterministic_vae_encode=True,
        )
        cdir = out_dir / name
        cdir.mkdir(parents=True, exist_ok=False)
        png_hashes = {}
        rgb_list = []
        for i, im in enumerate(out["images"]):
            p = cdir / f"generated_{i}.png"
            im.save(p)
            png_hashes[p.name] = sha256_file(p)
            rgb_list.append(np.asarray(im, dtype=np.uint8))
        cand_rgb = np.stack(rgb_list, axis=0)
        saved_rgb[name] = cand_rgb
        np.save(cdir / "final_latents_nchw.npy", out["final_latents_nchw"], allow_pickle=False)

        ref_rgb = np.stack([
            np.asarray(Image.open(torch_ref_dir / f"generated_{i}.png").convert("RGB"), dtype=np.uint8)
            for i in range(12)
        ], axis=0)
        diff = image_diff(ref_rgb, cand_rgb)
        results[name] = {
            "timings_s": out["timings_s"],
            "mlx_peak_mib": round(out["mlx_peak_memory_bytes"] / (1024 * 1024), 1),
            "reference_cache_layers": out["reference_cache_layers"],
            "vs_torch_capture": diff,
            "png_sha256": png_hashes,
        }

    repeat_diff = image_diff(saved_rgb["fixed512"], saved_rgb["fixed512_repeat"])
    if repeat_diff["max_abs_255"] != 0:
        raise RuntimeError(f"Repeat fixed512 after reference384 drifted: max_abs={repeat_diff['max_abs_255']}")

    blocked_loaded = [m for m in ("torch", "torchvision", "diffusers", "transformers") if m in sys.modules]
    if blocked_loaded:
        raise RuntimeError(f"Blocked modules imported: {blocked_loaded}")

    report = {
        "stage": "R4-paint-mlx-torch-free-e2e",
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "blocked_modules_loaded": blocked_loaded,
        "load_timings_s": pipe.load_timings_s,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "repeat_reset_exact": repeat_diff["max_abs_255"] == 0,
        "repeat_diff": repeat_diff,
        "cases": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    compact = {
        "blocked_modules_loaded": blocked_loaded,
        "load_total_s": round(pipe.load_timings_s["total"], 2),
        "repeat_reset_exact": report["repeat_reset_exact"],
        "cases": {
            k: {
                "total_s": round(v["timings_s"]["total"], 2),
                "denoise_s": round(v["timings_s"]["denoise_15steps"], 2),
                "vae_dec_s": round(v["timings_s"]["vae_decode"], 2),
                "peak_mib": v["mlx_peak_mib"],
                "vs_torch_mean_255": round(v["vs_torch_capture"]["mean_abs_255"], 4),
                "vs_torch_max_255": v["vs_torch_capture"]["max_abs_255"],
                "img5_max": v["vs_torch_capture"]["image5_max_255"],
                "img11_max": v["vs_torch_capture"]["image11_max_255"],
            }
            for k, v in results.items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
