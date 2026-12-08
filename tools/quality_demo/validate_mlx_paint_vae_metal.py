#!/usr/bin/env python3
"""Real-size [12, 4, 64, 64] paint VAE decoder comparison: Torch/MPS fp16 vs Torch-free MLX Metal."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))


class _BlockTorchImport:
    """Meta-path hook that guarantees Torch cannot be imported during MLX validation."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError(f"Torch import is forbidden in Torch-free MLX mode: {fullname}")
        return None


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_metrics(expected: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    exp = expected.astype(np.float64)
    act = actual.astype(np.float64)
    delta = act - exp
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    denom = float(np.sqrt(np.mean(exp ** 2))) + 1e-12
    return {
        "max_abs": float(np.abs(delta).max()),
        "mean_abs": float(np.abs(delta).mean()),
        "rmse": rmse,
        "nrmse": rmse / denom,
    }


def image_metrics(expected_rgb: np.ndarray, actual_rgb: np.ndarray) -> dict:
    delta = np.abs(actual_rgb.astype(np.int16) - expected_rgb.astype(np.int16))
    px = delta.max(axis=-1)
    idx, y, x = np.unravel_index(px.argmax(), px.shape)
    per_image = []
    for i in range(expected_rgb.shape[0]):
        d_i = delta[i]
        p_i = px[i]
        iy, ix = np.unravel_index(p_i.argmax(), p_i.shape)
        per_image.append({
            "image": f"generated_{i}.png",
            "mean_abs_255": float(d_i.mean()),
            "max_abs_255": int(p_i.max()),
            "max_xy": [int(ix), int(iy)],
            "pixels_above_1": int((p_i > 1).sum()),
            "pixels_above_32": int((p_i > 32).sum()),
        })
    return {
        "mean_abs_255": float(delta.mean()),
        "max_abs_255": int(px.max()),
        "peak_view": int(idx),
        "peak_xy": [int(x), int(y)],
        "pixels_above_1": int((px > 1).sum()),
        "pixels_above_32": int((px > 32).sum()),
        "image5": per_image[5],
        "image11": per_image[11],
        "per_image": per_image,
    }


def postprocess_nchw_to_rgb_uint8(decoded_nchw: np.ndarray) -> np.ndarray:
    """Match diffusers VaeImageProcessor.postprocess(..., output_type='pil') without Torch."""
    clipped = np.clip(decoded_nchw.astype(np.float32) / 2.0 + 0.5, 0.0, 1.0)
    nhwc = np.transpose(clipped, (0, 2, 3, 1))
    return np.round(nhwc * 255.0).astype(np.uint8)


def load_captured_pngs(capture_dir: Path) -> np.ndarray:
    return np.stack([
        np.asarray(Image.open(capture_dir / f"generated_{i}.png").convert("RGB"))
        for i in range(12)
    ])


def save_pngs(rgb_batch: np.ndarray, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for i in range(rgb_batch.shape[0]):
        out_path = directory / f"generated_{i}.png"
        Image.fromarray(rgb_batch[i], mode="RGB").save(out_path)
        hashes[out_path.name] = sha256_file(out_path)
    return hashes


def run_torch_phase(args) -> dict:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    import torch
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable")

    vae_dir = args.model_dir / "vae"
    ckpt = vae_dir / "diffusion_pytorch_model.bin"
    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha != args.source_sha256:
        raise ValueError(f"VAE checkpoint SHA256 mismatch: {ckpt_sha}")

    out_dir = args.output_dir.resolve()
    torch_dir = out_dir / "torch-mps-fp16"
    torch_dir.mkdir(parents=True, exist_ok=False)

    with torch.inference_mode():
        t_load0 = time.perf_counter()
        vae = AutoencoderKL.from_pretrained(
            vae_dir,
            torch_dtype=torch.float16,
            use_safetensors=False,
            local_files_only=True,
        ).to("mps").eval()
        torch.mps.synchronize()
        load_s = time.perf_counter() - t_load0
        processor = VaeImageProcessor(vae_scale_factor=2 ** (len(vae.config.block_out_channels) - 1))
        scaling_factor = float(vae.config.scaling_factor)

        cases_report = {}
        for case_spec in args.case:
            name, capture_str = case_spec.split("=", 1)
            capture_dir = Path(capture_str).resolve()
            latent_path = capture_dir / "resident-trace" / "resident_latents_14.npy"
            latents = np.load(latent_path, allow_pickle=False)
            if latents.shape != (12, 4, 64, 64) or latents.dtype != np.float16:
                raise ValueError(f"unexpected latent tensor for {name}: {latents.shape} {latents.dtype}")
            if not np.isfinite(latents).all():
                raise ValueError(f"non-finite input latents for {name}")

            case_out = torch_dir / name
            case_out.mkdir(parents=True, exist_ok=False)

            scaled_torch = torch.from_numpy(latents).to("mps") / scaling_factor
            torch.mps.synchronize()
            scaled_np = scaled_torch.detach().cpu().numpy()
            scaled_path = case_out / "scaled_latents_nchw.npy"
            np.save(scaled_path, scaled_np, allow_pickle=False)

            torch.mps.empty_cache()
            torch.mps.synchronize()
            t0 = time.perf_counter()
            decoded_torch = vae.decode(scaled_torch, return_dict=False)[0]
            torch.mps.synchronize()
            decode_s = time.perf_counter() - t0
            current_alloc = int(torch.mps.current_allocated_memory())
            driver_alloc = int(torch.mps.driver_allocated_memory())

            decoded_np = decoded_torch.detach().cpu().numpy()
            if not np.isfinite(decoded_np).all():
                raise ValueError(f"non-finite torch decoded output for {name}")
            decoded_path = case_out / "torch_decoded_nchw.npy"
            np.save(decoded_path, decoded_np, allow_pickle=False)

            imgs = processor.postprocess(decoded_torch.to(torch.float16), output_type="pil")
            pixels = np.stack([np.asarray(im.convert("RGB")) for im in imgs])
            png_hashes = save_pngs(pixels, case_out / "png")

            captured_pixels = load_captured_pngs(capture_dir)
            vs_captured = image_metrics(captured_pixels, pixels)
            if vs_captured["max_abs_255"] != 0:
                raise RuntimeError(f"Torch/MPS fp16 replay did not reproduce {name} PNGs exactly: {vs_captured['max_abs_255']}")

            del decoded_torch, scaled_torch
            torch.mps.empty_cache()

            cases_report[name] = {
                "capture_dir": str(capture_dir),
                "latent_path": str(latent_path),
                "latent_sha256": sha256_file(latent_path),
                "scaled_latents_path": str(scaled_path),
                "scaled_latents_sha256": sha256_file(scaled_path),
                "scaled_latents_dtype": str(scaled_np.dtype),
                "decoded_path": str(decoded_path),
                "decoded_sha256": sha256_file(decoded_path),
                "decoded_shape": list(decoded_np.shape),
                "decoded_dtype": str(decoded_np.dtype),
                "decode_sync_s": decode_s,
                "mps_current_allocated_bytes": current_alloc,
                "mps_driver_allocated_bytes": driver_alloc,
                "vs_captured_png": vs_captured,
                "png_sha256": png_hashes,
            }

    report = {
        "phase": "torch-mps-fp16",
        "torch_version": str(torch.__version__),
        "device": "mps",
        "dtype": "float16",
        "source_checkpoint": str(ckpt.resolve()),
        "source_sha256": ckpt_sha,
        "scaling_factor": scaling_factor,
        "model_load_s": load_s,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "cases": cases_report,
    }
    (torch_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_mlx_phase(args) -> dict:
    if "torch" in sys.modules:
        raise RuntimeError("torch already imported before MLX phase")
    sys.meta_path.insert(0, _BlockTorchImport())

    import mlx.core as mx
    from hy3dpaint.mlx_paint_vae import load_decoder

    if "torch" in sys.modules:
        raise RuntimeError("importing MLX paint VAE unexpectedly loaded torch")

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(args.cache_limit_mib * 1024 * 1024)

    out_dir = args.output_dir.resolve()
    torch_dir = out_dir / "torch-mps-fp16"
    torch_report = json.loads((torch_dir / "report.json").read_text())

    label = args.label or f"mlx-metal-{args.dtype}"
    mlx_dir = out_dir / label
    mlx_dir.mkdir(parents=True, exist_ok=False)

    config_path = args.model_dir / "vae" / "config.json"
    t_load0 = time.perf_counter()
    decoder = load_decoder(
        args.bundle,
        config_path,
        source_sha256=args.source_sha256,
        expected_dtype=args.dtype,
    )
    mx.eval(decoder.weights)
    load_s = time.perf_counter() - t_load0

    cases_report = {}
    for name, torch_case in torch_report["cases"].items():
        scaled_path = Path(torch_case["scaled_latents_path"])
        if sha256_file(scaled_path) != torch_case["scaled_latents_sha256"]:
            raise ValueError(f"scaled latent hash mismatch for {name}")
        scaled_nchw = np.load(scaled_path, allow_pickle=False)
        scaled_nhwc = np.ascontiguousarray(np.transpose(scaled_nchw, (0, 2, 3, 1)))

        case_out = mlx_dir / name
        case_out.mkdir(parents=True, exist_ok=False)

        mx.clear_cache()
        mx.reset_peak_memory()
        inp = mx.array(scaled_nhwc)
        mx.eval(inp)

        t0 = time.perf_counter()
        if args.chunk_size and args.chunk_size < scaled_nhwc.shape[0]:
            chunks = []
            for start in range(0, scaled_nhwc.shape[0], args.chunk_size):
                chunk_out = decoder(inp[start:start + args.chunk_size])
                mx.eval(chunk_out)
                chunks.append(chunk_out)
            decoded_mx = mx.concatenate(chunks, axis=0)
            mx.eval(decoded_mx)
        else:
            decoded_mx = decoder(inp)
            mx.eval(decoded_mx)
        decode_s = time.perf_counter() - t0
        peak_mem = int(mx.get_peak_memory())
        active_mem = int(mx.get_active_memory())

        decoded_nhwc = np.array(decoded_mx)
        if not np.isfinite(decoded_nhwc).all():
            raise ValueError(f"non-finite MLX decoded output for {name}")
        decoded_nchw = np.ascontiguousarray(np.transpose(decoded_nhwc, (0, 3, 1, 2)))
        decoded_path = case_out / "mlx_decoded_nchw.npy"
        np.save(decoded_path, decoded_nchw, allow_pickle=False)

        pixels = postprocess_nchw_to_rgb_uint8(decoded_nchw)
        png_hashes = save_pngs(pixels, case_out / "png")

        torch_decoded = np.load(torch_case["decoded_path"], allow_pickle=False)
        torch_pixels = load_captured_pngs(Path(torch_dir / name / "png"))

        raw_metric = array_metrics(torch_decoded, decoded_nchw)
        per_view_raw = [
            {"view": i, **array_metrics(torch_decoded[i], decoded_nchw[i])}
            for i in range(12)
        ]
        img_metric = image_metrics(torch_pixels, pixels)

        del decoded_mx, inp
        mx.clear_cache()

        cases_report[name] = {
            "scaled_latents_sha256": torch_case["scaled_latents_sha256"],
            "decoded_path": str(decoded_path),
            "decoded_sha256": sha256_file(decoded_path),
            "decoded_shape": list(decoded_nchw.shape),
            "decoded_dtype": str(decoded_nchw.dtype),
            "chunk_size": args.chunk_size,
            "decode_sync_s": decode_s,
            "mlx_peak_memory_bytes": peak_mem,
            "mlx_active_memory_bytes": active_mem,
            "raw_vs_torch_mps_fp16": raw_metric,
            "raw_image5": per_view_raw[5],
            "raw_image11": per_view_raw[11],
            "raw_per_image": per_view_raw,
            "png_vs_torch_mps_fp16": img_metric,
            "png_sha256": png_hashes,
        }

    if "torch" in sys.modules:
        raise RuntimeError("torch was imported during MLX decode phase")

    report = {
        "phase": f"mlx-metal-{args.dtype}",
        "torch_imported": "torch" in sys.modules,
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "dtype": args.dtype,
        "cache_limit_mib": args.cache_limit_mib,
        "bundle": str(args.bundle.resolve()),
        "bundle_sha256": sha256_file(args.bundle),
        "source_sha256": args.source_sha256,
        "model_load_s": load_s,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "cases": cases_report,
    }
    (mlx_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("torch", "mlx"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--case", action="append", default=[],
                        help="name=capture_dir (required for torch phase)")
    parser.add_argument("--bundle", type=Path, help="safetensors bundle (required for mlx phase)")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--label", default="", help="optional output subdirectory name for MLX phase")
    parser.add_argument("--chunk-size", type=int, default=0,
                        help="optional batch chunk size for MLX decode (0 = full batch of 12)")
    parser.add_argument("--cache-limit-mib", type=int, default=1024)
    args = parser.parse_args()

    if args.phase == "torch":
        if not args.case:
            parser.error("--case is required for --phase torch")
        report = run_torch_phase(args)
        summary = {
            name: {
                "decode_sync_s": round(row["decode_sync_s"], 4),
                "vs_captured_max_abs_255": row["vs_captured_png"]["max_abs_255"],
                "mps_driver_mib": round(row["mps_driver_allocated_bytes"] / (1024 * 1024), 1),
            }
            for name, row in report["cases"].items()
        }
    else:
        if args.bundle is None:
            parser.error("--bundle is required for --phase mlx")
        report = run_mlx_phase(args)
        summary = {
            name: {
                "decode_sync_s": round(row["decode_sync_s"], 4),
                "mlx_peak_mib": round(row["mlx_peak_memory_bytes"] / (1024 * 1024), 1),
                "raw_nrmse": row["raw_vs_torch_mps_fp16"]["nrmse"],
                "raw_max_abs": row["raw_vs_torch_mps_fp16"]["max_abs"],
                "png_mean_abs_255": row["png_vs_torch_mps_fp16"]["mean_abs_255"],
                "png_max_abs_255": row["png_vs_torch_mps_fp16"]["max_abs_255"],
                "img5_max_255": row["png_vs_torch_mps_fp16"]["image5"]["max_abs_255"],
                "img11_max_255": row["png_vs_torch_mps_fp16"]["image11"]["max_abs_255"],
                "torch_imported": report["torch_imported"],
            }
            for name, row in report["cases"].items()
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
