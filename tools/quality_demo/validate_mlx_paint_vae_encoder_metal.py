#!/usr/bin/env python3
"""Real-size paint VAE encoder comparison: Torch/MPS fp16 vs Torch-free MLX Metal."""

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


def load_fixture_batches(fixtures_512: Path, fixtures_384: Path) -> dict[str, np.ndarray]:
    def pil_to_nchw_neg1_1(paths: list[Path]) -> np.ndarray:
        imgs = []
        for p in paths:
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            arr = (arr - 0.5) * 2.0
            imgs.append(np.transpose(arr, (2, 0, 1)))
        return np.ascontiguousarray(np.stack(imgs, axis=0).astype(np.float16))

    return {
        "ref512": pil_to_nchw_neg1_1([fixtures_512 / "reference.png"]),
        "ref384": pil_to_nchw_neg1_1([fixtures_384 / "reference.png"]),
        "normals512": pil_to_nchw_neg1_1([fixtures_512 / f"normal_{i}.png" for i in range(6)]),
        "positions512": pil_to_nchw_neg1_1([fixtures_512 / f"position_{i}.png" for i in range(6)]),
    }


def run_torch_phase(args) -> dict:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    import torch
    from diffusers import AutoencoderKL

    vae_dir = args.model_dir / "vae"
    ckpt = vae_dir / "diffusion_pytorch_model.bin"
    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha != args.source_sha256:
        raise ValueError(f"VAE checkpoint SHA256 mismatch: {ckpt_sha}")

    out_dir = args.output_dir.resolve()
    torch_dir = out_dir / "torch-mps-fp16"
    torch_dir.mkdir(parents=True, exist_ok=False)

    batches = load_fixture_batches(args.fixtures_512, args.fixtures_384)
    rng = np.random.default_rng(20261209)

    with torch.inference_mode():
        vae = AutoencoderKL.from_pretrained(
            vae_dir,
            torch_dtype=torch.float16,
            use_safetensors=False,
            local_files_only=True,
        ).to("mps").eval()
        torch.mps.synchronize()
        scaling = float(vae.config.scaling_factor)

        cases = {}
        for name, inp_nchw in batches.items():
            cdir = torch_dir / name
            cdir.mkdir(parents=True, exist_ok=False)
            inp_path = cdir / "input_nchw.npy"
            np.save(inp_path, inp_nchw, allow_pickle=False)

            inp_t = torch.from_numpy(inp_nchw).to("mps", dtype=torch.float16)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            posterior = vae.encode(inp_t).latent_dist
            mean_t = posterior.mean
            std_t = posterior.std
            torch.mps.synchronize()
            elapsed = time.perf_counter() - t0

            mean_np = mean_t.detach().cpu().numpy()
            std_np = std_t.detach().cpu().numpy()
            noise_np = rng.standard_normal(mean_np.shape).astype(np.float16)
            sampled_t = (mean_t + std_t * torch.from_numpy(noise_np).to("mps", dtype=torch.float16)) * scaling
            torch.mps.synchronize()
            sampled_np = sampled_t.detach().cpu().numpy()

            np.save(cdir / "noise_nchw.npy", noise_np, allow_pickle=False)
            np.save(cdir / "torch_mean_nchw.npy", mean_np, allow_pickle=False)
            np.save(cdir / "torch_std_nchw.npy", std_np, allow_pickle=False)
            np.save(cdir / "torch_sampled_nchw.npy", sampled_np, allow_pickle=False)

            cases[name] = {
                "input_shape": list(inp_nchw.shape),
                "output_shape": list(mean_np.shape),
                "input_path": str(inp_path),
                "input_sha256": sha256_file(inp_path),
                "noise_path": str(cdir / "noise_nchw.npy"),
                "noise_sha256": sha256_file(cdir / "noise_nchw.npy"),
                "mean_path": str(cdir / "torch_mean_nchw.npy"),
                "std_path": str(cdir / "torch_std_nchw.npy"),
                "sampled_path": str(cdir / "torch_sampled_nchw.npy"),
                "encode_sync_s": elapsed,
            }

    report = {
        "phase": "torch-mps-fp16",
        "torch_version": str(torch.__version__),
        "source_sha256": ckpt_sha,
        "scaling_factor": scaling,
        "cases": cases,
    }
    (torch_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_mlx_phase(args) -> dict:
    if "torch" in sys.modules:
        raise RuntimeError("torch already imported")
    sys.meta_path.insert(0, _BlockTorchImport())

    import mlx.core as mx
    from hy3dpaint.mlx_paint_vae import load_vae

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(1024 * 1024 * 1024)

    out_dir = args.output_dir.resolve()
    torch_report = json.loads((out_dir / "torch-mps-fp16" / "report.json").read_text())
    mlx_dir = out_dir / f"mlx-metal-{args.dtype}"
    mlx_dir.mkdir(parents=True, exist_ok=False)

    vae = load_vae(
        args.bundle,
        args.model_dir / "vae" / "config.json",
        source_sha256=args.source_sha256,
        expected_dtype=args.dtype,
    )
    mx.eval(vae.weights)

    cases = {}
    for name, tcase in torch_report["cases"].items():
        inp_nchw = np.load(tcase["input_path"], allow_pickle=False)
        noise_nchw = np.load(tcase["noise_path"], allow_pickle=False)
        inp_nhwc = np.ascontiguousarray(np.transpose(inp_nchw, (0, 2, 3, 1)))
        noise_nhwc = np.ascontiguousarray(np.transpose(noise_nchw, (0, 2, 3, 1)))

        mx.clear_cache()
        mx.reset_peak_memory()
        x = mx.array(inp_nhwc)
        mx.eval(x)
        t0 = time.perf_counter()
        mean_mx, _, std_mx = vae.encoder.encode_distribution(x)
        sampled_mx = (mean_mx + std_mx * mx.array(noise_nhwc).astype(mean_mx.dtype)) * vae.scaling_factor
        mx.eval(mean_mx, std_mx, sampled_mx)
        elapsed = time.perf_counter() - t0
        peak_mem = int(mx.get_peak_memory())

        mean_np = np.transpose(np.array(mean_mx), (0, 3, 1, 2))
        std_np = np.transpose(np.array(std_mx), (0, 3, 1, 2))
        sampled_np = np.transpose(np.array(sampled_mx), (0, 3, 1, 2))
        if not (np.isfinite(mean_np).all() and np.isfinite(std_np).all() and np.isfinite(sampled_np).all()):
            raise ValueError(f"non-finite MLX encoder output for {name}")

        cdir = mlx_dir / name
        cdir.mkdir(parents=True, exist_ok=False)
        np.save(cdir / "mlx_mean_nchw.npy", mean_np, allow_pickle=False)
        np.save(cdir / "mlx_std_nchw.npy", std_np, allow_pickle=False)
        np.save(cdir / "mlx_sampled_nchw.npy", sampled_np, allow_pickle=False)

        t_mean = np.load(tcase["mean_path"], allow_pickle=False)
        t_std = np.load(tcase["std_path"], allow_pickle=False)
        t_sampled = np.load(tcase["sampled_path"], allow_pickle=False)

        cases[name] = {
            "encode_sync_s": elapsed,
            "mlx_peak_memory_bytes": peak_mem,
            "mean_vs_torch": array_metrics(t_mean, mean_np),
            "std_vs_torch": array_metrics(t_std, std_np),
            "sampled_vs_torch": array_metrics(t_sampled, sampled_np),
        }

    if "torch" in sys.modules:
        raise RuntimeError("torch imported during MLX encoder phase")

    report = {
        "phase": f"mlx-metal-{args.dtype}",
        "torch_imported": "torch" in sys.modules,
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "bundle_sha256": sha256_file(args.bundle),
        "cases": cases,
    }
    (mlx_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("torch", "mlx"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--fixtures-512", type=Path)
    parser.add_argument("--fixtures-384", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    if args.phase == "torch":
        report = run_torch_phase(args)
        print(json.dumps({k: {"shape": v["output_shape"], "s": round(v["encode_sync_s"], 4)}
                          for k, v in report["cases"].items()}, indent=2))
    else:
        report = run_mlx_phase(args)
        print(json.dumps({
            k: {
                "s": round(v["encode_sync_s"], 4),
                "peak_mib": round(v["mlx_peak_memory_bytes"] / (1024 * 1024), 1),
                "mean_nrmse": v["mean_vs_torch"]["nrmse"],
                "std_nrmse": v["std_vs_torch"]["nrmse"],
                "sampled_nrmse": v["sampled_vs_torch"]["nrmse"],
                "torch_imported": report["torch_imported"],
            }
            for k, v in report["cases"].items()
        }, indent=2))


if __name__ == "__main__":
    main()
