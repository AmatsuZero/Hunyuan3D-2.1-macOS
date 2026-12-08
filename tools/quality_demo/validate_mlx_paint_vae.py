#!/usr/bin/env python3
"""Compare the checked MLX paint VAE decoder with Torch CPU on frozen latents."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import torch
from diffusers import AutoencoderKL

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hy3dpaint.mlx_paint_vae import load_decoder


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(expected: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "max_abs": float(np.abs(delta).max()),
        "mean_abs": float(np.abs(delta).mean()),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "nrmse": float(np.sqrt(np.mean(delta ** 2)) / (np.sqrt(np.mean(expected.astype(np.float64) ** 2)) + 1e-12)),
    }


def write_array(path: Path, value: np.ndarray) -> str:
    np.save(path, value, allow_pickle=False)
    return sha256_file(path)


def validate(model_dir: Path, bundle: Path, latent_path: Path, output_dir: Path, *,
             source_sha256: str, batch: int, height: int, width: int) -> dict:
    model_dir, bundle, latent_path, output_dir = map(Path, (model_dir, bundle, latent_path, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    source = model_dir / "vae" / "diffusion_pytorch_model.bin"
    config = model_dir / "vae" / "config.json"
    if sha256_file(source) != source_sha256:
        raise ValueError("source checkpoint SHA256 mismatch")
    latents = np.load(latent_path, allow_pickle=False)
    if latents.ndim != 4 or latents.shape[1] != 4:
        raise ValueError("latent input must be NCHW with four channels")
    frozen = np.ascontiguousarray(latents[:batch, :, :height, :width].astype(np.float32))
    if frozen.shape != (batch, 4, height, width):
        raise ValueError("requested frozen latent slice exceeds input shape")
    output_dir.mkdir(parents=True)
    mx.set_default_device(mx.cpu)
    decoder = load_decoder(bundle, config, source_sha256=source_sha256, expected_dtype="float32")
    with torch.inference_mode():
        reference = AutoencoderKL.from_pretrained(model_dir / "vae", torch_dtype=torch.float32,
                                                   use_safetensors=False, local_files_only=True).cpu().eval()
        scaled = torch.from_numpy(frozen) / reference.config.scaling_factor
        torch_output = reference.decode(scaled, return_dict=False)[0].numpy()
    mlx_output = np.array(decoder(mx.array(frozen.transpose(0, 2, 3, 1) / reference.config.scaling_factor)))
    mlx_output_nchw = mlx_output.transpose(0, 3, 1, 2)
    mx.eval(decoder.weights, mlx_output)
    report = {
        "backend": {"torch": str(torch.__version__), "mlx": version("mlx"), "mlx_device": "cpu"},
        "source_checkpoint": str(source.resolve()),
        "source_sha256": source_sha256,
        "bundle": str(bundle.resolve()),
        "bundle_sha256": sha256_file(bundle),
        "latent_source": str(latent_path.resolve()),
        "latent_source_sha256": sha256_file(latent_path),
        "frozen_shape_nchw": list(frozen.shape),
        "scaling_factor": float(reference.config.scaling_factor),
        "metric": metrics(torch_output, mlx_output_nchw),
    }
    report["frozen_input_sha256"] = write_array(output_dir / "frozen_input_nchw.npy", frozen)
    report["torch_output_sha256"] = write_array(output_dir / "torch_output_nchw.npy", torch_output)
    report["mlx_output_sha256"] = write_array(output_dir / "mlx_output_nchw.npy", mlx_output_nchw)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--width", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(validate(args.model_dir, args.bundle, args.latents, args.output_dir,
                             source_sha256=args.source_sha256, batch=args.batch,
                             height=args.height, width=args.width), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
