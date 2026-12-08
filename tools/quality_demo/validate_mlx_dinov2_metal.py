#!/usr/bin/env python3
"""Real-size DINOv2-giant comparison: Torch/MPS fp16 vs Torch-free MLX Metal fp16 (224 paint + 518 shape)."""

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


def run_torch_phase(args) -> dict:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    import torch
    from transformers import AutoImageProcessor, AutoModel

    out_dir = args.output_dir.resolve()
    torch_dir = out_dir / "torch-mps-fp16"
    torch_dir.mkdir(parents=True, exist_ok=False)

    processor = AutoImageProcessor.from_pretrained(str(args.dino_dir), local_files_only=True)
    with torch.inference_mode():
        t_load0 = time.perf_counter()
        model = AutoModel.from_pretrained(
            str(args.dino_dir),
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("mps").eval()
        torch.mps.synchronize()
        load_s = time.perf_counter() - t_load0

        cases = {}
        specs = [
            ("paint_ref512", args.fixtures_512 / "reference.png", "paint"),
            ("paint_ref384", args.fixtures_384 / "reference.png", "paint"),
            ("shape_518", args.fixtures_512 / "reference.png", "shape518"),
        ]
        for name, img_path, mode in specs:
            cdir = torch_dir / name
            cdir.mkdir(parents=True, exist_ok=False)
            pil_img = Image.open(img_path).convert("RGB")
            if mode == "paint":
                pv = processor(images=pil_img, return_tensors="pt").pixel_values
            else:
                from torchvision import transforms
                tfm = transforms.Compose([
                    transforms.Resize(518, transforms.InterpolationMode.BILINEAR, antialias=True),
                    transforms.CenterCrop(518),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                pv = tfm(pil_img).unsqueeze(0)

            pv_np = pv.numpy().astype(np.float32)
            np.save(cdir / "torch_pixel_values.npy", pv_np, allow_pickle=False)

            pv_mps = pv.to("mps", dtype=torch.float16)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            hidden = model(pv_mps)[0]
            torch.mps.synchronize()
            elapsed = time.perf_counter() - t0

            hidden_np = hidden.detach().cpu().numpy()
            np.save(cdir / "torch_hidden.npy", hidden_np, allow_pickle=False)
            cases[name] = {
                "image_path": str(img_path.resolve()),
                "image_sha256": sha256_file(img_path),
                "mode": mode,
                "pixel_values_path": str(cdir / "torch_pixel_values.npy"),
                "hidden_path": str(cdir / "torch_hidden.npy"),
                "hidden_shape": list(hidden_np.shape),
                "hidden_dtype": str(hidden_np.dtype),
                "forward_sync_s": elapsed,
            }

    report = {
        "phase": "torch-mps-fp16",
        "torch_version": str(torch.__version__),
        "dino_safetensors_sha256": sha256_file(args.dino_dir / "model.safetensors"),
        "model_load_s": load_s,
        "cases": cases,
    }
    (torch_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_mlx_phase(args) -> dict:
    if "torch" in sys.modules:
        raise RuntimeError("torch already imported")
    sys.meta_path.insert(0, _BlockTorchImport())

    import mlx.core as mx
    from hy3dpaint.mlx_dinov2 import load_dinov2, preprocess_for_paint, preprocess_for_shape

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(1024 * 1024 * 1024)

    out_dir = args.output_dir.resolve()
    torch_report = json.loads((out_dir / "torch-mps-fp16" / "report.json").read_text())
    mlx_dir = out_dir / f"mlx-metal-{args.dtype}"
    mlx_dir.mkdir(parents=True, exist_ok=False)

    t_load0 = time.perf_counter()
    model = load_dinov2(args.dino_dir, dtype=args.dtype)
    mx.eval(model.weights)
    load_s = time.perf_counter() - t_load0

    cases = {}
    for name, tcase in torch_report["cases"].items():
        cdir = mlx_dir / name
        cdir.mkdir(parents=True, exist_ok=False)
        pil_img = Image.open(tcase["image_path"]).convert("RGB")
        torch_pv = np.load(tcase["pixel_values_path"], allow_pickle=False)
        torch_hidden = np.load(tcase["hidden_path"], allow_pickle=False)

        if tcase["mode"] == "paint":
            mlx_pv = preprocess_for_paint(pil_img)
        else:
            mlx_pv = preprocess_for_shape(pil_img, image_size=518)
        np.save(cdir / "mlx_pixel_values.npy", mlx_pv, allow_pickle=False)

        # 1) Same-input backbone comparison (using torch_pv)
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        same_out = model.forward_pixel_values(torch_pv)
        mx.eval(same_out)
        elapsed_same = time.perf_counter() - t0
        peak_mem = int(mx.get_peak_memory())
        same_np = np.array(same_out)
        if not np.isfinite(same_np).all():
            raise ValueError(f"non-finite MLX DINOv2 same-input output for {name}")
        np.save(cdir / "mlx_hidden_same_pv.npy", same_np, allow_pickle=False)

        # 2) End-to-end Torch-free (PIL -> MLX preprocessor -> MLX backbone)
        t1 = time.perf_counter()
        e2e_out = model.forward_pixel_values(mlx_pv)
        mx.eval(e2e_out)
        elapsed_e2e = time.perf_counter() - t1
        e2e_np = np.array(e2e_out)
        if not np.isfinite(e2e_np).all():
            raise ValueError(f"non-finite MLX DINOv2 e2e output for {name}")
        np.save(cdir / "mlx_hidden_e2e.npy", e2e_np, allow_pickle=False)

        cases[name] = {
            "forward_same_pv_s": elapsed_same,
            "forward_e2e_s": elapsed_e2e,
            "mlx_peak_memory_bytes": peak_mem,
            "preprocessor_vs_torch": array_metrics(torch_pv, mlx_pv),
            "backbone_same_input_vs_torch": array_metrics(torch_hidden, same_np),
            "e2e_vs_torch": array_metrics(torch_hidden, e2e_np),
        }

    if "torch" in sys.modules:
        raise RuntimeError("torch imported during MLX DINOv2 phase")

    report = {
        "phase": f"mlx-metal-{args.dtype}",
        "torch_imported": "torch" in sys.modules,
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "model_load_s": load_s,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "cases": cases,
    }
    (mlx_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("torch", "mlx"), required=True)
    parser.add_argument("--dino-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixtures-512", type=Path)
    parser.add_argument("--fixtures-384", type=Path)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    if args.phase == "torch":
        report = run_torch_phase(args)
        print(json.dumps({k: {"shape": v["hidden_shape"], "s": round(v["forward_sync_s"], 4)}
                          for k, v in report["cases"].items()}, indent=2))
    else:
        report = run_mlx_phase(args)
        print(json.dumps({
            k: {
                "s_same": round(v["forward_same_pv_s"], 4),
                "peak_mib": round(v["mlx_peak_memory_bytes"] / (1024 * 1024), 1),
                "preproc_max": v["preprocessor_vs_torch"]["max_abs"],
                "same_in_nrmse": v["backbone_same_input_vs_torch"]["nrmse"],
                "e2e_nrmse": v["e2e_vs_torch"]["nrmse"],
                "torch_imported": report["torch_imported"],
            }
            for k, v in report["cases"].items()
        }, indent=2))


if __name__ == "__main__":
    main()
