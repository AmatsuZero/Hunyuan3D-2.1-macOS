#!/usr/bin/env python3
"""R5 parity validation: Torch/MPS fp16 Shape pipeline vs Torch-free MLX Metal Shape pipeline."""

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
import trimesh

CHECKOUT = Path(__file__).resolve().parents[2]
SHAPE_DIR = CHECKOUT / "hy3dshape"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    r = ref.astype(np.float64)
    c = cand.astype(np.float64)
    d = c - r
    rmse = float(np.sqrt(np.mean(d ** 2)))
    denom = float(np.sqrt(np.mean(r ** 2))) + 1e-12
    return {
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "nrmse": rmse / denom,
    }


def run_torch_phase(args) -> dict:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    os.environ["HUNYUAN_DISABLE_MLX"] = "1"
    for p in (str(SHAPE_DIR), str(CHECKOUT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    out_dir = args.output_dir.resolve()
    tdir = out_dir / "torch-mps-fp16"
    tdir.mkdir(parents=True, exist_ok=False)

    dit_dir = args.models_root / "hunyuan3d-dit-v2-1"
    vae_dir = args.models_root / "hunyuan3d-vae-v2-1"

    t_load0 = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        str(dit_dir / "model.fp16.ckpt"),
        str(dit_dir / "config.yaml"),
        device="mps",
        dtype=torch.float16,
    )
    vae_sd = torch.load(vae_dir / "model.fp16.ckpt", map_location="cpu", weights_only=True)
    pipe.vae.load_state_dict(vae_sd, strict=False)
    pipe.vae.to(device="mps", dtype=torch.float16)
    pipe.vae.eval()
    pipe.model.eval()
    # Keep default VanillaVolumeDecoder on MPS (HierarchicalVolumeDecoding uses Conv3d fp16 which degenerates on MPS)
    torch.mps.synchronize()
    load_s = time.perf_counter() - t_load0

    rng = np.random.default_rng(args.seed)
    init_latents_np = rng.standard_normal((1, 4096, 64)).astype(np.float16)
    init_path = out_dir / "initial_shape_latents.npy"
    np.save(init_path, init_latents_np, allow_pickle=False)

    pil_img = Image.open(args.image).convert("RGBA")

    with torch.inference_mode():
        t0 = time.perf_counter()
        cond_inputs = pipe.prepare_image(pil_img)
        image_t = cond_inputs.pop("image")
        cond = pipe.encode_cond(
            image=image_t,
            additional_cond_inputs=cond_inputs,
            do_classifier_free_guidance=True,
            dual_guidance=False,
        )
        torch.mps.synchronize()
        t_cond = time.perf_counter() - t0
        cond_main_np = cond["main"][:1].detach().cpu().numpy()
        np.save(tdir / "torch_cond_main.npy", cond_main_np, allow_pickle=False)

        t1 = time.perf_counter()
        sigmas = np.linspace(0, 1, args.steps)
        pipe.scheduler.set_timesteps(args.steps, device="mps", sigmas=sigmas)
        latents = torch.from_numpy(init_latents_np).to("mps", dtype=torch.float16)
        for t in pipe.scheduler.timesteps:
            latent_in = torch.cat([latents, latents], dim=0)
            t_norm = t.expand(latent_in.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
            pred = pipe.model(latent_in, t_norm, cond)
            pred_c, pred_u = pred.chunk(2)
            pred = pred_u + args.guidance_scale * (pred_c - pred_u)
            latents = pipe.scheduler.step(pred, t, latents).prev_sample
        torch.mps.synchronize()
        t_dit = time.perf_counter() - t1

        final_latents_np = latents.detach().cpu().numpy()
        np.save(tdir / "torch_final_latents.npy", final_latents_np, allow_pickle=False)

        t2 = time.perf_counter()
        decoded = pipe.vae(latents * (1.0 / pipe.vae.scale_factor))
        torch.mps.synchronize()
        decoded_np = decoded.detach().cpu().numpy()
        np.save(tdir / "torch_decoded_latents.npy", decoded_np, allow_pickle=False)
        outputs = pipe.vae.latents2mesh(
            decoded,
            bounds=1.01,
            mc_level=0.0,
            num_chunks=20000,
            octree_resolution=args.octree_resolution,
            mc_algo="mc",
            enable_pbar=False,
        )
        from hy3dshape.pipelines import export_to_trimesh
        mesh = export_to_trimesh(outputs)[0]
        torch.mps.synchronize()
        t_vae = time.perf_counter() - t2

    glb_path = tdir / "shape_torch.glb"
    mesh.export(str(glb_path))

    report = {
        "phase": "torch-mps-fp16",
        "torch_version": str(torch.__version__),
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "octree_resolution": args.octree_resolution,
        "initial_latents_path": str(init_path),
        "initial_latents_sha256": sha256_file(init_path),
        "model_load_s": load_s,
        "timings_s": {
            "conditioner": t_cond,
            "dit": t_dit,
            "vae_and_mc": t_vae,
            "total": t_cond + t_dit + t_vae,
        },
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": mesh.bounds.tolist(),
        "glb_path": str(glb_path),
        "glb_sha256": sha256_file(glb_path),
    }
    (tdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_mlx_phase(args) -> dict:
    class _BlockTorchStack:
        _BLOCKED = ("torch", "torchvision", "diffusers", "transformers")

        def find_spec(self, fullname, path, target=None):
            for bad in self._BLOCKED:
                if fullname == bad or fullname.startswith(bad + "."):
                    raise ImportError(f"Blocked import in Torch-free R5 mode: {fullname}")
            return None

    sys.meta_path.insert(0, _BlockTorchStack())
    for p in (str(SHAPE_DIR), str(CHECKOUT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import mlx.core as mx
    from hy3dshape.mlx_shape_pipeline import MLXShapePipeline

    out_dir = args.output_dir.resolve()
    tdir = out_dir / "torch-mps-fp16"
    t_report = json.loads((tdir / "report.json").read_text())
    mdir = out_dir / args.mlx_label
    mdir.mkdir(parents=True, exist_ok=False)

    pipe = MLXShapePipeline(
        conditioner_bundle=args.bundles_dir / "shape-conditioner-dinov2l-float16.safetensors",
        dit_bundle=args.bundles_dir / "shape-dit-float16.safetensors",
        vae_bundle=args.bundles_dir / "shape-vae-decoder-float16.safetensors",
        dtype="float16",
        cache_limit_mib=1024,
    )

    init_latents = np.load(t_report["initial_latents_path"], allow_pickle=False)
    pil_img = Image.open(args.image).convert("RGBA")

    # Separate conditioner check + full generation
    cond_main_mx = pipe.encode_image(pil_img)
    mx.eval(cond_main_mx)
    cond_main_np = np.array(cond_main_mx)
    np.save(mdir / "mlx_cond_main.npy", cond_main_np, allow_pickle=False)

    res = pipe.generate(
        pil_img,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        octree_resolution=args.octree_resolution,
        mc_level=0.0,
        box_v=1.01,
        num_chunks=20000,
        initial_latents=init_latents,
    )
    mesh = res["mesh"]
    glb_path = mdir / "shape_mlx.glb"
    mesh.export(str(glb_path))
    np.save(mdir / "mlx_final_latents.npy", res["latents"], allow_pickle=False)

    # Also compare VAE decode_latents on IDENTICAL Torch final latents!
    torch_final = np.load(tdir / "torch_final_latents.npy", allow_pickle=False)
    torch_decoded = np.load(tdir / "torch_decoded_latents.npy", allow_pickle=False)
    mlx_decoded_same = pipe.vae.decode_latents(mx.array(torch_final, dtype=mx.float16))
    mx.eval(mlx_decoded_same)
    mlx_decoded_same_np = np.array(mlx_decoded_same)

    torch_cond = np.load(tdir / "torch_cond_main.npy", allow_pickle=False)
    blocked_loaded = [m for m in ("torch", "torchvision", "diffusers", "transformers") if m in sys.modules]
    if blocked_loaded:
        raise RuntimeError(f"Blocked modules imported: {blocked_loaded}")

    report = {
        "phase": "mlx-metal-fp16",
        "blocked_modules_loaded": blocked_loaded,
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "load_timings_s": pipe.load_timings_s,
        "timings_s": res["timings_s"],
        "mlx_peak_mib": round(res["mlx_peak_memory_bytes"] / (1024 * 1024), 1),
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "parity": {
            "conditioner_vs_torch": array_metrics(torch_cond, cond_main_np),
            "final_latents_vs_torch": array_metrics(torch_final, res["latents"]),
            "vae_decode_same_input_vs_torch": array_metrics(torch_decoded, mlx_decoded_same_np),
        },
        "vertices": res["vertices"],
        "faces": res["faces"],
        "watertight": bool(mesh.is_watertight),
        "bounds": mesh.bounds.tolist(),
        "torch_vertices": t_report["vertices"],
        "torch_faces": t_report["faces"],
        "torch_bounds": t_report["bounds"],
        "glb_path": str(glb_path),
        "glb_sha256": sha256_file(glb_path),
    }
    (mdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("torch", "mlx"), required=True)
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--bundles-dir", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlx-label", default="mlx-metal-fp16")
    args = parser.parse_args()

    if args.phase == "torch":
        report = run_torch_phase(args)
        print(json.dumps({
            "load_s": round(report["model_load_s"], 2),
            "timings_s": {k: round(v, 2) for k, v in report["timings_s"].items()},
            "vertices": report["vertices"],
            "faces": report["faces"],
        }, indent=2))
    else:
        report = run_mlx_phase(args)
        print(json.dumps({
            "blocked_modules_loaded": report["blocked_modules_loaded"],
            "load_s": round(report["load_timings_s"]["total"], 2),
            "timings_s": {k: round(v, 2) for k, v in report["timings_s"].items()},
            "peak_mib": report["mlx_peak_mib"],
            "cond_nrmse": report["parity"]["conditioner_vs_torch"]["nrmse"],
            "latents_nrmse": report["parity"]["final_latents_vs_torch"]["nrmse"],
            "vae_decode_nrmse": report["parity"]["vae_decode_same_input_vs_torch"]["nrmse"],
            "vertices": report["vertices"],
            "faces": report["faces"],
            "torch_vertices": report["torch_vertices"],
            "torch_faces": report["torch_faces"],
        }, indent=2))


if __name__ == "__main__":
    main()
