#!/usr/bin/env python3
"""R6 parity validation: Torch MeshRender vs Torch-free MLXMeshRender (render, bake, inpaint, GLB)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import trimesh

CHECKOUT = Path(__file__).resolve().parents[2]
PAINT_DIR = CHECKOUT / "hy3dpaint"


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


def pil_diff(ref_imgs: list[Image.Image], cand_imgs: list[Image.Image]) -> dict:
    r = np.stack([np.asarray(im.convert("RGB"), dtype=np.int16) for im in ref_imgs], axis=0)
    c = np.stack([np.asarray(im.convert("RGB"), dtype=np.int16) for im in cand_imgs], axis=0)
    d = np.abs(c - r)
    px = d.max(axis=-1)
    return {
        "mean_abs_255": float(d.mean()),
        "max_abs_255": int(px.max()),
        "per_view_max_255": px.max(axis=(1, 2)).tolist(),
    }


def _prepare_uv_mesh(mesh_path: Path, uv_mesh_cache: Path) -> trimesh.Trimesh:
    if uv_mesh_cache.is_file():
        data = np.load(uv_mesh_cache, allow_pickle=False)
        return trimesh.Trimesh(
            vertices=data["vertices"],
            faces=data["faces"],
            visual=trimesh.visual.TextureVisuals(uv=data["uv"]),
            process=False,
        )
    sys.path.insert(0, str(PAINT_DIR))
    from utils.uvwrap_utils import mesh_uv_wrap

    mesh = trimesh.load(str(mesh_path), process=False)
    mesh = mesh_uv_wrap(mesh)
    uv_mesh_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        uv_mesh_cache,
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        uv=np.asarray(mesh.visual.uv, dtype=np.float32),
    )
    return mesh


def run_torch_phase(args) -> dict:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
    for p in (str(args.raster_lib), str(PAINT_DIR / "custom_rasterizer"), str(PAINT_DIR), str(CHECKOUT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from DifferentiableRenderer.MeshRender import MeshRender
    from DifferentiableRenderer.mesh_utils import convert_obj_to_glb
    from utils.pipeline_utils import ViewProcessor

    out_dir = args.output_dir.resolve()
    tdir = out_dir / "torch-render"
    tdir.mkdir(parents=True, exist_ok=False)

    uv_mesh_path = out_dir / "uv_wrapped.npz"
    mesh = _prepare_uv_mesh(args.mesh, uv_mesh_path)

    elevs = [0, 0, 0, 0, 90, -90]
    azims = [0, 90, 180, 270, 0, 180]
    weights = [1.0, 0.1, 0.5, 0.1, 0.05, 0.05]

    class _Cfg:
        bake_exp = 4

    t0 = time.perf_counter()
    render = MeshRender(
        default_resolution=args.render_size,
        texture_size=args.texture_size,
        bake_mode="back_sample",
        raster_mode="cr",
        device="mps",
    )
    render.load_mesh(mesh=mesh)
    vp = ViewProcessor(_Cfg(), render)

    normals = vp.render_normal_multiview(elevs, azims, use_abs_coor=True)
    positions = vp.render_position_multiview(elevs, azims)
    alphas = np.stack([render.render_alpha(e, a, return_type="np") for e, a in zip(elevs, azims)], axis=0)
    t_render = time.perf_counter() - t0

    albedo_views = [
        Image.open(args.views_dir / f"generated_{i}.png").convert("RGB").resize((args.render_size, args.render_size))
        for i in range(6)
    ]
    mr_views = [
        Image.open(args.views_dir / f"generated_{i + 6}.png").convert("RGB").resize((args.render_size, args.render_size))
        for i in range(6)
    ]

    t1 = time.perf_counter()
    tex_alb, mask_alb = vp.bake_from_multiview(albedo_views, elevs, azims, weights)
    mask_alb_u8 = (mask_alb.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    tex_mr, mask_mr = vp.bake_from_multiview(mr_views, elevs, azims, weights)
    mask_mr_u8 = (mask_mr.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    torch.mps.synchronize()
    t_bake = time.perf_counter() - t1

    np.save(tdir / "alphas.npy", alphas, allow_pickle=False)
    np.save(tdir / "baked_albedo.npy", tex_alb.cpu().numpy(), allow_pickle=False)
    np.save(tdir / "mask_albedo.npy", mask_alb_u8, allow_pickle=False)
    np.save(tdir / "baked_mr.npy", tex_mr.cpu().numpy(), allow_pickle=False)
    np.save(tdir / "mask_mr.npy", mask_mr_u8, allow_pickle=False)
    for i, (n, p) in enumerate(zip(normals, positions)):
        n.save(tdir / f"normal_{i}.png")
        p.save(tdir / f"position_{i}.png")

    t2 = time.perf_counter()
    inpainted_alb = vp.texture_inpaint(tex_alb, mask_alb_u8)
    render.set_texture(inpainted_alb, force_set=True)
    inpainted_mr = vp.texture_inpaint(tex_mr, mask_mr_u8)
    render.set_texture_mr(inpainted_mr)
    obj_path = tdir / "textured_mesh.obj"
    glb_path = tdir / "textured_mesh.glb"
    render.save_mesh(str(obj_path), downsample=True)
    convert_obj_to_glb(str(obj_path), str(glb_path))
    t_inpaint_save = time.perf_counter() - t2

    np.save(tdir / "inpainted_albedo.npy", inpainted_alb.cpu().numpy(), allow_pickle=False)
    np.save(tdir / "inpainted_mr.npy", inpainted_mr.cpu().numpy(), allow_pickle=False)

    report = {
        "phase": "torch-render",
        "uv_mesh_path": str(uv_mesh_path),
        "uv_mesh_sha256": sha256_file(uv_mesh_path),
        "render_size": args.render_size,
        "texture_size": args.texture_size,
        "timings_s": {
            "render_6views": t_render,
            "bake_albedo_mr": t_bake,
            "inpaint_and_glb": t_inpaint_save,
        },
        "glb_path": str(glb_path),
        "glb_bytes": glb_path.stat().st_size,
        "glb_sha256": sha256_file(glb_path),
    }
    (tdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_mlx_phase(args) -> dict:
    class _BlockTorchAndLibtorch:
        _BLOCKED = ("torch", "torchvision", "custom_rasterizer_kernel")

        def find_spec(self, fullname, path, target=None):
            for bad in self._BLOCKED:
                if fullname == bad or fullname.startswith(bad + "."):
                    raise ImportError(f"Blocked import in Torch-free R6 mode: {fullname}")
            return None

    sys.meta_path.insert(0, _BlockTorchAndLibtorch())
    for p in (str(PAINT_DIR / "custom_rasterizer"), str(PAINT_DIR), str(CHECKOUT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from DifferentiableRenderer.mlx_mesh_render import MLXMeshRender, MLXViewProcessor
    from DifferentiableRenderer.mesh_utils import convert_obj_to_glb

    out_dir = args.output_dir.resolve()
    tdir = out_dir / "torch-render"
    t_report = json.loads((tdir / "report.json").read_text())
    mdir = out_dir / args.mlx_label
    mdir.mkdir(parents=True, exist_ok=False)

    mesh = _prepare_uv_mesh(args.mesh, Path(t_report["uv_mesh_path"]))
    elevs = [0, 0, 0, 0, 90, -90]
    azims = [0, 90, 180, 270, 0, 180]
    weights = [1.0, 0.1, 0.5, 0.1, 0.05, 0.05]

    t0 = time.perf_counter()
    render = MLXMeshRender(
        default_resolution=args.render_size,
        texture_size=args.texture_size,
        bake_mode="back_sample",
    )
    render.load_mesh(mesh=mesh)
    vp = MLXViewProcessor(render, bake_exp=4.0)

    normals = vp.render_normal_multiview(elevs, azims, use_abs_coor=True)
    positions = vp.render_position_multiview(elevs, azims)
    alphas = np.stack([render.render_alpha(e, a, return_type="np") for e, a in zip(elevs, azims)], axis=0)
    t_render = time.perf_counter() - t0

    albedo_views = [
        Image.open(args.views_dir / f"generated_{i}.png").convert("RGB").resize((args.render_size, args.render_size))
        for i in range(6)
    ]
    mr_views = [
        Image.open(args.views_dir / f"generated_{i + 6}.png").convert("RGB").resize((args.render_size, args.render_size))
        for i in range(6)
    ]

    t1 = time.perf_counter()
    tex_alb, mask_alb = vp.bake_from_multiview(albedo_views, elevs, azims, weights)
    mask_alb_u8 = (mask_alb.squeeze(-1) * 255).astype(np.uint8)
    tex_mr, mask_mr = vp.bake_from_multiview(mr_views, elevs, azims, weights)
    mask_mr_u8 = (mask_mr.squeeze(-1) * 255).astype(np.uint8)
    t_bake = time.perf_counter() - t1

    for i, (n, p) in enumerate(zip(normals, positions)):
        n.save(mdir / f"normal_{i}.png")
        p.save(mdir / f"position_{i}.png")

    t2 = time.perf_counter()
    inpainted_alb = vp.texture_inpaint(tex_alb, mask_alb_u8)
    render.set_texture(inpainted_alb, force_set=True)
    inpainted_mr = vp.texture_inpaint(tex_mr, mask_mr_u8)
    render.set_texture_mr(inpainted_mr)
    obj_path = mdir / "textured_mesh.obj"
    glb_path = mdir / "textured_mesh.glb"
    render.save_mesh(str(obj_path), downsample=True)
    convert_obj_to_glb(str(obj_path), str(glb_path), portable=True)
    t_inpaint_save = time.perf_counter() - t2

    # Compare every artifact against Torch baseline
    ref_normals = [Image.open(tdir / f"normal_{i}.png") for i in range(6)]
    ref_positions = [Image.open(tdir / f"position_{i}.png") for i in range(6)]
    ref_alphas = np.load(tdir / "alphas.npy", allow_pickle=False)
    ref_baked_alb = np.load(tdir / "baked_albedo.npy", allow_pickle=False)
    ref_mask_alb = np.load(tdir / "mask_albedo.npy", allow_pickle=False)
    ref_baked_mr = np.load(tdir / "baked_mr.npy", allow_pickle=False)
    ref_inp_alb = np.load(tdir / "inpainted_albedo.npy", allow_pickle=False)
    ref_inp_mr = np.load(tdir / "inpainted_mr.npy", allow_pickle=False)

    alpha_exact_ratio = float((alphas == ref_alphas).mean())
    mask_union = int(((mask_alb_u8 > 0) | (ref_mask_alb > 0)).sum())
    mask_inter = int(((mask_alb_u8 > 0) & (ref_mask_alb > 0)).sum())
    mask_iou = mask_inter / max(mask_union, 1)

    loaded_glb = trimesh.load(str(glb_path))
    blocked_loaded = [m for m in ("torch", "torchvision", "custom_rasterizer_kernel") if m in sys.modules]
    if blocked_loaded:
        raise RuntimeError(f"Blocked modules imported: {blocked_loaded}")

    report = {
        "phase": "mlx-render",
        "blocked_modules_loaded": blocked_loaded,
        "timings_s": {
            "render_6views": t_render,
            "bake_albedo_mr": t_bake,
            "inpaint_and_glb": t_inpaint_save,
        },
        "parity": {
            "normal_maps": pil_diff(ref_normals, normals),
            "position_maps": pil_diff(ref_positions, positions),
            "alpha_face_id_exact_ratio": alpha_exact_ratio,
            "bake_mask_iou": mask_iou,
            "baked_albedo": array_metrics(ref_baked_alb, tex_alb),
            "baked_mr": array_metrics(ref_baked_mr, tex_mr),
            "inpainted_albedo": array_metrics(ref_inp_alb, inpainted_alb),
            "inpainted_mr": array_metrics(ref_inp_mr, inpainted_mr),
        },
        "glb_path": str(glb_path),
        "glb_bytes": glb_path.stat().st_size,
        "glb_sha256": sha256_file(glb_path),
        "glb_geometries": len(loaded_glb.geometry) if hasattr(loaded_glb, "geometry") else 1,
    }
    (mdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("torch", "mlx"), required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--views-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raster-lib", type=Path, default=Path("/Users/daubert/Github/hy3d-upgrade-evidence/20261208/raster-lib"))
    parser.add_argument("--render-size", type=int, default=1024)
    parser.add_argument("--texture-size", type=int, default=2048)
    parser.add_argument("--mlx-label", default="mlx-render")
    args = parser.parse_args()

    if args.phase == "torch":
        report = run_torch_phase(args)
        print(json.dumps({
            "timings_s": {k: round(v, 3) for k, v in report["timings_s"].items()},
            "glb_bytes": report["glb_bytes"],
        }, indent=2))
    else:
        report = run_mlx_phase(args)
        print(json.dumps({
            "blocked_modules_loaded": report["blocked_modules_loaded"],
            "timings_s": {k: round(v, 3) for k, v in report["timings_s"].items()},
            "alpha_exact_ratio": report["parity"]["alpha_face_id_exact_ratio"],
            "normal_max_255": report["parity"]["normal_maps"]["max_abs_255"],
            "position_max_255": report["parity"]["position_maps"]["max_abs_255"],
            "bake_mask_iou": report["parity"]["bake_mask_iou"],
            "baked_albedo_nrmse": report["parity"]["baked_albedo"]["nrmse"],
            "inpainted_albedo_nrmse": report["parity"]["inpainted_albedo"]["nrmse"],
            "glb_bytes": report["glb_bytes"],
        }, indent=2))


if __name__ == "__main__":
    main()
