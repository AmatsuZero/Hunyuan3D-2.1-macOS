#!/usr/bin/env python3
"""R7 Standalone Torch-free End-to-End Hunyuan3D-2.1 MLX Pipeline (Image -> Shape GLB -> Textured PBR GLB).

Runs completely without PyTorch, Torchvision, Diffusers, Transformers, or libtorch extensions:
  1. Image -> MLX Shape Pipeline (DINOv2-L + DiT/MoE + FlowMatch Euler + ShapeVAE + Octree MC) -> shape.glb
  2. Remesh + xatlas UV wrap (PyMeshLab / xatlas, CPU)
  3. Native Metal 6-view normal & position rendering (MLXMeshRender)
  4. MLX Paint Pipeline (VAE encode + DINOv2-giant + Reference UNet + 15-step Inner UNet + CFG + UniPC + VAE decode)
  5. Optional MLX RealESRGAN 4x super-resolution (if bundle provided) or high-res resize
  6. Native Metal + MLX back-projection, fast cosine-weighted bake, vertex/NS UV inpaint, OBJ & PBR GLB export
  7. Environment, sys.modules, installed-packages, and native extension otool -L audit
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import trimesh
from mlx_entrypoint import FORBIDDEN_MODULES, require_torch_free, torch_stack_audit
from mlx_native_image_ops import NativeImageOps


class _ForbidTorchStack:
    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] in FORBIDDEN_MODULES:
            raise ImportError(f"Forbidden Torch-stack import in R7 runtime: {fullname}")
        return None


sys.meta_path.insert(0, _ForbidTorchStack())

CHECKOUT = Path(__file__).resolve().parents[2]
for _p in (
    str(CHECKOUT / "hy3dpaint" / "custom_rasterizer"),
    str(CHECKOUT / "hy3dpaint"),
    str(CHECKOUT / "hy3dshape"),
    str(CHECKOUT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx.core as mx  # noqa: E402
from mlx_runtime_paths import add_model_path_arguments, resolve_model_paths  # noqa: E402
from mlx_foreground import DEFAULT_MODEL, SUPPORTED_MODELS, SUPPORTED_MODES, prepare_foreground  # noqa: E402
from DifferentiableRenderer.mesh_utils import convert_obj_to_glb  # noqa: E402
from DifferentiableRenderer.mlx_mesh_render import MLXMeshRender, MLXViewProcessor, meshVerticeInpaint  # noqa: E402
from hy3dpaint.mlx_paint_pipeline import MLXPaintPipeline  # noqa: E402
from hy3dshape.mlx_shape_pipeline import MLXShapePipeline  # noqa: E402
from utils.simplify_mesh_utils import remesh_mesh  # noqa: E402
from utils.uvwrap_utils import mesh_uv_wrap  # noqa: E402

NATIVE_IMAGE_OPS_BACKEND = "macos-native"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render_4view_contact_sheet(mesh_obj_or_trimesh: trimesh.Trimesh, tex_albedo: np.ndarray,
                               out_path: Path, size: int = 512) -> None:
    """Render a 2x2 front / oblique-right / back / oblique-left preview using pure Metal rasterization."""
    render = MLXMeshRender(default_resolution=size, texture_size=tex_albedo.shape[0], bake_mode="back_sample")
    render.load_mesh(mesh=mesh_obj_or_trimesh)
    views = [(0, 0), (15, 35), (0, 180), (15, 325)]
    panels = []
    th, tw = tex_albedo.shape[:2]
    for elev, azim in views:
        _, _, _, pos_clip, res = render._create_view_state(elev, azim, resolution=(size, size))
        rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=res)
        uv, _ = render.raster_interpolate(render.vtx_uv[None, ...], rast, render.uv_idx)
        uv = uv[0]
        vis = np.clip(rast[0, ..., -1:], 0.0, 1.0)
        u_px = np.clip(np.round(uv[..., 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
        v_px = np.clip(np.round(uv[..., 1] * (th - 1)).astype(np.int32), 0, th - 1)
        color = tex_albedo[v_px, u_px]
        bg = np.array([0.55, 0.55, 0.55], dtype=np.float32)
        img = np.clip(color * vis + bg * (1.0 - vis), 0.0, 1.0)
        panels.append((img * 255.0).astype(np.uint8))
    top = np.concatenate([panels[0], panels[1]], axis=1)
    bot = np.concatenate([panels[2], panels[3]], axis=1)
    sheet = np.concatenate([top, bot], axis=0)
    Image.fromarray(sheet, mode="RGB").save(out_path)


def audit_runtime_environment(
    *,
    image_ops_backend: str | None = None,
    image_ops_library_path: Path | str | None = None,
    rembg_compatibility_requested: bool = False,
) -> dict:
    installed, forbidden_pkgs, loaded_forbidden = torch_stack_audit()
    native_audit = {}
    so_candidates = list((CHECKOUT / "hy3dpaint" / "DifferentiableRenderer").glob("mesh_inpaint_processor*.so"))
    lib_path = Path(image_ops_library_path) if image_ops_library_path is not None else None
    if lib_path is not None and lib_path.is_file():
        so_candidates.append(lib_path)
    for so in so_candidates:
        out = subprocess.check_output(["otool", "-L", str(so)], text=True)
        libs = [line.strip().split()[0] for line in out.splitlines()[1:] if line.strip()]
        native_audit[so.name] = {
            "libs": libs,
            "links_libtorch": any("torch" in lib.lower() or "c10" in lib.lower() or "aten" in lib.lower() for lib in libs),
        }
    cv2_loaded = "cv2" in sys.modules or any(mod.startswith("cv2.") for mod in sys.modules)
    return {
        "python": sys.version,
        "executable": sys.executable,
        "mlx_version": version("mlx"),
        "mlx_device": str(mx.default_device()),
        "installed_package_count": len(installed),
        "installed_packages": installed,
        "forbidden_packages_installed": forbidden_pkgs,
        "forbidden_modules_loaded": loaded_forbidden,
        "image_ops_backend": image_ops_backend,
        "image_ops_library_path": str(lib_path) if lib_path is not None else None,
        "cv2_loaded": cv2_loaded,
        "rembg_compatibility_requested": rembg_compatibility_requested,
        "native_extension_audit": native_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--foreground", choices=SUPPORTED_MODES, default="auto",
                        help="Foreground handling: auto preserves meaningful alpha; otherwise removes the background; never keeps input.")
    parser.add_argument("--foreground-model", choices=SUPPORTED_MODELS, default=DEFAULT_MODEL,
                        help="Foreground engine: auto uses Vision on macOS and U2NET elsewhere; u2net/u2netp force ONNX CPU.")
    add_model_path_arguments(parser)
    parser.add_argument("--shape-steps", type=int, default=30)
    parser.add_argument("--shape-guidance", type=float, default=5.0)
    parser.add_argument("--octree-resolution", type=int, help="Shape grid resolution (default 256, Ultra 384).")
    parser.add_argument("--paint-steps", type=int, default=15)
    parser.add_argument(
        "--execution-policy", choices=("default", "quality"), default="default",
        help="quality uses a lean FP32 reference UNet and VAE chunks of one with batched CFG.",
    )
    parser.add_argument("--paint-guidance", type=float, default=3.0)
    parser.add_argument("--render-size", type=int, default=1024)
    parser.add_argument("--texture-size", type=int, help="Texture atlas edge in pixels (default 2048, Ultra 4096).")
    parser.add_argument("--remesh-faces", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.execution_policy = args.execution_policy or "default"
    ultra = args.execution_policy == "ultra"
    if args.octree_resolution is None:
        args.octree_resolution = 384 if ultra else 256
    if args.texture_size is None:
        args.texture_size = 4096 if ultra else 2048
    shape_only = args.execution_policy == "shape-only"
    try:
        require_torch_free()
        args = resolve_model_paths(args)
        image_ops = NativeImageOps()
        if not shape_only and meshVerticeInpaint is None:
            raise RuntimeError(
                "Missing native vertex repair extension (DifferentiableRenderer.mesh_inpaint_processor). "
                f"Build it with: python tools/setup_mlx_runtime.py --env {sys.prefix} --build-only"
            )
    except (RuntimeError, OSError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    t_all0 = time.perf_counter()

    foreground_image, foreground = prepare_foreground(
        args.image,
        mode=args.foreground,
        model=args.foreground_model,
    )
    foreground_path = out_dir / "foreground.png"
    foreground_image.save(foreground_path)
    foreground["path"] = str(foreground_path)
    foreground["file_sha256"] = sha256_file(foreground_path)

    # ── Stage 1: Shape Generation (R5, Torch-free MLX) ──
    shape_pipe = MLXShapePipeline(
        conditioner_bundle=args.shape_bundles_dir / "shape-conditioner-dinov2l-float16.safetensors",
        dit_bundle=args.shape_bundles_dir / "shape-dit-float16.safetensors",
        vae_bundle=args.shape_bundles_dir / "shape-vae-decoder-float16.safetensors",
        dtype="float16",
        cache_limit_mib=1024,
        image_ops=image_ops,
        staged_loading=args.execution_policy == "low-memory",
    )
    shape_res = shape_pipe.generate(
        foreground_image,
        num_inference_steps=args.shape_steps,
        guidance_scale=args.shape_guidance,
        octree_resolution=args.octree_resolution,
        mc_level=0.0,
        box_v=1.01,
        num_chunks=20000,
        seed=args.seed,
    )
    shape_glb_path = out_dir / "shape_mlx_torchfree.glb"
    shape_res["mesh"].export(str(shape_glb_path))
    shape_peak_mib = round(shape_res["mlx_peak_memory_bytes"] / (1024 * 1024), 1)
    shape_load_s = shape_pipe.load_timings_s
    del shape_pipe
    gc.collect()
    mx.clear_cache()

    paint_sections = {} if shape_only else _run_paint(args, out_dir, shape_glb_path, foreground_image, image_ops)
    total_wall_s = time.perf_counter() - t_all0
    rembg_requested = args.foreground_model in ("u2net", "u2netp")
    audit = audit_runtime_environment(
        image_ops_backend=NATIVE_IMAGE_OPS_BACKEND,
        image_ops_library_path=image_ops.library_path,
        rembg_compatibility_requested=rembg_requested,
    )
    if audit["forbidden_modules_loaded"]:
        raise RuntimeError(f"Forbidden modules loaded: {audit['forbidden_modules_loaded']}")
    if audit["forbidden_packages_installed"]:
        raise RuntimeError(f"Forbidden packages installed in Torch-free runtime: {audit['forbidden_packages_installed']}")
    if audit["cv2_loaded"] and foreground.get("action") != "rembg":
        raise RuntimeError("cv2 was unexpectedly loaded on the macos-native path")
    for name, info in audit["native_extension_audit"].items():
        if info["links_libtorch"]:
            raise RuntimeError(f"Native extension links libtorch: {name}")

    report = {
        "stage": "R7-torch-free-shape-only" if shape_only else "R7-torch-free-end-to-end",
        "input_image": str(args.image.resolve()),
        "input_image_sha256": sha256_file(args.image),
        "foreground": foreground,
        "config": {
            "shape_steps": args.shape_steps,
            "shape_guidance": args.shape_guidance,
            "octree_resolution": args.octree_resolution,
            "execution_policy": args.execution_policy,
            "seed": args.seed,
            "foreground": args.foreground,
            "foreground_model": args.foreground_model,
        },
        "shape": {
            "load_timings_s": shape_load_s,
            "timings_s": shape_res["timings_s"],
            "mlx_peak_mib": shape_peak_mib,
            "vertices": shape_res["vertices"],
            "faces": shape_res["faces"],
            "glb_path": str(shape_glb_path),
            "glb_bytes": shape_glb_path.stat().st_size,
            "glb_sha256": sha256_file(shape_glb_path),
        },
        **paint_sections,
        "total_wall_s": total_wall_s,
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "audit": audit,
    }
    summary = {
        "total_wall_s": round(total_wall_s, 2),
        "shape_s": round(shape_res["timings_s"]["total"], 2),
        "shape_verts_faces": [shape_res["vertices"], shape_res["faces"]],
        "shape_peak_mib": shape_peak_mib,
        "image_ops_backend": audit["image_ops_backend"],
        "cv2_loaded": audit["cv2_loaded"],
        "forbidden_pkgs": audit["forbidden_packages_installed"],
        "forbidden_loaded": audit["forbidden_modules_loaded"],
    }
    if not shape_only:
        export = report["bake_and_export"]
        export["textured_glb_sha256"] = sha256_file(Path(export["textured_glb_path"]))
        report["config"].update({
            "paint_steps": args.paint_steps,
            "paint_guidance": args.paint_guidance,
            "render_size": args.render_size,
            "texture_size": args.texture_size,
            "remesh_faces": args.remesh_faces,
        })
        summary.update({
            "paint_s": round(report["paint"]["timings_s"]["total"], 2),
            "paint_peak_mib": report["paint"]["mlx_peak_mib"],
            "bake_glb_s": round(export["bake_inpaint_glb_s"], 2),
            "textured_glb_bytes": export["textured_glb_bytes"],
        })
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _run_paint(args: argparse.Namespace, out_dir: Path, shape_glb_path: Path,
               foreground_image: Image.Image, image_ops: NativeImageOps) -> dict:
    # ── Stage 2: Remesh & UV Wrap (CPU PyMeshLab + xatlas) ──
    t_uv0 = time.perf_counter()
    remeshed_obj = out_dir / "white_mesh_remesh.obj"
    remesh_mesh(str(shape_glb_path), str(remeshed_obj), target_count=args.remesh_faces)
    mesh = trimesh.load(str(remeshed_obj), process=False)
    mesh = mesh_uv_wrap(mesh)
    t_uv = time.perf_counter() - t_uv0

    # ── Stage 3: Native Metal Multiview Normal & Position Render (R6, Torch-free) ──
    t_ren0 = time.perf_counter()
    elevs = [0, 0, 0, 0, 90, -90]
    azims = [0, 90, 180, 270, 0, 180]
    weights = [1.0, 0.1, 0.5, 0.1, 0.05, 0.05]
    render = MLXMeshRender(
        default_resolution=args.render_size,
        texture_size=args.texture_size,
        bake_mode="back_sample",
        image_ops=image_ops,
    )
    render.load_mesh(mesh=mesh)
    vp = MLXViewProcessor(render, bake_exp=4.0)
    normal_maps = [im.resize((512, 512)) for im in vp.render_normal_multiview(elevs, azims, use_abs_coor=True)]
    position_maps = [im.resize((512, 512)) for im in vp.render_position_multiview(elevs, azims)]
    t_ren = time.perf_counter() - t_ren0

    # ── Stage 4: Multiview PBR Paint Diffusion (R4, Torch-free MLX) ──
    white = Image.new("RGB", foreground_image.size, (255, 255, 255))
    white.paste(foreground_image, mask=foreground_image.getchannel("A"))
    ref_rgb = white.resize((512, 512))

    use_quality_policy = args.execution_policy == "quality"
    paint_pipe = MLXPaintPipeline(
        vae_bundle=args.paint_vae_bundle,
        vae_config=args.paint_model_dir / "vae" / "config.json",
        dino_dir=args.dino_dir,
        condition_bundle=args.paint_condition_bundle,
        inner_unet_bundle=args.paint_bundles_dir / "paint-inner-unet-fp16.safetensors",
        reference_unet_bundle=args.paint_bundles_dir / "paint-reference-unet-fp32.safetensors",
        scheduler_config=args.paint_model_dir / "scheduler" / "scheduler_config.json",
        vae_decode_chunk_size=1 if use_quality_policy else 2,
        vae_encode_chunk_size=1 if use_quality_policy else 0,
        lean_reference_unet=use_quality_policy,
        rowwise_reference_linear2=True,
        cache_limit_mib=1024,
    )
    paint_res = paint_pipe.generate(
        ref_rgb,
        normal_maps,
        position_maps,
        camera_azims=azims,
        num_inference_steps=args.paint_steps,
        guidance_scale=args.paint_guidance,
        width=512,
        height=512,
        seed=0,
        deterministic_vae_encode=True,
    )
    paint_load_s = paint_pipe.load_timings_s
    paint_peak_mib = round(paint_res["mlx_peak_memory_bytes"] / (1024 * 1024), 1)
    views_dir = out_dir / "paint_views"
    views_dir.mkdir(parents=True, exist_ok=False)
    for i, im in enumerate(paint_res["images"]):
        im.save(views_dir / f"generated_{i}.png")
    del paint_pipe
    gc.collect()
    mx.clear_cache()

    # ── Stage 5: Native Metal + MLX Bake, UV Inpaint, and Textured PBR GLB Export (R6) ──
    t_bake0 = time.perf_counter()
    albedo_hi = [im.resize((args.render_size, args.render_size), Image.Resampling.BICUBIC) for im in paint_res["albedo_images"]]
    mr_hi = [im.resize((args.render_size, args.render_size), Image.Resampling.BICUBIC) for im in paint_res["mr_images"]]

    tex_alb, mask_alb = vp.bake_from_multiview(albedo_hi, elevs, azims, weights)
    mask_alb_u8 = (mask_alb.squeeze(-1) * 255).astype(np.uint8)
    tex_mr, mask_mr = vp.bake_from_multiview(mr_hi, elevs, azims, weights)
    mask_mr_u8 = (mask_mr.squeeze(-1) * 255).astype(np.uint8)

    inpainted_alb = vp.texture_inpaint(tex_alb, mask_alb_u8)
    render.set_texture(inpainted_alb, force_set=True)
    inpainted_mr = vp.texture_inpaint(tex_mr, mask_mr_u8)
    render.set_texture_mr(inpainted_mr)

    textured_obj = out_dir / "textured_mlx_torchfree.obj"
    textured_glb = out_dir / "textured_mlx_torchfree.glb"
    render.save_mesh(str(textured_obj), downsample=True)
    convert_obj_to_glb(str(textured_obj), str(textured_glb), portable=True)
    t_bake = time.perf_counter() - t_bake0

    preview_path = out_dir / "textured_4view_preview.png"
    render_4view_contact_sheet(mesh, inpainted_alb, preview_path, size=512)

    total_wall_s = time.perf_counter() - t_all0
    rembg_requested = args.foreground_model in ("u2net", "u2netp")
    audit = audit_runtime_environment(
        image_ops_backend=NATIVE_IMAGE_OPS_BACKEND,
        image_ops_library_path=image_ops.library_path,
        rembg_compatibility_requested=rembg_requested,
    )
    if audit["forbidden_modules_loaded"]:
        raise RuntimeError(f"Forbidden modules loaded: {audit['forbidden_modules_loaded']}")
    if audit["forbidden_packages_installed"]:
        raise RuntimeError(f"Forbidden packages installed in Torch-free runtime: {audit['forbidden_packages_installed']}")
    if audit["cv2_loaded"] and foreground.get("action") != "rembg":
        raise RuntimeError("cv2 was unexpectedly loaded on the macos-native path")
    for name, info in audit["native_extension_audit"].items():
        if info["links_libtorch"]:
            raise RuntimeError(f"Native extension links libtorch: {name}")

    report = {
        "stage": "R7-torch-free-end-to-end",
        "input_image": str(args.image.resolve()),
        "input_image_sha256": sha256_file(args.image),
        "foreground": foreground,
        "config": {
            "shape_steps": args.shape_steps,
            "shape_guidance": args.shape_guidance,
            "octree_resolution": args.octree_resolution,
            "paint_steps": args.paint_steps,
            "execution_policy": args.execution_policy,
            "paint_guidance": args.paint_guidance,
            "render_size": args.render_size,
            "texture_size": args.texture_size,
            "remesh_faces": args.remesh_faces,
            "seed": args.seed,
            "foreground": args.foreground,
            "foreground_model": args.foreground_model,
        },
        "shape": {
            "load_timings_s": shape_load_s,
            "timings_s": shape_res["timings_s"],
            "mlx_peak_mib": shape_peak_mib,
            "vertices": shape_res["vertices"],
            "faces": shape_res["faces"],
            "glb_path": str(shape_glb_path),
            "glb_bytes": shape_glb_path.stat().st_size,
            "glb_sha256": sha256_file(shape_glb_path),
        },
        "uv_and_render": {
            "remesh_and_uv_s": t_uv,
            "render_6views_s": t_ren,
            "uv_mesh_vertices": int(len(mesh.vertices)),
            "uv_mesh_faces": int(len(mesh.faces)),
        },
        "paint": {
            "load_timings_s": paint_load_s,
            "timings_s": paint_res["timings_s"],
            "mlx_peak_mib": paint_peak_mib,
        },
        "bake_and_export": {
            "bake_inpaint_glb_s": t_bake,
            "textured_glb_path": str(textured_glb),
            "textured_glb_bytes": textured_glb.stat().st_size,
            "preview_4view_path": str(preview_path),
        },
    }


if __name__ == "__main__":
    main()
