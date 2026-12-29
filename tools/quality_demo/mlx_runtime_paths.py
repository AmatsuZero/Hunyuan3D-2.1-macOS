"""Resolve and validate local assets for the standalone MLX runtime.

This module intentionally uses only the standard library so callers can
produce useful preflight errors before importing the MLX/Torch runtime stack.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


# 工程根 = tools/quality_demo/mlx_runtime_paths.py 上三级。
# 模型产物（下载与转换所得）放在工程内的 artifacts/，不进 git 追踪；
# 这样使用者无需在工程外额外维护一个目录。
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
ARTIFACTS_ROOT_ENV = "HUNYUAN3D_ARTIFACTS_ROOT"
BUNDLES_ROOT_ENV = "HUNYUAN3D_MLX_BUNDLES"

_SHAPE_BUNDLES = (
    "shape-conditioner-dinov2l-float16.safetensors",
    "shape-dit-float16.safetensors",
    "shape-vae-decoder-float16.safetensors",
)
_PAINT_BUNDLES = (
    "paint-inner-unet-fp16.safetensors",
    "paint-reference-unet-fp32.safetensors",
)


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def add_model_path_arguments(parser: argparse.ArgumentParser) -> None:
    """Add optional model-location overrides to a runner parser."""
    group = parser.add_argument_group("standalone MLX model locations")
    group.add_argument("--shape-bundles-dir", type=Path,
                       help="Directory containing the three shape MLX safetensors bundles.")
    group.add_argument("--paint-bundles-dir", type=Path,
                       help="Directory containing the Paint UNet MLX safetensors bundles.")
    group.add_argument("--paint-vae-bundle", type=Path,
                       help="Full Paint VAE MLX safetensors bundle.")
    group.add_argument("--paint-condition-bundle", type=Path,
                       help="Paint condition MLX safetensors bundle.")
    group.add_argument("--paint-model-dir", type=Path,
                       help="Official hunyuan3d-paintpbr-v2-1 model directory.")
    group.add_argument("--dino-dir", type=Path,
                       help="DINOv2 giant model directory.")


def _missing_error(missing: list[Path]) -> argparse.ArgumentTypeError:
    lines = "\n".join(f"  - {path}" for path in missing)
    return argparse.ArgumentTypeError(
        "Standalone MLX assets are incomplete. Missing required files/directories:\n"
        f"{lines}\n"
        f"Set {ARTIFACTS_ROOT_ENV} to the artifact root, set {BUNDLES_ROOT_ENV} "
        "to its mlx-bundles directory, or supply the matching explicit CLI overrides."
    )


def resolve_model_paths(
    args: argparse.Namespace,
    *,
    environ: dict[str, str] | None = None,
) -> argparse.Namespace:
    """Fill runner model paths and validate every required asset.

    Per-path CLI arguments take precedence. The bundle-root environment
    variable is used only for paths that have not been explicitly supplied;
    the artifact-root environment variable supplies official model locations
    and the default bundle root.
    """
    env = os.environ if environ is None else environ
    artifact_root = _path(env.get(ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT))
    bundles_root = _path(env.get(BUNDLES_ROOT_ENV, artifact_root / "mlx-bundles"))
    paint_root = artifact_root / "Hunyuan3D-2.1-modelscope" / "hunyuan3d-paintpbr-v2-1"

    args.shape_bundles_dir = _path(args.shape_bundles_dir or bundles_root / "shape")
    required = [args.shape_bundles_dir / name for name in _SHAPE_BUNDLES]
    if getattr(args, "execution_policy", "default") != "shape-only":
        args.paint_bundles_dir = _path(args.paint_bundles_dir or bundles_root / "paint")
        args.paint_vae_bundle = _path(args.paint_vae_bundle or args.paint_bundles_dir / "paint-vae-full-fp16.safetensors")
        args.paint_condition_bundle = _path(args.paint_condition_bundle or args.paint_bundles_dir / "conditions.safetensors")
        args.paint_model_dir = _path(args.paint_model_dir or paint_root)
        args.dino_dir = _path(args.dino_dir or artifact_root / "dinov2-giant")
        required.extend([
            *(args.paint_bundles_dir / name for name in _PAINT_BUNDLES),
            args.paint_vae_bundle,
            args.paint_condition_bundle,
            args.paint_model_dir / "vae" / "config.json",
            args.paint_model_dir / "scheduler" / "scheduler_config.json",
            args.paint_model_dir / "unet" / "config.json",
            args.dino_dir / "config.json",
            args.dino_dir / "model.safetensors",
        ])
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise _missing_error(missing)
    return args
