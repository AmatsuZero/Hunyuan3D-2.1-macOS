"""Small shared helpers for legacy hybrid entrypoints."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar


Config = TypeVar("Config")


def configure_paint_config(config: Config, project_root: Path) -> Config:
    """Use checkout-local custom code and retain the legacy checkpoint location."""
    config.custom_pipeline = str(project_root / "hy3dpaint" / "hunyuanpaintpbr")
    legacy_checkpoint = project_root / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"
    if not Path(config.realesrgan_ckpt_path).is_file() and legacy_checkpoint.is_file():
        config.realesrgan_ckpt_path = str(legacy_checkpoint)
    return config
