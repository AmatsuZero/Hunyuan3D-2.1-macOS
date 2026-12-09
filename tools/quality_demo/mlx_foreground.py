"""Torch-free foreground preparation for the standalone MLX pipeline."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import time
from typing import Callable

from PIL import Image, ImageOps
from mlx_runtime_paths import ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT


DEFAULT_MODEL = "u2net"
SUPPORTED_MODELS = ("u2net", "u2netp")
SUPPORTED_MODES = ("auto", "always", "never")
U2NET_HOME_ENV = "U2NET_HOME"
CPU_PROVIDERS = ["CPUExecutionProvider"]


def image_sha256(image: Image.Image) -> str:
    """Hash the normalized RGBA PNG bytes used by both standalone stages."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def has_meaningful_alpha(image: Image.Image) -> bool:
    """Return true only for a nonempty, non-opaque alpha matte."""
    alpha = image.convert("RGBA").getchannel("A")
    low, high = alpha.getextrema()
    return low < 255 and high > 0


def _remove_background(
    image: Image.Image,
    model: str,
    session_factory: Callable[..., object] | None,
    remove_fn: Callable[..., Image.Image] | None,
) -> tuple[Image.Image, list[str]]:
    if session_factory is None or remove_fn is None:
        # Keep the ONNX/rembg import deferred so the legacy Torch path never sees it.
        from rembg import new_session, remove

        session_factory = new_session
        remove_fn = remove
    session = session_factory(model, providers=CPU_PROVIDERS)
    providers = session.inner_session.get_providers()
    if providers != CPU_PROVIDERS:
        raise RuntimeError(f"Expected CPU-only foreground inference, got ONNX providers {providers}")
    result = remove_fn(image, session=session)
    if not isinstance(result, Image.Image):
        raise RuntimeError("rembg did not return a PIL image")
    return result.convert("RGBA"), providers


def prepare_foreground(
    source: Path | str | Image.Image,
    *,
    mode: str = "auto",
    model: str = DEFAULT_MODEL,
    session_factory: Callable[..., object] | None = None,
    remove_fn: Callable[..., Image.Image] | None = None,
) -> tuple[Image.Image, dict[str, object]]:
    """Normalize, optionally remove background, and describe the exact result.

    In ``auto`` mode, a supplied, meaningful alpha matte is preserved. Otherwise the
    official rembg model is created with the ONNX CPU execution provider. No model
    fallback is attempted: selecting ``u2netp`` remains an explicit quality choice.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported foreground mode {mode!r}; choose from {SUPPORTED_MODES}")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported foreground model {model!r}; choose from {SUPPORTED_MODELS}")

    started = time.perf_counter()
    if isinstance(source, Image.Image):
        source_path = None
        normalized = ImageOps.exif_transpose(source).convert("RGBA")
    else:
        source_path = Path(source).expanduser().resolve()
        with Image.open(source_path) as original:
            normalized = ImageOps.exif_transpose(original).convert("RGBA")

    if normalized.getchannel("A").getextrema()[1] == 0:
        raise ValueError("Input is fully transparent")
    original_has_alpha = has_meaningful_alpha(normalized)
    action = "preserved-alpha" if original_has_alpha and mode == "auto" else "no-removal"
    model_home = None
    providers = []

    if mode == "always" or (mode == "auto" and not original_has_alpha):
        if "MODEL_CHECKSUM_DISABLED" in os.environ:
            raise RuntimeError("Unset MODEL_CHECKSUM_DISABLED to verify the foreground model checksum")
        default_home = Path(os.environ.get(ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT)).expanduser() / "rembg"
        model_home = Path(os.environ.setdefault(U2NET_HOME_ENV, str(default_home))).expanduser().resolve()
        normalized, providers = _remove_background(normalized, model, session_factory, remove_fn)
        action = "rembg"

    alpha = normalized.getchannel("A")
    _, alpha_max = alpha.getextrema()
    if alpha_max == 0:
        raise ValueError("Foreground preparation produced a fully transparent image")

    return normalized, {
        "mode": mode,
        "model": model,
        "action": action,
        "source_path": str(source_path) if source_path else None,
        "source_has_meaningful_alpha": original_has_alpha,
        "output_mode": normalized.mode,
        "output_size": list(normalized.size),
        "output_sha256": image_sha256(normalized),
        "providers": providers,
        "u2net_home": str(model_home) if model_home is not None else None,
        "timing_s": time.perf_counter() - started,
    }
