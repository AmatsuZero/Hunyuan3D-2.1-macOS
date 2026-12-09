"""Torch-free foreground preparation for the standalone MLX pipeline."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import platform
import time
from typing import Callable

import numpy as np
from PIL import Image, ImageOps
from mlx_runtime_paths import ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT


DEFAULT_MODEL = "auto"
SUPPORTED_MODELS = ("auto", "vision", "u2net", "u2netp")
SUPPORTED_MODES = ("auto", "always", "never")
U2NET_HOME_ENV = "U2NET_HOME"
CPU_PROVIDERS = ["CPUExecutionProvider"]


def _is_macos() -> bool:
    return platform.system() == "Darwin"


def _resolve_model(model: str) -> str:
    """Choose the platform default without importing either foreground backend."""
    if model == "auto":
        return "vision" if _is_macos() else "u2net"
    return model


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
        try:
            from rembg import new_session, remove
        except ImportError as exc:
            raise RuntimeError(
                "The ONNX foreground backend is not installed. On macOS run "
                "tools/setup_mlx_runtime.py --with-onnx, or use --foreground-model vision."
            ) from exc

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


def _copy_vision_mask(pixel_buffer: object, quartz: object) -> Image.Image:
    """Copy a Vision CVPixelBuffer into an 8-bit PIL alpha mask.

    Vision currently returns `L00f` (one-component float32) on macOS 27, but
    the documented 8-bit one-component format is accepted as well.  The rows
    are copied using the buffer's actual stride so padding never becomes alpha.
    """
    lock_status = quartz.CVPixelBufferLockBaseAddress(pixel_buffer, quartz.kCVPixelBufferLock_ReadOnly)
    if lock_status:
        raise RuntimeError(f"Could not lock Vision foreground pixel buffer: status {lock_status}")
    try:
        width = int(quartz.CVPixelBufferGetWidth(pixel_buffer))
        height = int(quartz.CVPixelBufferGetHeight(pixel_buffer))
        bytes_per_row = int(quartz.CVPixelBufferGetBytesPerRow(pixel_buffer))
        pixel_format = int(quartz.CVPixelBufferGetPixelFormatType(pixel_buffer))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Vision foreground mask has invalid size {width}x{height}.")
        if pixel_format == quartz.kCVPixelFormatType_OneComponent32Float:
            dtype = np.float32
            bytes_per_pixel = 4
            normalize = True
        elif pixel_format == quartz.kCVPixelFormatType_OneComponent8:
            dtype = np.uint8
            bytes_per_pixel = 1
            normalize = False
        else:
            fourcc = pixel_format.to_bytes(4, "big").decode("latin-1")
            raise RuntimeError(f"Unsupported Vision foreground pixel format {fourcc!r} ({pixel_format}).")
        if bytes_per_row < width * bytes_per_pixel:
            raise RuntimeError(
                f"Vision foreground row stride {bytes_per_row} is smaller than {width} {dtype} samples."
            )
        base = quartz.CVPixelBufferGetBaseAddress(pixel_buffer)
        if base is None:
            raise RuntimeError("Vision foreground pixel buffer has no base address.")
        byte_count = bytes_per_row * height
        raw = memoryview(base.as_buffer(byte_count))
        if raw.nbytes < byte_count:
            raise RuntimeError("Vision foreground pixel buffer is shorter than its declared stride.")
        samples = np.ndarray(
            shape=(height, width),
            dtype=dtype,
            buffer=raw,
            strides=(bytes_per_row, bytes_per_pixel),
        )
        if normalize:
            alpha = np.rint(np.clip(samples, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            alpha = samples.copy()
        return Image.fromarray(alpha)
    finally:
        quartz.CVPixelBufferUnlockBaseAddress(pixel_buffer, quartz.kCVPixelBufferLock_ReadOnly)


def _remove_background_with_vision(image: Image.Image) -> tuple[Image.Image, list[str]]:
    """Use the macOS 14+ Vision subject mask without shipping a foreground model.

    The request consumes in-memory PNG data so EXIF-normalized PIL pixels are the
    only image representation seen by the generation pipeline.  Vision produces a
    scaled mask at the source image dimensions; the explicit size check prevents a
    lower-resolution observation mask from silently changing the reference image.
    """
    if not _is_macos():
        raise RuntimeError("The Vision foreground backend is only available on macOS; choose u2net or u2netp.")
    try:
        import Quartz
        from Foundation import NSData
        import Vision
    except ImportError as exc:
        raise RuntimeError(
            "The Vision foreground backend requires pyobjc-framework-Vision. "
            "Install the macOS MLX runtime dependencies or choose --foreground-model u2net."
        ) from exc

    request_type = getattr(Vision, "VNGenerateForegroundInstanceMaskRequest", None)
    if request_type is None:
        raise RuntimeError("The Vision foreground backend requires macOS 14 or later.")

    data_buffer = io.BytesIO()
    image.save(data_buffer, format="PNG")
    request = request_type.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
        NSData.dataWithBytes_length_(data_buffer.getvalue(), len(data_buffer.getvalue())), None
    )
    performed, error = handler.performRequests_error_([request], None)
    if not performed:
        raise RuntimeError(f"Vision foreground request failed: {error}")
    observations = request.results() or []
    if len(observations) != 1:
        raise RuntimeError("Vision foreground request produced no subject mask.")
    observation = observations[0]
    instances = observation.allInstances()
    if instances.count() == 0:
        raise RuntimeError("Vision foreground request found no foreground subject.")
    pixel_buffer, error = observation.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
        instances, handler, None
    )
    if pixel_buffer is None:
        raise RuntimeError(f"Vision foreground mask generation failed: {error}")

    mask = _copy_vision_mask(pixel_buffer, Quartz)
    if mask.size != image.size:
        raise RuntimeError(f"Vision foreground mask size {mask.size} does not match source image size {image.size}.")
    result = image.convert("RGBA").copy()
    result.putalpha(mask)
    return result, ["Vision"]


def prepare_foreground(
    source: Path | str | Image.Image,
    *,
    mode: str = "auto",
    model: str = DEFAULT_MODEL,
    session_factory: Callable[..., object] | None = None,
    remove_fn: Callable[..., Image.Image] | None = None,
    vision_remove_fn: Callable[[Image.Image], tuple[Image.Image, list[str]]] | None = None,
) -> tuple[Image.Image, dict[str, object]]:
    """Normalize, optionally remove background, and describe the exact result.

    In ``auto`` mode, a supplied meaningful alpha matte is preserved. Otherwise,
    on macOS ``auto`` selects the system Vision foreground request. On other
    platforms it selects the official rembg U2NET model with ONNX CPU execution.
    Selecting either U2NET model remains an explicit portability/quality choice.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported foreground mode {mode!r}; choose from {SUPPORTED_MODES}")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported foreground model {model!r}; choose from {SUPPORTED_MODELS}")
    selected_model = _resolve_model(model)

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
        if selected_model == "vision":
            vision_remove_fn = vision_remove_fn or _remove_background_with_vision
            normalized, providers = vision_remove_fn(normalized)
            action = "vision"
        else:
            if "MODEL_CHECKSUM_DISABLED" in os.environ:
                raise RuntimeError("Unset MODEL_CHECKSUM_DISABLED to verify the foreground model checksum")
            default_home = Path(os.environ.get(ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT)).expanduser() / "rembg"
            model_home = Path(os.environ.setdefault(U2NET_HOME_ENV, str(default_home))).expanduser().resolve()
            normalized, providers = _remove_background(normalized, selected_model, session_factory, remove_fn)
            action = "rembg"

    alpha = normalized.getchannel("A")
    _, alpha_max = alpha.getextrema()
    if alpha_max == 0:
        raise ValueError("Foreground preparation produced a fully transparent image")

    return normalized, {
        "mode": mode,
        "model": selected_model,
        "requested_model": model,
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
