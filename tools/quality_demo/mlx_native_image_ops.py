"""Standalone macOS native image ops wrapper backed by hunyuan3d_mlx_image_ops.dylib."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LIBRARY_NAME = "hunyuan3d_mlx_image_ops.dylib"
MAX_DIM = 8192


def default_library_path() -> Path:
    return Path(sys.prefix) / "lib" / LIBRARY_NAME


def _missing_library_message(path: Path) -> str:
    return (
        f"Native macOS image ops library not found at {path}. "
        f"Run 'python3 tools/setup_mlx_runtime.py --env {sys.prefix} --build-only' "
        "(or 'python3 tools/setup_mlx_runtime.py') to build it."
    )


def _validate_dim(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    dim = int(value)
    if dim < 1 or dim > MAX_DIM:
        raise ValueError(f"{name} must be in [1, {MAX_DIM}], got {dim}")
    return dim


def _validate_size(size: object) -> tuple[int, int]:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"size must be a (width, height) pair, got {size!r}")
    width = _validate_dim(size[0], "width")
    height = _validate_dim(size[1], "height")
    return width, height


def _require_array(
    arr: object,
    name: str,
    *,
    dtype: type,
    ndim: int,
    channels: int | None = None,
) -> tuple[np.ndarray, int, int]:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    expected_dtype = np.dtype(dtype)
    if arr.dtype != expected_dtype:
        raise ValueError(f"{name} must have dtype {expected_dtype}, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {arr.ndim}")
    if channels is not None and arr.shape[2] != channels:
        raise ValueError(f"{name} must have {channels} channels, got {arr.shape[2]}")
    height = _validate_dim(arr.shape[0], f"{name} height")
    width = _validate_dim(arr.shape[1], f"{name} width")
    buf = np.ascontiguousarray(arr)
    if buf.size == 0 or buf.ctypes.data == 0:
        raise ValueError(f"{name} has an empty or null data buffer")
    return buf, height, width


class NativeImageOps:
    """Thin ctypes wrapper over sys.prefix/lib/hunyuan3d_mlx_image_ops.dylib."""

    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        self.library_path = Path(library_path) if library_path is not None else default_library_path()
        if not self.library_path.is_file():
            raise FileNotFoundError(_missing_library_message(self.library_path))
        try:
            lib = ctypes.CDLL(str(self.library_path))
        except OSError as exc:
            raise RuntimeError(
                f"Failed to load native macOS image ops library at {self.library_path}: {exc}. "
                f"Rebuild with 'python3 tools/setup_mlx_runtime.py --env {sys.prefix} --build-only'."
            ) from exc

        self._lib = lib
        ptr = ctypes.c_void_p
        c_int = ctypes.c_int
        c_size = ctypes.c_size_t

        self._area_rgba8 = self._bind("area_rgba8", [ptr, c_int, c_int, ptr, c_int, c_int], c_int)
        self._cubic_rgb8 = self._bind("cubic_rgb8", [ptr, c_int, c_int, ptr, c_int, c_int], c_int)
        self._linear_rgb32 = self._bind("linear_rgb32", [ptr, c_int, c_int, ptr, c_int, c_int], c_int)
        self._maximum8 = self._bind("maximum8", [ptr, c_size, c_size, ptr, c_size], c_int)
        self._depth_canny_u8 = self._bind("depth_canny_u8", [ptr, c_int, c_int, ptr], c_int)
        self._uv_inpaint_ns3_u8 = self._bind("uv_inpaint_ns3_u8", [ptr, ptr, c_int, c_int, ptr], c_int)

    def _bind(self, symbol: str, argtypes: list[object], restype: object):
        try:
            fn = getattr(self._lib, symbol)
        except AttributeError as exc:
            raise RuntimeError(
                f"Native macOS image ops library at {self.library_path} is missing symbol {symbol!r}. "
                f"Rebuild with 'python3 tools/setup_mlx_runtime.py --env {sys.prefix} --build-only'."
            ) from exc
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def resize_area_rgba(self, src: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        buf, src_h, src_w = _require_array(src, "src", dtype=np.uint8, ndim=3, channels=4)
        dst_w, dst_h = _validate_size(size)
        dst = np.empty((dst_h, dst_w, 4), dtype=np.uint8)
        status = self._area_rgba8(buf.ctypes.data, src_w, src_h, dst.ctypes.data, dst_w, dst_h)
        if status != 0:
            raise RuntimeError(f"native area_rgba8 failed with status {status}")
        return dst

    def resize_cubic_rgb(self, src: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        buf, src_h, src_w = _require_array(src, "src", dtype=np.uint8, ndim=3, channels=3)
        dst_w, dst_h = _validate_size(size)
        dst = np.empty((dst_h, dst_w, 3), dtype=np.uint8)
        status = self._cubic_rgb8(buf.ctypes.data, src_w, src_h, dst.ctypes.data, dst_w, dst_h)
        if status != 0:
            raise RuntimeError(f"native cubic_rgb8 failed with status {status}")
        return dst

    def resize_linear_rgb(self, src: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        buf, src_h, src_w = _require_array(src, "src", dtype=np.float32, ndim=3, channels=3)
        dst_w, dst_h = _validate_size(size)
        dst = np.empty((dst_h, dst_w, 3), dtype=np.float32)
        status = self._linear_rgb32(buf.ctypes.data, src_w, src_h, dst.ctypes.data, dst_w, dst_h)
        if status != 0:
            raise RuntimeError(f"native linear_rgb32 failed with status {status}")
        return dst

    def dilate_binary(self, src: np.ndarray, k: int) -> np.ndarray:
        buf, height, width = _require_array(src, "src", dtype=np.uint8, ndim=2)
        kernel = _validate_dim(k, "k")
        if kernel % 2 != 1:
            raise ValueError(f"k must be an odd positive integer, got {kernel}")
        dst = np.empty((height, width), dtype=np.uint8)
        status = self._maximum8(buf.ctypes.data, width, height, dst.ctypes.data, kernel)
        if status != 0:
            raise RuntimeError(f"native maximum8 failed with status {status}")
        return dst

    def depth_edges(self, src: np.ndarray) -> np.ndarray:
        if not isinstance(src, np.ndarray):
            raise TypeError(f"src must be a numpy.ndarray, got {type(src).__name__}")
        if src.dtype != np.uint8:
            raise ValueError(f"src must have dtype uint8, got {src.dtype}")
        if src.ndim == 3 and src.shape[2] == 1:
            view = src[:, :, 0]
        elif src.ndim == 2:
            view = src
        else:
            raise ValueError(f"src must be HxW or HxWx1 uint8, got shape {src.shape}")
        height = _validate_dim(view.shape[0], "src height")
        width = _validate_dim(view.shape[1], "src width")
        buf = np.ascontiguousarray(view)
        if buf.size == 0 or buf.ctypes.data == 0:
            raise ValueError("src has an empty or null data buffer")
        dst = np.empty((height, width), dtype=np.uint8)
        status = self._depth_canny_u8(buf.ctypes.data, width, height, dst.ctypes.data)
        if status != 0:
            raise RuntimeError(f"native depth_canny_u8 failed with status {status}")
        return dst

    def inpaint_rgb(self, src: np.ndarray, mask: np.ndarray) -> np.ndarray:
        src_buf, height, width = _require_array(src, "src", dtype=np.uint8, ndim=3, channels=3)
        mask_buf, mask_h, mask_w = _require_array(mask, "mask", dtype=np.uint8, ndim=2)
        if (mask_h, mask_w) != (height, width):
            raise ValueError(f"mask shape {(mask_h, mask_w)} does not match src spatial shape {(height, width)}")
        if height < 2 or width < 2:
            raise ValueError(f"inpaint_rgb requires dimensions >= 2, got {(height, width)}")
        dst = np.empty((height, width, 3), dtype=np.uint8)
        status = self._uv_inpaint_ns3_u8(src_buf.ctypes.data, mask_buf.ctypes.data, width, height, dst.ctypes.data)
        if status != 0:
            raise RuntimeError(f"native uv_inpaint_ns3_u8 failed with status {status}")
        return dst

    @staticmethod
    def save_texture(
        texture: np.ndarray,
        base_path: str | os.PathLike[str],
        suffix: str = "",
        *,
        gray: bool = False,
    ) -> str:
        if not isinstance(texture, np.ndarray):
            raise TypeError(f"texture must be a numpy.ndarray, got {type(texture).__name__}")
        if not np.issubdtype(texture.dtype, np.floating):
            raise ValueError(f"texture must be a floating-point RGB array, got {texture.dtype}")
        if texture.ndim != 3 or texture.shape[2] != 3:
            raise ValueError(f"texture must have shape HxWx3, got {texture.shape}")
        _validate_dim(texture.shape[0], "texture height")
        _validate_dim(texture.shape[1], "texture width")
        if not isinstance(suffix, str):
            raise TypeError(f"suffix must be a str, got {type(suffix).__name__}")
        if not isinstance(gray, bool):
            raise TypeError(f"gray must be a bool, got {type(gray).__name__}")

        data = (texture * 255).astype(np.uint8)
        if gray:
            if not (np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(data[..., 0], data[..., 2])):
                raise ValueError("expected exact repeated 3-channel grayscale texture")
            encoded_input = np.ascontiguousarray(data[..., 0])
        else:
            encoded_input = np.ascontiguousarray(data)

        output_path = Path(f"{os.fspath(base_path)}{suffix}.jpg")
        save_kwargs: dict[str, object] = {
            "format": "JPEG",
            "quality": 95,
            "optimize": False,
            "progressive": False,
        }
        if not gray:
            save_kwargs["subsampling"] = 2
        Image.fromarray(encoded_input).save(output_path, **save_kwargs)
        return output_path.name
