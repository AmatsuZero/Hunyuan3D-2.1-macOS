"""Contracts for lazy standalone foreground processing."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
QUALITY_DEMO = ROOT / "tools" / "quality_demo"
sys.path.insert(0, str(QUALITY_DEMO))

from mlx_foreground import CPU_PROVIDERS, _copy_vision_mask, _remove_background, prepare_foreground  # noqa: E402


class _FakeBaseAddress:
    def __init__(self, payload: bytes):
        self.payload = payload

    def as_buffer(self, size: int):
        if size != len(self.payload):
            raise AssertionError(f"requested {size}, have {len(self.payload)}")
        return self.payload


class _FakeQuartz:
    kCVPixelBufferLock_ReadOnly = 1
    kCVPixelFormatType_OneComponent8 = 0x4C303038
    kCVPixelFormatType_OneComponent32Float = 0x4C303066

    def __init__(self, *, width: int, height: int, bytes_per_row: int, pixel_format: int, payload: bytes):
        self.width = width
        self.height = height
        self.bytes_per_row = bytes_per_row
        self.pixel_format = pixel_format
        self.base = _FakeBaseAddress(payload)
        self.unlock_calls = []

    def CVPixelBufferLockBaseAddress(self, _buffer, _flags):
        return 0

    def CVPixelBufferUnlockBaseAddress(self, buffer, flags):
        self.unlock_calls.append((buffer, flags))

    def CVPixelBufferGetWidth(self, _buffer):
        return self.width

    def CVPixelBufferGetHeight(self, _buffer):
        return self.height

    def CVPixelBufferGetBytesPerRow(self, _buffer):
        return self.bytes_per_row

    def CVPixelBufferGetPixelFormatType(self, _buffer):
        return self.pixel_format

    def CVPixelBufferGetBaseAddress(self, _buffer):
        return self.base


class ForegroundTests(unittest.TestCase):
    def test_vision_float_mask_clamps_rounds_and_skips_padded_bytes(self):
        # Two rows of two float32 samples with four bytes of unrelated row padding.
        payload = b"".join((
            struct.pack("<ff", -0.1, 0.5) + b"PAD!",
            struct.pack("<ff", 1.0, 1.2) + b"PAD!",
        ))
        quartz = _FakeQuartz(
            width=2, height=2, bytes_per_row=12,
            pixel_format=_FakeQuartz.kCVPixelFormatType_OneComponent32Float,
            payload=payload,
        )
        mask = _copy_vision_mask(object(), quartz)
        self.assertEqual(list(mask.getdata()), [0, 128, 255, 255])
        self.assertEqual(len(quartz.unlock_calls), 1)

    def test_vision_u8_mask_copies_padded_rows_without_gamma_conversion(self):
        quartz = _FakeQuartz(
            width=2, height=2, bytes_per_row=4,
            pixel_format=_FakeQuartz.kCVPixelFormatType_OneComponent8,
            payload=bytes((0, 64, 99, 98, 128, 255, 97, 96)),
        )
        mask = _copy_vision_mask(object(), quartz)
        self.assertEqual(list(mask.getdata()), [0, 64, 128, 255])
        self.assertEqual(len(quartz.unlock_calls), 1)

    def test_missing_onnx_package_explains_the_opt_in_setup_command(self):
        import builtins

        original_import = builtins.__import__

        def block_rembg(name, *args, **kwargs):
            if name == "rembg":
                raise ModuleNotFoundError("rembg")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=block_rembg):
            with self.assertRaisesRegex(RuntimeError, "--with-onnx"):
                _remove_background(Image.new("RGB", (1, 1)), "u2net", None, None)

    def test_auto_preserves_meaningful_alpha_without_importing_rembg(self):
        image = Image.new("RGBA", (2, 2), (10, 20, 30, 128))

        def forbidden(*args, **kwargs):
            raise AssertionError("rembg should not run for a meaningful alpha matte")

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"U2NET_HOME": temp}):
            prepared, report = prepare_foreground(
                image,
                mode="auto",
                session_factory=forbidden,
                remove_fn=forbidden,
            )
        self.assertEqual(prepared.getchannel("A").getextrema(), (128, 128))
        self.assertEqual(report["action"], "preserved-alpha")
        self.assertEqual(report["providers"], [])
        self.assertEqual(report["requested_model"], "auto")

    def test_auto_uses_selected_cpu_onnx_model_when_alpha_is_missing(self):
        calls: list[tuple[object, ...]] = []
        source = Image.new("RGB", (2, 2), (100, 120, 140))

        def session_factory(model, *, providers):
            calls.append((model, providers))
            return SimpleNamespace(inner_session=SimpleNamespace(get_providers=lambda: list(CPU_PROVIDERS)))

        def remove_fn(image, *, session):
            result = image.convert("RGBA")
            result.putalpha(200)
            return result

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"U2NET_HOME": temp}):
            prepared, report = prepare_foreground(
                source,
                mode="auto",
                model="u2netp",
                session_factory=session_factory,
                remove_fn=remove_fn,
            )
        self.assertEqual(calls, [("u2netp", CPU_PROVIDERS)])
        self.assertEqual(prepared.getchannel("A").getextrema(), (200, 200))
        self.assertEqual(report["action"], "rembg")
        self.assertEqual(report["providers"], CPU_PROVIDERS)
        self.assertEqual(report["model"], "u2netp")

    def test_auto_uses_vision_on_macos_without_importing_onnx(self):
        source = Image.new("RGB", (2, 2), (100, 120, 140))
        calls = []

        def vision(image):
            calls.append(image.size)
            result = image.convert("RGBA")
            result.putalpha(180)
            return result, ["Vision"]

        with patch("mlx_foreground._is_macos", return_value=True):
            prepared, report = prepare_foreground(
                source,
                mode="auto",
                session_factory=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ONNX should not run")),
                remove_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ONNX should not run")),
                vision_remove_fn=vision,
            )
        self.assertEqual(calls, [(2, 2)])
        self.assertEqual(prepared.getchannel("A").getextrema(), (180, 180))
        self.assertEqual(report["action"], "vision")
        self.assertEqual(report["model"], "vision")
        self.assertEqual(report["providers"], ["Vision"])

    def test_auto_uses_onnx_off_macos(self):
        source = Image.new("RGB", (2, 2), (100, 120, 140))
        calls = []

        def session_factory(model, *, providers):
            calls.append((model, providers))
            return SimpleNamespace(inner_session=SimpleNamespace(get_providers=lambda: list(CPU_PROVIDERS)))

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", {"U2NET_HOME": temp}),
            patch("mlx_foreground._is_macos", return_value=False),
        ):
            _prepared, report = prepare_foreground(
                source,
                session_factory=session_factory,
                remove_fn=lambda image, **_kw: image.convert("RGBA"),
            )
        self.assertEqual(calls, [("u2net", CPU_PROVIDERS)])
        self.assertEqual(report["action"], "rembg")
        self.assertEqual(report["model"], "u2net")

    def test_vision_error_is_propagated_without_onnx_fallback(self):
        with patch("mlx_foreground._is_macos", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "no foreground subject"):
                prepare_foreground(
                    Image.new("RGB", (2, 2)),
                    model="vision",
                    vision_remove_fn=lambda _image: (_ for _ in ()).throw(RuntimeError("no foreground subject")),
                )

    def test_fully_transparent_foreground_is_rejected(self):
        image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "fully transparent"):
            prepare_foreground(image)

    def test_unexpected_onnx_provider_is_rejected_before_inference(self):
        session = SimpleNamespace(inner_session=SimpleNamespace(get_providers=lambda: ["CoreMLExecutionProvider"]))
        with patch.dict("os.environ", {"U2NET_HOME": "/does/not/matter"}):
            with self.assertRaisesRegex(RuntimeError, "CPU-only"):
                prepare_foreground(Image.new("RGB", (2, 2)),
                                   model="u2net",
                                   session_factory=lambda *_a, **_kw: session, remove_fn=lambda *_a: None)


if __name__ == "__main__":
    unittest.main()
