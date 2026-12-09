"""Contracts for lazy standalone foreground processing."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
QUALITY_DEMO = ROOT / "tools" / "quality_demo"
sys.path.insert(0, str(QUALITY_DEMO))

from mlx_foreground import CPU_PROVIDERS, prepare_foreground  # noqa: E402


class ForegroundTests(unittest.TestCase):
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

    def test_fully_transparent_foreground_is_rejected(self):
        image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "fully transparent"):
            prepare_foreground(image)

    def test_unexpected_onnx_provider_is_rejected_before_inference(self):
        session = SimpleNamespace(inner_session=SimpleNamespace(get_providers=lambda: ["CoreMLExecutionProvider"]))
        with patch.dict("os.environ", {"U2NET_HOME": "/does/not/matter"}):
            with self.assertRaisesRegex(RuntimeError, "CPU-only"):
                prepare_foreground(Image.new("RGB", (2, 2)),
                                   session_factory=lambda *_a, **_kw: session, remove_fn=lambda *_a: None)


if __name__ == "__main__":
    unittest.main()
