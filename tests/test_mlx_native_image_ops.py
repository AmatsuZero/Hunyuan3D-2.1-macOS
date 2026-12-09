"""Contracts at the standalone native image boundary."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from tools.quality_demo.mlx_native_image_ops import NativeImageOps, default_library_path


class NativeImageOpsTests(unittest.TestCase):
    def test_missing_library_points_to_setup(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(FileNotFoundError, r"setup_mlx_runtime\.py.*--build-only"),
        ):
            NativeImageOps(Path(directory) / "missing.dylib")

    def test_material_export_accepts_only_repeated_grayscale(self):
        tex = np.full((4, 7, 3), 0.5, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            stem = Path(directory) / "model"
            name = NativeImageOps.save_texture(tex, stem, "_metallic", gray=True)
            with Image.open(stem.parent / name) as img:
                self.assertEqual((img.mode, img.size, img.getextrema()), ("L", (7, 4), (127, 127)))
            tex[0, 0, 1] = 0.0
            with self.assertRaises(ValueError):
                NativeImageOps.save_texture(tex, stem, "_roughness", gray=True)
            self.assertFalse(stem.with_name("model_roughness.jpg").exists())

    @unittest.skipUnless(default_library_path().is_file(), "requires initialized standalone environment")
    def test_packed_abi_handles_strided_rectangular_input(self):
        ops = NativeImageOps()
        rgb = np.zeros((5, 12, 3), dtype=np.float32)[:, ::2, :]
        rgb[..., 1] = 0.5
        result = ops.resize_linear_rgb(rgb, (3, 2))
        np.testing.assert_array_equal(result, np.broadcast_to([0, 0.5, 0], (2, 3, 3)))
        mask = np.zeros((5, 7), dtype=np.uint8)
        mask[0, 2] = 1
        expected = np.zeros_like(mask)
        expected[:2, 1:4] = 1
        np.testing.assert_array_equal(ops.dilate_binary(mask, 3), expected)
        with self.assertRaises(ValueError):
            ops.resize_linear_rgb(rgb.astype(np.uint8), (3, 2))
        with self.assertRaises(ValueError):
            ops.resize_linear_rgb(rgb, (8193, 1))
        with self.assertRaises(ValueError):
            ops.inpaint_rgb(np.zeros((2, 3, 3), dtype=np.uint8), mask)

    @unittest.skipUnless(find_spec("cv2"), "requires the hybrid OpenCV backend")
    def test_shared_exporter_keeps_hybrid_gray_conversion(self):
        import cv2

        from hy3dpaint.DifferentiableRenderer.mesh_utils import _save_texture_map

        rng = np.random.default_rng(19)
        texture = rng.random((15, 21, 3), dtype=np.float32)
        gray = cv2.cvtColor((texture * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ok, reference = cv2.imencode(".jpg", gray)
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as directory:
            stem = str(Path(directory) / "material")
            filename = _save_texture_map(texture, stem, "_roughness", gray=True)
            self.assertEqual((Path(directory) / filename).read_bytes(), reference.tobytes())
