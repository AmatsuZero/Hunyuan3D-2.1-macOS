"""R4 contracts for Torch-free MLX DINOv2 preprocessing, bicubic pos interpolation, and runtime."""

import subprocess
import sys
import unittest

import numpy as np
from PIL import Image


class MLXDinoV2Tests(unittest.TestCase):
    def test_runtime_module_import_does_not_load_torch(self):
        script = """
import sys
import hy3dpaint.mlx_dinov2 as m
assert 'torch' not in sys.modules
print('mlx_dinov2_torch_free')
"""
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("mlx_dinov2_torch_free", completed.stdout)

    def test_bicubic_pos_interpolation_matches_torch_float32(self):
        import torch
        import torch.nn.functional as F
        from hy3dpaint.mlx_dinov2 import bicubic_interpolate_pos_grid

        rng = np.random.default_rng(7)
        grid = rng.standard_normal((37, 37, 64)).astype(np.float32)
        expected = F.interpolate(
            torch.from_numpy(grid).permute(2, 0, 1).unsqueeze(0),
            size=(16, 16),
            mode="bicubic",
            align_corners=False,
        )[0].permute(1, 2, 0).numpy()
        actual = bicubic_interpolate_pos_grid(grid, 16, 16)
        max_abs = float(np.abs(actual - expected).max())
        self.assertLess(max_abs, 1e-5, f"bicubic mismatch max_abs={max_abs}")

    def test_paint_preprocessor_matches_bit_image_processor(self):
        from transformers import BitImageProcessor
        from hy3dpaint.mlx_dinov2 import preprocess_for_paint

        rng = np.random.default_rng(13)
        arr = rng.integers(0, 256, size=(384, 512, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        hf = BitImageProcessor(
            do_resize=True,
            size={"shortest_edge": 256},
            resample=3,
            do_center_crop=True,
            crop_size={"height": 224, "width": 224},
            do_rescale=True,
            rescale_factor=1.0 / 255.0,
            do_normalize=True,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        )
        expected = hf(images=pil_img, return_tensors="np").pixel_values
        actual = preprocess_for_paint(pil_img)
        max_abs = float(np.abs(actual - expected).max())
        self.assertLess(max_abs, 1e-6, f"preprocessor mismatch max_abs={max_abs}")


if __name__ == "__main__":
    unittest.main()
