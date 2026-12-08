"""R4 contracts for the Torch-free paint VAE MLX decoder runtime."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mlx.core as mx


class MLXPaintVAETests(unittest.TestCase):
    def module(self):
        return importlib.import_module("hy3dpaint.mlx_paint_vae")

    def test_expected_decoder_key_contract_includes_channel_shortcuts(self):
        module = self.module()
        self.assertEqual(len(module.EXPECTED_NAMES), 140)
        self.assertIn("decoder.up_blocks.2.resnets.0.conv_shortcut.weight", module.EXPECTED_NAMES)
        self.assertIn("decoder.up_blocks.3.resnets.0.conv_shortcut.bias", module.EXPECTED_NAMES)

    def test_runtime_module_import_does_not_load_torch(self):
        script = """
import sys
from hy3dpaint.mlx_paint_vae import EXPECTED_NAMES
assert len(EXPECTED_NAMES) == 140
assert 'torch' not in sys.modules
print('mlx_paint_vae_torch_free')
"""
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("mlx_paint_vae_torch_free", completed.stdout)

    def test_config_rejects_unsupported_architecture(self):
        module = self.module()
        config = dict(module._REQUIRED_CONFIG)
        config["mid_block_add_attention"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "mid attention"):
                module._config(path)

    def test_metadata_rejects_source_mismatch(self):
        module = self.module()
        metadata = module._metadata("a" * 64, "b" * 64, "float32", 140)
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            module._validate_metadata(metadata, source_sha256="c" * 64)

    def test_one_by_one_convolution_preserves_spatial_shape(self):
        module = self.module()
        value = mx.zeros((1, 8, 8, 4), dtype=mx.float32)
        weight = mx.zeros((4, 1, 1, 4), dtype=mx.float32)
        bias = mx.zeros((4,), dtype=mx.float32)
        self.assertEqual(module._conv1(value, weight, bias).shape, (1, 8, 8, 4))

    def test_fp16_group_norm_accumulates_without_overflow(self):
        module = self.module()
        values = mx.array([[[[500.0, -500.0] * 16]]], dtype=mx.float16)
        weight = mx.ones((32,), dtype=mx.float16)
        bias = mx.zeros((32,), dtype=mx.float16)
        out = module._group_norm(values, weight, bias, groups=1)
        mx.eval(out)
        self.assertEqual(out.dtype, mx.float16)
        self.assertTrue(bool(mx.all(mx.isfinite(out)).item()))


if __name__ == "__main__":
    unittest.main()
