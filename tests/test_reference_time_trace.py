"""Opt-in time probes preserve output and expose both sides of SiLU."""
import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from hy3dpaint.mlx_unet import ResnetBlock2D, TimestepEmbedding


class TimeTraceTests(unittest.TestCase):
    def test_rowwise_fp16_setup_rejected_before_pipeline_modification(self):
        from hy3dpaint.mlx_utils import setup_mlx_dispatch

        with patch.dict(os.environ, {
            "HUNYUAN_MLX_FP32": "0",
            "HUNYUAN_MLX_REFERENCE_FORWARD": "1",
            "HUNYUAN_MLX_REFERENCE_FP32": "0",
            "HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2": "1",
        }), self.assertRaisesRegex(ValueError, "requires fp32"):
            setup_mlx_dispatch(object())

    def test_rowwise_linear_2_preserves_distinct_timestep_rows_and_weights(self):
        mx.set_default_device(mx.cpu)
        embedding = TimestepEmbedding(4, 8)
        self.assertFalse(embedding.rowwise_linear_2)
        x = mx.arange(12, dtype=mx.float32).reshape(3, 4) / 8
        original_layer = embedding.linear_2
        input_shapes = []
        linear_call = type(original_layer).__call__

        def record(layer, value):
            if layer is original_layer:
                input_shapes.append(value.shape)
            return linear_call(layer, value)

        with patch.object(type(original_layer), "__call__", record):
            baseline = np.array(embedding(x))
            embedding.rowwise_linear_2 = True
            actual = np.array(embedding(x))
        self.assertEqual(input_shapes, [(3, 8), (8,), (8,), (8,)])
        expected = np.stack([np.array(embedding(x[i:i+1]))[0] for i in range(3)])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_allclose(actual, baseline, atol=1e-6)
        self.assertIs(embedding.linear_2, original_layer)

    def test_time_and_resnet_probes_preserve_output(self):
        mx.set_default_device(mx.cpu)
        embedding = TimestepEmbedding(4, 8)
        resnet = ResnetBlock2D(4, 4, 8, groups=1)
        time = mx.array([[0.2, -0.4, 1.0, 0.0]])
        spatial = mx.ones((1, 2, 2, 4))
        temb = embedding(time)
        expected = np.array(resnet(spatial, temb))
        captured = {}

        def trace(name, value):
            self.assertNotIn(name, captured)
            captured[name] = np.array(value)

        embedding._reference_debug_trace = trace
        resnet._reference_debug_trace = trace
        actual = np.array(resnet(spatial, embedding(time)))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(captured["time_embedding.linear_1.input"], np.array(time))
        np.testing.assert_array_equal(captured["time_embedding.linear_2"], np.array(temb))
        np.testing.assert_array_equal(captured["down_0_resnet_0.temb"], np.array(temb))
        for before, after in (("time_embedding.linear_1", "time_embedding.linear_2.input"),
                              ("down_0_resnet_0.temb", "down_0_resnet_0.time_emb_proj.input")):
            x = captured[before]
            np.testing.assert_allclose(captured[after], x / (1 + np.exp(-x)), rtol=2e-6, atol=1e-7)
        self.assertEqual(captured["down_0_resnet_0.time_emb_proj"].shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
