"""R5 contracts for Torch-free MLX Shape pipeline components."""

from pathlib import Path
import subprocess
import sys
import unittest

import mlx.core as mx
import numpy as np
from PIL import Image


class MLXShapePipelineTests(unittest.TestCase):
    def test_shape_mlx_modules_import_without_torch(self):
        script = """
import sys
from pathlib import Path

class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        for bad in ('torch', 'torchvision', 'diffusers', 'transformers'):
            if fullname == bad or fullname.startswith(bad + '.'):
                raise ImportError(f'blocked {fullname}')
        return None

sys.meta_path.insert(0, BlockTorch())
root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'hy3dshape'))

from hy3dshape.mlx_shape_vae import MLXShapeVAE
from hy3dshape.mlx_shape_pipeline import MLXShapePipeline, MLXFlowMatchEulerScheduler, recenter_image_v2
assert 'torch' not in sys.modules
print('r5_torch_free_import_ok')
"""
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("r5_torch_free_import_ok", completed.stdout)

    def test_staged_shape_evaluates_only_routed_experts(self):
        from importlib import import_module
        from unittest.mock import patch

        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root / "hy3dshape"), *sys.path]):
            shape = import_module("hy3dshape.mlx_shape_pipeline")

        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)
        metadata = {"depth": "3", "num_moe_layers": "2", "num_experts": "4",
                    "num_heads": "2", "hidden_size": "8", "context_dim": "8"}
        pipeline = shape.MLXShapePipeline.__new__(shape.MLXShapePipeline)
        pipeline.dtype = mx.float32
        pipeline._dit_bundle = Path("tiny.safetensors")
        inputs = mx.arange(48, dtype=mx.float32).reshape(2, 3, 8) / 48
        with patch.object(mx, "load", return_value=({}, metadata)), patch.object(
            shape.MLXHunYuanDiTPlain, "load_weights"
        ):
            pipeline.staged_loading = False
            baseline = pipeline._load_dit()
            pipeline.staged_loading = True
            staged = pipeline._load_dit()

        for original, candidate in zip(baseline.blocks[1:], staged.blocks[1:]):
            candidate.moe.update(original.moe.parameters())
            with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
                expected = original.moe(inputs)
                evaluate.assert_not_called()
                actual = candidate.moe(inputs)
                self.assertEqual(evaluate.call_count, 4)
                for call in evaluate.call_args_list:
                    self.assertEqual(call.args[0].shape, (12, 8))
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_staged_shape_releases_models_and_reloads_on_retry(self):
        import tempfile
        import weakref
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import patch

        from safetensors.numpy import save_file

        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root / "hy3dshape"), *sys.path]):
            shape = import_module("hy3dshape.mlx_shape_pipeline")

        refs = []
        loads = []
        batches = []
        clock = 0
        failure = None

        class Conditioner:
            def forward_pixel_values(self, pixels):
                return mx.ones((1, 2, 3))

        class DiT:
            def __call__(self, latents, timestep, cond):
                batches.append((latents.shape[0], cond.shape[0]))
                return mx.zeros_like(latents)

        class Decoder:
            def latents_to_mesh(self, latents, **kwargs):
                if failure is Decoder:
                    raise ValueError("decode failed")
                return SimpleNamespace(vertices=[0, 1, 2], faces=[0])

        def load(kind, seconds):
            nonlocal clock
            self.assertTrue(all(ref() is None for ref in refs))
            loads.append(kind)
            if kind is failure and kind is not Decoder:
                raise OSError("load failed")
            model = kind()
            refs.append(weakref.ref(model))
            clock += seconds
            return model

        image = Image.new("RGB", (2, 2))
        self.enterContext(patch.object(shape, "time", SimpleNamespace(perf_counter=lambda: clock)))
        self.enterContext(patch.object(shape, "preprocess_for_shape", return_value=mx.zeros((1, 2, 2, 3))))
        recenter = self.enterContext(patch.object(shape, "recenter_image_v2", return_value=image))
        self.enterContext(patch.object(mx, "set_default_device"))
        self.enterContext(patch.object(mx, "set_cache_limit"))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "vae.safetensors"
        save_file({"sample": np.zeros(1)}, path, metadata={"num_latents": "7", "embed_dim": "4"})
        pipe = shape.MLXShapePipeline(
            conditioner_bundle=path, dit_bundle=path, vae_bundle=path, staged_loading=True,
        )
        self.enterContext(patch.multiple(
            pipe, _load_conditioner=lambda: load(Conditioner, 2),
            _load_dit=lambda: load(DiT, 3), _load_vae=lambda: load(Decoder, 5),
        ))
        self.assertEqual(pipe.encode_image(image).shape, (1, 2, 3))
        self.assertIsNone(refs[-1]())
        recenter.assert_called_once()
        stages = [Conditioner, DiT, Decoder]
        for index, failure in enumerate(stages):
            loads.clear()
            with self.assertRaisesRegex((OSError, ValueError), "failed"):
                pipe.generate(image, num_inference_steps=2, skip_recenter=True)
            self.assertEqual(loads, stages[:index + 1])
            self.assertTrue(all(ref() is None for ref in refs))
        recenter.assert_called_once()
        failure = None
        evaluate = mx.eval

        def fail_eval(*values):
            if refs and isinstance(refs[-1](), DiT):
                raise RuntimeError("sampling failed")
            evaluate(*values)

        with patch.object(mx, "eval", fail_eval):
            try:
                pipe.generate(image, num_inference_steps=2)
            except RuntimeError as error:
                self.assertEqual(str(error), "sampling failed")
                self.assertIsNone(refs[-1]())
            else:
                self.fail("expected a sampling failure")

        for initial in (None, np.ones((1, 5, 4), dtype=np.float16)):
            loads.clear()
            batches.clear()
            result = pipe.generate(image, num_inference_steps=2, initial_latents=initial,
                                   guidance_scale=5.0 if initial is None else -1.0)
            self.assertEqual(loads, stages)
            self.assertTrue(all(ref() is None for ref in refs))
            self.assertEqual(batches, [(2, 2)] * 2 if initial is None else [(1, 1)] * 2)
            expected = (np.random.default_rng(42).standard_normal((1, 7, 4)).astype(np.float16)
                        if initial is None else initial)
            np.testing.assert_array_equal(result["latents"], expected)
            self.assertEqual(pipe.load_timings_s, {"conditioner": 2, "dit": 3, "vae": 5, "total": 10})
            self.assertEqual(set(result["timings_s"].values()), {0})

    def test_flow_match_scheduler_matches_torch_reference(self):
        root = Path(__file__).resolve().parents[1]
        if str(root / "hy3dshape") not in sys.path:
            sys.path.insert(0, str(root / "hy3dshape"))
        import torch
        from hy3dshape.schedulers import FlowMatchEulerDiscreteScheduler
        from hy3dshape.mlx_shape_pipeline import MLXFlowMatchEulerScheduler

        pt_sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        mlx_sched = MLXFlowMatchEulerScheduler(num_train_timesteps=1000, shift=1.0)
        sigmas = np.linspace(0, 1, 10)
        pt_sched.set_timesteps(10, sigmas=sigmas)
        mlx_sched.set_timesteps(10, sigmas=sigmas)

        np.testing.assert_allclose(mlx_sched.timesteps, pt_sched.timesteps.numpy(), atol=1e-5)
        rng = np.random.default_rng(123)
        sample_np = rng.standard_normal((1, 16, 8)).astype(np.float16)
        pred_np = rng.standard_normal((1, 16, 8)).astype(np.float16)

        pt_s = torch.from_numpy(sample_np.copy())
        mx_s = mx.array(sample_np.copy())
        for t_pt in pt_sched.timesteps:
            pt_s = pt_sched.step(torch.from_numpy(pred_np), t_pt, pt_s).prev_sample
            mx_s = mlx_sched.step(mx.array(pred_np), mx_s)
        mx.eval(mx_s)
        max_abs = float(np.abs(np.array(mx_s) - pt_s.numpy()).max())
        self.assertLess(max_abs, 1e-3, f"scheduler drift {max_abs}")

    def test_shape_residual_attention_block_matches_torch(self):
        root = Path(__file__).resolve().parents[1]
        if str(root / "hy3dshape") not in sys.path:
            sys.path.insert(0, str(root / "hy3dshape"))
        import torch
        from hy3dshape.models.autoencoders.attention_blocks import ResidualAttentionBlock
        from hy3dshape.mlx_shape_vae import MLXShapeResidualAttentionBlock

        torch.manual_seed(0)
        pt_blk = ResidualAttentionBlock(n_ctx=8, width=32, heads=4, qkv_bias=False, qk_norm=True).eval()
        mx_blk = MLXShapeResidualAttentionBlock(width=32, heads=4, qkv_bias=False, qk_norm=True)
        sd = pt_blk.state_dict()
        mapping = {
            "ln_1.weight": sd["ln_1.weight"],
            "ln_1.bias": sd["ln_1.bias"],
            "ln_2.weight": sd["ln_2.weight"],
            "ln_2.bias": sd["ln_2.bias"],
            "c_qkv.weight": sd["attn.c_qkv.weight"],
            "c_proj.weight": sd["attn.c_proj.weight"],
            "c_proj.bias": sd["attn.c_proj.bias"],
            "q_norm.weight": sd["attn.attention.q_norm.weight"],
            "q_norm.bias": sd["attn.attention.q_norm.bias"],
            "k_norm.weight": sd["attn.attention.k_norm.weight"],
            "k_norm.bias": sd["attn.attention.k_norm.bias"],
            "mlp_fc.weight": sd["mlp.c_fc.weight"],
            "mlp_fc.bias": sd["mlp.c_fc.bias"],
            "mlp_proj.weight": sd["mlp.c_proj.weight"],
            "mlp_proj.bias": sd["mlp.c_proj.bias"],
        }
        mx_blk.load_weights([(k, mx.array(v.numpy())) for k, v in mapping.items()], strict=True)
        x_np = np.random.default_rng(9).standard_normal((1, 8, 32)).astype(np.float32)
        with torch.no_grad():
            expected = pt_blk(torch.from_numpy(x_np)).numpy()
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            actual = np.array(mx_blk(mx.array(x_np)))
        finally:
            mx.set_default_device(prev_dev)
        max_abs = float(np.abs(actual - expected).max())
        self.assertLess(max_abs, 1e-5, f"ShapeResidualAttentionBlock mismatch {max_abs}")

    def test_recenter_image_matches_image_processor_v2(self):
        root = Path(__file__).resolve().parents[1]
        if str(root / "hy3dshape") not in sys.path:
            sys.path.insert(0, str(root / "hy3dshape"))
        from hy3dshape.preprocessors import ImageProcessorV2
        from hy3dshape.mlx_shape_pipeline import recenter_image_v2

        rgba = np.zeros((100, 120, 4), dtype=np.uint8)
        rgba[20:80, 30:90, :3] = [200, 50, 20]
        rgba[20:80, 30:90, 3] = 255
        pil_img = Image.fromarray(rgba, mode="RGBA")
        pt_arr, _ = ImageProcessorV2(size=128, border_ratio=0.15).load_image(pil_img, border_ratio=0.15, to_tensor=False)
        mx_pil = recenter_image_v2(pil_img, size=128, border_ratio=0.15)
        np.testing.assert_array_equal(np.asarray(mx_pil), pt_arr)

    def test_shape_preprocessor_matches_torchvision_bilinear(self):
        from torchvision import transforms
        import torch
        from hy3dpaint.mlx_dinov2 import preprocess_for_shape

        rng = np.random.default_rng(19)
        arr = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        tfm = transforms.Compose([
            transforms.Resize(518, transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.CenterCrop(518),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        expected = tfm(torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)).numpy()
        actual = preprocess_for_shape(pil_img, image_size=518)
        max_abs = float(np.abs(actual - expected).max())
        self.assertLess(max_abs, 5e-4, f"shape preprocess mismatch {max_abs}")


if __name__ == "__main__":
    unittest.main()
