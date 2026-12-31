"""R7 contracts for standalone Torch-free runtime audit and 4-view Metal preview rendering."""

from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh


class R7RuntimeAuditTests(unittest.TestCase):
    def test_run_mlx_end_to_end_imports_without_torch(self):
        script = """
import sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'tools' / 'quality_demo'))
import run_mlx_end_to_end as mod
assert 'cv2' not in sys.modules
assert 'torch' not in sys.modules
assert 'torchvision' not in sys.modules
assert 'diffusers' not in sys.modules
assert 'transformers' not in sys.modules
assert 'custom_rasterizer_kernel' not in sys.modules
print('r7_import_clean')
"""
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("r7_import_clean", completed.stdout)

    def test_default_policy_parity(self):
        root = Path(__file__).resolve().parents[1]
        pythonpath = os.pathsep.join(map(str, (root / "tools" / "quality_demo", root / "tests")))
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "-v",
             "test_r7_runtime_audit.R7RuntimeAuditTests._check_default_policy_parity"],
            cwd=root,
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def _check_default_policy_parity(self):
        import run_mlx_end_to_end as runner

        class ReachedPaint(Exception):
            pass

        def fake_model_paths(args):
            for name in ("shape_bundles_dir", "paint_model_dir", "paint_bundles_dir",
                         "paint_vae_bundle", "dino_dir", "paint_condition_bundle"):
                setattr(args, name, Path("example-models") / name)
            return args

        paint_signature = inspect.signature(runner.MLXPaintPipeline)
        defaults = (30, 5.0, 256, 42, 15, 3.0, 1024, 2048, 40000)
        cases = (
            ([], (0, 2, False), defaults),
            (["--execution-policy", "default"], (0, 2, False), defaults),
            (["--execution-policy", "quality"], (1, 1, True), defaults),
            (["--execution-policy", "low-memory"], (1, 1, True), defaults),
            (["--execution-policy", "ultra"], (1, 1, True), (30, 5.0, 384, 42, 15, 3.0, 1024, 4096, 40000)),
            (["--octree-resolution", "256", "--execution-policy", "ultra", "--texture-size", "2048"],
             (1, 1, True), defaults),
            (["--execution-policy", "ultra", "--texture-size", "1536"],
             (1, 1, True), (30, 5.0, 384, 42, 15, 3.0, 1024, 1536, 40000)),
            (["--execution-policy", "quality", "--shape-steps", "19", "--shape-guidance", "4.5",
              "--octree-resolution", "384", "--seed", "83", "--paint-steps", "12",
              "--paint-guidance", "2.5", "--render-size", "768", "--texture-size", "1536",
              "--remesh-faces", "25000"], (1, 1, True), (19, 4.5, 384, 83, 12, 2.5, 768, 1536, 25000)),
            (["--execution-policy", "shape-only"], None, defaults),
            (["--no-texture"], None, defaults),
        )
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            Image.new("RGBA", (2, 2)).save(image)
            common = ["cli", "--image", str(image), "--output-dir"]
            for index, (flags, expected, settings) in enumerate(cases):
                output = Path(directory) / str(index)
                argv = [*common, str(output), *flags]
                shape_only = expected is None
                with self.subTest(flags=flags), ExitStack() as stack:
                    stack.enter_context(patch.object(sys, "argv", argv))
                    runtime_check = stack.enter_context(patch.object(runner, "require_torch_free"))
                    stack.enter_context(patch.object(runner, "resolve_model_paths", side_effect=fake_model_paths))
                    stack.enter_context(patch.object(runner, "NativeImageOps"))
                    stack.enter_context(patch.object(runner, "meshVerticeInpaint", None if shape_only else object()))
                    stack.enter_context(patch.object(runner, "prepare_foreground", return_value=(
                        Image.new("RGBA", (2, 2)), {},
                    )))
                    shape = stack.enter_context(patch.object(runner, "MLXShapePipeline"))
                    shape.return_value.load_timings_s = {"total": 0.01}
                    shape.return_value.generate.return_value = {
                        "mesh": trimesh.creation.box(), "mlx_peak_memory_bytes": 1048576,
                        "vertices": 8, "faces": 12, "timings_s": {"total": 0.02},
                    }
                    remesh = stack.enter_context(patch.object(runner, "remesh_mesh"))
                    uv = stack.enter_context(patch.object(runner, "mesh_uv_wrap"))
                    render = stack.enter_context(patch.object(runner, "MLXMeshRender"))
                    views = stack.enter_context(patch.object(runner, "MLXViewProcessor"))
                    for method in (views.return_value.render_normal_multiview, views.return_value.render_position_multiview):
                        method.return_value = [Image.new("RGB", (4, 4)) for _ in range(6)]
                    clear = stack.enter_context(patch.object(runner.mx, "clear_cache"))
                    stack.enter_context(patch.object(runner.trimesh, "load"))
                    paint = stack.enter_context(patch.object(runner, "MLXPaintPipeline"))
                    paint.return_value.generate.side_effect = ReachedPaint
                    if shape_only:
                        audit = stack.enter_context(patch.object(runner, "audit_runtime_environment", return_value={
                            "forbidden_modules_loaded": [], "forbidden_packages_installed": [],
                            "cv2_loaded": False, "native_extension_audit": {}, "image_ops_backend": "macos-native",
                        }))
                        runner.main()
                        runtime_check.assert_called_once_with()
                        self.assertFalse(shape.call_args.kwargs["staged_loading"])
                        clear.assert_called_once_with()
                        audit.assert_called_once()
                        for stage in (remesh, uv, render, views, paint):
                            stage.assert_not_called()
                        self.assertEqual({p.name for p in output.iterdir()},
                                         {"foreground.png", "shape_mlx_torchfree.glb", "report.json"})
                        report = json.loads((output / "report.json").read_text())
                        self.assertEqual(report["stage"], "R7-torch-free-shape-only")
                        self.assertEqual(report["config"]["execution_policy"], "shape-only")
                        self.assertEqual(report["audit"], audit.return_value)
                        self.assertFalse({"paint", "uv_and_render", "bake_and_export"}.intersection(report))
                        self.assertFalse({"paint_steps", "paint_guidance", "render_size", "texture_size",
                                          "remesh_faces"}.intersection(report["config"]))
                        glb = (output / "shape_mlx_torchfree.glb").read_bytes()
                        self.assertEqual(glb[:4], b"glTF")
                        self.assertEqual(report["shape"]["glb_sha256"], hashlib.sha256(glb).hexdigest())
                        self.assertEqual(report["shape"]["mlx_peak_mib"], 1.0)
                        continue
                    with self.assertRaises(ReachedPaint):
                        runner.main()
                    runtime_check.assert_called_once_with()
                    self.assertEqual(shape.call_args.kwargs["dtype"], "float16")
                    self.assertEqual(shape.call_args.kwargs["cache_limit_mib"], 1024)
                    self.assertEqual(shape.call_args.kwargs["staged_loading"], "low-memory" in flags)
                    shape_args = shape.return_value.generate.call_args.kwargs
                    self.assertEqual(tuple(shape_args[k] for k in (
                        "num_inference_steps", "guidance_scale", "octree_resolution", "seed",
                    )), settings[:4])
                    paint_steps, paint_guidance, render_size, texture_size, faces = settings[4:]
                    self.assertEqual(remesh.call_args.kwargs["target_count"], faces)
                    self.assertEqual(render.call_args.kwargs["default_resolution"], render_size)
                    self.assertEqual(render.call_args.kwargs["texture_size"], texture_size)
                    bound = paint_signature.bind(**paint.call_args.kwargs)
                    bound.apply_defaults()
                    kwargs = bound.arguments
                    self.assertEqual(kwargs["cache_limit_mib"], 1024)
                    self.assertEqual(kwargs["reference_dtype"], "float32")
                    self.assertEqual(kwargs["vae_dtype"], "float16")
                    self.assertEqual(kwargs["dino_dtype"], "float16")
                    self.assertEqual(kwargs["inner_unet_bundle"].name, "paint-inner-unet-fp16.safetensors")
                    self.assertEqual(tuple(kwargs[key] for key in (
                        "vae_encode_chunk_size", "vae_decode_chunk_size", "lean_reference_unet",
                    )), expected)
                    self.assertTrue(kwargs["rowwise_reference_linear2"])
                    self.assertEqual(kwargs["staged_loading"], "low-memory" in flags)
                    self.assertFalse(kwargs.get("sequential_cfg", False))
                    call = paint.return_value.generate.call_args
                    ref, normals, positions = call.args
                    self.assertEqual((len(normals), len(positions)), (6, 6))
                    for view in [ref, *normals, *positions]:
                        self.assertEqual(view.size, (512, 512))
                    self.assertEqual(call.kwargs["camera_azims"], [0, 90, 180, 270, 0, 180])
                    self.assertEqual(call.kwargs["num_inference_steps"], paint_steps)
                    self.assertEqual(call.kwargs["guidance_scale"], paint_guidance)
                    self.assertEqual((call.kwargs["width"], call.kwargs["height"]), (512, 512))
                    self.assertEqual(call.kwargs["seed"], 0)
                    self.assertTrue(call.kwargs["deterministic_vae_encode"])

            for flags in (["--execution-policy", "unknown"], ["--execution-policy", "quality", "--no-texture"]):
                with self.subTest(flags=flags), patch.object(sys, "argv", [*common, str(Path(directory) / "invalid"), *flags]), \
                     patch.object(runner, "require_torch_free") as runtime_check:
                    with self.assertRaises(SystemExit) as error:
                        runner.main()
                    self.assertEqual(error.exception.code, 2)
                    runtime_check.assert_not_called()

    def test_staged_paint_releases_models_on_failure_and_reuse(self):
        import weakref
        from types import SimpleNamespace

        from hy3dpaint import mlx_paint_pipeline as paint

        mx = paint.mx
        pipeline = paint.MLXPaintPipeline.__new__(paint.MLXPaintPipeline)
        pipeline.staged_loading = True
        pipeline.dino = pipeline.reference_unet = pipeline.inner_unet = None
        pipeline._setup_timings_s = {"dino": 0.0, "reference_unet": 1.0, "inner_unet": 0.0, "total": 4.0}
        pipeline.vae_encode_chunk_size = pipeline.vae_decode_chunk_size = 1

        def decode(latents, **kwargs):
            self.assertIsNone(refs[-1]())
            return latents[..., :3]

        vae = SimpleNamespace(
            encode=lambda images, **kwargs: mx.zeros((len(images), 8, 8, 4)),
            decode=decode,
            scaling_factor=1,
        )
        pipeline.reference_dtype = mx.float32
        pipeline.learned_text_clip_ref = mx.zeros((77, 1024))
        pipeline.learned_text_clip_albedo = pipeline.learned_text_clip_mr = pipeline.learned_text_clip_ref
        pipeline.scheduler_config = {
            "beta_schedule": "scaled_linear", "prediction_type": "v_prediction", "timestep_spacing": "trailing",
            "rescale_betas_zero_snr": True, "num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012,
        }
        inner_steps = []
        loads = []
        refs = []
        clock = 0
        failure = None
        evaluate = mx.eval

        class Dino:
            def encode_paint_images(self, images):
                return mx.zeros((1, 1, 1))

        class Reference:
            def __call__(self, sample, *args, reference_cache, **kwargs):
                reference_cache["layer"] = sample
                return sample

        class Inner:
            def __call__(self, inputs, *args, condition_embed_dict, **kwargs):
                inner_steps.append(condition_embed_dict["layer"].dtype)
                return inputs[:, :4]

        def load(model, seconds):
            nonlocal clock
            self.assertTrue(all(ref() is None for ref in refs))
            refs.append(weakref.ref(model))
            loads.append(type(model))
            clock += seconds
            return model

        def check_eval(*arrays):
            if failure and refs and isinstance(refs[-1](), failure):
                raise RuntimeError("injected eval failure")
            evaluate(*arrays)

        self.enterContext(patch.multiple(
            pipeline, create=True, vae=vae, dino_projector=lambda values: values, _load_inner=lambda: load(Inner(), 5),
            _load_dino=lambda: load(Dino(), 2), _load_reference=lambda: load(Reference(), 3),
        ))
        image = Image.new("RGB", (64, 64))

        def generate():
            return pipeline.generate(image, [image], [image], camera_azims=[0], width=64, height=64,
                                     num_inference_steps=2)

        with patch.object(paint, "time", SimpleNamespace(perf_counter=lambda: clock)), \
             patch.object(mx, "eval", check_eval), \
             patch.object(paint, "calc_multires_voxel_idxs_mlx", return_value={}):
            stages = [Dino, Reference, Inner]
            for count, failure in enumerate(stages, start=1):
                loads.clear()
                try:
                    generate()
                except RuntimeError as error:
                    self.assertEqual(str(error), "injected eval failure")
                    self.assertEqual(loads, stages[:count])
                    # Check while the caller still owns the traceback.
                    self.assertIsNone(refs[-1]())
                else:
                    self.fail("stage evaluation should have failed")
            failure = None
            loads.clear()
            with (
                patch.object(pipeline, "_load_inner", side_effect=OSError("missing inner bundle")),
                self.assertRaisesRegex(OSError, "missing inner bundle"),
            ):
                generate()
            self.assertEqual(loads, [Dino, Reference])
            for _ in range(2):
                loads.clear()
                inner_steps.clear()
                timings = generate()["timings_s"]
                self.assertEqual(loads, stages)
                self.assertEqual(inner_steps, [mx.float16, mx.float16])
                self.assertEqual(timings["denoise_15steps"], 0)
                self.assertEqual(timings["total"], 0)
                self.assertEqual(pipeline.load_timings_s, {"dino": 2, "reference_unet": 4, "inner_unet": 5, "total": 14})

    def test_render_4view_contact_sheet_on_textured_box(self):
        root = Path(__file__).resolve().parents[1]
        for p in (
            str(root / "hy3dpaint" / "custom_rasterizer"),
            str(root / "hy3dpaint"),
            str(root / "tools" / "quality_demo"),
        ):
            if p not in sys.path:
                sys.path.insert(0, p)
        from custom_rasterizer.metal_rasterizer import metal_available
        if not metal_available():
            self.skipTest("Metal unavailable")
        from run_mlx_end_to_end import render_4view_contact_sheet

        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        uv = np.zeros((len(box.vertices), 2), dtype=np.float32)
        uv[:, 0] = (box.vertices[:, 0] + 0.5)
        uv[:, 1] = (box.vertices[:, 1] + 0.5)
        box.visual = trimesh.visual.TextureVisuals(uv=uv)
        tex = np.full((64, 64, 3), [0.9, 0.1, 0.1], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preview.png"
            render_4view_contact_sheet(box, tex, out, size=64)
            img = Image.open(out)
            self.assertEqual(img.size, (128, 128))
            arr = np.asarray(img)
            # Red box pixels must be present against neutral gray background
            self.assertGreater(int(arr[..., 0].max()), 200)


if __name__ == "__main__":
    unittest.main()
