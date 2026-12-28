"""R7 contracts for standalone Torch-free runtime audit and 4-view Metal preview rendering."""

from contextlib import ExitStack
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

        cases = (([], (0, 2, False)), (["--execution-policy", "default"], (0, 2, False)),
                 (["--execution-policy", "quality"], (1, 1, True)))
        with tempfile.TemporaryDirectory() as directory:
            for index, (flags, expected) in enumerate(cases):
                argv = ["cli", "--image", "input.png", "--output-dir", str(Path(directory) / str(index)), *flags]
                with self.subTest(flags=flags), ExitStack() as stack:
                    stack.enter_context(patch.object(sys, "argv", argv))
                    runtime_check = stack.enter_context(patch.object(runner, "require_torch_free"))
                    stack.enter_context(patch.object(runner, "resolve_model_paths", side_effect=fake_model_paths))
                    stack.enter_context(patch.object(runner, "NativeImageOps"))
                    stack.enter_context(patch.object(runner, "meshVerticeInpaint", object()))
                    stack.enter_context(patch.object(runner, "prepare_foreground", return_value=(
                        Image.new("RGBA", (2, 2)), {},
                    )))
                    shape = stack.enter_context(patch.object(runner, "MLXShapePipeline"))
                    shape.return_value.generate.return_value = {"mesh": trimesh.creation.box(), "mlx_peak_memory_bytes": 0}
                    for name in ("remesh_mesh", "mesh_uv_wrap", "MLXMeshRender", "MLXViewProcessor"):
                        stack.enter_context(patch.object(runner, name))
                    stack.enter_context(patch.object(runner.mx, "clear_cache"))
                    stack.enter_context(patch.object(runner.trimesh, "load"))
                    paint = stack.enter_context(patch.object(runner, "MLXPaintPipeline", side_effect=ReachedPaint))
                    with self.assertRaises(ReachedPaint):
                        runner.main()
                    runtime_check.assert_called_once_with()
                    kwargs = paint.call_args.kwargs
                    self.assertEqual(tuple(kwargs[key] for key in (
                        "vae_encode_chunk_size", "vae_decode_chunk_size", "lean_reference_unet",
                    )), expected)
                    self.assertTrue(kwargs["rowwise_reference_linear2"])
                    self.assertFalse(kwargs.get("sequential_cfg", False))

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
