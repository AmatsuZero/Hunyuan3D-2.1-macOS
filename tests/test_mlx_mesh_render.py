"""R6 contracts for Torch-free native Metal rasterization and MLXMeshRender."""

import subprocess
import sys
import unittest

import numpy as np


class MLXMeshRenderTests(unittest.TestCase):
    def test_mlx_mesh_render_imports_without_torch_or_libtorch_extension(self):
        script = """
import sys
from pathlib import Path

class BlockTorch:
    def find_spec(self, fullname, path, target=None):
        for bad in ('torch', 'custom_rasterizer_kernel'):
            if fullname == bad or fullname.startswith(bad + '.'):
                raise ImportError(f'blocked {fullname}')
        return None

sys.meta_path.insert(0, BlockTorch())
root = Path.cwd()
sys.path.insert(0, str(root / 'hy3dpaint' / 'custom_rasterizer'))
sys.path.insert(0, str(root / 'hy3dpaint'))

from custom_rasterizer.metal_rasterizer import metal_available, rasterize_image_metal_numpy
from DifferentiableRenderer.mlx_mesh_render import MLXMeshRender, MLXViewProcessor
assert 'torch' not in sys.modules
assert 'custom_rasterizer_kernel' not in sys.modules
print('r6_torch_free_import_ok', metal_available())
"""
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("r6_torch_free_import_ok", completed.stdout)

    def test_known_occluding_triangles_metal_depth_and_barycentrics(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for p in (str(root / "hy3dpaint" / "custom_rasterizer"), str(root / "hy3dpaint")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from custom_rasterizer.metal_rasterizer import (
            interpolate_numpy,
            metal_available,
            rasterize_image_metal_numpy,
        )
        if not metal_available():
            self.skipTest("Metal unavailable")

        # Two overlapping triangles covering center pixel (32, 32):
        # Face 1 (near, z=0.2) and Face 2 (far, z=0.8) in NDC clip space.
        verts = np.array([
            [-0.5, -0.5, 0.2, 1.0],
            [ 0.5, -0.5, 0.2, 1.0],
            [ 0.0,  0.5, 0.2, 1.0],
            [-0.8, -0.8, 0.8, 1.0],
            [ 0.8, -0.8, 0.8, 1.0],
            [ 0.0,  0.8, 0.8, 1.0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        fi, bc = rasterize_image_metal_numpy(verts, faces, 64, 64)

        self.assertEqual(fi.shape, (64, 64))
        self.assertEqual(bc.shape, (64, 64, 3))
        # Center pixel must belong to nearer Face 1 (1-based index == 1)
        self.assertEqual(int(fi[32, 32]), 1)
        # Barycentric weights sum to 1 on covered pixels
        self.assertAlmostEqual(float(bc[32, 32].sum()), 1.0, places=4)
        # Corner pixel outside both triangles is background (0)
        self.assertEqual(int(fi[0, 0]), 0)
        # Outer region covered only by Face 2 has face id 2
        self.assertTrue(bool(np.any(fi == 2)))

        # Verify attribute interpolation reproduces exact depth z=0.2 on Face 1
        z_attr = verts[:, 2:3]
        interp_z = interpolate_numpy(z_attr, fi, bc, faces)[0, ..., 0]
        self.assertAlmostEqual(float(interp_z[32, 32]), 0.2, places=4)


if __name__ == "__main__":
    unittest.main()
