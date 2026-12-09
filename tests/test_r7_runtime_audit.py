"""R7 contracts for standalone Torch-free runtime audit and 4-view Metal preview rendering."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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
