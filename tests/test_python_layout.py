"""Contracts for the lightweight API package and relocated quality tools."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
QUALITY = ROOT / "tools" / "quality_demo"


class PythonLayoutTests(unittest.TestCase):
    def test_api_package_is_lightweight(self):
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import hy3d_api; "
                "assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules); "
                "print(hy3d_api.__name__)",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), "hy3d_api")

    def test_manual_client_is_available_as_an_example(self):
        self.assertTrue((ROOT / "examples" / "api_client.py").is_file())

    def test_quality_entrypoints_work_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            for script in ("run_shape_quality.py", "run_paint.py"):
                process = subprocess.run(
                    [sys.executable, str(QUALITY / script), "--help"],
                    cwd=temporary,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertIn("usage:", process.stdout)


if __name__ == "__main__":
    unittest.main()
