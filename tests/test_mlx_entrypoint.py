"""Contracts for early, explicit standalone process dispatch."""

from __future__ import annotations

from pathlib import Path
import stat
import os
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "quality_demo"))

from mlx_entrypoint import (
    LEGACY_MLX_PYTHON,
    LEGACY_PROJECT_MLX_PYTHON,
    PROJECT_MLX_PYTHON,
    StandaloneLaunchError,
    default_project_mlx_python,
    launch_if_requested,
    parse_standalone_request,
)  # noqa: E402


class EntryPointTests(unittest.TestCase):
    def test_project_default_mlx_interpreter_is_the_root_venv(self):
        self.assertEqual(PROJECT_MLX_PYTHON, ROOT / ".venv" / "bin" / "python")
        self.assertEqual(LEGACY_PROJECT_MLX_PYTHON, ROOT / ".venv-mlx-runtime" / "bin" / "python")

    def test_default_uses_the_first_clean_project_mlx_environment(self):
        with patch("mlx_entrypoint._is_mlx_runtime", side_effect=[False, True]):
            self.assertEqual(default_project_mlx_python(), LEGACY_PROJECT_MLX_PYTHON)
        with patch("mlx_entrypoint._is_mlx_runtime", side_effect=[False, False]):
            self.assertEqual(default_project_mlx_python(), LEGACY_MLX_PYTHON)

    def make_python(self, root: Path) -> Path:
        python = root / "python"
        python.write_text("#!/bin/sh\nexit 0\n")
        python.chmod(python.stat().st_mode | stat.S_IXUSR)
        return python

    def test_legacy_request_does_not_dispatch(self):
        self.assertIsNone(parse_standalone_request(["--port", "8080"]))

    def test_standalone_uses_requested_interpreter_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            python = self.make_python(Path(temp))
            with patch("mlx_entrypoint.subprocess.run") as run:
                run.return_value.returncode = 23
                result = launch_if_requested(
                    ["--backend", "mlx-standalone", "--mlx-python", str(python), "--image", "input.png"],
                    ROOT / "tools" / "quality_demo" / "run_mlx_end_to_end.py",
                )
        self.assertEqual(result, 23)
        command = run.call_args.args[0]
        self.assertEqual(command[:2], [str(python), str(ROOT / "tools" / "quality_demo" / "run_mlx_end_to_end.py")])
        self.assertEqual(command[2:], ["--image", "input.png"])

    def test_venv_python_symlink_is_not_resolved_to_its_base_interpreter(self):
        with tempfile.TemporaryDirectory() as temp:
            environment = Path(temp) / "runtime"
            binary_dir = environment / "bin"
            binary_dir.mkdir(parents=True)
            interpreter = binary_dir / "python"
            os.symlink(sys.executable, interpreter)
            selected, forwarded = parse_standalone_request(
                ["--backend", "mlx-standalone", "--mlx-env", str(environment), "--image", "input.png"]
            )
            was_symlink = interpreter.is_symlink()
        self.assertTrue(was_symlink)
        self.assertEqual(selected, interpreter)
        self.assertEqual(forwarded, ["--image", "input.png"])

    def test_launcher_arguments_require_explicit_standalone_backend(self):
        with self.assertRaisesRegex(StandaloneLaunchError, "require --backend"):
            parse_standalone_request(["--mlx-env", "/tmp/runtime"])

    def test_legacy_sources_dispatch_before_torchvision_fix_or_torch_import(self):
        for relative in ("demo.py", "gradio_app.py"):
            source = (ROOT / relative).read_text()
            dispatch = source.index("launch_if_requested")
            torch_import = source.index("import torch") if "import torch" in source else len(source)
            self.assertLess(dispatch, torch_import, relative)
            self.assertLess(dispatch, source.index("from torchvision_fix import apply_fix"), relative)


if __name__ == "__main__":
    unittest.main()
