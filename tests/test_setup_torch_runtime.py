"""Torch runtime setup command contracts without creating an environment."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import setup_torch_runtime as setup  # noqa: E402


class SetupTorchRuntimeTests(unittest.TestCase):
    def test_setup_targets_the_isolated_torch_environment_and_builds_extensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            environment = Path(temporary) / ".venv-torch-runtime"
            interpreter = environment / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            commands = []

            def record(command, *, env=None):
                commands.append((command, env))
                return ""

            with patch.object(setup.sys, "argv", ["setup_torch_runtime", "--env", str(environment), "--with-ui"]), \
                 patch.object(setup.sys, "platform", "darwin"), \
                 patch.object(setup.platform, "machine", return_value="arm64"), \
                 patch.object(setup, "run", side_effect=record), \
                 patch("setup_mlx_runtime.build_mesh_inpaint_processor", return_value=Path("mesh.so")):
                setup.main()

        sync, sync_env = next((command, env) for command, env in commands if command[:2] == ["uv", "sync"])
        self.assertIn("--no-default-groups", sync)
        self.assertIn("torch", sync)
        self.assertIn("ui", sync)
        self.assertNotIn("mlx-runtime", sync)
        self.assertNotIn("--inexact", sync)
        self.assertEqual(sync_env["UV_PROJECT_ENVIRONMENT"], str(environment.resolve()))
        rasterizer, _ = commands[1]
        self.assertEqual(rasterizer[:5], ["uv", "pip", "install", "--python", str(interpreter.resolve())])
        self.assertIn("--editable", rasterizer)
        self.assertEqual(commands[2][0], [str(interpreter.resolve()), "-c", "import torch; import custom_rasterizer_kernel"])


if __name__ == "__main__":
    unittest.main()
