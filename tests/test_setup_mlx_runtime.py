"""Pure setup-tool behavior checks; no environment creation or compilation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import setup_mlx_runtime as setup  # noqa: E402


class SetupMLXRuntimeTests(unittest.TestCase):
    def test_default_environment_is_the_project_venv(self):
        self.assertEqual(setup.DEFAULT_ENV, ROOT / ".venv")

    def test_missing_models_fail_without_download_or_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, "does not download or convert"):
                setup.check_models(Path(temp))

    def test_runtime_audit_rejects_torch_contamination(self):
        with patch.object(setup, "inspect_python", return_value={
            "system": "Darwin", "machine": "arm64", "version": [3, 11, 16], "forbidden": ["torch"],
        }), patch.object(Path, "is_file", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Torch-contaminated"):
                setup.validate_runtime_python(Path("/tmp/python"))

    def test_sync_uses_the_explicit_torch_free_group_and_prunes_old_groups(self):
        commands = []
        validations = []
        def record(command, **kwargs):
            commands.append((command, kwargs))
            return type("Result", (), {"stdout": ""})()

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(setup, "run", side_effect=record), \
             patch.object(setup, "validate_runtime_python", side_effect=lambda python, **kwargs: validations.append(kwargs)):
            environment = Path(temp)
            setup.sync_environment(environment, "3.11.16", include_ui=True)

        sync, kwargs = next((command, kwargs) for command, kwargs in commands if command[:2] == ["uv", "sync"])
        self.assertIn("--no-default-groups", sync)
        self.assertIn("mlx-runtime", sync)
        self.assertIn("ui", sync)
        self.assertNotIn("--inexact", sync)
        self.assertNotIn("foreground-onnx", sync)
        self.assertIn("--locked", sync)
        self.assertEqual(kwargs["env"]["UV_PROJECT_ENVIRONMENT"], str(environment))
        self.assertEqual(validations, [{"reject_torch": False}, {}])


if __name__ == "__main__":
    unittest.main()
