"""CPU-only contracts for the editable console launchers."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hunyuan3d_launcher import launcher  # noqa: E402
from hunyuan3d_launcher.hybrid_runtime import configure_paint_config  # noqa: E402
import demo  # noqa: E402


class LauncherTests(unittest.TestCase):
    def test_missing_checkout_hint_preserves_macos_mlx_environment(self):
        with patch.object(launcher.sys, "platform", "darwin"), \
             patch.object(launcher.platform, "machine", return_value="arm64"), \
             patch.object(launcher.Path, "exists", return_value=False):
            with self.assertRaises(launcher.LauncherError) as error:
                launcher.project_root()

        message = str(error.exception)
        self.assertIn("editable mode from the checkout", message)
        self.assertIn("tools/setup_mlx_runtime.py", message)
        self.assertIn("UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli", message)
        self.assertIn("UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync app", message)
        self.assertNotIn("uv run cli`", message)
        self.assertNotIn("uv run app`", message)

    def test_other_platform_checkout_hint_keeps_torch_default_commands(self):
        with patch.object(launcher.sys, "platform", "win32"), \
             patch.object(launcher.platform, "machine", return_value="AMD64"), \
             patch.object(launcher.Path, "exists", return_value=False):
            with self.assertRaises(launcher.LauncherError) as error:
                launcher.project_root()

        message = str(error.exception)
        self.assertIn("uv run cli", message)
        self.assertIn("uv run app", message)
        self.assertNotIn("tools/setup_mlx_runtime.py", message)

    def test_help_is_lightweight_and_does_not_import_torch_or_gradio(self):
        code = """
import sys
from hunyuan3d_launcher.launcher import cli_main
try:
    cli_main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not any(name == 'torch' or name.startswith('torch.') or name == 'gradio' or name.startswith('gradio.') for name in sys.modules)
"""
        process = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True, check=False
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("usage: cli", process.stdout)
        self.assertIn("--backend", process.stdout)

    def test_direct_cli_help_is_lightweight(self):
        process = subprocess.run(
            [sys.executable, "demo.py", "--help"], cwd=ROOT, text=True, capture_output=True, check=False
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("usage:", process.stdout)

    def test_macos_cli_defaults_to_standalone_mlx(self):
        with tempfile.TemporaryDirectory() as temporary:
            caller = Path(temporary)
            (caller / "input.png").write_bytes(b"fixture")
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="arm64"):
                    with patch.object(launcher, "_launch_standalone", return_value=0) as run:
                        result = launcher.cli_main(["--image", "input.png", "--output-dir", "outputs"])
            finally:
                os.chdir(previous)
        self.assertEqual(result, 0)
        root, arguments, script = run.call_args.args
        self.assertEqual(root, ROOT)
        self.assertEqual(script, "tools/quality_demo/run_mlx_end_to_end.py")
        self.assertEqual(arguments, ["--backend", "mlx-standalone", "--image", "input.png", "--output-dir", "outputs"])

    def test_macos_cli_forwards_the_optional_mlx_quality_policy(self):
        with patch.object(launcher, "_is_macos_apple_silicon", return_value=True), \
             patch.object(launcher, "_launch_standalone", return_value=0) as run:
            result = launcher.cli_main(["--execution-policy", "quality"])

        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1][2:4], ["--execution-policy", "quality"])

    def test_macos_cli_forwards_shape_only_options(self):
        for flags in (["--execution-policy", "shape-only"], ["--no-texture"]):
            with self.subTest(flags=flags), patch.object(launcher, "_is_macos_apple_silicon", return_value=True), \
                 patch.object(launcher, "_launch_standalone", return_value=0) as run:
                self.assertEqual(launcher.cli_main(flags), 0)
                self.assertEqual(run.call_args.args[1][:2 + len(flags)], ["--backend", "mlx-standalone", *flags])

    def test_macos_default_cli_keeps_the_demo_image_and_output_defaults(self):
        with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="arm64"):
            with patch.object(launcher, "_launch_standalone", return_value=0) as run:
                result = launcher.cli_main([])
        self.assertEqual(result, 0)
        self.assertEqual(
            run.call_args.args[1],
            ["--backend", "mlx-standalone", "--image", "assets/demo.png", "--output-dir", "."],
        )

    def test_macos_torch_cli_uses_the_separate_torch_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            caller = Path(temporary)
            (caller / "input.png").write_bytes(b"fixture")
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="arm64"):
                    with patch.object(launcher, "_run_torch_runtime", return_value=0) as run:
                        result = launcher.cli_main(["--backend", "torch", "--image", "input.png"])
            finally:
                os.chdir(previous)
        self.assertEqual(result, 0)
        root, script, arguments = run.call_args.args
        self.assertEqual(root, ROOT)
        self.assertEqual(script, "demo.py")
        self.assertEqual(arguments[:2], ["--image", str((caller / "input.png").resolve())])
        self.assertEqual(arguments[-2:], ["--device", "mps"])

    def test_explicit_torch_selection_installs_runtime_when_missing(self):
        interpreter = ROOT / ".venv-torch-runtime" / "bin" / "python"
        with patch.object(launcher.Path, "is_file", side_effect=[False, True]), \
             patch.object(launcher.subprocess, "run") as run:
            run.return_value.returncode = 0
            result = launcher._run_torch_runtime(ROOT, "gradio_app.py", ["--port", "8080"])
        self.assertEqual(result, 0)
        setup_command = run.call_args_list[0].args[0]
        self.assertEqual(setup_command[:5], ["uv", "run", "--no-project", "--python", "3.11.16"])
        self.assertIn(str(ROOT / "tools" / "setup_torch_runtime.py"), setup_command)
        self.assertIn("--with-ui", setup_command)
        self.assertEqual(run.call_args_list[1].args[0], [str(interpreter), "-c", "import torch; import custom_rasterizer_kernel; import gradio"])
        self.assertEqual(run.call_args_list[2].args[0], [str(interpreter), str(ROOT / "gradio_app.py"), "--port", "8080"])

    def test_explicit_torch_app_adds_ui_to_an_existing_runtime(self):
        interpreter = ROOT / ".venv-torch-runtime" / "bin" / "python"
        with patch.object(launcher.Path, "is_file", return_value=True), \
             patch.object(launcher.subprocess, "run") as run:
            run.side_effect = [
                type("Result", (), {"returncode": 1})(),
                type("Result", (), {"returncode": 0})(),
                type("Result", (), {"returncode": 0})(),
                type("Result", (), {"returncode": 0})(),
            ]
            result = launcher._run_torch_runtime(ROOT, "gradio_app.py", ["--port", "8080"])
        self.assertEqual(result, 0)
        self.assertIn("--with-ui", run.call_args_list[1].args[0])
        self.assertEqual(run.call_args_list[3].args[0], [str(interpreter), str(ROOT / "gradio_app.py"), "--port", "8080"])

    def test_windows_default_remains_torch_hybrid(self):
        with patch.object(launcher.sys, "platform", "win32"), patch.object(launcher.platform, "machine", return_value="AMD64"):
            with patch.object(launcher, "_run_legacy", return_value=0) as run:
                result = launcher.cli_main([])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "demo.py")

    def test_intel_macos_default_remains_torch_pipeline(self):
        with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="x86_64"):
            with patch.object(launcher, "_run_legacy", return_value=0) as run:
                with patch.object(launcher, "_launch_standalone") as mlx_run:
                    result = launcher.cli_main([])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "demo.py")
        mlx_run.assert_not_called()

    def test_linux_default_remains_torch_pipeline(self):
        with patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.platform, "machine", return_value="x86_64"):
            with patch.object(launcher, "_run_legacy", return_value=0) as run:
                with patch.object(launcher, "_launch_standalone") as mlx_run:
                    result = launcher.cli_main([])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "demo.py")
        mlx_run.assert_not_called()

    def test_windows_explicit_torch_uses_torch_hybrid(self):
        with patch.object(launcher.sys, "platform", "win32"), patch.object(launcher.platform, "machine", return_value="AMD64"):
            with patch.object(launcher, "_run_legacy", return_value=0) as run:
                result = launcher.cli_main(["--backend", "torch"])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "demo.py")

    def test_windows_rejects_explicit_mlx_backend(self):
        with patch.object(launcher.sys, "platform", "win32"), patch.object(launcher.platform, "machine", return_value="AMD64"):
            with patch.object(launcher, "_launch_standalone") as run:
                with self.assertRaises(SystemExit) as error:
                    launcher.cli_main(["--backend", "mlx-standalone"])
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_macos_app_defaults_to_standalone_mlx(self):
        with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="arm64"):
            with patch.object(launcher, "_launch_standalone", return_value=0) as run:
                result = launcher.app_main(["--port", "9090"])
        self.assertEqual(result, 0)
        root, arguments, script = run.call_args.args
        self.assertEqual(root, ROOT)
        self.assertEqual(script, "tools/quality_demo/mlx_gradio_app.py")
        self.assertEqual(arguments, ["--backend", "mlx-standalone", "--port", "9090"])

    def test_windows_app_defaults_to_torch_pipeline(self):
        with patch.object(launcher.sys, "platform", "win32"), patch.object(launcher.platform, "machine", return_value="AMD64"):
            with patch.object(launcher.importlib.util, "find_spec", return_value=object()):
                with patch.object(launcher, "_run_legacy", return_value=0) as run:
                    with patch.object(launcher, "_launch_standalone") as mlx_run:
                        result = launcher.app_main([])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "gradio_app.py")
        mlx_run.assert_not_called()

    def test_linux_app_defaults_to_torch_pipeline(self):
        with patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.platform, "machine", return_value="x86_64"):
            with patch.object(launcher.importlib.util, "find_spec", return_value=object()):
                with patch.object(launcher, "_run_legacy", return_value=0) as run:
                    with patch.object(launcher, "_launch_standalone") as mlx_run:
                        result = launcher.app_main([])
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], "gradio_app.py")
        mlx_run.assert_not_called()

    def test_macos_torch_app_preserves_legacy_flag_spelling(self):
        with tempfile.TemporaryDirectory() as temporary:
            caller = Path(temporary)
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with patch.object(launcher.sys, "platform", "darwin"), patch.object(launcher.platform, "machine", return_value="arm64"):
                    with patch.object(launcher, "_run_torch_runtime", return_value=0) as run:
                        result = launcher.app_main(["--backend", "torch", "--cache-path", "cache", "--disable_tex"])
            finally:
                os.chdir(previous)
        self.assertEqual(result, 0)
        arguments = run.call_args.args[2]
        self.assertEqual(arguments[:3], ["--cache-path", str((caller / "cache").resolve()), "--disable_tex"])
        self.assertIn("--device", arguments)
        self.assertIn("mps", arguments)
        self.assertEqual(arguments[-2:], ["--host", "127.0.0.1"])

    def test_existing_bare_model_directory_keeps_caller_relative_meaning(self):
        with tempfile.TemporaryDirectory() as temporary:
            caller = Path(temporary)
            (caller / "models").mkdir()
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.platform, "machine", return_value="x86_64"):
                    with patch("hunyuan3d_launcher.launcher.importlib.util.find_spec", return_value=object()):
                        with patch.object(launcher, "_run_legacy", return_value=0) as run:
                            result = launcher.app_main(["--model_path", "models"])
            finally:
                os.chdir(previous)
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[2][:2], ["--model_path", str((caller / "models").resolve())])

    def test_non_apple_launcher_preserves_explicit_cuda_device(self):
        with patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.platform, "machine", return_value="x86_64"):
            with patch("hunyuan3d_launcher.launcher.importlib.util.find_spec", return_value=object()):
                with patch.object(launcher, "_run_legacy", return_value=0) as run:
                    result = launcher.app_main(["--device", "cuda:0"])
        self.assertEqual(result, 0)
        arguments = run.call_args.args[2]
        self.assertEqual(arguments[:2], ["--device", "cuda:0"])
        self.assertNotIn("mps", arguments)

    def test_prepare_input_image_removes_rgb_background_and_keeps_alpha(self):
        rgb = unittest.mock.Mock(mode="RGB")
        transparent = object()
        remover = unittest.mock.Mock(return_value=unittest.mock.Mock(return_value=transparent))
        self.assertIs(demo.prepare_input_image(rgb, remover), transparent)
        remover.assert_called_once_with()

        rgba = unittest.mock.Mock(mode="RGBA")
        preserved = object()
        rgba.convert.return_value = preserved
        self.assertIs(demo.prepare_input_image(rgba, remover), preserved)
        rgba.convert.assert_called_once_with("RGBA")
        self.assertEqual(remover.call_count, 1)

    def test_shared_paint_config_prefers_root_checkpoint_then_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(b"checkpoint")
            config = unittest.mock.Mock(realesrgan_ckpt_path=str(root / "ckpt" / "missing.pth"))
            self.assertIs(configure_paint_config(config, root), config)
        self.assertEqual(config.custom_pipeline, str(root / "hy3dpaint" / "hunyuanpaintpbr"))
        self.assertEqual(config.realesrgan_ckpt_path, str(legacy))

    def test_explicit_standalone_forwards_without_changing_caller_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            caller = Path(temporary)
            (caller / "image.png").write_bytes(b"fixture")
            previous = Path.cwd()
            os.chdir(caller)
            try:
                with patch.object(launcher, "_launch_standalone", return_value=0) as run:
                    result = launcher.cli_main(
                        ["--backend", "mlx-standalone", "--image", "image.png", "--mlx-env", "runtime"]
                    )
            finally:
                os.chdir(previous)
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[1], ["--backend", "mlx-standalone", "--image", "image.png", "--mlx-env", "runtime"])


    def test_app_reports_how_to_install_missing_ui(self):
        with patch.object(launcher.sys, "platform", "linux"), patch.object(launcher.platform, "machine", return_value="x86_64"):
            with patch("hunyuan3d_launcher.launcher.importlib.util.find_spec", return_value=None):
                with self.assertRaises(SystemExit) as exit_status:
                    launcher.app_main([])
        self.assertEqual(exit_status.exception.code, 2)

    def test_package_metadata_declares_only_lightweight_launch_package(self):
        source = (ROOT / "pyproject.toml").read_text()
        self.assertIn('build-backend = "setuptools.build_meta"', source)
        self.assertIn('cli = "hunyuan3d_launcher.launcher:cli_main"', source)
        self.assertIn('app = "hunyuan3d_launcher.launcher:app_main"', source)
        self.assertIn('packages = ["hunyuan3d_launcher"]', source)


if __name__ == "__main__":
    unittest.main()
