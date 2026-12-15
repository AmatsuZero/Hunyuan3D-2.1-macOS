"""Small, import-safe launchers for the hybrid and standalone entrypoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import importlib.util
import os
import platform
import subprocess
import sys
from typing import Sequence


class LauncherError(RuntimeError):
    """Raised when a console entrypoint cannot locate its source checkout."""


def project_root() -> Path:
    """Return the checkout that supplies the legacy runnable scripts.

    The wheel intentionally contains only this package.  The model source and
    native extensions remain in the checkout, so an installed wheel without it
    must fail before starting a partial runtime.
    """
    root = Path(__file__).resolve().parents[1]
    required = (root / "demo.py", root / "gradio_app.py", root / "hy3dshape", root / "hy3dpaint")
    if not all(path.exists() for path in required):
        message = (
            "Hunyuan3D launchers require a source checkout containing demo.py, "
            "gradio_app.py, hy3dshape, and hy3dpaint. Install this project in "
            "editable mode from the checkout."
        )
        if _is_macos_apple_silicon():
            message += (
                " On Apple Silicon macOS, initialize the default MLX runtime with "
                "`uv run --no-project --python 3.11.16 tools/setup_mlx_runtime.py` "
                "(add `--with-ui` to use app), then launch with "
                "`UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli` or "
                "`UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync app`. "
                "Pass `--backend torch` only to explicitly select Torch/MPS."
            )
        else:
            message += " Then run `uv run cli` or `uv run app`."
        raise LauncherError(message)
    return root


def _absolute_from_original_cwd(value: str, original_cwd: Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else original_cwd / path)


def _looks_like_local_path(value: str) -> bool:
    return value.startswith((".", "~", "/"))


def _normalise_path_options(argv: Sequence[str], original_cwd: Path) -> list[str]:
    """Preserve caller-relative paths before running a hybrid script from root."""
    always_paths = {"--image", "--output-dir", "--cache-path"}
    model_paths = {"--model_path", "--texgen_model_path"}
    result: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        option, separator, value = argument.partition("=")
        if option in always_paths | model_paths:
            if not separator:
                if index + 1 >= len(argv):
                    raise LauncherError(f"{option} requires a value")
                value = argv[index + 1]
            should_normalise = (
                option in always_paths
                or _looks_like_local_path(value)
                or (option in model_paths and (original_cwd / Path(value).expanduser()).exists())
            )
            normalised = _absolute_from_original_cwd(value, original_cwd) if should_normalise else value
            result.append(f"{option}={normalised}" if separator else option)
            if not separator:
                result.append(normalised)
                index += 2
            else:
                index += 1
            continue
        result.append(argument)
        index += 1
    return result

def _validate_input_path(argv: Sequence[str]) -> None:
    for index, argument in enumerate(argv):
        if argument == "--image" and index + 1 < len(argv):
            image = Path(argv[index + 1])
        elif argument.startswith("--image="):
            image = Path(argument.split("=", 1)[1])
        else:
            continue
        if not image.is_file():
            raise LauncherError(f"input image was not found: {image}")
        return


def _run_legacy(root: Path, script: str, arguments: Sequence[str]) -> int:
    completed = subprocess.run([sys.executable, str(root / script), *arguments], cwd=root, check=False)
    return completed.returncode


def _torch_runtime_ready(interpreter: Path, *, app: bool) -> bool:
    imports = "import torch; import custom_rasterizer_kernel"
    if app:
        imports += "; import gradio"
    completed = subprocess.run(
        [str(interpreter), "-c", imports],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode == 0


def _run_torch_runtime(root: Path, script: str, arguments: Sequence[str]) -> int:
    interpreter = root / ".venv-torch-runtime" / "bin" / "python"
    if not interpreter.is_file() or not _torch_runtime_ready(interpreter, app=script == "gradio_app.py"):
        setup = [
            "uv", "run", "--no-project", "--python", "3.11.16",
            str(root / "tools" / "setup_torch_runtime.py"),
        ]
        if script == "gradio_app.py":
            setup.append("--with-ui")
        completed = subprocess.run(setup, cwd=root, check=False)
        if completed.returncode:
            return completed.returncode
        if not interpreter.is_file():
            raise LauncherError(f"Torch runtime setup completed without creating {interpreter}")
        if not _torch_runtime_ready(interpreter, app=script == "gradio_app.py"):
            raise LauncherError(f"Torch runtime setup did not install the dependencies required by {script}")
    completed = subprocess.run([str(interpreter), str(root / script), *arguments], cwd=root, check=False)
    return completed.returncode


def _launch_standalone(root: Path, arguments: Sequence[str], target: str) -> int:
    # Keep the caller's cwd: the standalone target resolves its checkout from
    # __file__, while its relative model and input overrides belong to the user.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.quality_demo.mlx_entrypoint import launch_if_requested

    result = launch_if_requested(arguments, root / target)
    if result is None:
        raise LauncherError("standalone dispatch requires --backend mlx-standalone")
    return result


def _take_backend(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    backend: str | None = None
    forwarded: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--backend":
            if index + 1 >= len(argv):
                raise LauncherError("--backend requires a value")
            if backend is not None:
                raise LauncherError("--backend may only be specified once")
            backend = argv[index + 1]
            index += 2
        elif argument.startswith("--backend="):
            if backend is not None:
                raise LauncherError("--backend may only be specified once")
            backend = argument.split("=", 1)[1]
            index += 1
        else:
            forwarded.append(argument)
            index += 1
    return backend, forwarded


def _is_macos_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() == "arm64"


def hybrid_default_device() -> str:
    """Use MPS only for the packaged native Apple Silicon shortcut."""
    return "mps" if sys.platform == "darwin" and platform.machine().lower() == "arm64" else "cuda"


def build_cli_parser(*, default_device: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli",
        description="Run the Hunyuan3D CLI from the installed checkout.",
        epilog=("Apple Silicon macOS defaults to standalone MLX. Other supported "
                "platforms default to the Torch pipeline. Use `--backend torch` "
                "on macOS to select its separate Torch/MPS runtime."),
    )
    parser.add_argument("--image", default="assets/demo.png", help="Input image path (relative to the calling directory).")
    parser.add_argument("--output-dir", default=".", help="Directory for demo.glb and demo_textured.glb.")
    parser.add_argument("--device", default=default_device, help="Shape pipeline device; Paint selects its backend independently.")
    parser.add_argument("--backend", choices=("mlx-standalone", "torch"),
                        help="Select a runtime. MLX is supported on Apple Silicon macOS.")
    parser.add_argument("--no-texture", action="store_true", help="Export only the untextured shape mesh.")
    return parser


def build_app_parser(*, default_device: str, default_host: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Run the Hunyuan3D Gradio app from the installed checkout.",
        epilog=("Apple Silicon macOS defaults to standalone MLX. Other supported "
                "platforms default to the Torch pipeline. Use `--backend torch` "
                "on macOS to select its separate Torch/MPS runtime."),
    )
    parser.add_argument("--model_path", default="tencent/Hunyuan3D-2.1")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-1")
    parser.add_argument("--texgen_model_path", default="tencent/Hunyuan3D-2.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default=default_host, help="Bind address.")
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--backend", choices=("mlx-standalone", "torch"),
                        help="Select a runtime. MLX is supported on Apple Silicon macOS.")
    parser.add_argument("--mc_algo", default="mc")
    parser.add_argument("--cache-path", default="./save_dir")
    parser.add_argument("--enable_t23d", action="store_true")
    parser.add_argument("--disable_tex", action="store_true")
    parser.add_argument("--enable_flashvdm", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--low_vram_mode", action="store_true")
    return parser

def _has_option(argv: Sequence[str], option: str) -> bool:
    return any(argument == option or argument.startswith(f"{option}=") for argument in argv)


def _add_hybrid_defaults(argv: Sequence[str], *, app: bool) -> list[str]:
    result = list(argv)
    if not _has_option(result, "--device") and hybrid_default_device() == "mps":
        result.extend(("--device", "mps"))
    if app and not _has_option(result, "--host"):
        result.extend(("--host", "127.0.0.1"))
    return result


def _main(argv: Sequence[str] | None, parser: argparse.ArgumentParser, script: str, standalone_target: str) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    original_cwd = Path.cwd()
    try:
        backend, backend_arguments = _take_backend(supplied)
        if backend is None and any(argument in ("-h", "--help") for argument in supplied):
            parser.parse_args(supplied)
        if backend == "mlx-standalone" and not _is_macos_apple_silicon():
            raise LauncherError("--backend mlx-standalone requires Apple Silicon macOS.")
        root = project_root()
        if backend == "mlx-standalone" or (backend is None and _is_macos_apple_silicon()):
            standalone_arguments = list(backend_arguments)
            if backend is None and script == "demo.py":
                if not _has_option(standalone_arguments, "--image"):
                    standalone_arguments.extend(("--image", "assets/demo.png"))
                if not _has_option(standalone_arguments, "--output-dir"):
                    standalone_arguments.extend(("--output-dir", "."))
            _validate_input_path(standalone_arguments)
            return _launch_standalone(
                root,
                ["--backend", "mlx-standalone", *standalone_arguments],
                standalone_target,
            )
        if backend not in (None, "torch"):
            raise LauncherError(f"Unsupported backend {backend!r}; use 'mlx-standalone' or 'torch'.")
        # Validate unsupported flags before importing the legacy Torch or UI stack.
        parser.parse_args(backend_arguments)
        uses_macos_torch_runtime = backend == "torch" and _is_macos_apple_silicon()
        if (
            script == "gradio_app.py"
            and not uses_macos_torch_runtime
            and importlib.util.find_spec("gradio") is None
        ):
            raise LauncherError("Gradio is not installed. Run the runtime setup command for the selected backend with --with-ui.")
        dispatch = _normalise_path_options(backend_arguments, original_cwd)
        dispatch = _add_hybrid_defaults(dispatch, app=script == "gradio_app.py")
        if script == "demo.py":
            _validate_input_path(dispatch)
        if uses_macos_torch_runtime:
            return _run_torch_runtime(root, script, dispatch)
        return _run_legacy(root, script, dispatch)
    except LauncherError as exc:
        parser.error(str(exc))
    return 2

def cli_main(argv: Sequence[str] | None = None) -> int:
    """Console script for the hybrid CLI, with explicit standalone forwarding."""
    return _main(argv, build_cli_parser(default_device=hybrid_default_device()), "demo.py", "tools/quality_demo/run_mlx_end_to_end.py")


def app_main(argv: Sequence[str] | None = None) -> int:
    """Console script for the hybrid UI, with explicit standalone forwarding."""
    return _main(argv, build_app_parser(default_device=hybrid_default_device(), default_host="127.0.0.1"), "gradio_app.py", "tools/quality_demo/mlx_gradio_app.py")
