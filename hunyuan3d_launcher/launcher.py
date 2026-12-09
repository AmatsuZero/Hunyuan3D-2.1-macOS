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
        raise LauncherError(
            "Hunyuan3D launchers require a source checkout containing demo.py, "
            "gradio_app.py, hy3dshape, and hy3dpaint. Install this project in "
            "editable mode from the checkout, then run `uv run cli` or `uv run app`."
        )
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


def _has_standalone_backend(argv: Sequence[str]) -> bool:
    for index, argument in enumerate(argv):
        if argument == "--backend" and index + 1 < len(argv):
            return argv[index + 1] == "mlx-standalone"
        if argument.startswith("--backend="):
            return argument.split("=", 1)[1] == "mlx-standalone"
    return False


def hybrid_default_device() -> str:
    """Use MPS only for the packaged native Apple Silicon shortcut."""
    return "mps" if sys.platform == "darwin" and platform.machine().lower() == "arm64" else "cuda"


def build_cli_parser(*, default_device: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli",
        description="Run the Hunyuan3D hybrid CLI from the installed checkout.",
        epilog=("For the explicit Torch-free runtime use `--backend mlx-standalone`; "
                "run `cli --backend mlx-standalone --help` for its backend options."),
    )
    parser.add_argument("--image", default="assets/demo.png", help="Input image path (relative to the calling directory).")
    parser.add_argument("--output-dir", default=".", help="Directory for demo.glb and demo_textured.glb.")
    parser.add_argument("--device", default=default_device, help="Shape pipeline device; Paint selects its backend independently.")
    parser.add_argument("--no-texture", action="store_true", help="Export only the untextured shape mesh.")
    return parser


def build_app_parser(*, default_device: str, default_host: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Run the Hunyuan3D hybrid Gradio app from the installed checkout.",
        epilog=("For the explicit Torch-free runtime use `--backend mlx-standalone`; "
                "run `app --backend mlx-standalone --help` for its backend options."),
    )
    parser.add_argument("--model_path", default="tencent/Hunyuan3D-2.1")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-1")
    parser.add_argument("--texgen_model_path", default="tencent/Hunyuan3D-2.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default=default_host, help="Bind address.")
    parser.add_argument("--device", default=default_device)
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
        if _has_standalone_backend(supplied):
            root = project_root()
            _validate_input_path(supplied)
            return _launch_standalone(root, supplied, standalone_target)
        # Validate unsupported flags before importing the legacy Torch or UI stack.
        parser.parse_args(supplied)
        root = project_root()
        if script == "gradio_app.py" and importlib.util.find_spec("gradio") is None:
            raise LauncherError("Gradio is not installed. Run `uv run --group ui app` after installing the hybrid runtime.")
        dispatch = _normalise_path_options(supplied, original_cwd)
        dispatch = _add_hybrid_defaults(dispatch, app=script == "gradio_app.py")
        if script == "demo.py":
            _validate_input_path(dispatch)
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
