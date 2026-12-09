"""Standard-library launcher for the explicit standalone MLX backend."""

from __future__ import annotations

from importlib.metadata import distributions
from pathlib import Path
import os
import subprocess
import sys
from typing import Sequence


BACKEND = "mlx-standalone"
PROJECT_MLX_PYTHON = Path(__file__).resolve().parents[2] / ".venv-mlx-runtime" / "bin" / "python"
LEGACY_MLX_PYTHON = Path.home() / "Github" / ".venvs" / "hunyuan3d-mlx-runtime" / "bin" / "python"
MLX_PYTHON_ENV = "HUNYUAN3D_MLX_PYTHON"
FORBIDDEN_PACKAGES = ("torch", "torchvision", "torchaudio", "diffusers", "transformers")
FORBIDDEN_MODULES = (*FORBIDDEN_PACKAGES, "custom_rasterizer_kernel")


def torch_stack_audit() -> tuple[list[str], list[str], list[str]]:
    installed = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata.get("Name"))
    forbidden = [p for p in installed if p.partition("==")[0].lower() in FORBIDDEN_PACKAGES]
    loaded = sorted({m.partition(".")[0] for m in sys.modules if m.partition(".")[0] in FORBIDDEN_MODULES})
    return installed, forbidden, loaded


def require_torch_free() -> None:
    _, forbidden, loaded = torch_stack_audit()
    if forbidden or loaded:
        raise RuntimeError(
            f"Use the dedicated standalone MLX environment; found Torch stack packages {forbidden} "
            f"or loaded modules {loaded} in {sys.executable}."
        )


class StandaloneLaunchError(ValueError):
    """Raised before legacy imports when standalone launcher arguments are invalid."""


def _take_value(arguments: list[str], index: int, option: str) -> tuple[str, int]:
    if index + 1 >= len(arguments):
        raise StandaloneLaunchError(f"{option} requires a value")
    return arguments[index + 1], index + 2


def parse_standalone_request(argv: Sequence[str]) -> tuple[Path, list[str]] | None:
    """Remove launcher-only arguments and return interpreter plus target arguments.

    Returning ``None`` leaves the historical entrypoint exactly on its Torch path.
    """
    arguments = list(argv)
    backend: str | None = None
    interpreter: str | None = None
    environment: str | None = None
    forwarded: list[str] = []
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value == "--backend":
            backend, index = _take_value(arguments, index, value)
        elif value.startswith("--backend="):
            backend = value.split("=", 1)[1]
            index += 1
        elif value == "--mlx-python":
            interpreter, index = _take_value(arguments, index, value)
        elif value.startswith("--mlx-python="):
            interpreter = value.split("=", 1)[1]
            index += 1
        elif value == "--mlx-env":
            environment, index = _take_value(arguments, index, value)
        elif value.startswith("--mlx-env="):
            environment = value.split("=", 1)[1]
            index += 1
        else:
            forwarded.append(value)
            index += 1

    if backend is None:
        if interpreter or environment:
            raise StandaloneLaunchError("--mlx-python/--mlx-env require --backend mlx-standalone")
        return None
    if backend != BACKEND:
        raise StandaloneLaunchError(f"Unsupported backend {backend!r}; use {BACKEND!r} or omit --backend")
    if interpreter and environment:
        raise StandaloneLaunchError("Choose only one of --mlx-python or --mlx-env")

    if interpreter:
        executable = Path(interpreter).expanduser()
    elif environment:
        executable = Path(environment).expanduser() / "bin" / "python"
    else:
        default = PROJECT_MLX_PYTHON if PROJECT_MLX_PYTHON.is_file() else LEGACY_MLX_PYTHON
        executable = Path(os.environ.get(MLX_PYTHON_ENV, default)).expanduser()
    # Do not resolve the final interpreter path: venv bin/python is intentionally a
    # symlink to a base executable, and resolving it bypasses pyvenv.cfg discovery.
    if not executable.is_absolute():
        executable = Path.cwd() / executable
    if not executable.is_file():
        raise StandaloneLaunchError(
            f"Standalone MLX Python was not found at {executable}. "
            "Run tools/setup_mlx_runtime.py or supply --mlx-python/--mlx-env."
        )
    return executable, forwarded


def launch_if_requested(argv: Sequence[str], target: Path) -> int | None:
    """Run the dedicated interpreter and propagate its exact nonzero exit status."""
    try:
        request = parse_standalone_request(argv)
    except StandaloneLaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if request is None:
        return None
    executable, forwarded = request
    try:
        completed = subprocess.run([str(executable), str(target), *forwarded], check=False)
    except OSError as exc:
        print(f"error: failed to start standalone MLX: {exc}", file=sys.stderr)
        return 2
    return 128 - completed.returncode if completed.returncode < 0 else completed.returncode
