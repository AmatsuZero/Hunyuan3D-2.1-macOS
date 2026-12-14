#!/usr/bin/env python3
"""Create or refresh the opt-in macOS Torch runtime."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV = ROOT / ".venv-torch-runtime"


def run(command: list[str], *, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(command, text=True, capture_output=True, env=env)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or
                           f"{command[0]} exited with status {completed.returncode}")
    return completed.stdout.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV, help="Torch runtime venv path.")
    parser.add_argument("--python", default="3.11.16", help="Python passed to uv when creating --env.")
    optional_group = parser.add_mutually_exclusive_group()
    optional_group.add_argument("--with-ui", action="store_true", help="Install the optional Gradio UI group.")
    optional_group.add_argument("--with-api", action="store_true", help="Install the optional FastAPI group.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        raise RuntimeError("The opt-in Torch runtime setup is for Apple Silicon macOS.")

    environment = args.env.expanduser().resolve()
    if not environment.exists():
        run(["uv", "venv", "--python", args.python, str(environment)])
    interpreter = environment / "bin" / "python"
    if not interpreter.is_file():
        raise FileNotFoundError(f"Expected interpreter at {interpreter}")

    groups = ["torch"]
    if args.with_ui:
        groups.append("ui")
    elif args.with_api:
        groups.append("api")
    command = [
        "uv", "sync", "--locked", "--project", str(ROOT), "--python", str(interpreter),
        "--no-default-groups", "--group", groups[0],
    ]
    for group in groups[1:]:
        command.extend(["--group", group])
    run(command, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)})

    run([
        "uv", "pip", "install", "--python", str(interpreter), "--no-build-isolation",
        "--editable", str(ROOT / "hy3dpaint" / "custom_rasterizer"),
    ])
    run([str(interpreter), "-c", "import torch; import custom_rasterizer_kernel"])

    sys.path.insert(0, str(ROOT / "tools"))
    import setup_mlx_runtime

    extension = setup_mlx_runtime.build_mesh_inpaint_processor(interpreter)
    print(f"Torch runtime ready at {environment}")
    print(f"Rasterizer installed for {interpreter}")
    print(f"Mesh inpaint extension ready at {extension}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
