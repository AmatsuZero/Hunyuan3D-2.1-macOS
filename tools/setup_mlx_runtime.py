#!/usr/bin/env python3
"""Create or refresh the explicit Torch-free MLX runtime without touching legacy venvs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from quality_demo.mlx_entrypoint import FORBIDDEN_PACKAGES
from quality_demo.mlx_runtime_paths import ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT, resolve_model_paths

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV = ROOT / ".venv-mlx-runtime"


def run(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, text=True, capture_output=True, env=env)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or
                           f"{command[0]} exited with status {completed.returncode}")
    return completed


def runtime_python(environment: Path) -> Path:
    return environment / "bin" / "python"


def inspect_python(python: Path) -> dict[str, object]:
    script = """
import importlib.util
import json
import platform
import sys
print(json.dumps({
    'version': list(sys.version_info[:3]),
    'implementation': platform.python_implementation(),
    'system': platform.system(),
    'machine': platform.machine(),
    'forbidden': [name for name in %r if importlib.util.find_spec(name) is not None],
}))
""" % (FORBIDDEN_PACKAGES,)
    completed = run([str(python), "-c", script])
    return json.loads(completed.stdout)


def validate_runtime_python(python: Path, *, reject_torch: bool = True) -> dict[str, object]:
    if not python.is_file():
        raise FileNotFoundError(f"Expected standalone interpreter at {python}")
    info = inspect_python(python)
    if info["system"] != "Darwin" or info["machine"] != "arm64":
        raise RuntimeError(f"Standalone MLX runtime requires Apple Silicon macOS, got {info['system']} {info['machine']}")
    version = tuple(info["version"])
    if not ((3, 11, 0) <= version < (3, 12, 0)):
        raise RuntimeError(f"Standalone MLX runtime requires Python 3.11, got {version}")
    if reject_torch and info["forbidden"]:
        raise RuntimeError(f"Refusing Torch-contaminated standalone environment: {info['forbidden']}")
    return info


def check_models(artifacts_root: Path) -> None:
    args = argparse.Namespace(shape_bundles_dir=None, paint_bundles_dir=None,
                              paint_vae_bundle=None, paint_condition_bundle=None,
                              paint_model_dir=None, dino_dir=None)
    try:
        resolve_model_paths(args, environ={**os.environ, ARTIFACTS_ROOT_ENV: str(artifacts_root)})
    except argparse.ArgumentTypeError as exc:
        raise FileNotFoundError(f"{exc}\nThis setup does not download or convert model weights.") from exc


NATIVE_IMAGE_LIB_NAME = "hunyuan3d_mlx_image_ops.dylib"
NATIVE_IMAGE_SYMBOLS = (
    "area_rgba8",
    "cubic_rgb8",
    "linear_rgb32",
    "maximum8",
    "depth_canny_u8",
    "uv_inpaint_ns3_u8",
)
NATIVE_IMAGE_C_SOURCES = (
    ROOT / "tools" / "quality_demo" / "native_bake_export" / "mask_dilate.c",
)
NATIVE_IMAGE_CPP_SOURCES = (
    ROOT / "tools" / "quality_demo" / "native_depth_canny" / "depth_canny.cpp",
    ROOT / "tools" / "quality_demo" / "native_uv_inpaint" / "uv_inpaint.cpp",
    ROOT / "tools" / "quality_demo" / "native_shape_input" / "resize.cpp",
)


def audit_libtorch(path: Path) -> list[str]:
    completed = run(["otool", "-L", str(path)])
    libraries = [line.strip().split()[0] for line in completed.stdout.splitlines()[1:] if line.strip()]
    offenders = [lib for lib in libraries if any(token in lib.lower() for token in ("torch", "c10", "aten"))]
    if offenders:
        raise RuntimeError(f"Native extension links Torch libraries: {offenders}")
    return libraries


def audit_native_image_library(path: Path) -> list[str]:
    completed = run(["otool", "-L", str(path)])
    libraries = [line.strip().split()[0] for line in completed.stdout.splitlines()[1:] if line.strip()]
    forbidden_tokens = ("torch", "c10", "aten", "opencv", "cv2", "libcv")
    offenders = [lib for lib in libraries if any(token in lib.lower() for token in forbidden_tokens)]
    if offenders:
        raise RuntimeError(f"Native image ops library links forbidden Torch/OpenCV libraries: {offenders}")
    expected_self = f"@loader_path/{NATIVE_IMAGE_LIB_NAME}"
    non_system = [
        lib for lib in libraries
        if lib != expected_self and not lib.startswith(("/System/Library/", "/usr/lib/"))
    ]
    if non_system:
        raise RuntimeError(f"Native image ops library links non-system libraries: {non_system}")
    return libraries


def build_native_image_ops(python: Path) -> Path:
    for source in (*NATIVE_IMAGE_C_SOURCES, *NATIVE_IMAGE_CPP_SOURCES):
        if not source.is_file():
            raise FileNotFoundError(f"Missing native image ops source: {source}")

    prefix = Path(run([str(python), "-I", "-c", "import sys; print(sys.prefix)"]).stdout.strip())
    lib_dir = prefix / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    destination = lib_dir / NATIVE_IMAGE_LIB_NAME
    common_flags = ["-O3", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fPIC"]
    verify_script = (
        "import ctypes, sys; "
        "lib = ctypes.CDLL(sys.argv[1]); "
        "[getattr(lib, name) for name in sys.argv[2:]]"
    )

    with tempfile.TemporaryDirectory(dir=lib_dir, prefix="native-image-ops-build-") as temp_dir:
        build_dir = Path(temp_dir)
        objects: list[Path] = []
        for source in NATIVE_IMAGE_C_SOURCES:
            obj = build_dir / f"{source.stem}.o"
            run(["xcrun", "clang", "-std=c11", *common_flags, "-c", str(source), "-o", str(obj)])
            objects.append(obj)
        for source in NATIVE_IMAGE_CPP_SOURCES:
            obj = build_dir / f"{source.stem}.o"
            run(["xcrun", "clang++", "-std=c++17", *common_flags, "-c", str(source), "-o", str(obj)])
            objects.append(obj)
        candidate = build_dir / NATIVE_IMAGE_LIB_NAME
        run([
            "xcrun", "clang++", "-dynamiclib",
            f"-Wl,-install_name,@loader_path/{NATIVE_IMAGE_LIB_NAME}",
            *(str(obj) for obj in objects),
            "-framework", "Accelerate",
            "-o", str(candidate),
        ])
        audit_native_image_library(candidate)
        run([str(python), "-I", "-c", verify_script, str(candidate), *NATIVE_IMAGE_SYMBOLS])
        os.replace(candidate, destination)
    return destination


def build_mesh_inpaint_processor(python: Path, *, force: bool = False) -> Path:
    renderer = ROOT / "hy3dpaint" / "DifferentiableRenderer"
    source = renderer / "mesh_inpaint_processor.cpp"
    suffix = run([str(python), "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"]).stdout.strip()
    destination = renderer / f"mesh_inpaint_processor{suffix}"
    foreign_abis = [path for path in renderer.glob("mesh_inpaint_processor*.so") if path != destination]
    if foreign_abis:
        raise RuntimeError(f"Refusing to overwrite extension with a different ABI: {foreign_abis}")

    def verify(candidate: Path) -> None:
        audit_libtorch(candidate)
        run([str(python), "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import mesh_inpaint_processor", str(candidate.parent)])

    if destination.exists() and not force:
        verify(destination)
        return destination

    includes = run([str(python), "-m", "pybind11", "--includes"]).stdout.split()
    with tempfile.TemporaryDirectory(dir=renderer, prefix="mesh-inpaint-build-") as temp_dir:
        candidate = Path(temp_dir) / destination.name
        run([
            "c++", "-O3", "-Wall", "-shared", "-std=c++11", "-undefined", "dynamic_lookup", "-fPIC",
            *includes, str(source), "-o", str(candidate),
        ])
        verify(candidate)
        os.replace(candidate, destination)
    return destination


def sync_environment(environment: Path, python_spec: str, *, include_ui: bool, include_onnx: bool = False) -> None:
    if not environment.exists():
        run(["uv", "venv", "--python", python_spec, str(environment)])
    interpreter = runtime_python(environment)
    validate_runtime_python(interpreter)
    command = [
        "uv", "sync", "--locked", "--project", str(ROOT), "--python", str(interpreter),
        "--no-default-groups", "--group", "mlx-runtime", "--inexact",
    ]
    if include_onnx:
        command.extend(["--group", "foreground-onnx"])
    if include_ui:
        command.extend(["--group", "ui"])
    run(command, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)})
    validate_runtime_python(interpreter)


def download_foreground_model(python: Path, model: str, home: Path) -> None:
    env = os.environ.copy()
    env["U2NET_HOME"] = str(home)
    env.pop("MODEL_CHECKSUM_DISABLED", None)
    run([str(python), "-c", f"from rembg import new_session; new_session({model!r}, providers=['CPUExecutionProvider'])"], env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV, help="New or existing dedicated runtime venv.")
    parser.add_argument("--python", default="3.11.16", help="Python passed to uv venv when creating --env.")
    parser.add_argument("--with-ui", action="store_true", help="Install the optional standalone Gradio UI group.")
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(os.environ.get(ARTIFACTS_ROOT_ENV, DEFAULT_ARTIFACTS_ROOT)),
    )
    parser.add_argument("--skip-model-check", action="store_true")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Only validate and build the native extension in an existing runtime.")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--with-onnx", action="store_true",
                        help="Install the optional rembg/ONNX backend for u2net and u2netp.")
    parser.add_argument("--download-foreground-model", choices=("u2net", "u2netp"),
                        help="Explicitly cache the official rembg model; checksums remain rembg-managed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    environment = args.env.expanduser().resolve()
    artifacts_root = args.artifact_root.expanduser().resolve()
    foreground_home = Path(os.environ.get("U2NET_HOME", artifacts_root / "rembg")).expanduser().resolve()
    if not args.skip_model_check:
        check_models(artifacts_root)
    if not (args.skip_sync or args.build_only):
        sync_environment(environment, args.python, include_ui=args.with_ui,
                         include_onnx=args.with_onnx or bool(args.download_foreground_model))

    interpreter = runtime_python(environment)
    validate_runtime_python(interpreter)
    extension = build_mesh_inpaint_processor(interpreter, force=args.force_rebuild)
    native_image_library = build_native_image_ops(interpreter)
    if args.download_foreground_model:
        download_foreground_model(interpreter, args.download_foreground_model, foreground_home)
    print(json.dumps({
        "environment": str(environment),
        "extension": str(extension),
        "native_image_library": str(native_image_library),
        "artifact_root": str(artifacts_root),
        "foreground_home": str(foreground_home),
        "models_checked": not args.skip_model_check,
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
