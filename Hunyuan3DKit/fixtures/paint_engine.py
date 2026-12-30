"""Pack mesh, foreground and initial noise, then check Swift Paint against Quality on CPU."""
import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import paint_geometry
from paint_bake import MESH, check_output, verify
from paint_conditions import validate
from paint_denoise import SHAPES, STEPS, sha256, tensor
from paint_denoise import compare as compare_trajectory
from paint_vae import LATENTS, PIXELS
from safetensors import SafetensorError, safe_open
from safetensors.numpy import load_file, save_file


def capture_latent(trajectory, key):
    with safe_open(trajectory, framework="numpy") as capture:
        return tensor({key: capture.get_tensor(key)}, key, LATENTS, np.float16)


def check_trajectory(path, final):
    expected = {"sigma", "timestep"} | {f"{name}_{step}" for name in SHAPES for step in range(STEPS)}
    with safe_open(path, framework="numpy") as capture:
        if set(capture.keys()) != expected:
            raise ValueError("Incomplete or unexpected Paint trajectory keys")
        key = f"latent_{STEPS - 1}"
        last = tensor({key: capture.get_tensor(key)}, key, LATENTS, np.float16)
    if last.tobytes() != final.tobytes():
        raise ValueError("Paint trajectory and decoder input differ")


def prepare(source, capture, output):
    check_output(capture, output)
    check_output(source, output)
    trajectory = paint_geometry.checked_capture(capture, "python-output.safetensors")
    initial = capture_latent(trajectory, "initial_latents")
    with TemporaryDirectory(dir=output.parent) as staging:
        fixture = Path(staging) / "fixture"
        paint_geometry.prepare(source, fixture)
        noise = fixture / "initial.safetensors"
        save_file({"latent": initial}, noise)
        manifest = fixture / "fixture.json"
        receipt = json.loads(manifest.read_text())
        receipt["fixture_sha256"][noise.name] = sha256(noise)
        manifest.write_text(json.dumps(receipt, indent=2) + "\n")
        fixture.rename(output)


def compare(capture, fixture, output, reference_coverage, *, require_trajectory=False):
    conditions = paint_geometry.checked_capture(capture, "conditions.safetensors")
    trajectory = paint_geometry.checked_capture(capture, "python-output.safetensors")
    snapshot = output / "conditions.safetensors"
    diffusion = output / "diffusion-output.safetensors"
    if conditions.samefile(snapshot):
        raise ValueError("Expected an independent Swift conditions snapshot")
    files = (*MESH, "cameras.json", "foreground-size.json", "foreground.rgba8", "initial.safetensors")
    export = verify(fixture, output, reference_coverage, files=files)
    expected = load_file(conditions)
    actual = load_file(snapshot)
    validate(expected)
    validate(actual)
    exact = {key: expected[key].tobytes() == actual[key].tobytes() for key in sorted(expected)}

    result = load_file(diffusion)
    if set(result) != {"latent", "rgb"}:
        raise ValueError("Expected only latent and rgb from Swift Paint")
    final = tensor(result, "latent", LATENTS, np.float16)
    pixels = tensor(result, "rgb", PIXELS, np.uint8)
    trace = output / "trajectory.safetensors"
    reference = capture_latent(trajectory, f"latent_{STEPS - 1}")
    latent_exact = reference.tobytes() == final.tobytes()
    report = {
        "scope": "bitwise conditions and final latent, RGB layout, GLB structure and optional coverage IoU",
        "passed": all(exact.values()) and latent_exact and export["passed"],
        "export": export,
        "conditions_bitwise": exact,
        "final_latents_bitwise": latent_exact,
        "pixels_shape": list(pixels.shape),
        "pixels_dtype": str(pixels.dtype),
        "conditions_sha256": sha256(conditions),
        "trajectory_sha256": sha256(trajectory),
        "swift_conditions_sha256": sha256(snapshot),
        "swift_diffusion_sha256": sha256(diffusion),
        "swift_trajectory_sha256": None,
    }
    if trace.exists():
        check_trajectory(trace, final)
        trajectory_report = compare_trajectory(trajectory, trace, scheduler=False)
        report["trajectory"] = trajectory_report
        report["swift_trajectory_sha256"] = trajectory_report["swift_sha256"]
        report["scope"] += ", 15-step trajectory"
        report["passed"] = report["passed"] and trajectory_report["passed"]
    elif require_trajectory or trace.is_symlink():
        raise ValueError("Missing Paint trajectory.safetensors")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("prepare")
    pack.add_argument("source", type=Path, help="Directory containing uv.npz and foreground.png")
    check = commands.add_parser("compare")
    pack.add_argument("capture", type=Path)
    pack.add_argument("fixture", type=Path)
    check.add_argument("capture", type=Path)
    check.add_argument("fixture", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--reference-coverage", type=Path)
    check.add_argument("--require-trajectory", action="store_true",
                       help="Fail if the Swift run omitted trajectory.safetensors")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.source, args.capture, args.fixture)
            return 0
        report = compare(args.capture, args.fixture, args.output, args.reference_coverage,
                         require_trajectory=args.require_trajectory)
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error, SafetensorError) as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
