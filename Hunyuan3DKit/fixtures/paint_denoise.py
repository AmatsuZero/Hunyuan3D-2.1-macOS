#!/usr/bin/env python3
"""Compare a 15-step Swift Paint replay with a frozen Python trajectory on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import load_file

STEPS = 15
BRANCHES = ("unconditional", "reference", "reference_dino")
SHAPES = {"noise": (36, 4, 64, 64), "guided": (12, 4, 64, 64), "latent": (12, 4, 64, 64)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor(arrays, key, shape, dtype):
    value = arrays.get(key)
    if value is None or value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {dtype.__name__} {key} with shape {shape}")
    return value


def metrics(expected, actual):
    left, right = expected.astype(np.float64), actual.astype(np.float64)
    reference_norm, actual_norm = np.linalg.norm(left), np.linalg.norm(right)
    if min(reference_norm, actual_norm) == 0:
        raise ValueError("Undefined relative error or cosine for an all-zero Paint tensor")
    delta = right - left
    nrmse = float(np.linalg.norm(delta) / reference_norm)
    cosine = float(np.clip(np.vdot(left, right) / (reference_norm * actual_norm), -1, 1))
    return {
        "shape": list(expected.shape),
        "exact_fraction": float(np.mean(expected == actual)),
        "max_abs": float(np.max(np.abs(delta))),
        "nrmse": nrmse,
        "cosine": cosine,
        "passed": nrmse <= 0.01 and cosine >= 0.9999,
    }


def compare_dino(expected, actual):
    if expected.samefile(actual):
        raise ValueError("Expected an independent Swift output file")
    candidate = load_file(actual)
    tensor(candidate, "pixel_values", (1, 3, 224, 224), np.float32)
    tensor(candidate, "hidden", (1, 257, 1536), np.float16)
    shape = (3, 1028, 1024)
    with safe_open(expected, framework="np") as capture:
        keys = set(capture.keys())
        if not {"model_input", "paint_text", "paint_dino"} <= keys or keys.intersection({"hidden", "pixel_values"}):
            raise ValueError("Expected a Quality conditions capture as the DINO reference")
        reference = {"paint_dino": capture.get_tensor("paint_dino")}
    left = tensor(reference, "paint_dino", shape, np.float16)
    right = tensor(candidate, "paint_dino", shape, np.float16)
    results = {}
    for branch, ref, value in zip(BRANCHES, left, right, strict=True):
        results[branch] = dict(metrics(ref, value), bitwise=ref.tobytes() == value.tobytes())
    return {
        "expected_sha256": sha256(expected),
        "swift_sha256": sha256(actual),
        "mode": "dino",
        "metrics": results,
        "passed": all(row["passed"] for row in results.values()),
    }


def compare(expected, actual, scheduler):
    if expected.samefile(actual):
        raise ValueError("Expected an independent Swift output file")
    reference, candidate = load_file(expected), load_file(actual)
    if "initial_latents" in candidate:
        raise ValueError("The candidate contains Python capture inputs")
    for key, shape, dtype in (("timestep", (STEPS,), np.int32), ("sigma", (STEPS + 1,), np.float32)):
        left = tensor(reference, key, shape, dtype)
        right = tensor(candidate, key, shape, dtype)
        if left.tobytes() != right.tobytes():
            raise ValueError(f"Swift and Python {key} differ")

    results = {}
    for index in range(STEPS):
        for name, shape in SHAPES.items():
            if scheduler and name == "noise":
                continue
            key = f"{name}_{index}"
            left = tensor(reference, key, shape, np.float16)
            right = tensor(candidate, key, shape, np.float16)
            if name == "noise":
                for branch, ref, value in zip(BRANCHES, np.split(left, 3), np.split(right, 3), strict=True):
                    results[f"{key}/{branch}"] = metrics(ref, value)
            else:
                results[key] = metrics(left, right)
    return {
        "expected_sha256": sha256(expected),
        "swift_sha256": sha256(actual),
        "mode": "scheduler" if scheduler else "trajectory",
        "sigma_max_abs_difference": float(np.max(np.abs(reference["sigma"] - candidate["sigma"]))),
        "metrics": results,
        "max_nrmse": max(row["nrmse"] for row in results.values()),
        "min_cosine": min(row["cosine"] for row in results.values()),
        "passed": all(row["passed"] for row in results.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("actual", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scheduler", action="store_true", help="Compare only guided predictions and latents")
    mode.add_argument("--dino", action="store_true", help="Compare the three DINO branches with conditions.safetensors")
    args = parser.parse_args()
    try:
        if args.dino:
            report = compare_dino(args.expected, args.actual)
        else:
            report = compare(args.expected, args.actual, args.scheduler)
    except (OSError, SafetensorError, ValueError) as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
