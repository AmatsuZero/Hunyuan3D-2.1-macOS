#!/usr/bin/env python3
"""Check all 16 Swift Paint reference caches, separately for each CFG branch."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import load_file

from paint_conditions import reference_shapes
from paint_denoise import BRANCHES, metrics, sha256, tensor


def compare(expected, actual):
    if expected.samefile(actual):
        raise ValueError("Expected independent Swift reference caches")
    shapes = reference_shapes()
    candidate = load_file(actual)
    if set(candidate) != set(shapes):
        raise ValueError("Expected exactly the sixteen Paint reference caches")
    results = {}
    with safe_open(expected, framework="numpy") as capture:
        if not {"model_input", "paint_text", "paint_dino", *shapes} <= set(capture.keys()):
            raise ValueError("Expected a Quality conditions capture")
        for name, shape in shapes.items():
            reference = {name: capture.get_tensor(name)}
            left = tensor(reference, name, shape, np.float16)
            right = tensor(candidate, name, shape, np.float16)
            for branch, a, b in zip(BRANCHES, left, right, strict=True):
                results[f"{name}/{branch}"] = dict(metrics(a, b), bitwise=a.tobytes() == b.tobytes())
    return {
        "expected_sha256": sha256(expected), "swift_sha256": sha256(actual),
        "passed": all(row["passed"] for row in results.values()),
        "bitwise": all(row["bitwise"] for row in results.values()),
        "max_nrmse": max(row["nrmse"] for row in results.values()),
        "min_cosine": min(row["cosine"] for row in results.values()),
        "metrics": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditions", type=Path)
    parser.add_argument("caches", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.conditions, args.caches)
    except (OSError, SafetensorError, ValueError) as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
