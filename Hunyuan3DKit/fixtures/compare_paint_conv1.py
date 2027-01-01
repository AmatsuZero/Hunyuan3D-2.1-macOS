#!/usr/bin/env python3
"""Compare two independent PaintConv1Fixture outputs without initializing MLX."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open

from paint_denoise import sha256, tensor


KEYS = ("pre_bias", "conv1")
SHAPE = (12, 64, 64, 320)


def compare_tensor(reference, candidate):
    left, right = reference.ravel(), candidate.ravel()
    different_bits = 0
    norm_left = norm_right = dot = error = max_abs = 0.0
    for start in range(0, left.size, 262144):
        x, y = left[start:start + 262144], right[start:start + 262144]
        different_bits += int(np.count_nonzero(x.view(np.uint16) != y.view(np.uint16)))
        x, y = x.astype(np.float64), y.astype(np.float64)
        delta = x - y
        norm_left += float(x @ x)
        norm_right += float(y @ y)
        dot += float(x @ y)
        error += float(delta @ delta)
        max_abs = max(max_abs, float(np.max(np.abs(delta))))
    return {
        "shape": list(reference.shape),
        "elements": int(left.size),
        "different_bits": different_bits,
        "max_abs": max_abs,
        "nrmse": float(np.sqrt(error / norm_left)) if norm_left else None,
        "cosine": float(np.clip(dot / np.sqrt(norm_left * norm_right), -1, 1))
        if norm_left and norm_right else None,
    }


def compare(reference, candidate):
    if reference.samefile(candidate):
        raise ValueError("Expected two independent conv1 outputs")
    with safe_open(reference, framework="np") as left, safe_open(candidate, framework="np") as right:
        if set(left.keys()) != set(KEYS) or set(right.keys()) != set(KEYS):
            raise ValueError("Expected isolated conv1 outputs with pre_bias and conv1 tensors")
        rows = {}
        for key in KEYS:
            a = tensor({key: left.get_tensor(key)}, key, SHAPE, np.float16)
            b = tensor({key: right.get_tensor(key)}, key, SHAPE, np.float16)
            rows[key] = compare_tensor(a, b)
    return {
        "reference_sha256": sha256(reference),
        "candidate_sha256": sha256(candidate),
        "bitwise_equal": all(row["different_bits"] == 0 for row in rows.values()),
        "metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-bitwise", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(args.reference, args.candidate)
    except (OSError, ValueError, SafetensorError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.require_bitwise and not result["bitwise_equal"])


if __name__ == "__main__":
    raise SystemExit(main())
