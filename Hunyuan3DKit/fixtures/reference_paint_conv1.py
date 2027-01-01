#!/usr/bin/env python3
"""Check frozen Paint conv1 pre-bias outputs against sampled direct FP64 convolution."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open

from compare_paint_conv1 import SHAPE
from paint_denoise import sha256, tensor


def sample_reference(operands):
    with safe_open(operands, framework="np") as capture:
        if set(capture.keys()) != {"input", "weight", "bias"}:
            raise ValueError("Expected frozen conv1 input, weight and bias")
        activation = tensor({"input": capture.get_tensor("input")}, "input", SHAPE, np.float16)
        weight = tensor({"weight": capture.get_tensor("weight")}, "weight", (320, 3, 3, 320), np.float16)
        weights = weight.reshape(320, -1).astype(np.float64)
    padded = np.pad(activation, ((0, 0), (1, 1), (1, 1), (0, 0)))
    # Include the top/bottom and left/right padding boundaries in all views.
    axis = np.r_[np.arange(0, 64, 4), 63]
    view, row, col = (a.ravel() for a in np.meshgrid(np.arange(12), axis, axis, indexing="ij"))
    result = np.empty((len(view), 320), dtype=np.float64)
    for start in range(0, len(view), 128):
        span = slice(start, start + 128)
        patches = np.concatenate(
            [padded[view[span], row[span] + dy, col[span] + dx, :] for dy in range(3) for dx in range(3)],
            axis=1,
        )
        result[span] = patches.astype(np.float64) @ weights.T
    return (view, row, col), result


def compare(operands, candidates):
    indices, reference = sample_reference(operands)
    rounded = reference.astype(np.float16)
    norm = np.linalg.norm(reference)
    rows = []
    for path in candidates:
        with safe_open(path, framework="np") as candidate:
            if set(candidate.keys()) != {"conv1", "pre_bias"}:
                raise ValueError("Expected an isolated conv1 output")
            actual = tensor({"pre_bias": candidate.get_tensor("pre_bias")}, "pre_bias", SHAPE, np.float16)[indices]
        error = actual.astype(np.float64) - reference
        rows.append({
            "candidate": str(path),
            "sha256": sha256(path),
            "different_bits_vs_rounded_fp64": int(np.count_nonzero(actual.view(np.uint16) != rounded.view(np.uint16))),
            "nrmse_vs_fp64": float(np.linalg.norm(error) / norm) if norm else None,
            "max_abs_vs_fp64": float(np.abs(error).max()),
        })
    return {
        "fixture_sha256": sha256(operands),
        "spatial_positions": int(reference.shape[0]),
        "elements": int(reference.size),
        "candidates": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operands", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        result = compare(args.operands, args.candidates)
    except (OSError, ValueError, SafetensorError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
