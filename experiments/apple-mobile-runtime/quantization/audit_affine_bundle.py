#!/usr/bin/env python3
"""Audit MLX affine packed weights without allocating an MLX device.

This is a read-only bundle check. It validates the Bundle v2 layout and samples
the same q * scale + bias reconstruction used by MLX's affine dequantizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = reference.astype(np.float64, copy=False).ravel()
    cand = candidate.astype(np.float64, copy=False).ravel()
    delta = cand - ref
    denom = float(np.linalg.norm(ref))
    cosine = float(np.dot(ref, cand) / (np.linalg.norm(ref) * np.linalg.norm(cand)))
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "nrmse": float(np.linalg.norm(delta) / denom) if denom else float(np.linalg.norm(delta)),
        "cosine": cosine,
    }


def unpack_affine(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray,
                  bits: int, group_size: int) -> np.ndarray:
    if bits != 8:
        raise ValueError("this audit currently accepts q8 only")
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    values = ((weight[..., None].astype(np.uint32) >> shifts) & ((1 << bits) - 1)).astype(np.float32)
    rows = weight.shape[0]
    values = values.reshape(rows, -1)
    values = values.reshape(rows, scales.shape[1], group_size)
    values = values * scales.astype(np.float32)[..., None]
    values = values + biases.astype(np.float32)[..., None]
    return values.reshape(rows, -1)


def audit(source: Path, packed: Path, bits: int, group_size: int, sample_count: int) -> dict:
    with safe_open(source, framework="numpy") as source_file:
        source_keys = set(source_file.keys())
        with safe_open(packed, framework="numpy") as packed_file:
            packed_keys = set(packed_file.keys())
            weight_keys = sorted(
                key for key in packed_keys
                if key.endswith(".weight") and packed_file.get_tensor(key).dtype == np.uint32
            )
            if not weight_keys:
                raise ValueError(f"no packed weights found in {packed}")

            records = []
            invalid = []
            for key in weight_keys:
                prefix = key.removesuffix(".weight")
                scales_key = prefix + ".scales"
                biases_key = prefix + ".biases"
                if key not in source_keys or scales_key not in packed_keys or biases_key not in packed_keys:
                    invalid.append({"key": key, "reason": "missing source or affine sidecar"})
                    continue
                source_weight = source_file.get_tensor(key)
                packed_weight = packed_file.get_tensor(key)
                scales = packed_file.get_tensor(scales_key)
                biases = packed_file.get_tensor(biases_key)
                expected_scale_shape = (packed_weight.shape[0], source_weight.shape[1] // group_size)
                valid = {
                    "packed_dtype": str(packed_weight.dtype),
                    "scales_dtype": str(scales.dtype),
                    "biases_dtype": str(biases.dtype),
                    "source_shape": list(source_weight.shape),
                    "packed_shape": list(packed_weight.shape),
                    "sidecar_shape": list(scales.shape),
                }
                if (packed_weight.ndim != 2 or source_weight.ndim != 2
                        or source_weight.shape[1] % group_size != 0
                        or packed_weight.shape != (source_weight.shape[0], source_weight.shape[1] * bits // 32)
                        or scales.shape != expected_scale_shape or biases.shape != expected_scale_shape
                        or packed_weight.dtype != np.uint32
                        or scales.dtype != np.float16 or biases.dtype != np.float16):
                    invalid.append({"key": key, "reason": "invalid affine layout", **valid})
                    continue
                if len(records) < sample_count:
                    reconstructed = unpack_affine(packed_weight, scales, biases, bits, group_size)
                    reference = source_weight.astype(np.float16).astype(np.float32)
                    records.append({"key": key, **valid, "metrics_vs_source_fp16": metrics(reference, reconstructed)})

            packed_base_keys = set(weight_keys)
            unmatched_base = sorted(packed_base_keys - source_keys)
            return {
                "classification": "Verified" if not invalid else "Failed",
                "source": {"path": str(source), "sha256": digest(source)},
                "packed": {"path": str(packed), "sha256": digest(packed)},
                "quantization": {"scheme": "mlx-affine-v1", "bits": bits, "group_size": group_size,
                                 "packed_weight": "uint32", "packing_order": "low_bits_first",
                                 "dequant_formula": "q * scale + bias"},
                "packed_weight_count": len(weight_keys),
                "sampled_layers": records,
                "invalid_layers": invalid,
                "sidecar_count": len(packed_keys - packed_base_keys),
                "unmatched_packed_keys": unmatched_base,
            }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--sample-count", type=int, default=5)
    args = parser.parse_args()
    result = audit(args.source.resolve(strict=True), args.packed.resolve(strict=True),
                   args.bits, args.group_size, args.sample_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "classification": result["classification"],
        "packed_weight_count": result["packed_weight_count"],
        "sampled_layers": result["sampled_layers"],
        "invalid_count": len(result["invalid_layers"]),
        "output": str(args.output),
    }, indent=2, sort_keys=True))
    if result["invalid_layers"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
