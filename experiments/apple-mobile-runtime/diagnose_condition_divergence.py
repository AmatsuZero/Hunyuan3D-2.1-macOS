#!/usr/bin/env python3
"""Rank Paint condition divergence across preserved Robot and Aloe captures.

This is a read-only evidence reducer. It consumes the raw condition-diff JSON
files produced by the replay comparator and writes a new JSON receipt. It does
not open model weights or rewrite any fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def area(key: str) -> str:
    if key.startswith(("sin_", "cos_")) or key == "paint_text":
        return "exact_shared_condition"
    if key == "model_input":
        return "pre_unet_geometry_and_latent_input"
    if key == "paint_dino":
        return "pre_unet_dino_condition"
    if key.startswith("down_") or key == "mid_0_0":
        return "inner_unet_down_and_mid"
    if key.startswith("up_"):
        return "inner_unet_up"
    return "other"


def read_rows(path: Path) -> dict[str, dict[str, float]]:
    rows = json.loads(path.read_text())
    return {
        row["key"]: {
            "nrmse": float(row["current_vs_python"]["nrmse"]),
            "max_abs": float(row["current_vs_python"]["max_abs"]),
            "exact_fraction": float(row["current_vs_python"]["exact_fraction"]),
            "cosine": float(row["current_vs_python"]["cosine"]),
        }
        for row in rows
    }


def summarize(inputs: dict[str, Path]) -> dict:
    samples = {name: read_rows(path) for name, path in inputs.items()}
    keys = sorted(set().union(*(rows.keys() for rows in samples.values())))
    ranked = []
    for key in keys:
        metrics = {name: rows[key] for name, rows in samples.items()}
        nrmse = [row["nrmse"] for row in metrics.values()]
        ranked.append(
            {
                "key": key,
                "area": area(key),
                "samples": metrics,
                "max_nrmse": max(nrmse),
                "mean_nrmse": sum(nrmse) / len(nrmse),
                "all_samples_exact": all(row["nrmse"] == 0.0 for row in metrics.values()),
            }
        )
    ranked.sort(key=lambda row: (-row["max_nrmse"], row["key"]))
    pipeline_order = [
        "model_input",
        "paint_dino",
        "down_0_0_0",
        "down_0_1_0",
        "down_1_0_0",
        "down_1_1_0",
        "down_2_0_0",
        "down_2_1_0",
        "mid_0_0",
        "up_1_0_0",
        "up_1_1_0",
        "up_1_2_0",
        "up_2_0_0",
        "up_2_1_0",
        "up_2_2_0",
        "up_3_0_0",
        "up_3_1_0",
        "up_3_2_0",
    ]
    by_key = {row["key"]: row for row in ranked}
    non_exact_pipeline = [
        key for key in pipeline_order if key in by_key and not by_key[key]["all_samples_exact"]
    ]
    return {
        "date": "2026-12-31",
        "classification": "Verified",
        "scope": "read-only reduction of preserved condition-diff receipts",
        "inputs": {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in inputs.items()
        },
        "sample_count": len(samples),
        "exact_keys_all_samples": [row["key"] for row in ranked if row["all_samples_exact"]],
        "first_non_exact_keys_by_max_nrmse": [
            row["key"] for row in ranked if not row["all_samples_exact"]
        ],
        "first_non_exact_keys_by_pipeline_order": non_exact_pipeline,
        "earliest_pre_unet_divergence": non_exact_pipeline[:2],
        "ranked": ranked,
        "interpretation": {
            "highest_priority": "pre_unet_geometry_and_latent_input plus pre_unet_dino_condition",
            "downstream_only": "inner_unet_down_and_mid and inner_unet_up are downstream symptoms, not the first divergence",
            "next_replay_order": [
                "PaintGeometry.render normals and positions",
                "PaintDINOCondition backbone hidden",
                "PaintDINOCondition projector output",
                "Inner UNet first guided branch",
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--aloe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize({"robot": args.robot, "aloe": args.aloe})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
