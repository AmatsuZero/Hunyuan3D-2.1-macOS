"""Validate the opt-in Robot step-4 Reference and Multiview trace."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open


PREFIX = "first_spatial_all.branch_2.down_0_0_0."
REF = (
    "reference_input", "reference_q", "reference_k", "reference_albedo_v",
    "reference_material_v", "reference_albedo_sdpa", "reference_material_sdpa",
    "reference_albedo_out", "reference_material_out",
)
MV = (
    "multiview_q", "multiview_k", "multiview_v", "multiview_q_rotary",
    "multiview_k_rotary", "multiview_sdpa", "multiview_out",
)
TRACE = {PREFIX + name for name in REF + MV}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, manifest):
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if digest(directory / name) != sha:
            raise ValueError(f"Hash mismatch: {directory / name}")


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view("u1"), b.view("u1"))


def measure(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != np.float16:
        raise ValueError("Expected matching FP16 tensor signatures")
    x, y = a.ravel(), b.ravel()
    error = norm_x = norm_y = dot = max_abs = 0.0
    different = 0
    for i in range(0, x.size, 262144):
        p, q = x[i:i + 262144], y[i:i + 262144]
        different += int(np.count_nonzero(p.view("u2") != q.view("u2")))
        p, q = p.astype(np.float64), q.astype(np.float64)
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("Non-finite attention trace")
        d = p - q
        error += float(d @ d)
        norm_x += float(p @ p)
        norm_y += float(q @ q)
        dot += float(p @ q)
        max_abs = max(max_abs, float(np.max(np.abs(d))))
    return {
        "shape": list(a.shape), "elements": a.size, "different_bits_elements": different,
        "nrmse": (error / norm_x) ** 0.5 if norm_x else None,
        "cosine": dot / (norm_x * norm_y) ** 0.5 if norm_x and norm_y else None,
        "max_abs": max_abs,
    }


def device_run(capture, trace):
    run = capture.parent
    verify(capture, capture / "result.sha256")
    for name in ("fixture", "fixture-readback"):
        verify(run / name, run / "fixture.sha256")
    receipt = json.loads((capture / "receipt.json").read_text())
    expected = {
        "runID": run.name.removeprefix("device-"), "status": "success", "reason": "completed",
        "frozenStep": 4, "traceFirstSpatialTransformerBranch": 2, "traceFirstResNet": False,
        "traceSpatialProjInAll": True, "substituteFirstSpatialProjIn": True,
        "substituteFirstSelfAttentionQKV": True,
        "selfAttentionQKVDonorSHA256": digest(run / "fixture-readback/self-attention-qkv.safetensors"),
    }
    if (any(receipt.get(k) != v for k, v in expected.items())
        or receipt.get("traceFirstReferenceMultiview", False) is not trace):
        raise ValueError(f"Unexpected terminal receipt: {capture}")
    records = [json.loads(line) for line in (capture / "telemetry.jsonl").read_text().splitlines()]
    branches = [r["label"] for r in records if re.fullmatch(r"step_4_branch_[012]_end", r["label"])]
    if (branches != [f"step_4_branch_{i}_end" for i in range(3)]
        or any(r["didReceiveMemoryWarning"] for r in records)
        or records[-1]["label"] != "released" or records[-1]["mlxCacheBytes"] != 0):
        raise ValueError(f"Incomplete branch or cleanup telemetry: {capture}")
    return expected["runID"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mac-control", "mac-trace", "iphone-control", "iphone-trace", "prior-mac", "prior-iphone", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    for path in (args.mac_control, args.mac_trace, args.prior_mac):
        verify(path, path / "output.sha256")
    verify(args.prior_iphone, args.prior_iphone / "result.sha256")
    run_ids = {"control": device_run(args.iphone_control, False), "trace": device_run(args.iphone_trace, True)}
    inputs = args.iphone_trace.parent / "fixture-readback"
    shared_inputs = ("conditions.safetensors", "frozen-trajectory.safetensors",
                     "first-spatial-proj-in.safetensors", "self-attention-qkv.safetensors", "assets.json")
    input_hashes = {name: digest(inputs / name) for name in shared_inputs}
    for run in (args.iphone_control, args.prior_iphone):
        if any(digest(run.parent / "fixture-readback" / n) != digest(inputs / n) for n in shared_inputs):
            raise ValueError(f"Device fixture differs outside trace flag: {run}")
    tensors = {
        "mac_control": args.mac_control / "frozen-step.safetensors",
        "mac_trace": args.mac_trace / "frozen-step.safetensors",
        "iphone_control": args.iphone_control / "output/frozen-step.safetensors",
        "iphone_trace": args.iphone_trace / "output/frozen-step.safetensors",
        "prior_mac": args.prior_mac / "frozen-step.safetensors",
        "prior_iphone": args.prior_iphone / "output/frozen-step.safetensors",
    }
    comparisons = {}
    with ExitStack() as stack:
        runs = {name: stack.enter_context(safe_open(path, framework="np")) for name, path in tensors.items()}
        qkv = stack.enter_context(safe_open(inputs / "self-attention-qkv.safetensors", framework="np"))
        proj = stack.enter_context(safe_open(inputs / "first-spatial-proj-in.safetensors", framework="np"))
        for platform in ("mac", "iphone"):
            control, trace, prior = (runs[name] for name in (
                platform + "_control", platform + "_trace", "prior_" + platform))
            keys = set(control.keys())
            if len(keys) != 46 or set(trace.keys()) != (keys | TRACE) or keys & TRACE or set(prior.keys()) != keys:
                raise ValueError(f"Unexpected trace scope: {platform}")
            for key in keys:
                if not exact(control.get_tensor(key), trace.get_tensor(key)):
                    raise ValueError(f"Trace changed {platform} output: {key}")
            for key in qkv.keys():
                if not exact(qkv.get_tensor(key), trace.get_tensor(PREFIX + f"self_{key}_consumed")):
                    raise ValueError(f"{platform} did not consume Q/K/V donor: {key}")
            for i in range(3):
                key = f"first_spatial_all.branch_{i}.down_0_0_0.proj_in_consumed"
                if not exact(proj.get_tensor("proj_in"), trace.get_tensor(key)):
                    raise ValueError(f"{platform} did not consume spatial donor: {key}")
            changed = [k for k in sorted(keys) if not exact(control.get_tensor(k), prior.get_tensor(k))]
            comparisons[platform] = {"trace_vs_control_exact_tensors": len(keys), "control_vs_prior_changed_keys": changed}
        mac, iphone = runs["mac_trace"], runs["iphone_trace"]
        fields = {n: PREFIX + n for n in REF + MV + (
            "norm1", "reference_attention_delta", "multiview_attention_delta",
            "self_albedo_attention", "self_material_attention",
        )} | {"guided_4": "guided_4", "noise_4": "noise_4"}
        differences = {label: measure(mac.get_tensor(k), iphone.get_tensor(k)) for label, k in fields.items()}
    with args.output.open("x") as stream:
        json.dump({
            "classification": "Verified", "device_uuids": run_ids, "within_platform": comparisons,
            "input_sha256": input_hashes, "capture_sha256": {k: digest(p) for k, p in tensors.items()},
            "mac_vs_iphone": differences,
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
