"""Validate the Robot step-4 matched-QKV SDPA experiment from archived runs."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open


PREFIX = "first_spatial_all.branch_2.down_0_0_0."
FIELDS = {name: PREFIX + name for name in (
    "self_albedo_attention", "self_material_attention", "self_albedo_out",
    "self_material_out", "self_attention_delta", "reference_attention_delta",
    "multiview_attention_delta", "feed_forward_delta", "proj_out",
)} | {"guided_4": "guided_4"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, manifest):
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if digest(directory / name) != sha:
            raise ValueError(f"Hash mismatch: {directory / name}")


def dispatch(path, mode, backend, rows):
    pattern = (
        rf"HY3D_PAINT_SDPA_DISPATCH mode={mode} backend={backend} "
        rf"kernel=(steel_attention_float16_bq{rows}_bk32_bd64_bv64_wm4_wn1_maskfloat16) "
        r"arch_gen=([0-9]+)"
    )
    lines = [line for line in path.read_text().splitlines()
             if line.startswith("HY3D_PAINT_SDPA_DISPATCH ")]
    if len(lines) != 30 or not all(re.fullmatch(pattern, line) for line in lines):
        raise ValueError(f"Unexpected dispatch trace: {path}")
    first = re.fullmatch(pattern, lines[0])
    return {"mode": mode, "backend": backend, "kernel": first[1],
            "architecture_generation": int(first[2]), "calls": len(lines), "sha256": digest(path)}


def bits(x):
    return x.view(f"u{x.itemsize}")


def exact(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(bits(x), bits(y))


def metrics(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("Different tensor shape or dtype")
    mismatches = int(np.count_nonzero(bits(x) != bits(y)))
    a, b = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite tensor")
    denom = np.linalg.norm(a)
    return {"elements": x.size, "different_bits_elements": mismatches,
            "nrmse": float(np.linalg.norm(a - b) / denom) if denom else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mac-auto", "mac-regular", "iphone-auto", "prior-mac", "prior-iphone", "donor", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    a, b, i = args.mac_auto, args.mac_regular, args.iphone_auto
    for run in (a, b, args.prior_mac):
        verify(run, run / "output.sha256")
    for run in (i, args.prior_iphone):
        verify(run, run / "result.sha256")
        for kind in ("fixture", "fixture-readback"):
            verify(run.parent / kind, run.parent / "fixture.sha256")
    for name in ("conditions.safetensors", "frozen-trajectory.safetensors", "assets.json",
                 "first-spatial-proj-in.safetensors", "self-attention-qkv.safetensors"):
        if digest(i.parent / "fixture-readback" / name) != digest(args.prior_iphone.parent / "fixture-readback" / name):
            raise ValueError(f"iPhone replay input changed: {name}")
    receipt = json.loads((i / "receipt.json").read_text())
    run_id = i.parent.name.removeprefix("device-")
    donor_hash = digest(args.donor)
    if (receipt["status"] != "success" or receipt["runID"] != run_id or receipt["frozenStep"] != 4
        or receipt["traceFirstSpatialTransformerBranch"] != 2 or not receipt["substituteFirstSpatialProjIn"]
        or not receipt["substituteFirstSelfAttentionQKV"] or receipt["selfAttentionQKVDonorSHA256"] != donor_hash):
        raise ValueError("Unexpected iPhone terminal receipt")
    records = [json.loads(line) for line in (i / "telemetry.jsonl").read_text().splitlines()]
    branches = [r["label"] for r in records if re.fullmatch(r"step_4_branch_[012]_end", r["label"])]
    if (len(branches) != 3 or branches != [f"step_4_branch_{n}_end" for n in range(3)]
        or any(r["didReceiveMemoryWarning"] for r in records)
        or records[-1]["label"] != "released" or records[-1]["mlxCacheBytes"] != 0):
        raise ValueError("Unexpected iPhone branch/cleanup telemetry")
    traces = {"mac_auto": dispatch(a / "run.stderr", "auto", "nax", 64),
              "mac_regular": dispatch(b / "run.stderr", "regular", "regular", 32),
              "iphone_auto": dispatch(i / "sdpa-dispatch.log", "auto", "regular", 32)}
    paths = {"mac_auto": a / "frozen-step.safetensors", "mac_regular": b / "frozen-step.safetensors",
             "iphone_auto": i / "output/frozen-step.safetensors",
             "prior_mac": args.prior_mac / "frozen-step.safetensors",
             "prior_iphone": args.prior_iphone / "output/frozen-step.safetensors"}
    with ExitStack() as stack:
        t = {k: stack.enter_context(safe_open(p, framework="np")) for k, p in paths.items()}
        donor = stack.enter_context(safe_open(args.donor, framework="np"))
        if len(donor.keys()) != 6:
            raise ValueError("Expected both streams' Q/K/V")
        for run in ("mac_auto", "mac_regular", "iphone_auto"):
            for name in donor.keys():
                if not exact(donor.get_tensor(name), t[run].get_tensor(PREFIX + f"self_{name}_consumed")):
                    raise ValueError(f"Consumed Q/K/V differs from donor: {run} {name}")
        counts = {}
        for current, previous in (("mac_auto", "prior_mac"), ("iphone_auto", "prior_iphone")):
            keys = set(t[current].keys())
            if keys != set(t[previous].keys()) or not all(exact(t[current].get_tensor(k), t[previous].get_tensor(k)) for k in keys):
                raise ValueError(f"Default replay does not reproduce #129: {current}")
            counts[current] = len(keys)
        comparisons = {
            f"{x}_vs_{y}": {label: metrics(t[x].get_tensor(key), t[y].get_tensor(key)) for label, key in FIELDS.items()}
            for x, y in (("mac_auto", "iphone_auto"), ("mac_regular", "iphone_auto"), ("mac_auto", "mac_regular"))
        }
    result = {"classification": "Verified", "scope": "Robot frozen step 4, CFG branch 2, both streams matched FP16 Q/K/V",
              "device_uuid": run_id, "zero_memory_warnings": True, "cache_bytes_after_release": 0,
              "completed_branches": branches, "dispatch": traces, "auto_exact_tensors_vs_pr129": counts,
              "sha256": {k: digest(p) for k, p in paths.items()} | {"donor": donor_hash, "iphone_receipt": digest(i / "receipt.json")},
              "comparisons": comparisons}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
