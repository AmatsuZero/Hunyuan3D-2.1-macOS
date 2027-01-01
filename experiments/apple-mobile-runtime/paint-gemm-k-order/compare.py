"""Compare full-size FP16 outputs with pinned Swift controls and an independent oracle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--spatial", type=Path, nargs=3, required=True, metavar=("INPUT", "MAC", "IPHONE"))
parser.add_argument("--attention", type=Path, nargs=3, required=True, metavar=("INPUT", "MAC", "IPHONE"))
parser.add_argument("--prior-spatial-oracle", type=Path)
args = parser.parse_args()
out = args.output
raw = {"proj-in": args.spatial, "self-attention-output": args.attention}

def hash_path(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def compare(left, right):
    if left.dtype != np.float16 or right.dtype != np.float16 or left.shape != right.shape:
        raise ValueError("Expected matched FP16 output arrays")
    a, b = (x.reshape(-1) for x in (left, right))
    n, error, energy_a, energy_b, dot, max_abs = 0, 0., 0., 0., 0., 0.
    for start in range(0, a.size, 256 * 1024):
        u, v = (x[start:start+256*1024] for x in (a,b))
        n += int(np.count_nonzero(u.view(np.uint16) != v.view(np.uint16)))
        x, y = u.astype(np.float64), v.astype(np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Nonfinite projection")
        diff = x - y
        error += float(diff @ diff)
        energy_a += float(x @ x)
        energy_b += float(y @ y)
        dot += float(x @ y)
        max_abs = max(max_abs, float(np.max(np.abs(diff))))
    return {"elements": int(a.size), "bit_differences": n, "max_abs": max_abs, "nrmse": np.sqrt(error / energy_b),
            "cosine": dot / np.sqrt(energy_a * energy_b)}

report = {"classification": "Verified", "reference": "NumPy float64 matmul plus bias; rounded once to FP16",
          "scope": "offline projection only, using pinned saved Swift controls; no new phone replay", "datasets": {}}
for dataset, (fixture, mac_path, ios_path) in raw.items():
    inputs, mac, ios = (load_file(str(p)) for p in (fixture, mac_path, ios_path))
    info = { "inputs": {str(p): hash_path(p) for p in (fixture, mac_path, ios_path)}, "lanes": {} }
    report["datasets"][dataset] = info
    prefix = {"spatial": ""} if "norm" in inputs else {"albedo": "albedo.", "material": "material."}
    for lane, key in prefix.items():
        x = inputs["norm" if lane == "spatial" else key + "attention"]
        weight, bias = inputs[key+"weight"], inputs[key+"bias"]
        x2 = x.reshape(-1, x.shape[-1])
        oracle = np.empty_like(x2)
        w, b = weight.astype(np.float64), bias.astype(np.float64)
        for start in range(0, len(x2), 1024):
            oracle[start:start+1024] = x2[start:start+1024].astype(np.float64) @ w.T + b
        oracle = oracle.reshape(x.shape)
        oracle_path = out / f"{lane}-fp64-rounded.safetensors"
        if oracle_path.exists():
            raise ValueError(f"Refusing overwrite: {oracle_path}")
        save_file({"output": oracle}, str(oracle_path))
        baseline_mac, baseline_ios = mac[key+"fused_fp16"], ios[key+"fused_fp16"]
        result = {"oracle_sha256": hash_path(oracle_path), "prior_mac_vs_iphone": compare(baseline_mac, baseline_ios),
                  "mac_vs_oracle": compare(baseline_mac, oracle), "iphone_vs_oracle": compare(baseline_ios, oracle), "variants": {}}
        if lane == "spatial" and args.prior_spatial_oracle:
            prior_ref = load_file(str(args.prior_spatial_oracle))
            result["previous_oracle_check"] = compare(oracle, next(iter(prior_ref.values())))
            if result["previous_oracle_check"]["max_abs"] != 0:
                raise ValueError("Independent reference does not reproduce prior Float64 oracle")
        variants = sorted(out.glob(f"{dataset}-tf32-*/{lane}-*.safetensors"))
        modes = ["native", "full-wide"] + [f"k{k}-{reverse}" for k in (16, 32, 64, 80, 160) for reverse in (0, 1)]
        expected = {out / f"{dataset}-tf32-{tf32}/{lane}-{mode}.safetensors" for tf32 in (0, 1) for mode in modes}
        if set(variants) != expected:
            raise ValueError(f"Incomplete variant matrix for {lane}")
        for path in variants:
            a = load_file(str(path))["output"]
            result["variants"][str(path.relative_to(out))] = {
                "sha256": hash_path(path), "vs_oracle": compare(a, oracle),
                "vs_saved_mac": compare(a, baseline_mac), "vs_saved_iphone": compare(a, baseline_ios)}
        info["lanes"][lane] = result
(out / "comparison.json").open("x").write(json.dumps(report, indent=2, allow_nan=False) + "\n")
