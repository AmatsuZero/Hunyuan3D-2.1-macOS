"""Validate a frozen Robot step 4 matrix and its matched-input Q/K/V screen."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open

VARIANTS = ("native", "addmm", "matmul", "both", "matched-native", "matched-matmul")
ROUTE = re.compile(r"hy3d-(addmm|matmul) route=(\S+) dtype=(\S+) M=(\d+) N=(\d+) K=(\d+) batch=(\d+)")
FROZEN = ("model_input", "timestep")
BOUNDARY = "first_spatial_all.branch_2.down_0_0_0."


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measure(value, ref):
    if value.shape != ref.shape or value.dtype != ref.dtype:
        raise ValueError("Tensor shape/dtype differs")
    kind = np.dtype(f"u{value.dtype.itemsize}")
    n, distance, ref_norm, value_norm, dot = 0, 0., 0., 0., 0.
    for start in range(0, value.size, 1 << 18):
        x = value.reshape(-1)[start:start + (1 << 18)]
        y = ref.reshape(-1)[start:start + (1 << 18)]
        n += int(np.count_nonzero(x.view(kind) != y.view(kind)))
        x, y = x.astype(np.float64), y.astype(np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite tensor")
        delta = x - y
        distance += np.dot(delta, delta)
        ref_norm += np.dot(y, y)
        value_norm += np.dot(x, x)
        dot += np.dot(x, y)
    if n and not (ref_norm and value_norm):
        raise ValueError("Cannot normalize a differing zero tensor")
    return {"elements": value.size, "different_bits": n,
            "nrmse": float(np.sqrt(distance / ref_norm)) if n else 0.,
            "cosine": float(np.clip(dot / np.sqrt(ref_norm * value_norm), -1, 1)) if n else 1.}


def telemetry(directory, variant):
    receipt = json.loads((directory / "guard.run.json").read_text())
    if receipt["status"] != "completed" or receipt["exit_code"] != 0:
        raise ValueError(f"Missing successful guard receipt for {variant}")
    lines = (directory / "dispatch.log").read_text().splitlines()
    events, counts = [], Counter()
    for line in lines:
        if line.startswith("{"):
            events.append(json.loads(line))
        if line.startswith(("hy3d-addmm ", "hy3d-matmul ")):
            match = ROUTE.fullmatch(line)
            if match is None:
                raise ValueError(f"Invalid dispatch: {line}")
            op, route, dtype = match.groups()[:3]
            counts[op, dtype, route] += 1
    for op in ("addmm", "matmul"):
        routes = {route for (kind, dtype, route) in counts if kind == op and dtype == "f16"}
        forced = variant == "both" or variant.removeprefix("matched-") == op
        if (not routes or (forced and any(not route.startswith("steel-") for route in routes))
                or (not forced and not any(route.startswith("nax-") for route in routes))):
            raise ValueError(f"Wrong routes for {variant}/{op}: {routes}")
    branches = [e["event"] for e in events if re.fullmatch(r"step_4_branch_[0-2]_end", e["event"])]
    releases = [e for e in events if e["event"] == "released"]
    if branches != [f"step_4_branch_{i}_end" for i in range(3)] or len(releases) != 1 or releases[0]["mlx_cache_bytes"]:
        raise ValueError(f"Incomplete or unclean replay for {variant}")
    return {"routes": {"/".join(key): number for key, number in sorted(counts.items())},
            "branches": branches, "peak_mlx_bytes": releases[0]["mlx_peak_bytes"],
            "peak_sampled_phys_footprint_bytes": max(e["phys_footprint_bytes"] for e in events),
            "released_cache_bytes": releases[0]["mlx_cache_bytes"]}


def compare(actual, reference, keys):
    return {key: measure(actual.get_tensor(key), reference.get_tensor(key)) for key in sorted(keys)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "plain-mac", "plain-iphone", "matched-mac", "matched-iphone", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    arg = cli.parse_args()
    refs = {"plain": (arg.plain_mac, arg.plain_iphone), "matched": (arg.matched_mac, arg.matched_iphone)}
    report = {"classification": "Verified", "step": 4, "sample": "Robot", "runs": {},
              "references": {key: {"mac": digest(pair[0]), "iphone": digest(pair[1])}
                             for key, pair in refs.items()}}
    for variant in VARIANTS:
        directories = [p for p in arg.evidence.glob(f"{variant}-paint-matmul-*")
                       if (p / "frozen-step.safetensors").is_file()]
        if len(directories) != 1:
            raise ValueError(f"Expected exactly one completed output for {variant}")
        directory, = directories
        path = directory / "frozen-step.safetensors"
        matched = variant.startswith("matched-")
        macpath, iphonepath = refs["matched" if matched else "plain"]
        run = {"directory": directory.name, "sha256": digest(path), **telemetry(directory, variant)}
        with ExitStack() as stack:
            actual, mac, iphone = [stack.enter_context(safe_open(p, framework="numpy"))
                                   for p in (path, macpath, iphonepath)]
            keys = set(actual.keys())
            if keys != set(mac.keys()) or keys != set(iphone.keys()) or len(keys) != (40 if matched else 10):
                raise ValueError(f"Wrong trace schema for {variant}")
            run["vs_mac"] = compare(actual, mac, keys)
            run["vs_iphone"] = compare(actual, iphone, keys)
            if any(run["vs_iphone"][k]["different_bits"] for k in FROZEN):
                raise ValueError("Frozen operands or timestep differ")
            if variant.endswith("native") and any(r["different_bits"] for r in run["vs_mac"].values()):
                raise ValueError(f"Native control does not reproduce the Mac trace: {variant}")
            if matched:
                for lane in ("albedo", "material"):
                    if run["vs_iphone"][BOUNDARY + f"self_{lane}_input"]["different_bits"]:
                        raise ValueError("Input to Q/K/V differs from the saved iPhone trace")
            noise, ref_noise = actual.get_tensor("noise_4"), iphone.get_tensor("noise_4")
            if noise.shape[0] != 36:
                raise ValueError("Expected 12 rows per CFG branch")
            run["noise_by_branch_vs_iphone"] = [
                measure(noise[i:i + 12], ref_noise[i:i + 12]) for i in (0, 12, 24)]
        report["runs"][variant] = run
    with arg.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
