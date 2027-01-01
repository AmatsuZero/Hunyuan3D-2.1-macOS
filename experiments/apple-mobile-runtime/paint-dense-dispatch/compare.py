"""Compare complete frozen Robot step 4 tensors and the three isolated fused projections."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open


def measure(candidate, reference):
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        raise ValueError("Compared tensors must share shape and dtype")
    raw = np.dtype(f"u{candidate.dtype.itemsize}")
    different = int(np.count_nonzero(candidate.view(raw) != reference.view(raw)))
    a = candidate.ravel().astype(np.float64)
    b = reference.ravel().astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite tensors")
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if not different:
        return {"elements": a.size, "different_bits": 0, "nrmse": 0.0, "cosine": 1.0}
    if not norm_a or not norm_b:
        raise ValueError("Cannot normalize a differing tensor with zero norm")
    return {"elements": a.size, "different_bits": different,
            "nrmse": float(np.linalg.norm(a - b) / norm_b),
            "cosine": float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1, 1))}


def telemetry(path, allowed_dtype, allowed_routes):
    events = []
    routes = Counter()
    for line in path.read_text().splitlines():
        if line.startswith("hy3d-addmm "):
            match = re.fullmatch(r"hy3d-addmm route=(\S+) dtype=(\S+) M=\d+ N=\d+ K=\d+ batch=\d+", line)
            if match is None or match[1] not in allowed_routes or match[2] != allowed_dtype:
                raise ValueError(f"Unexpected AddMM dispatch: {line}")
            routes[match[1]] += 1
        elif line.startswith("{"):
            events.append(json.loads(line))
    if sum(routes.values()) == 0:
        raise ValueError(f"Missing AddMM dispatch: {path}")
    branches = [e["event"] for e in events if re.fullmatch(r"step_4_branch_[0-2]_end", e["event"])]
    released = [e for e in events if e["event"] == "released"]
    if branches != [f"step_4_branch_{i}_end" for i in range(3)] or len(released) != 1 or released[0]["mlx_cache_bytes"]:
        raise ValueError(f"Incomplete or unclean replay: {path}")
    return {"routes": dict(routes), "peak_mlx_bytes": released[0]["mlx_peak_bytes"],
            "peak_sampled_phys_footprint_bytes": max(e["phys_footprint_bytes"] for e in events),
            "released_cache_bytes": released[0]["mlx_cache_bytes"]}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("saved-mac", "saved-iphone", "native", "steel-fp16", "steel-fp32", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("spatial", "self-attention"):
        parser.add_argument(f"--{name}", type=Path, nargs=3, required=True,
                            metavar=("NATIVE", "STEEL_FP16", "SAVED_IPHONE"))
    for name in ("native", "steel-fp16", "steel-fp32"):
        parser.add_argument(f"--{name}-log", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ("saved_mac", "saved_iphone", "native", "steel_fp16", "steel_fp32")}
    logs = {name: getattr(args, f"{name}_log") for name in ("native", "steel_fp16", "steel_fp32")}
    report = {"classification": "Verified", "step": 4, "replay": {}, "isolated": {}}
    with ExitStack() as stack:
        files = {name: stack.enter_context(safe_open(path, framework="numpy")) for name, path in paths.items()}
        keys = set(files["native"].keys())
        if (keys != set(files["saved_iphone"].keys()) or
                not {"model_input", "timestep", "noise_4", "guided_4"}.issubset(keys) or
                any(set(f.keys()) != keys for f in files.values())):
            raise ValueError("Frozen spatial trace schemas differ")
        for name in logs:
            allowed = {"nax-regular", "nax-thin", "nax-split-k"} if name == "native" else {"steel-regular", "steel-split-k"}
            row = telemetry(logs[name], "f32" if name == "steel_fp32" else "f16", allowed)
            row["vs_saved_iphone"] = {}
            row["different_bits_from_saved_mac"] = {}
            row["different_bits_from_steel_fp16"] = {}
            for key in sorted(keys):
                value = files[name].get_tensor(key)
                iphone = files["saved_iphone"].get_tensor(key)
                row["vs_saved_iphone"][key] = measure(value, iphone)
                for baseline, field in (("saved_mac", "different_bits_from_saved_mac"),
                                        ("steel_fp16", "different_bits_from_steel_fp16")):
                    arr = files[baseline].get_tensor(key)
                    kind = np.dtype(f"u{value.dtype.itemsize}")
                    row[field][key] = int(np.count_nonzero(value.view(kind) != arr.view(kind)))
                if key == "noise_4":
                    if value.shape[0] != 36:
                        raise ValueError("Expected 12 rows per CFG branch")
                    row["noise_by_branch_vs_saved_iphone"] = [
                        measure(value[i:i + 12], iphone[i:i + 12]) for i in (0, 12, 24)]
            if any(row["vs_saved_iphone"][k]["different_bits"] for k in ("model_input", "timestep")):
                raise ValueError("Frozen inputs or timestep differ")
            if name == "native" and any(row["different_bits_from_saved_mac"].values()):
                raise ValueError("Instrumented native control changed the saved Mac result")
            report["replay"][name] = row

    for names, inputs in (([""], args.spatial), (["albedo.", "material."], args.self_attention)):
        with ExitStack() as stack:
            native, steel, iphone = [stack.enter_context(safe_open(p, framework="numpy")) for p in inputs]
            for lane in names:
                fp16 = lane + "fused_fp16"
                fp32 = lane + "fused_fp32_cast_fp16"
                ref = iphone.get_tensor(fp16)
                report["isolated"][lane.removesuffix(".") or "spatial"] = {
                    "native_fp16": measure(native.get_tensor(fp16), ref),
                    "steel_fp16": measure(steel.get_tensor(fp16), ref),
                    "steel_fp32": measure(native.get_tensor(fp32), ref),
                }
    report["sha256"] = {str(p): digest(p) for p in dict.fromkeys(
        [*paths.values(), *logs.values(), *args.spatial, *args.self_attention])}
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
