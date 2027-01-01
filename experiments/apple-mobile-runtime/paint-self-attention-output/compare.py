#!/usr/bin/env python3
"""Extract and compare first Paint self-attention output projections from #130."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save


LANES = {"albedo": "attn1_to_out", "material": "attn1_to_out_mr"}
TRACE = "first_spatial_all.branch_2.down_0_0_0."
WEIGHT = "down_block_0.attentions.0.transformer_blocks.0."
SHAPE = (6, 4096, 320)
VARIANTS = ("fused_fp16", "split_bias_fp16", "fused_fp32_cast_fp16")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_hash(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def verify(value, shape, key):
    if value.shape != shape or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ValueError(f"{key}: expected finite FP16 {shape}; got {value.shape}, {value.dtype}")
    return value


def write_new(path, data):
    with path.open("xb") as f:
        f.write(data)


def write_report(path, report):
    write_new(path, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


def extract(mac, iphone, weights, directory):
    directory.mkdir()
    inputs, expected = {}, {}
    with (
        safe_open(mac, framework="np") as m,
        safe_open(iphone, framework="np") as i,
        safe_open(weights, framework="np") as w,
    ):
        for lane, layer in LANES.items():
            key = TRACE + "self_" + lane + "_attention"
            a, b = [verify(f.get_tensor(key), SHAPE, key) for f in (m, i)]
            if tensor_hash(a) != tensor_hash(b):
                raise ValueError(f"{key}: the two graph inputs are not byte-identical")
            inputs[f"{lane}.attention"] = a
            for name, shape in (("weight", (320, 320)), ("bias", (320,))):
                key = f"{WEIGHT}{layer}.{name}"
                inputs[f"{lane}.{name}"] = verify(w.get_tensor(key), shape, key)
            key = TRACE + "self_" + lane + "_out"
            for platform, f in (("mac", m), ("iphone", i)):
                expected[f"{platform}.{lane}"] = verify(f.get_tensor(key), SHAPE, key)
    files = {"self-attention-output.safetensors": inputs, "graph-outputs.safetensors": expected}
    for name, arrays in files.items():
        write_new(directory / name, save(arrays))
    write_report(directory / "manifest.json", {
        "sources": {label: {"path": str(p), "sha256": file_hash(p)}
                    for label, p in (("mac_regular", mac), ("iphone", iphone), ("weights", weights))},
        "outputs": {name: {"sha256": file_hash(directory / name),
                           "tensors": {key: tensor_hash(a) for key, a in arrays.items()}}
                    for name, arrays in files.items()},
    })


def metrics(actual, reference):
    x, y = [a.astype(np.float64).ravel() for a in (actual, reference)]
    delta = x - y
    norm_x, norm_y = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    different = int(np.count_nonzero(actual.view(np.uint16) != reference.view(np.uint16)))
    return {
        "elements": int(x.size),
        "differing_fp16_elements": different,
        "bitwise_equal": different == 0,
        "nrmse": float(np.linalg.norm(delta)) / norm_y if norm_y else None,
        "cosine": float(x @ y) / (norm_x * norm_y) if norm_x and norm_y else None,
        "max_abs": float(np.max(np.abs(delta))),
    }


def compare(expected, mac, iphone, output):
    g, m, i = map(load_file, (expected, mac, iphone))
    keys = {f"{lane}.{variant}" for lane in LANES for variant in VARIANTS}
    if m.keys() != keys or i.keys() != keys or g.keys() != {f"{p}.{l}" for p in ("mac", "iphone") for l in LANES}:
        raise ValueError("Unexpected projection output keys")
    for arrays in (g, m, i):
        for key, arr in arrays.items():
            verify(arr, SHAPE, key)
    report = {"sha256": {label: file_hash(p) for label, p in
                         (("graph", expected), ("mac", mac), ("iphone", iphone))}, "lanes": {}}
    for lane in LANES:
        gm, gi = g[f"mac.{lane}"], g[f"iphone.{lane}"]
        report["lanes"][lane] = {
            "mac_graph_vs_iphone_graph": metrics(gm, gi),
            "replay": {
                variant: {
                    "mac_vs_own_graph": metrics(m[f"{lane}.{variant}"], gm),
                    "iphone_vs_own_graph": metrics(i[f"{lane}.{variant}"], gi),
                    "mac_vs_iphone": metrics(m[f"{lane}.{variant}"], i[f"{lane}.{variant}"]),
                }
                for variant in VARIANTS
            },
        }
    write_report(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, args in (("extract", ("mac", "iphone", "weights", "directory")),
                          ("compare", ("expected", "mac", "iphone", "output"))):
        action = sub.add_parser(command)
        for arg in args:
            action.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    (extract if command == "extract" else compare)(**args)


if __name__ == "__main__":
    main()
