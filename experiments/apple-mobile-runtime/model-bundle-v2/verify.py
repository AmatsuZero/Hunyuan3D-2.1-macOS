#!/usr/bin/env python3
"""Verify and reload an offline v2 bundle without writing to its inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from convert import (DENSE_SHAPE_COMPONENTS, POSITION_EMBEDDINGS, SHAPE_CONDITIONER,
                     describe, payload_metadata, validate_conditioner)


def verify_file(root, receipt, relative_path):
    path = (root / relative_path).resolve(strict=True)
    if root not in path.parents or describe(path) != {key: receipt[key] for key in ("file", "bytes", "sha256")}:
        raise ValueError(f"file integrity check failed: {relative_path}")
    return path


def verify_component(mx, component, bundle, source):
    name = component["id"]
    dense_shape = name in DENSE_SHAPE_COMPONENTS
    if dense_shape and (component["quantization"] is not None or component["precision"] != "float16"
                        or component["source"]["relative_path"] != DENSE_SHAPE_COMPONENTS[name][0]):
        raise ValueError(f"invalid dense Shape component declaration: {name}")
    payload = verify_file(bundle, component["payload"], component["payload"]["file"])
    if "config" in component:
        verify_file(bundle, component["config"], component["config"]["file"])
    weights, metadata = mx.load(str(payload), return_metadata=True)
    if (metadata.get("schema") != "hunyuan3d.mobile.weights.v2" or metadata.get("component") != name
            or len(weights) != component["tensor_count"]):
        raise ValueError(f"invalid payload metadata: {name}")
    if dense_shape:
        original, source_metadata = mx.load(str(source), return_metadata=True)
        if not source_metadata.get("schema") or metadata != payload_metadata(name, source_metadata):
            raise ValueError(f"dense Shape payload metadata differs from source: {name}")
    else:
        original = mx.load(str(source))
    if name == SHAPE_CONDITIONER:
        validate_conditioner(weights, metadata)

    quant = component["quantization"]
    packed = set(quant["module_paths"]) if quant else set()
    if quant and (quant["scheme"] != "affine" or quant["group_size"] != 64
                  or quant["packed_weight"] != "uint32" or quant["bits"] not in (4, 8)
                  or not packed or len(packed) != len(quant["module_paths"])):
        raise ValueError(f"unsupported quantization contract: {name}")
    if any(prefix + ".weight" not in original for prefix in packed):
        raise ValueError(f"packed layer missing from source: {name}")
    sidecars = {f"{prefix}.{suffix}" for prefix in packed for suffix in ("scales", "biases")}
    if set(weights) != set(original) | sidecars:
        raise ValueError(f"unexpected tensor key set: {name}")

    for key, array in original.items():
        reloaded = weights[key]
        prefix = key.removesuffix(".weight")
        if key.endswith(".weight") and prefix in packed:
            if name.startswith("shape-") and (not prefix.startswith("blocks.") or prefix.endswith("moe.gate")):
                raise ValueError(f"packed sensitive Shape tensor: {key}")
            rows, width = array.shape
            scales = weights[prefix + ".scales"]
            biases = weights[prefix + ".biases"]
            if (reloaded.dtype != mx.uint32 or reloaded.shape != (rows, width * quant["bits"] // 32)
                    or scales.shape != (rows, width // quant["group_size"]) or biases.shape != scales.shape
                    or scales.dtype != mx.float16 or biases.dtype != mx.float16):
                raise ValueError(f"invalid affine tensor layout: {key}")
        else:
            expected = mx.float32 if name.endswith("fp32") or key == POSITION_EMBEDDINGS else mx.float16
            if array.dtype not in (mx.float16, mx.float32, mx.bfloat16):
                expected = array.dtype
            if reloaded.shape != array.shape or reloaded.dtype != expected:
                raise ValueError(f"invalid dense tensor layout: {key}")

    if packed:
        prefix = min(packed)
        array = original[prefix + ".weight"].astype(mx.float16)
        x = mx.sin(mx.arange(array.shape[-1], dtype=mx.float32)).astype(mx.float16)[None, :]
        expected = (x @ array.T).astype(mx.float32)
        result = mx.quantized_matmul(
            x, weights[prefix + ".weight"], weights[prefix + ".scales"], weights[prefix + ".biases"],
            transpose=True, bits=quant["bits"], group_size=quant["group_size"], mode="affine",
        ).astype(mx.float32)
        nrmse = mx.sqrt(mx.mean((result - expected) ** 2) / mx.mean(expected ** 2)).item()
        if not 0 <= nrmse < {4: 0.25, 8: 0.04}[quant["bits"]]:
            raise ValueError(f"packed Linear smoke test failed: {name}, NRMSE={nrmse}")
        probe = {"tensor": prefix + ".weight", "linear_nrmse": nrmse}
    else:
        key = POSITION_EMBEDDINGS if name == SHAPE_CONDITIONER else min(
            key for key, array in original.items() if array.ndim >= 2)
        expected = original[key].astype(weights[key].dtype)
        if not mx.all(expected == weights[key]).item():
            raise ValueError(f"dense tensor smoke test failed: {name}")
        probe = {"tensor": key, "matches_cast_source": True}

    return {"component": name, "payload_bytes": payload.stat().st_size, "tensors": len(weights),
            "packed_linears": len(packed), "probe": probe}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    artifacts = args.artifacts.resolve(strict=True)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (manifest["schema"] != "hunyuan3d.mobile.model-bundle" or manifest["version"] != 2
            or manifest["compatibility"] != {"required_formats": ["safetensors"],
                                            "optional_quantization": "mlx-affine-v1"}
            or not manifest["components"]):
        raise ValueError("unsupported bundle contract")

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    checked = {}
    seen = set()
    for component in manifest["components"]:
        name = component["id"]
        if name in seen or component["tensor_layout"] != "safetensors":
            raise ValueError(f"duplicate or unsupported component: {name}")
        seen.add(name)
        receipt = component["source"]
        relative = receipt["relative_path"]
        if relative not in checked:
            checked[relative] = (verify_file(artifacts, receipt, relative), receipt)
        source, previous_receipt = checked[relative]
        if receipt != previous_receipt:
            raise ValueError(f"inconsistent source receipts: {relative}")
        result = verify_component(mx, component, bundle, source)
        mx.clear_cache()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
