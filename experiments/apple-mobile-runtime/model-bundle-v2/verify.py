#!/usr/bin/env python3
"""Verify and reload an offline v2 bundle without writing to its inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from convert import (COMPONENTS, DENSE_SHAPE_COMPONENTS, GROUP_SIZE, INNER_LINEARS,
                     INNER_PACKED_TENSORS, PAINT_INNER, POSITION_EMBEDDINGS, SHAPE_CONDITIONER,
                     describe, dino_config, inner_transformer, payload_metadata, quantized_modules,
                     validate_conditioner, validate_inner_source)


def validate_manifest(manifest):
    if (manifest["schema"] != "hunyuan3d.mobile.model-bundle" or manifest["version"] != 2
            or manifest["compatibility"] != {"required_formats": ["safetensors"],
                                            "optional_quantization": "mlx-affine-v1"}
            or not manifest["components"]):
        raise ValueError("unsupported bundle contract")
    seen = set()
    for component in manifest["components"]:
        name = component["id"]
        if name in seen or name not in COMPONENTS or component["tensor_layout"] != "safetensors":
            raise ValueError(f"duplicate or unsupported component: {name}")
        seen.add(name)
        relative, family, bits = COMPONENTS[name]
        precision = "float32" if name.endswith("fp32") else "float16"
        if component["source"]["relative_path"] != relative or component["precision"] != precision:
            raise ValueError(f"invalid source or precision: {name}")
        if (family == "dino" and not isinstance(component.get("config"), dict)
                or family != "dino" and "config" in component):
            raise ValueError(f"invalid config declaration: {name}")
        quant = component["quantization"]
        if not bits:
            if quant is not None:
                raise ValueError(f"expected a dense component: {name}")
            continue
        if (not isinstance(quant, dict) or quant.get("scheme") != "affine"
                or quant.get("bits") != bits or quant.get("group_size") != GROUP_SIZE
                or quant.get("packed_weight") != "uint32" or not quant.get("module_paths")):
            raise ValueError(f"unsupported quantization contract: {name}")
        if name == PAINT_INNER:
            if (component["source"].get("file") != Path(relative).name
                    or component.get("payload", {}).get("file") != f"{name}.safetensors"):
                raise ValueError("invalid Paint Inner UNet filename")
            paths = quant["module_paths"]
            if (component.get("tensor_count") != INNER_PACKED_TENSORS
                    or not isinstance(paths, list) or len(paths) != INNER_LINEARS
                    or not all(isinstance(path, str) and inner_transformer(path) for path in paths)
                    or len(set(paths)) != INNER_LINEARS):
                raise ValueError("invalid Paint Inner UNet tensor count or transformer paths")


def verify_modules(component, original):
    name = component["id"]
    expected = quantized_modules(name, original)
    if expected:
        paths = component["quantization"].get("module_paths")
        if (not isinstance(paths, list) or len(paths) != len(expected)
                or not all(isinstance(path, str) for path in paths) or set(paths) != expected):
            raise ValueError(f"quantized layer set differs from source: {name}")
    return expected


def verify_file(root, receipt, relative_path=None):
    bundle_file = relative_path is None
    if bundle_file:
        relative_path = receipt["file"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", relative_path):
            raise ValueError(f"invalid bundle filename: {relative_path}")
    path = (root / relative_path).resolve(strict=True)
    if root not in path.parents or not path.is_file() or (bundle_file and path.parent != root):
        raise ValueError(f"invalid file location: {relative_path}")
    if describe(path) != {key: receipt[key] for key in ("file", "bytes", "sha256")}:
        raise ValueError(f"file integrity check failed: {relative_path}")
    return path


def verify_component(mx, component, bundle, source, artifacts):
    name = component["id"]
    dense_shape = name in DENSE_SHAPE_COMPONENTS
    payload = verify_file(bundle, component["payload"])
    if "config" in component:
        verify_file(bundle, component["config"])
        config_source = dino_config(source, artifacts)
        if describe(config_source)["sha256"] != component["config"]["sha256"]:
            raise ValueError(f"DINO configuration differs from source: {name}")
    weights, metadata = mx.load(str(payload), return_metadata=True)
    if (metadata.get("schema") != "hunyuan3d.mobile.weights.v2" or metadata.get("component") != name
            or len(weights) != component["tensor_count"]):
        raise ValueError(f"invalid payload metadata: {name}")
    if dense_shape or name == PAINT_INNER:
        original, source_metadata = mx.load(str(source), return_metadata=True)
        if name == PAINT_INNER:
            validate_inner_source(original, source_metadata, mx.float16)
        if not source_metadata.get("schema") or metadata != payload_metadata(name, source_metadata):
            raise ValueError(f"payload metadata differs from source: {name}")
    else:
        original = mx.load(str(source))
    if name == SHAPE_CONDITIONER:
        validate_conditioner(weights, metadata)

    quant = component["quantization"]
    packed = verify_modules(component, original)
    sidecars = {f"{prefix}.{suffix}" for prefix in packed for suffix in ("scales", "biases")}
    if set(weights) != set(original) | sidecars:
        raise ValueError(f"unexpected tensor key set: {name}")

    for key, array in original.items():
        reloaded = weights[key]
        prefix = key.removesuffix(".weight")
        if key.endswith(".weight") and prefix in packed:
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
    validate_manifest(manifest)

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    checked = {}
    for component in manifest["components"]:
        receipt = component["source"]
        relative = receipt["relative_path"]
        if relative not in checked:
            checked[relative] = (verify_file(artifacts, receipt, relative), receipt)
        source, previous_receipt = checked[relative]
        if receipt != previous_receipt:
            raise ValueError(f"inconsistent source receipts: {relative}")
        result = verify_component(mx, component, bundle, source, artifacts)
        mx.clear_cache()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
