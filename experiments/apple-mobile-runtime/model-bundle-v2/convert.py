#!/usr/bin/env python3
"""Produce a fresh Mobile Model Bundle v2 from pre-existing read-only sources."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil

PROTOTYPE_COMPONENTS = {
    "dino-giant-fp16": ("dinov2-giant/model.safetensors", "dino", 0),
    "dino-giant-q8": ("dinov2-giant/model.safetensors", "dino", 8),
    "paint-reference-lean-fp32": ("mlx-bundles/paint/paint-reference-unet-fp32.safetensors", "reference", 0),
    "paint-reference-lean-fp16": ("mlx-bundles/paint/paint-reference-unet-fp32.safetensors", "reference", 0),
    "shape-dit-q8-blocks-only": ("mlx-bundles/shape/shape-dit-float16.safetensors", "shape", 8),
    "shape-dit-q4-blocks-only": ("mlx-bundles/shape/shape-dit-float16.safetensors", "shape", 4),
}
DEFAULT_COMPONENTS = tuple(PROTOTYPE_COMPONENTS)
SHAPE_CONDITIONER = "shape-conditioner-dinov2l-float16"
SHAPE_VAE = "shape-vae-decoder-float16"
DENSE_SHAPE_COMPONENTS = {
    SHAPE_CONDITIONER: ("mlx-bundles/shape/shape-conditioner-dinov2l-float16.safetensors", "shape", 0),
    SHAPE_VAE: ("mlx-bundles/shape/shape-vae-decoder-float16.safetensors", "shape", 0),
}
PAINT_INNER = "paint-inner-q8-transformers"
INNER_TENSORS = 1054
INNER_LINEARS = 480
INNER_PACKED_TENSORS = INNER_TENSORS + 2 * INNER_LINEARS
COMPONENTS = {
    **PROTOTYPE_COMPONENTS,
    **DENSE_SHAPE_COMPONENTS,
    PAINT_INNER: ("mlx-bundles/paint/paint-inner-unet-fp16.safetensors", "inner", 8),
}
POSITION_EMBEDDINGS = "embeddings.position_embeddings"
GROUP_SIZE = 64


def validate_inner_source(weights, metadata, fp16):
    if (metadata.get("schema") != "hy3d-inner-unet-mlx-v1"
            or metadata.get("layout") != "conv2d=OHWI;linear=OI;norm=channels"
            or metadata.get("dtype") != "float16"
            or metadata.get("parameter_count") != str(INNER_TENSORS)
            or len(weights) != INNER_TENSORS or POSITION_EMBEDDINGS in weights
            or any(array.dtype != fp16 or key.endswith((".scales", ".biases"))
                   for key, array in weights.items())):
        raise ValueError("expected the dense FP16 Paint Inner UNet source")


def inner_transformer(path):
    return ".attentions." in path or path.startswith("mid_attn.")


def quantized_modules(name, weights):
    """Derive the full Linear set from the unmodified source shapes."""
    _, family, bits = COMPONENTS[name]
    modules = set()
    for key, array in weights.items():
        if family == "reference" and any(segment.startswith(("attn_ref_", "attn_mv_", "attn_dino_"))
                                         or segment.endswith("_mr") for segment in key.split(".")):
            raise ValueError(f"expected a lean reference source, saw {key}")
        if not bits or not key.endswith(".weight") or array.ndim != 2:
            continue
        prefix = key.removesuffix(".weight")
        inner = family == "inner" and inner_transformer(prefix)
        if array.shape[-1] % GROUP_SIZE:
            if inner:
                raise ValueError(f"incompatible Paint transformer width: {key}")
            continue
        if (inner or (family == "dino" and key.startswith("encoder.layer."))
                or (family == "shape" and key.startswith("blocks.") and not key.endswith("moe.gate.weight"))):
            modules.add(prefix)
    if name == PAINT_INNER and len(modules) != INNER_LINEARS:
        raise ValueError(f"expected {INNER_LINEARS} Paint transformer Linears")
    if bits and not modules:
        raise ValueError(f"no eligible layers: {name}")
    return modules


def describe(path: Path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest}


def payload_metadata(name, metadata):
    return {
        **{k: v for k, v in metadata.items() if k not in {"mlx_version", "parameter_count", "dtype", "schema"}},
        "source_schema": metadata.get("schema", metadata.get("format", "safetensors")),
        "schema": "hunyuan3d.mobile.weights.v2", "component": name,
    }


def validate_conditioner(weights, metadata):
    try:
        config = json.loads(metadata.get("dinov2_config_json", "null"))
    except json.JSONDecodeError as exc:
        raise ValueError("invalid embedded DINOv2 configuration") from exc
    if not isinstance(config, dict) or not config:
        raise ValueError("missing or invalid embedded DINOv2 configuration")
    if POSITION_EMBEDDINGS not in weights:
        raise ValueError("missing Shape conditioner position embeddings")


def dino_config(source, artifacts):
    config = source.with_name("config.json").resolve(strict=True)
    if artifacts not in config.parents:
        raise ValueError("DINO config escapes artifacts")
    return config


def convert(name: str, artifacts: Path, output: Path):
    import mlx.core as mx

    relative, family, bits = COMPONENTS[name]
    source = (artifacts / relative).resolve(strict=True)
    if artifacts not in source.parents:
        raise ValueError(f"source escapes artifacts: {relative}")
    weights, metadata = mx.load(str(source), return_metadata=True)
    if family in {"reference", "shape"} and not metadata.get("schema"):
        raise ValueError(f"missing source model schema: {relative}")
    if name == SHAPE_CONDITIONER:
        validate_conditioner(weights, metadata)
    if name == PAINT_INNER:
        validate_inner_source(weights, metadata, mx.float16)

    packed = {}
    quantized = quantized_modules(name, weights)
    for key in sorted(weights):
        array = weights.pop(key)
        dtype = mx.float32 if name.endswith("fp32") or key == POSITION_EMBEDDINGS else mx.float16
        if array.dtype in (mx.float16, mx.float32, mx.bfloat16):
            array = array.astype(dtype)
        prefix = key.removesuffix(".weight")
        if key.endswith(".weight") and prefix in quantized:
            result = mx.quantize(array, bits=bits, group_size=GROUP_SIZE, mode="affine")
            mx.eval(*result)
            packed[key], packed[prefix + ".scales"], packed[prefix + ".biases"] = result
        else:
            mx.eval(array)
            packed[key] = array

    if name == PAINT_INNER and len(packed) != INNER_PACKED_TENSORS:
        raise ValueError("unexpected Paint Inner UNet tensor count")
    payload = output / f"{name}.safetensors"
    mx.save_safetensors(str(payload), packed, metadata=payload_metadata(name, metadata))
    del packed
    mx.clear_cache()
    with payload.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
    if any(header[prefix + ".weight"]["dtype"] != "U32" for prefix in quantized):
        raise RuntimeError("quantized payload is not packed")
    receipt = {
        "id": name, "payload": describe(payload),
        "source": {**describe(source), "relative_path": relative},
        "tensor_count": len(header) - 1, "tensor_layout": "safetensors",
        "precision": "float32" if name.endswith("fp32") else "float16",
        "quantization": {"scheme": "affine", "bits": bits, "group_size": GROUP_SIZE,
                         "packed_weight": "uint32", "module_paths": sorted(quantized)} if bits else None,
    }
    if family == "dino":
        config_source = dino_config(source, artifacts)
        target = output / "dino-giant.config.json"
        if not target.exists():
            shutil.copyfile(config_source, target)
        receipt["config"] = describe(target)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", choices=COMPONENTS, action="append")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve(strict=True)
    checkout = Path(__file__).resolve().parents[3]
    outputs = [args.output.absolute(), args.output.resolve()]
    protected = [artifacts, checkout / "artifacts", (checkout / "artifacts").resolve()]
    if any(root == path or root in path.parents for path in outputs for root in protected):
        parser.error("output must be outside every shared artifact directory")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("output must be a fresh directory with an existing parent")
    args.output.mkdir(exist_ok=False)
    import mlx.core as mx

    mx.set_default_device(getattr(mx, args.device))
    mx.set_cache_limit(256 * 1024 * 1024)
    manifest = {
        "schema": "hunyuan3d.mobile.model-bundle", "version": 2,
        "compatibility": {"required_formats": ["safetensors"], "optional_quantization": "mlx-affine-v1"},
        "producer": {"tool": "mlx-python", "version": version("mlx"), "device": args.device},
        "components": [],
    }
    for component in dict.fromkeys(args.component or DEFAULT_COMPONENTS):
        receipt = convert(component, artifacts, args.output)
        manifest["components"].append(receipt)
        print(f"{component}: {receipt['payload']['bytes']} bytes", flush=True)
    with (args.output / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
