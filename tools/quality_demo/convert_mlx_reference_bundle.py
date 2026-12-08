#!/usr/bin/env python3
"""Convert the unet_dual reference UNet subtree to a Torch-free MLX safetensors bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hy3dpaint"))

from mlx_unet import HunyuanInnerUNet  # noqa: E402
from mlx_utils import load_reference_weights_from_pytorch  # noqa: E402
from mlx_weight_bundle import REFERENCE_BUNDLE_SCHEMA, build_metadata  # noqa: E402


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flatten_tree(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            yield from flatten_tree(child, child_prefix)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from flatten_tree(child, f"{prefix}.{index}")
    else:
        yield prefix, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    args = parser.parse_args()

    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("refusing to overwrite an existing reference bundle or manifest")
    mx.set_default_device(mx.cpu)
    target_dtype = getattr(mx, args.dtype)

    # Record initial sentinel parameter ids so we export ONLY the 686 mapped unet_dual tensors.
    model = HunyuanInnerUNet()
    before_ids = {k: id(v) for k, v in flatten_tree(model.parameters())}
    mapped_count = load_reference_weights_from_pytorch(model, str(args.checkpoint))
    after = dict(flatten_tree(model.parameters()))
    exported = {
        k: v.astype(target_dtype)
        for k, v in after.items()
        if id(v) != before_ids.get(k)
    }
    if len(exported) != mapped_count:
        raise ValueError(f"exported {len(exported)} tensors != mapped {mapped_count}")

    metadata = build_metadata(
        sha256_file(args.checkpoint),
        args.dtype,
        len(exported),
        schema=REFERENCE_BUNDLE_SCHEMA,
    )
    metadata["config_sha256"] = sha256_file(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_b = None
    tmp_m = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{args.output.name}.", suffix=".safetensors",
                                         dir=args.output.parent, delete=False) as stream:
            tmp_b = Path(stream.name)
        mx.save_safetensors(str(tmp_b), exported, metadata=metadata)
        os.replace(tmp_b, args.output)
        tmp_b = None
        manifest = {
            **metadata,
            "source_checkpoint": str(args.checkpoint.resolve()),
            "config_path": str(args.config.resolve()),
            "bundle": str(args.output.resolve()),
            "bundle_sha256": sha256_file(args.output),
            "parameter_names": sorted(exported),
        }
        with tempfile.NamedTemporaryFile(prefix=f".{args.manifest.name}.", suffix=".tmp",
                                         dir=args.manifest.parent, mode="w", encoding="utf-8",
                                         delete=False) as stream:
            tmp_m = Path(stream.name)
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(tmp_m, args.manifest)
        tmp_m = None
    finally:
        for t in (tmp_b, tmp_m):
            if t is not None:
                t.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in manifest.items() if k != "parameter_names"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
