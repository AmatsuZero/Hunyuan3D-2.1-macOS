#!/usr/bin/env python3
"""Convert the paint AutoencoderKL decoder into a checked MLX bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hy3dpaint.mlx_paint_vae import (
    convert_checkpoint,
    convert_encoder_checkpoint,
    convert_full_checkpoint,
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(checkpoint: Path, config: Path, bundle: Path, manifest: Path, *,
            dtype: str, part: str = "decoder") -> dict:
    checkpoint, config, bundle, manifest = map(Path, (checkpoint, config, bundle, manifest))
    if bundle.exists() or manifest.exists():
        raise FileExistsError("refusing to overwrite a paint VAE bundle or manifest")
    if not checkpoint.is_file() or not config.is_file():
        raise FileNotFoundError("paint VAE checkpoint and config must exist")
    mx.set_default_device(mx.cpu)
    converters = {
        "decoder": convert_checkpoint,
        "encoder": convert_encoder_checkpoint,
        "full": convert_full_checkpoint,
    }
    metadata = converters[part](checkpoint, config, bundle, dtype=dtype)
    report = {
        **metadata,
        "source_checkpoint": str(checkpoint.resolve()),
        "config": str(config.resolve()),
        "bundle": str(bundle.resolve()),
        "bundle_sha256": sha256_file(bundle),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{manifest.name}.", suffix=".tmp",
                                         dir=manifest.parent, mode="w", encoding="utf-8",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, manifest)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--part", choices=("decoder", "encoder", "full"), default="decoder")
    args = parser.parse_args()
    print(json.dumps(convert(args.checkpoint, args.config, args.bundle, args.manifest,
                             dtype=args.dtype, part=args.part), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
