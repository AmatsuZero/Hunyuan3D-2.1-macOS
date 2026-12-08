"""Torch-free MLX decoder for the paint AutoencoderKL.

The converter imports Torch only while building a checked safetensors bundle.
Runtime loading and decoding use MLX and NumPy only.
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

BUNDLE_SCHEMA = "hy3d-paint-vae-decoder-mlx-v1"
LAYOUT = "conv2d=OHWI;linear=OI;norm=channels;activation=silu"
_REQUIRED_CONFIG = {
    "in_channels": 3, "out_channels": 3, "latent_channels": 4,
    "block_out_channels": [128, 256, 512, 512], "layers_per_block": 2,
    "norm_num_groups": 32, "act_fn": "silu",
}


def _sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _config(path: str | Path) -> tuple[dict, str]:
    path = Path(path)
    config = json.loads(path.read_text())
    for name, expected in _REQUIRED_CONFIG.items():
        if config.get(name) != expected:
            raise ValueError(f"unsupported paint VAE {name}: {config.get(name)!r}")
    if config.get("mid_block_add_attention", True) is not True:
        raise ValueError("paint VAE decoder requires its mid attention block")
    return config, _sha256(path)


def _expected_names() -> set[str]:
    names = {"post_quant_conv.weight", "post_quant_conv.bias",
             "decoder.conv_in.weight", "decoder.conv_in.bias",
             "decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias",
             "decoder.conv_out.weight", "decoder.conv_out.bias"}
    for block in range(4):
        for resnet in range(3):
            base = f"decoder.up_blocks.{block}.resnets.{resnet}"
            names.update(f"{base}.{part}.{field}" for part in ("norm1", "norm2")
                         for field in ("weight", "bias"))
            names.update(f"{base}.{part}.{field}" for part in ("conv1", "conv2")
                         for field in ("weight", "bias"))
        if block in (2, 3):
            base = f"decoder.up_blocks.{block}.resnets.0"
            names.update(f"{base}.conv_shortcut.{field}" for field in ("weight", "bias"))
        if block < 3:
            names.update(f"decoder.up_blocks.{block}.upsamplers.0.conv.{field}"
                         for field in ("weight", "bias"))
    for resnet in range(2):
        base = f"decoder.mid_block.resnets.{resnet}"
        names.update(f"{base}.{part}.{field}" for part in ("norm1", "norm2")
                     for field in ("weight", "bias"))
        names.update(f"{base}.{part}.{field}" for part in ("conv1", "conv2")
                     for field in ("weight", "bias"))
    base = "decoder.mid_block.attentions.0"
    names.update(f"{base}.{part}.{field}" for part in ("group_norm",)
                 for field in ("weight", "bias"))
    names.update(f"{base}.{part}.{field}" for part in ("query", "key", "value", "proj_attn")
                 for field in ("weight", "bias"))
    return names


EXPECTED_NAMES = frozenset(_expected_names())


def _dtype_name(value: mx.array) -> str:
    return str(value.dtype).removeprefix("mlx.core.")


def _metadata(source_sha256: str, config_sha256: str, dtype: str, count: int) -> dict[str, str]:
    return {"schema": BUNDLE_SCHEMA, "source_sha256": source_sha256,
            "config_sha256": config_sha256, "mlx_version": version("mlx"),
            "dtype": dtype, "parameter_count": str(count), "layout": LAYOUT}


def _validate_metadata(metadata: dict[str, str], source_sha256=None, config_sha256=None,
                       expected_dtype=None) -> None:
    if metadata.get("schema") != BUNDLE_SCHEMA or metadata.get("layout") != LAYOUT:
        raise ValueError("paint VAE bundle schema/layout mismatch")
    if metadata.get("mlx_version") != version("mlx"):
        raise ValueError("paint VAE bundle mlx_version mismatch")
    for name, value in (("source_sha256", metadata.get("source_sha256", "")),
                        ("config_sha256", metadata.get("config_sha256", ""))):
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"invalid {name}")
    if source_sha256 is not None and metadata["source_sha256"] != source_sha256:
        raise ValueError("source_sha256 mismatch")
    if config_sha256 is not None and metadata["config_sha256"] != config_sha256:
        raise ValueError("config_sha256 mismatch")
    if metadata.get("dtype") not in {"float16", "float32"}:
        raise ValueError("unsupported bundle dtype")
    if expected_dtype is not None and metadata["dtype"] != expected_dtype:
        raise ValueError("bundle dtype mismatch")
    if not metadata.get("parameter_count", "").isdecimal():
        raise ValueError("invalid parameter_count")


def convert_checkpoint(checkpoint: str | Path, config_path: str | Path, bundle: str | Path,
                       dtype: str = "float32") -> dict[str, str]:
    """Offline conversion. This is the only function in this module that imports Torch."""
    if dtype not in {"float16", "float32"}:
        raise ValueError("dtype must be float16 or float32")
    import torch

    bundle = Path(bundle)
    if bundle.exists():
        raise FileExistsError(f"refusing to overwrite {bundle}")
    _, config_sha = _config(config_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source = {name: value for name, value in state.items() if name in EXPECTED_NAMES}
    if set(source) != EXPECTED_NAMES:
        missing = sorted(EXPECTED_NAMES - set(source))
        unexpected = sorted(set(source) - EXPECTED_NAMES)
        raise ValueError(f"paint VAE decoder keys differ, missing={missing[:3]}, unexpected={unexpected[:3]}")
    converted = {}
    for name, value in source.items():
        array = value.detach().cpu().numpy()
        if array.ndim == 4:
            array = array.transpose(0, 2, 3, 1)
        converted[name] = mx.array(array, dtype=getattr(mx, dtype))
    actual_dtypes = {_dtype_name(value) for value in converted.values()}
    if actual_dtypes != {dtype}:
        raise ValueError(f"conversion dtype mismatch: {actual_dtypes}")
    metadata = _metadata(_sha256(checkpoint), config_sha, dtype, len(converted))
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{bundle.name}.", suffix=".safetensors",
                                         dir=bundle.parent, delete=False) as stream:
            temporary = Path(stream.name)
        mx.save_safetensors(str(temporary), converted, metadata=metadata)
        os.replace(temporary, bundle)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return metadata


def load_decoder(bundle: str | Path, config_path: str | Path, *, source_sha256=None,
                 expected_dtype=None) -> "PaintVAEDecoder":
    config, config_sha = _config(config_path)
    arrays, metadata = mx.load(str(bundle), return_metadata=True)
    _validate_metadata(metadata, source_sha256, config_sha, expected_dtype)
    if set(arrays) != EXPECTED_NAMES or len(arrays) != int(metadata["parameter_count"]):
        raise ValueError("paint VAE bundle tensor names/count mismatch")
    if {_dtype_name(value) for value in arrays.values()} != {metadata["dtype"]}:
        raise ValueError("paint VAE bundle tensor dtype mismatch")
    return PaintVAEDecoder(arrays, config, metadata)


def _silu(value: mx.array) -> mx.array:
    return value * mx.sigmoid(value)


def _conv(value: mx.array, weight: mx.array, bias: mx.array, stride=1) -> mx.array:
    return mx.conv2d(value, weight, stride=stride, padding=1) + bias.reshape(1, 1, 1, -1)


def _conv1(value: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    return mx.conv2d(value, weight, padding=0) + bias.reshape(1, 1, 1, -1)


def _group_norm(value: mx.array, weight: mx.array, bias: mx.array, groups=32, eps=1e-6) -> mx.array:
    batch, height, width, channels = value.shape
    if channels % groups:
        raise ValueError("group norm channel count does not divide groups")
    orig_dtype = value.dtype
    grouped = value.astype(mx.float32).reshape(batch, height, width, groups, channels // groups)
    mean = grouped.mean(axis=(1, 2, 4), keepdims=True)
    variance = ((grouped - mean) ** 2).mean(axis=(1, 2, 4), keepdims=True)
    normalized = ((grouped - mean) * mx.rsqrt(variance + eps)).reshape(batch, height, width, channels)
    out = normalized * weight.astype(mx.float32).reshape(1, 1, 1, -1) + bias.astype(mx.float32).reshape(1, 1, 1, -1)
    return out.astype(orig_dtype)


def _resnet(weights: dict[str, mx.array], base: str, value: mx.array) -> mx.array:
    hidden = _conv(_silu(_group_norm(value, weights[base + ".norm1.weight"], weights[base + ".norm1.bias"])),
                   weights[base + ".conv1.weight"], weights[base + ".conv1.bias"])
    hidden = _conv(_silu(_group_norm(hidden, weights[base + ".norm2.weight"], weights[base + ".norm2.bias"])),
                   weights[base + ".conv2.weight"], weights[base + ".conv2.bias"])
    shortcut_weight = base + ".conv_shortcut.weight"
    shortcut = _conv1(value, weights[shortcut_weight], weights[base + ".conv_shortcut.bias"]) if shortcut_weight in weights else value
    return hidden + shortcut


def _attention(weights: dict[str, mx.array], value: mx.array) -> mx.array:
    base = "decoder.mid_block.attentions.0"
    residual = value
    value = _group_norm(value, weights[base + ".group_norm.weight"], weights[base + ".group_norm.bias"])
    batch, height, width, channels = value.shape
    tokens = value.reshape(batch, height * width, channels)
    def project(name):
        return tokens @ weights[base + f".{name}.weight"].T + weights[base + f".{name}.bias"]
    query, key, val = (project(name) for name in ("query", "key", "value"))
    scores = (query @ key.swapaxes(-1, -2)) * (channels ** -0.5)
    attended = mx.softmax(scores, axis=-1, precise=True) @ val
    output = attended @ weights[base + ".proj_attn.weight"].T + weights[base + ".proj_attn.bias"]
    return residual + output.reshape(batch, height, width, channels)


class PaintVAEDecoder:
    """A frozen MLX decoder matching the paint AutoencoderKL decoder contract."""

    def __init__(self, weights: dict[str, mx.array], config: dict, metadata: dict[str, str]):
        self.weights = weights
        self.config = config
        self.metadata = metadata

    def decode(self, latents: mx.array | np.ndarray) -> mx.array:
        value = mx.array(latents)
        if value.ndim != 4 or value.shape[-1] != self.config["latent_channels"]:
            raise ValueError("latents must be NHWC with four channels")
        if _dtype_name(value) != self.metadata["dtype"]:
            value = value.astype(getattr(mx, self.metadata["dtype"]))
        w = self.weights
        value = _conv1(value, w["post_quant_conv.weight"], w["post_quant_conv.bias"])
        value = _conv(value, w["decoder.conv_in.weight"], w["decoder.conv_in.bias"])
        value = _resnet(w, "decoder.mid_block.resnets.0", value)
        value = _attention(w, value)
        value = _resnet(w, "decoder.mid_block.resnets.1", value)
        for block in range(4):
            for resnet in range(3):
                value = _resnet(w, f"decoder.up_blocks.{block}.resnets.{resnet}", value)
            if block < 3:
                value = mx.repeat(mx.repeat(value, 2, axis=1), 2, axis=2)
                base = f"decoder.up_blocks.{block}.upsamplers.0.conv"
                value = _conv(value, w[base + ".weight"], w[base + ".bias"])
        value = _group_norm(value, w["decoder.conv_norm_out.weight"], w["decoder.conv_norm_out.bias"])
        return _conv(_silu(value), w["decoder.conv_out.weight"], w["decoder.conv_out.bias"])

    __call__ = decode
