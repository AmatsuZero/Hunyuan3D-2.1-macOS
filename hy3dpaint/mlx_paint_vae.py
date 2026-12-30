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
ENCODER_BUNDLE_SCHEMA = "hy3d-paint-vae-encoder-mlx-v1"
FULL_BUNDLE_SCHEMA = "hy3d-paint-vae-mlx-v1"
DEFAULT_SCALING_FACTOR = 0.18215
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


def _expected_encoder_names() -> set[str]:
    names = {"quant_conv.weight", "quant_conv.bias",
             "encoder.conv_in.weight", "encoder.conv_in.bias",
             "encoder.conv_norm_out.weight", "encoder.conv_norm_out.bias",
             "encoder.conv_out.weight", "encoder.conv_out.bias"}
    for block in range(4):
        for resnet in range(2):
            base = f"encoder.down_blocks.{block}.resnets.{resnet}"
            names.update(f"{base}.{part}.{field}" for part in ("norm1", "norm2")
                         for field in ("weight", "bias"))
            names.update(f"{base}.{part}.{field}" for part in ("conv1", "conv2")
                         for field in ("weight", "bias"))
        if block in (1, 2):
            base = f"encoder.down_blocks.{block}.resnets.0"
            names.update(f"{base}.conv_shortcut.{field}" for field in ("weight", "bias"))
        if block < 3:
            names.update(f"encoder.down_blocks.{block}.downsamplers.0.conv.{field}"
                         for field in ("weight", "bias"))
    for resnet in range(2):
        base = f"encoder.mid_block.resnets.{resnet}"
        names.update(f"{base}.{part}.{field}" for part in ("norm1", "norm2")
                     for field in ("weight", "bias"))
        names.update(f"{base}.{part}.{field}" for part in ("conv1", "conv2")
                     for field in ("weight", "bias"))
    base = "encoder.mid_block.attentions.0"
    names.update(f"{base}.{part}.{field}" for part in ("group_norm",)
                 for field in ("weight", "bias"))
    names.update(f"{base}.{part}.{field}" for part in ("query", "key", "value", "proj_attn")
                 for field in ("weight", "bias"))
    return names


EXPECTED_NAMES = frozenset(_expected_names())
EXPECTED_ENCODER_NAMES = frozenset(_expected_encoder_names())
EXPECTED_ALL_NAMES = frozenset(EXPECTED_NAMES | EXPECTED_ENCODER_NAMES)


def _dtype_name(value: mx.array) -> str:
    return str(value.dtype).removeprefix("mlx.core.")


def _metadata(source_sha256: str, config_sha256: str, dtype: str, count: int,
              schema: str = BUNDLE_SCHEMA) -> dict[str, str]:
    return {"schema": schema, "source_sha256": source_sha256,
            "config_sha256": config_sha256, "mlx_version": version("mlx"),
            "dtype": dtype, "parameter_count": str(count), "layout": LAYOUT}


def _validate_metadata(metadata: dict[str, str], source_sha256=None, config_sha256=None,
                       expected_dtype=None, expected_schema: str = BUNDLE_SCHEMA) -> None:
    if metadata.get("schema") != expected_schema or metadata.get("layout") != LAYOUT:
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


def _convert_subset(checkpoint: str | Path, config_path: str | Path, bundle: str | Path,
                    expected_names: frozenset[str], schema: str, dtype: str = "float32") -> dict[str, str]:
    """Offline conversion helper. Only offline conversion imports Torch."""
    if dtype not in {"float16", "float32"}:
        raise ValueError("dtype must be float16 or float32")
    import torch

    bundle = Path(bundle)
    if bundle.exists():
        raise FileExistsError(f"refusing to overwrite {bundle}")
    _, config_sha = _config(config_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source = {name: value for name, value in state.items() if name in expected_names}
    if set(source) != expected_names:
        missing = sorted(expected_names - set(source))
        unexpected = sorted(set(source) - expected_names)
        raise ValueError(f"paint VAE keys differ, missing={missing[:3]}, unexpected={unexpected[:3]}")
    converted = {}
    for name, value in source.items():
        array = value.detach().cpu().numpy()
        if array.ndim == 4:
            array = array.transpose(0, 2, 3, 1)
        converted[name] = mx.array(array, dtype=getattr(mx, dtype))
    actual_dtypes = {_dtype_name(value) for value in converted.values()}
    if actual_dtypes != {dtype}:
        raise ValueError(f"conversion dtype mismatch: {actual_dtypes}")
    metadata = _metadata(_sha256(checkpoint), config_sha, dtype, len(converted), schema=schema)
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


def convert_checkpoint(checkpoint: str | Path, config_path: str | Path, bundle: str | Path,
                       dtype: str = "float32") -> dict[str, str]:
    """Offline decoder conversion."""
    return _convert_subset(checkpoint, config_path, bundle, EXPECTED_NAMES, BUNDLE_SCHEMA, dtype=dtype)


def convert_encoder_checkpoint(checkpoint: str | Path, config_path: str | Path, bundle: str | Path,
                               dtype: str = "float32") -> dict[str, str]:
    """Offline encoder conversion."""
    return _convert_subset(checkpoint, config_path, bundle, EXPECTED_ENCODER_NAMES, ENCODER_BUNDLE_SCHEMA, dtype=dtype)


def convert_full_checkpoint(checkpoint: str | Path, config_path: str | Path, bundle: str | Path,
                            dtype: str = "float32") -> dict[str, str]:
    """Offline full encoder+decoder conversion (all 248 parameters)."""
    return _convert_subset(checkpoint, config_path, bundle, EXPECTED_ALL_NAMES, FULL_BUNDLE_SCHEMA, dtype=dtype)


def _load_checked_arrays(bundle: str | Path, config_path: str | Path, expected_names: frozenset[str],
                         expected_schema: str, *, source_sha256=None, expected_dtype=None):
    config, config_sha = _config(config_path)
    arrays, metadata = mx.load(str(bundle), return_metadata=True)
    _validate_metadata(metadata, source_sha256, config_sha, expected_dtype, expected_schema=expected_schema)
    if set(arrays) != expected_names or len(arrays) != int(metadata["parameter_count"]):
        raise ValueError("paint VAE bundle tensor names/count mismatch")
    if {_dtype_name(value) for value in arrays.values()} != {metadata["dtype"]}:
        raise ValueError("paint VAE bundle tensor dtype mismatch")
    return arrays, config, metadata


def load_decoder(bundle: str | Path, config_path: str | Path, *, source_sha256=None,
                 expected_dtype=None) -> "PaintVAEDecoder":
    arrays, config, metadata = _load_checked_arrays(
        bundle, config_path, EXPECTED_NAMES, BUNDLE_SCHEMA,
        source_sha256=source_sha256, expected_dtype=expected_dtype,
    )
    return PaintVAEDecoder(arrays, config, metadata)


def load_encoder(bundle: str | Path, config_path: str | Path, *, source_sha256=None,
                 expected_dtype=None) -> "PaintVAEEncoder":
    arrays, config, metadata = _load_checked_arrays(
        bundle, config_path, EXPECTED_ENCODER_NAMES, ENCODER_BUNDLE_SCHEMA,
        source_sha256=source_sha256, expected_dtype=expected_dtype,
    )
    return PaintVAEEncoder(arrays, config, metadata)


def load_vae(bundle: str | Path, config_path: str | Path, *, source_sha256=None,
             expected_dtype=None) -> "PaintVAE":
    arrays, config, metadata = _load_checked_arrays(
        bundle, config_path, EXPECTED_ALL_NAMES, FULL_BUNDLE_SCHEMA,
        source_sha256=source_sha256, expected_dtype=expected_dtype,
    )
    return PaintVAE(arrays, config, metadata)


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


def _downsample(value: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    padded = mx.pad(value, [(0, 0), (0, 1), (0, 1), (0, 0)])
    return mx.conv2d(padded, weight, stride=2, padding=0) + bias.reshape(1, 1, 1, -1)


def _attention(weights: dict[str, mx.array], value: mx.array,
               base: str = "decoder.mid_block.attentions.0") -> mx.array:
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


class PaintVAEEncoder:
    """A frozen MLX encoder matching the paint AutoencoderKL encoder contract."""

    def __init__(self, weights: dict[str, mx.array], config: dict, metadata: dict[str, str]):
        self.weights = weights
        self.config = config
        self.metadata = metadata
        self.scaling_factor = float(config.get("scaling_factor", DEFAULT_SCALING_FACTOR))

    def encode_moments(self, images_nhwc: mx.array | np.ndarray) -> mx.array:
        value = mx.array(images_nhwc)
        if value.ndim != 4 or value.shape[-1] != self.config["in_channels"]:
            raise ValueError("images must be NHWC with three channels")
        if _dtype_name(value) != self.metadata["dtype"]:
            value = value.astype(getattr(mx, self.metadata["dtype"]))
        w = self.weights
        value = _conv(value, w["encoder.conv_in.weight"], w["encoder.conv_in.bias"])
        for block in range(4):
            for resnet in range(2):
                value = _resnet(w, f"encoder.down_blocks.{block}.resnets.{resnet}", value)
            if block < 3:
                base = f"encoder.down_blocks.{block}.downsamplers.0.conv"
                value = _downsample(value, w[base + ".weight"], w[base + ".bias"])
        value = _resnet(w, "encoder.mid_block.resnets.0", value)
        value = _attention(w, value, base="encoder.mid_block.attentions.0")
        value = _resnet(w, "encoder.mid_block.resnets.1", value)
        value = _group_norm(value, w["encoder.conv_norm_out.weight"], w["encoder.conv_norm_out.bias"])
        value = _conv(_silu(value), w["encoder.conv_out.weight"], w["encoder.conv_out.bias"])
        return _conv1(value, w["quant_conv.weight"], w["quant_conv.bias"])

    def encode_distribution(self, images_nhwc: mx.array | np.ndarray) -> tuple[mx.array, mx.array, mx.array]:
        moments = self.encode_moments(images_nhwc)
        latent_ch = self.config["latent_channels"]
        mean = moments[..., :latent_ch]
        logvar = mx.clip(moments[..., latent_ch:], -30.0, 20.0)
        std = mx.exp(0.5 * logvar)
        return mean, logvar, std

    def encode(self, images_nhwc: mx.array | np.ndarray, *, noise_nhwc: mx.array | np.ndarray | None = None,
               deterministic: bool = False, scale: bool = True, chunk_size: int = 0) -> mx.array:
        if chunk_size < 0:
            raise ValueError("VAE encode chunk size must be nonnegative")
        if chunk_size and not deterministic:
            raise ValueError("chunked VAE encoding requires deterministic latents")
        if chunk_size and len(images_nhwc):
            chunks = []
            for start in range(0, len(images_nhwc), chunk_size):
                images = images_nhwc[start:start + chunk_size]
                latent = self._encode_batch(images, noise_nhwc=None, deterministic=True, scale=scale)
                mx.eval(latent)
                chunks.append(latent)
            return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
        return self._encode_batch(images_nhwc, noise_nhwc=noise_nhwc,
                                  deterministic=deterministic, scale=scale)

    def _encode_batch(self, images_nhwc, *, noise_nhwc, deterministic, scale) -> mx.array:
        mean, _, std = self.encode_distribution(images_nhwc)
        if deterministic:
            latents = mean
        else:
            if noise_nhwc is None:
                noise = mx.random.normal(mean.shape, dtype=mean.dtype)
            else:
                noise = mx.array(noise_nhwc).astype(mean.dtype)
            latents = mean + std * noise
        if scale:
            latents = latents * self.scaling_factor
        return latents

    __call__ = encode


class PaintVAEDecoder:
    """A frozen MLX decoder matching the paint AutoencoderKL decoder contract."""

    def __init__(self, weights: dict[str, mx.array], config: dict, metadata: dict[str, str]):
        self.weights = weights
        self.config = config
        self.metadata = metadata
        self.scaling_factor = float(config.get("scaling_factor", DEFAULT_SCALING_FACTOR))

    def decode(self, latents: mx.array | np.ndarray, *, chunk_size: int = 0) -> mx.array:
        value = mx.array(latents)
        if value.ndim != 4 or value.shape[-1] != self.config["latent_channels"]:
            raise ValueError("latents must be NHWC with four channels")
        if _dtype_name(value) != self.metadata["dtype"]:
            value = value.astype(getattr(mx, self.metadata["dtype"]))
        if chunk_size and chunk_size < value.shape[0]:
            chunks = []
            for start in range(0, value.shape[0], chunk_size):
                chunk = self._decode_batch(value[start:start + chunk_size])
                mx.eval(chunk)
                chunks.append(chunk)
            return mx.concatenate(chunks, axis=0)
        return self._decode_batch(value)

    def _decode_batch(self, value: mx.array) -> mx.array:
        w = self.weights
        value = _conv1(value, w["post_quant_conv.weight"], w["post_quant_conv.bias"])
        value = _conv(value, w["decoder.conv_in.weight"], w["decoder.conv_in.bias"])
        value = _resnet(w, "decoder.mid_block.resnets.0", value)
        value = _attention(w, value, base="decoder.mid_block.attentions.0")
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


class PaintVAE:
    """Full Torch-free MLX AutoencoderKL (encoder + decoder) for paint."""

    def __init__(self, weights: dict[str, mx.array], config: dict, metadata: dict[str, str]):
        self.weights = weights
        self.config = config
        self.metadata = metadata
        self.scaling_factor = float(config.get("scaling_factor", DEFAULT_SCALING_FACTOR))
        enc_weights = {k: weights[k] for k in EXPECTED_ENCODER_NAMES}
        dec_weights = {k: weights[k] for k in EXPECTED_NAMES}
        self.encoder = PaintVAEEncoder(enc_weights, config, metadata)
        self.decoder = PaintVAEDecoder(dec_weights, config, metadata)

    def encode(self, images_nhwc: mx.array | np.ndarray, **kwargs) -> mx.array:
        return self.encoder.encode(images_nhwc, **kwargs)

    def decode(self, latents_nhwc: mx.array | np.ndarray, **kwargs) -> mx.array:
        return self.decoder.decode(latents_nhwc, **kwargs)
