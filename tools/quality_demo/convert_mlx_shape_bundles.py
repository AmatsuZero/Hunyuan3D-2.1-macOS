#!/usr/bin/env python3
"""Offline converter for Hunyuan3D-2.1 Shape MLX safetensors bundles (R5).

Converts:
  1. Shape conditioner (DINOv2-Large, 24 layers) from hunyuan3d-dit-v2-1/model.fp16.ckpt
  2. Shape DiT (HunYuanDiTPlain, 21 blocks, 6 MoE) from hunyuan3d-dit-v2-1/model.fp16.ckpt
  3. Shape VAE decoder (post_kl + 16-layer Transformer + geo_decoder) from hunyuan3d-vae-v2-1/model.fp16.ckpt

Torch is imported ONLY in this offline conversion script.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile

import mlx.core as mx
import numpy as np
import torch
import yaml


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_save_safetensors(path: Path, tensors: dict[str, mx.array], metadata: dict[str, str]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".safetensors",
                                         dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        mx.save_safetensors(str(tmp), tensors, metadata=metadata)
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return sha256_file(path)


def _to_mx(t: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(t.detach().cpu().float().numpy()).astype(dtype)


def convert_conditioner(cond_sd: dict[str, torch.Tensor], dit_cfg: dict, source_sha: str,
                        out_path: Path, dtype_str: str) -> dict:
    dtype = getattr(mx, dtype_str)
    # Keys in ckpt['conditioner'] are prefixed with "main_image_encoder.model."
    prefix = "main_image_encoder.model."
    tensors = {}
    for k, v in cond_sd.items():
        if not k.startswith(prefix):
            continue
        short = k[len(prefix):]
        if short == "embeddings.position_embeddings":
            tensors[short] = _to_mx(v, mx.float32)
        else:
            tensors[short] = _to_mx(v, dtype)
    if not tensors:
        raise ValueError(f"no conditioner keys with prefix {prefix!r}; sample={list(cond_sd.keys())[:5]}")
    dino_cfg = dit_cfg["conditioner"]["params"]["main_image_encoder"]["kwargs"]["config"]
    meta = {
        "schema": "hy3d-shape-conditioner-mlx-v1",
        "source_sha256": source_sha,
        "mlx_version": version("mlx"),
        "dtype": dtype_str,
        "parameter_count": str(len(tensors)),
        "dinov2_config_json": json.dumps(dino_cfg, sort_keys=True),
    }
    bsha = _atomic_save_safetensors(out_path, tensors, meta)
    return {**meta, "bundle": str(out_path.resolve()), "bundle_sha256": bsha}


def convert_dit(model_sd: dict[str, torch.Tensor], dit_cfg: dict, source_sha: str,
                out_path: Path, dtype_str: str) -> dict:
    dtype = getattr(mx, dtype_str)
    params = dit_cfg["model"]["params"]
    depth = int(params["depth"])
    weights: dict[str, mx.array] = {}
    used: set[str] = set()

    def take(src: str, dst: str) -> None:
        if src in model_sd:
            weights[dst] = _to_mx(model_sd[src], dtype)
            used.add(src)

    def linear(sp: str, dp: str) -> None:
        take(f"{sp}.weight", f"{dp}.weight")
        take(f"{sp}.bias", f"{dp}.bias")

    linear("x_embedder", "x_embedder")
    linear("t_embedder.mlp.0", "t_embedder.mlp_0")
    linear("t_embedder.mlp.2", "t_embedder.mlp_2")

    for i in range(depth):
        sp = f"blocks.{i}"
        dp = f"blocks.{i}"
        for n in ("norm1", "norm2", "norm3"):
            take(f"{sp}.{n}.weight", f"{dp}.{n}.weight")
            take(f"{sp}.{n}.bias", f"{dp}.{n}.bias")
        for attn in ("attn1", "attn2"):
            for proj in ("to_q", "to_k", "to_v", "out_proj"):
                linear(f"{sp}.{attn}.{proj}", f"{dp}.{attn}.{proj}")
            take(f"{sp}.{attn}.q_norm.weight", f"{dp}.{attn}.q_norm.weight")
            take(f"{sp}.{attn}.k_norm.weight", f"{dp}.{attn}.k_norm.weight")
        if f"{sp}.skip_linear.weight" in model_sd:
            linear(f"{sp}.skip_linear", f"{dp}.skip_linear")
            take(f"{sp}.skip_norm.weight", f"{dp}.skip_norm.weight")
            take(f"{sp}.skip_norm.bias", f"{dp}.skip_norm.bias")
        if f"{sp}.mlp.fc1.weight" in model_sd:
            linear(f"{sp}.mlp.fc1", f"{dp}.mlp.fc1")
            linear(f"{sp}.mlp.fc2", f"{dp}.mlp.fc2")
        elif f"{sp}.moe.gate.weight" in model_sd:
            take(f"{sp}.moe.gate.weight", f"{dp}.moe.gate.weight")
            num_experts = int(params["num_experts"])
            for e in range(num_experts):
                linear(f"{sp}.moe.experts.{e}.net.0.proj", f"{dp}.moe.experts.{e}.proj_in")
                linear(f"{sp}.moe.experts.{e}.net.2", f"{dp}.moe.experts.{e}.proj_out")
            linear(f"{sp}.moe.shared_experts.net.0.proj", f"{dp}.moe.shared_experts.proj_in")
            linear(f"{sp}.moe.shared_experts.net.2", f"{dp}.moe.shared_experts.proj_out")

    take("final_layer.norm_final.weight", "final_layer.norm_final.weight")
    take("final_layer.norm_final.bias", "final_layer.norm_final.bias")
    linear("final_layer.linear", "final_layer.linear")

    unmapped = sorted(set(model_sd.keys()) - used)
    if unmapped:
        raise ValueError(f"unmapped DiT keys ({len(unmapped)}): {unmapped[:8]}")

    meta = {
        "schema": "hy3d-shape-dit-mlx-v1",
        "source_sha256": source_sha,
        "mlx_version": version("mlx"),
        "dtype": dtype_str,
        "parameter_count": str(len(weights)),
        "input_size": str(params["input_size"]),
        "in_channels": str(params["in_channels"]),
        "hidden_size": str(params["hidden_size"]),
        "context_dim": str(params["context_dim"]),
        "depth": str(depth),
        "num_heads": str(params["num_heads"]),
        "num_moe_layers": str(params["num_moe_layers"]),
        "num_experts": str(params["num_experts"]),
        "moe_top_k": str(params["moe_top_k"]),
    }
    bsha = _atomic_save_safetensors(out_path, weights, meta)
    return {**meta, "bundle": str(out_path.resolve()), "bundle_sha256": bsha}


def convert_vae(vae_sd: dict[str, torch.Tensor], vae_cfg: dict, source_sha: str,
                out_path: Path, dtype_str: str) -> dict:
    dtype = getattr(mx, dtype_str)
    params = vae_cfg["params"]
    num_layers = int(params["num_decoder_layers"])
    weights: dict[str, mx.array] = {}
    used: set[str] = set()

    def take(src: str, dst: str) -> None:
        if src in vae_sd:
            weights[dst] = _to_mx(vae_sd[src], dtype)
            used.add(src)

    take("post_kl.weight", "post_kl.weight")
    take("post_kl.bias", "post_kl.bias")

    for i in range(num_layers):
        sp = f"transformer.resblocks.{i}"
        dp = f"resblocks.{i}"
        for ln in ("ln_1", "ln_2"):
            take(f"{sp}.{ln}.weight", f"{dp}.{ln}.weight")
            take(f"{sp}.{ln}.bias", f"{dp}.{ln}.bias")
        take(f"{sp}.attn.c_qkv.weight", f"{dp}.c_qkv.weight")
        take(f"{sp}.attn.c_qkv.bias", f"{dp}.c_qkv.bias")
        take(f"{sp}.attn.c_proj.weight", f"{dp}.c_proj.weight")
        take(f"{sp}.attn.c_proj.bias", f"{dp}.c_proj.bias")
        take(f"{sp}.attn.attention.q_norm.weight", f"{dp}.q_norm.weight")
        take(f"{sp}.attn.attention.q_norm.bias", f"{dp}.q_norm.bias")
        take(f"{sp}.attn.attention.k_norm.weight", f"{dp}.k_norm.weight")
        take(f"{sp}.attn.attention.k_norm.bias", f"{dp}.k_norm.bias")
        take(f"{sp}.mlp.c_fc.weight", f"{dp}.mlp_fc.weight")
        take(f"{sp}.mlp.c_fc.bias", f"{dp}.mlp_fc.bias")
        take(f"{sp}.mlp.c_proj.weight", f"{dp}.mlp_proj.weight")
        take(f"{sp}.mlp.c_proj.bias", f"{dp}.mlp_proj.bias")

    # geo_decoder
    gp = "geo_decoder."
    take(gp + "query_proj.weight", gp + "query_proj.weight")
    take(gp + "query_proj.bias", gp + "query_proj.bias")
    for ln in ("ln_1", "ln_2", "ln_3"):
        take(gp + f"cross_attn_decoder.{ln}.weight", gp + f"{ln}.weight")
        take(gp + f"cross_attn_decoder.{ln}.bias", gp + f"{ln}.bias")
    for proj in ("c_q", "c_kv", "c_proj"):
        take(gp + f"cross_attn_decoder.attn.{proj}.weight", gp + f"{proj}.weight")
        take(gp + f"cross_attn_decoder.attn.{proj}.bias", gp + f"{proj}.bias")
    for qk in ("q_norm", "k_norm"):
        take(gp + f"cross_attn_decoder.attn.attention.{qk}.weight", gp + f"{qk}.weight")
        take(gp + f"cross_attn_decoder.attn.attention.{qk}.bias", gp + f"{qk}.bias")
    take(gp + "cross_attn_decoder.mlp.c_fc.weight", gp + "mlp_fc.weight")
    take(gp + "cross_attn_decoder.mlp.c_fc.bias", gp + "mlp_fc.bias")
    take(gp + "cross_attn_decoder.mlp.c_proj.weight", gp + "mlp_proj.weight")
    take(gp + "cross_attn_decoder.mlp.c_proj.bias", gp + "mlp_proj.bias")
    take(gp + "ln_post.weight", gp + "ln_post.weight")
    take(gp + "ln_post.bias", gp + "ln_post.bias")
    take(gp + "output_proj.weight", gp + "output_proj.weight")
    take(gp + "output_proj.bias", gp + "output_proj.bias")

    # Verify all decoder-side keys (excluding encoder.* and pre_kl.*) are mapped
    decoder_keys = {k for k in vae_sd if not k.startswith(("encoder.", "pre_kl."))}
    unmapped = sorted(decoder_keys - used)
    if unmapped:
        raise ValueError(f"unmapped ShapeVAE decoder keys ({len(unmapped)}): {unmapped[:8]}")

    meta = {
        "schema": "hy3d-shape-vae-decoder-mlx-v1",
        "source_sha256": source_sha,
        "mlx_version": version("mlx"),
        "dtype": dtype_str,
        "parameter_count": str(len(weights)),
        "num_latents": str(params["num_latents"]),
        "embed_dim": str(params["embed_dim"]),
        "width": str(params["width"]),
        "heads": str(params["heads"]),
        "num_decoder_layers": str(num_layers),
        "scale_factor": str(params["scale_factor"]),
    }
    bsha = _atomic_save_safetensors(out_path, weights, meta)
    return {**meta, "bundle": str(out_path.resolve()), "bundle_sha256": bsha}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, required=True,
                        help="Directory containing hunyuan3d-dit-v2-1/ and hunyuan3d-vae-v2-1/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    mx.set_default_device(mx.cpu)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dit_dir = args.models_root / "hunyuan3d-dit-v2-1"
    vae_dir = args.models_root / "hunyuan3d-vae-v2-1"
    dit_ckpt_path = dit_dir / "model.fp16.ckpt"
    vae_ckpt_path = vae_dir / "model.fp16.ckpt"
    dit_cfg = yaml.safe_load((dit_dir / "config.yaml").read_text())
    vae_cfg = yaml.safe_load((vae_dir / "config.yaml").read_text())

    dit_sha = sha256_file(dit_ckpt_path)
    vae_sha = sha256_file(vae_ckpt_path)

    dit_ckpt = torch.load(dit_ckpt_path, map_location="cpu", weights_only=True)
    cond_report = convert_conditioner(
        dit_ckpt["conditioner"], dit_cfg, dit_sha,
        out_dir / f"shape-conditioner-dinov2l-{args.dtype}.safetensors", args.dtype,
    )
    dit_report = convert_dit(
        dit_ckpt["model"], dit_cfg, dit_sha,
        out_dir / f"shape-dit-{args.dtype}.safetensors", args.dtype,
    )
    del dit_ckpt

    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=True)
    vae_report = convert_vae(
        vae_ckpt, vae_cfg, vae_sha,
        out_dir / f"shape-vae-decoder-{args.dtype}.safetensors", args.dtype,
    )

    manifest = {
        "conditioner": cond_report,
        "dit": dit_report,
        "vae": vae_report,
    }
    manifest_path = out_dir / f"shape-bundles-{args.dtype}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        k: {"parameter_count": v["parameter_count"], "bundle_sha256": v["bundle_sha256"]}
        for k, v in manifest.items()
    }, indent=2))


if __name__ == "__main__":
    main()
