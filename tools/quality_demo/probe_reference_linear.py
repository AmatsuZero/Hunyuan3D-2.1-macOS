"""Replay both reference time projections on frozen inputs with real loader weights."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from validate_mlx_reference_report import EXPECTED_CHECKPOINT_SHA256

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hy3dpaint"))
from mlx_unet import HunyuanInnerUNet, timestep_embedding
from mlx_utils import _tree_map_to_f32, load_reference_weights_from_pytorch


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def metrics(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("invalid output")
    reference = expected.astype(np.float64)
    difference = actual.astype(np.float64) - reference
    return {"nrmse": float(np.linalg.norm(difference) / np.linalg.norm(reference)),
            "max_abs": float(np.abs(difference).max()), "exact": np.array_equal(expected, actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, help="previous output with frozen inputs and summary")
    parser.add_argument("--capture-metal", action="store_true", help="requires MTL_CAPTURE_ENABLED=1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha(args.checkpoint)
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA256 mismatch")
    mx.set_cache_limit(1024**3)
    mx.set_default_device(mx.cpu)
    model = HunyuanInnerUNet(input_channels=4, transformer_norm_eps=1e-6)
    count = load_reference_weights_from_pytorch(model, str(args.checkpoint))
    if count != 686:
        raise ValueError(f"unexpected reference weight count {count}")
    model.update(_tree_map_to_f32(model.parameters()))
    layers = [("time_embedding.linear_2", "unet_dual.time_embedding.linear_2", model.time_embedding.linear_2),
              ("down_0_resnet_0.time_emb_proj", "unet_dual.down_blocks.0.resnets.0.time_emb_proj",
               model.down_block_0.resnets[0].time_emb_proj)]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    report = {"checkpoint_sha256": digest, "mapped_weights": count, "script_sha256": sha(Path(__file__)),
              "python": sys.version, "macOS": platform.mac_ver()[0], "mlx": importlib.metadata.version("mlx"),
              "torch": torch.__version__, "metal": mx.metal.device_info(), "cache_limit": 1024**3,
              "env": {k: os.getenv(k) for k in ("MLX_ENABLE_TF32", "MLX_CONV_WINOGRAD",
                                                  "MTL_CAPTURE_ENABLED", "PYTORCH_ENABLE_MPS_FALLBACK")},
              "frozen_source": str(args.frozen.resolve()) if args.frozen else "reference timestep=0, batch=3",
              "layers": {}}
    if args.frozen:
        prior = json.loads((args.frozen / "summary.json").read_text())
        if prior["checkpoint_sha256"] != digest:
            raise ValueError("frozen input checkpoint mismatch")
    else:
        if os.getenv("MLX_ENABLE_TF32", "1") != "1":
            raise ValueError("freeze baseline with the default precision first")
        mx.set_default_device(mx.gpu)
        # The reference path uses timestep zero for each of the three CFG branches.
        emb = timestep_embedding(mx.broadcast_to(mx.array([0.], dtype=mx.float32), (3,)), 320)
        x = nn.silu(model.time_embedding.linear_1(emb))
        inputs = [np.array(x), np.array(nn.silu(model.time_embedding.linear_2(x)))]

    for index, (name, key, layer) in enumerate(layers):
        filename = name + ".input.npy"
        if args.frozen:
            source = args.frozen / filename
            if sha(source) != prior["layers"][name]["input_sha256"]:
                raise ValueError(f"frozen input SHA256 mismatch: {name}")
            x = np.load(source, allow_pickle=False)
        else:
            x = inputs[index]
        w, b = np.array(layer.weight), np.array(layer.bias)
        if x.dtype != np.float32 or x.shape != (3, 1280) or w.dtype != np.float32 or b.dtype != np.float32:
            raise ValueError(f"unexpected dtype/shape for {name}")
        if not (np.array_equal(w, state[key + ".weight"].float().numpy()) and
                np.array_equal(b, state[key + ".bias"].float().numpy())):
            raise ValueError(f"loader parameter mismatch: {key}")
        oracle = torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b)).numpy()
        np.save(args.output / filename, x)
        np.save(args.output / (name + ".torch_cpu.npy"), oracle)
        row = {"input_sha256": sha(args.output / filename), "shape": list(x.shape), "weight_shape": list(w.shape),
               "loaded_parameters_exact": True, "outputs": {}}
        for label, device in (("cpu", mx.cpu), ("metal", mx.gpu)):
            mx.set_default_device(device)
            arg = mx.array(x)
            mx.eval(arg, layer.weight, layer.bias)
            for mode in ("linear", "matmul_plus_bias", "addmm"):
                capture = args.capture_metal and label == "metal" and mode == "linear"
                if capture:
                    mx.metal.start_capture(str(args.output / (name + ".gputrace")))
                try:
                    if mode == "linear":
                        result = layer(arg)
                    elif mode == "matmul_plus_bias":
                        result = arg @ layer.weight.T + layer.bias
                    else:
                        result = mx.addmm(layer.bias, arg, layer.weight.T)
                    mx.eval(result)
                    actual = np.array(result)
                finally:
                    if capture:
                        mx.metal.stop_capture()
                output_name = f"{name}.{label}.{mode}.npy"
                np.save(args.output / output_name, actual)
                row["outputs"][f"{label}.{mode}"] = {**metrics(oracle, actual), "sha256": sha(args.output / output_name)}
        report["layers"][name] = row
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
