#!/usr/bin/env python3
"""Build and check Swift parity fixtures from the exact Bundle v2 packed tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hy3dshape"), str(ROOT)]
from hy3dshape.mlx_dit import HunYuanDiTBlock, MLXHunYuanDiTPlain


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed_weights(bundle, bits=8):
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["schema"] != "hunyuan3d.mobile.model-bundle" or manifest["version"] != 2:
        raise ValueError("expected Bundle v2")
    if manifest["compatibility"]["optional_quantization"] != "mlx-affine-v1":
        raise ValueError("unexpected packed weight format")
    component_id = f"shape-dit-q{bits}-blocks-only"
    matches = [row for row in manifest["components"] if row["id"] == component_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {component_id} component")
    component = matches[0]
    payload = component["payload"]
    source = bundle / f"{component_id}.safetensors"
    quant = component["quantization"]
    if (source.name != payload["file"] or source.stat().st_size != payload["bytes"]
            or (quant["scheme"], quant["bits"], quant["group_size"], quant["packed_weight"])
            != ("affine", bits, 64, "uint32") or digest(source) != payload["sha256"]):
        raise ValueError(f"unexpected or corrupt q{bits} payload")
    weights, metadata = mx.load(str(source), return_metadata=True)
    if metadata.get("component") != component_id:
        raise ValueError("packed payload component differs from Bundle v2 manifest")
    packed = {key.removesuffix(".scales") for key in weights if key.endswith(".scales")}
    modules = quant["module_paths"]
    if (not packed or packed != set(modules) or len(packed) != len(modules)
            or any(not name.startswith("blocks.") or name.endswith(".moe.gate") for name in packed)):
        raise ValueError(f"q{bits} layer coverage differs from Bundle v2 manifest")
    return source, weights, payload["sha256"]


def load_packed_model(model, weights, bits=8):
    selected = {key.removesuffix(".scales") for key in weights if key.endswith(".scales")}
    nn.quantize(model, group_size=64, bits=bits,
                class_predicate=lambda name, module: name in selected)
    model.load_weights(list(weights.items()), strict=True)
    return model


def block_fixture(source, directory, block_inputs, bits=8):
    _, weights, sha = packed_weights(source, bits)
    prefix = "blocks.15."
    block_weights = {key.removeprefix(prefix): tensor for key, tensor in weights.items()
                     if key.startswith(prefix)}
    projections = [key.removesuffix(".scales") for key in block_weights if key.endswith(".scales")]
    gate = block_weights["moe.gate.weight"]
    if len(projections) != 27 or gate.dtype != mx.float16 or gate.shape != (8, 2048):
        raise ValueError("expected 27 packed projections and the FP16 gate in block 15")
    for name in projections:
        matrix = block_weights[name + ".weight"]
        scales = block_weights[name + ".scales"]
        offsets = block_weights[name + ".biases"]
        if (matrix.dtype != mx.uint32 or scales.dtype != mx.float16 or offsets.dtype != mx.float16
                or scales.ndim != 2 or scales.shape != offsets.shape
                or matrix.shape != (scales.shape[0], scales.shape[1] * 64 * bits // 32)):
            raise ValueError(f"invalid q{bits}/g64 block projection: {name}")
    inputs = {key: tensor for key, tensor in mx.load(str(block_inputs)).items()
              if key.startswith("shape_")}
    block = HunYuanDiTBlock(2048, 16, 1024, qk_norm=True, skip_connection=True, use_moe=True)
    load_packed_model(block, block_weights, bits)
    prediction = block(inputs["shape_input"], inputs["shape_condition"], inputs["shape_skip"])
    mx.eval(prediction)
    mx.save_safetensors(str(directory / f"shape-q{bits}-block.safetensors"), block_weights)
    return inputs, prediction, sha


def prediction_fixture(source, directory, foreground, native_image_library):
    from PIL import Image

    sys.path.insert(0, str(ROOT / "tools/quality_demo"))
    from run_mlx_end_to_end import NativeImageOps
    from hy3dshape.mlx_shape_pipeline import recenter_image_v2
    from hy3dpaint.mlx_dinov2 import MLXDinoV2, preprocess_for_shape

    checkpoint = ROOT / "artifacts/mlx-bundles/shape/shape-conditioner-dinov2l-float16.safetensors"
    weights, metadata = mx.load(str(checkpoint), return_metadata=True)
    dino = MLXDinoV2(weights, json.loads(metadata["dinov2_config_json"]), mx.float16)
    native = NativeImageOps(native_image_library) if native_image_library else None
    with Image.open(foreground) as image:
        recentered = recenter_image_v2(image, image_ops=native)
    pixels = preprocess_for_shape(recentered, image_ops=native)
    condition = dino.forward_pixel_values(pixels)
    mx.eval(condition)
    del dino, weights
    mx.clear_cache()
    path, weights, sha = packed_weights(source)
    latent = mx.array(np.random.default_rng(42).standard_normal((1, 4096, 64)).astype(np.float16))
    model = load_packed_model(MLXHunYuanDiTPlain(), weights)
    prediction = model(latent, mx.zeros((1,), dtype=mx.float16), condition)
    mx.eval(prediction)
    (directory / path.name).symlink_to(path.resolve())
    return {"latent": latent, "condition": condition}, prediction, sha


def compare(directory, limit):
    reference = directory / "python-output.safetensors"
    candidate = directory / "swift-output.safetensors"
    a, b = (np.asarray(mx.load(str(path))["prediction"]).astype(np.float64)
            for path in (reference, candidate))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid Swift comparison output")
    delta = b - a
    nrmse = np.linalg.norm(delta) / np.linalg.norm(a)
    print(json.dumps({"shape": list(a.shape), "python_sha256": digest(reference),
                      "swift_sha256": digest(candidate), "max_abs": float(np.max(np.abs(delta))),
                      "nrmse": float(nrmse), "threshold": limit, "passed": bool(nrmse <= limit)},
                     indent=2, allow_nan=False))
    return 0 if nrmse <= limit else 1


def alpha_input(directory, bundle, foreground):
    directory.mkdir()
    (directory / "bundle").symlink_to(bundle.resolve(strict=True), target_is_directory=True)
    shutil.copyfile(foreground, directory / "foreground.png")
    (directory / "settings.json").write_text('{"steps":15,"resolution":32,"seed":42}\n')
    mx.set_default_device(mx.cpu)
    noise = np.random.default_rng(42).standard_normal((1, 4096, 64)).astype(np.float16)
    mx.save_safetensors(str(directory / "input.safetensors"), {"latent": mx.array(noise)})


def alpha_mesh(logits, points, destination):
    from skimage.measure import marching_cubes
    import trimesh

    positions = np.asarray(points, dtype=np.float32)
    side = next((edge for edge in (33, 49) if positions.shape == (1, edge**3, 3)), None)
    if side is None:
        raise ValueError("Expected the 32- or 48-cell Alpha lattice")
    positions = positions.reshape(side, side, side, 3)
    axes = (positions[:, 0, 0, 0], positions[0, :, 0, 1], positions[0, 0, :, 2])
    field = np.array(logits, dtype=np.float32, copy=True).reshape(side, side, side)
    field[field == 0] = -0.00001
    vertices, faces, _, _ = marching_cubes(field, 0, method="lewiner")
    for dimension, axis in enumerate(axes):
        vertices[:, dimension] = np.interp(vertices[:, dimension], np.arange(axis.size), axis)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces[:, ::-1], process=False)
    if (not mesh.is_watertight or not mesh.is_winding_consistent
            or not np.isfinite(mesh.vertices).all() or mesh.volume <= 0):
        raise ValueError("Python occupancy mesh did not pass geometry checks")
    with destination.open("xb") as stream:
        stream.write(mesh.export(file_type="glb"))


def alpha_compare(directory, limit, bits=8):
    from hy3dpaint.mlx_dinov2 import MLXDinoV2
    from hy3dshape.mlx_shape_vae import MLXShapeVAE
    from shape_port import nrmse

    outputs = [directory / name for name in ("python-output.safetensors", "python-shape.glb", "python-fixed-volume.glb")]
    if any(path.exists() or path.is_symlink() for path in outputs):
        raise ValueError("Python fixture outputs already exist")
    bundle = directory / "bundle"
    swift_path = directory / "swift-output.safetensors"
    swift = mx.load(str(swift_path))
    latent_path = directory / "input.safetensors"
    initial = mx.load(str(latent_path))["latent"]
    timesteps = np.asarray(swift["timesteps"])
    sigmas = np.asarray(swift["sigmas"])
    expected_sigmas = np.linspace(0, 1, 15, dtype=np.float32)
    if (not np.array_equal(sigmas, np.append(expected_sigmas, np.float32(1)))
            or not np.array_equal(timesteps, (expected_sigmas * 1000) / 1000)):
        raise ValueError("unexpected Swift fixture timetable")

    checkpoint = bundle / "shape-conditioner-dinov2l-float16.safetensors"
    weights, metadata = mx.load(str(checkpoint), return_metadata=True)
    model = MLXDinoV2(weights, json.loads(metadata["dinov2_config_json"]), mx.float16)
    condition = model(swift["pixels"])
    mx.eval(condition)
    del model, weights
    mx.clear_cache()

    _, weights, dit_sha = packed_weights(bundle, bits)
    model = load_packed_model(MLXHunYuanDiTPlain(), weights, bits)
    first_prediction = model(initial, mx.zeros((1,), dtype=mx.float16), swift["condition"])
    mx.eval(first_prediction)
    unconditional = mx.zeros_like(condition)
    denoised = initial
    for index, timestep in enumerate(timesteps):
        time = mx.array([float(timestep)], dtype=mx.float16)
        conditioned = model(denoised, time, condition)
        mx.eval(conditioned)
        unconditioned = model(denoised, time, unconditional)
        mx.eval(unconditioned)
        prediction = unconditioned + 5.0 * (conditioned - unconditioned)
        step_size = float(sigmas[index + 1] - sigmas[index])
        delta = mx.array(step_size, dtype=mx.float16) * prediction
        denoised = (denoised.astype(mx.float32) + delta.astype(mx.float32)).astype(mx.float16)
        mx.eval(denoised)
    del model, weights
    mx.clear_cache()

    vae = MLXShapeVAE()
    weights = mx.load(str(bundle / "shape-vae-decoder-float16.safetensors"))
    weights.setdefault("geo_decoder.fourier_embedder.frequencies", vae.geo_decoder.fourier_embedder.frequencies)
    vae.load_weights(list(weights.items()), strict=True)
    point_array = swift["points"].astype(mx.float16)

    def occupancy(source):
        vae.geo_decoder.cache_kv(vae.decode_latents(source))
        chunks = []
        for offset in range(0, point_array.shape[1], 1024):
            chunk = vae.geo_decoder(point_array[:, offset:offset + 1024, :])
            mx.eval(chunk)
            chunks.append(chunk)
        return mx.concatenate(chunks, axis=1)

    logits = occupancy(denoised)
    matched_latent_logits = occupancy(swift["denoised"])
    mx.eval(logits, matched_latent_logits)
    data = {"condition": condition, "first_prediction": first_prediction, "denoised": denoised,
            "logits": logits, "matched_latent_logits": matched_latent_logits}
    mx.save_safetensors(str(outputs[0]), data)
    metrics = {
        "conditioning_nrmse": nrmse(condition, swift["condition"]),
        "first_prediction_nrmse": nrmse(first_prediction, swift["first_prediction"]),
        "occupancy_matched_latent_nrmse": nrmse(matched_latent_logits, swift["logits"]),
        "denoised_nrmse": nrmse(denoised, swift["denoised"]),
        "occupancy_end_to_end_nrmse": nrmse(logits, swift["logits"]),
        "occupancy_sign_agreement": float(np.mean((np.asarray(logits) > 0) == (np.asarray(swift["logits"]) > 0))),
        "threshold": limit, "bits": bits,
        "input_sha256": digest(directory / "foreground.png"), "initial_latent_sha256": digest(latent_path),
        "bundle_manifest_sha256": digest(bundle / "manifest.json"), "dit_sha256": dit_sha,
        "swift_sha256": digest(swift_path), "python_sha256": digest(outputs[0]),
    }
    metrics["passed"] = all(metrics[key] <= limit for key in (
        "conditioning_nrmse", "first_prediction_nrmse", "occupancy_matched_latent_nrmse",
    ))
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)
    alpha_mesh(logits, swift["points"], outputs[1])
    alpha_mesh(swift["logits"], swift["points"], outputs[2])
    return 0 if metrics["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("block", "prediction", "compare", "alpha-input", "alpha-compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--block-input", type=Path)
    parser.add_argument("--bits", type=int, choices=(4, 8), help="block or alpha-compare, defaults to 8")
    parser.add_argument("--foreground", type=Path)
    parser.add_argument("--native-image-library", type=Path)
    parser.add_argument("--limit", type=float, default=0.01)
    args = parser.parse_args()
    if args.bits is not None and args.action not in ("block", "alpha-compare"):
        parser.error("--bits applies only to block or alpha-compare")
    bits = args.bits if args.bits is not None else 8
    directory = args.directory.resolve()
    artifacts = (ROOT / "artifacts").resolve()
    if directory.is_relative_to(artifacts):
        parser.error("fixture output must be outside the shared artifact tree")
    if args.action == "compare":
        return compare(directory, args.limit)
    if args.action == "alpha-input":
        if not args.bundle or not args.foreground:
            parser.error("alpha-input requires --bundle and --foreground")
        alpha_input(directory, args.bundle, args.foreground)
        return 0
    if args.action == "alpha-compare":
        mx.set_cache_limit(64 * 1024 * 1024)
        mx.set_default_device(mx.gpu)
        return alpha_compare(directory, args.limit, bits)
    if not args.bundle or (args.action == "block" and not args.block_input) or (
            args.action == "prediction" and not args.foreground):
        parser.error("provide --bundle and the applicable --block-input or --foreground")
    directory.mkdir()
    mx.set_cache_limit(64 * 1024 * 1024)
    if args.action == "block":
        mx.set_default_device(mx.cpu)
        inputs, expected, sha = block_fixture(args.bundle, directory, args.block_input, bits)
    else:
        mx.set_default_device(mx.gpu)
        inputs, expected, sha = prediction_fixture(args.bundle, directory, args.foreground,
                                                   args.native_image_library)
    mx.save_safetensors(str(directory / "input.safetensors"), inputs)
    mx.save_safetensors(str(directory / "python-output.safetensors"), {"prediction": expected})
    print(json.dumps({"stage": args.action, "payload_sha256": sha, "shape": list(expected.shape),
                      "bits": bits,
                      "oracle": "python-mlx-cpu" if args.action == "block" else "python-mlx-metal",
                      "mlx_peak_bytes": mx.get_peak_memory()}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
