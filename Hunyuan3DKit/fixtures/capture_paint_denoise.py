#!/usr/bin/env python3
"""Record the six-view Quality pipeline's FP16 inputs and 15-step Python oracle."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from paint_denoise import STEPS, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
AZIMUTHS = [0, 90, 180, 270, 0, 180]


def rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (512, 512):
            raise ValueError(f"Expected a 512×512 RGB image at {path}")
        return image.copy()


def capture(images, output, bundles, model, dino):
    import mlx.core as mx

    from hy3dpaint.mlx_cfg import combine_classifier_free
    from hy3dpaint.mlx_paint_pipeline import MLXPaintPipeline
    from hy3dpaint.mlx_unet import get_3d_rotary_pos_embed
    from hy3dpaint.mlx_unipc_scheduler import MLXUniPCScheduler

    reference = rgb(images / "reference.png")
    normals = [rgb(images / f"normal_{i}.png") for i in range(6)]
    positions = [rgb(images / f"position_{i}.png") for i in range(6)]
    weights = bundles / "paint-inner-unet-fp16.safetensors"
    config = model / "scheduler/scheduler_config.json"
    pipeline = MLXPaintPipeline(
        vae_bundle=bundles / "paint-vae-full-fp16.safetensors",
        vae_config=model / "vae/config.json",
        dino_dir=dino,
        condition_bundle=bundles / "conditions.safetensors",
        inner_unet_bundle=weights,
        reference_unet_bundle=bundles / "paint-reference-unet-fp32.safetensors",
        scheduler_config=config,
        vae_encode_chunk_size=1,
        vae_decode_chunk_size=1,
        lean_reference_unet=True,
    )
    inner = pipeline.inner_unet
    conditions = {}
    predictions = []

    def record(sample, timestep, text, **kwargs):
        if not predictions:
            conditions.update(model_input=sample, paint_text=text, paint_dino=kwargs["dino_hidden_states"])
            conditions.update(kwargs["condition_embed_dict"])
            for length, entry in kwargs["position_voxel_indices"].items():
                xyz = mx.repeat(entry["voxel_indices"], 2, axis=0)
                cos, sin = get_3d_rotary_pos_embed(xyz, 64, entry["voxel_resolution"])
                conditions[f"cos_{length}"] = cos
                conditions[f"sin_{length}"] = sin
        noise = inner(sample, timestep, text, **kwargs)
        predictions.append(noise)
        return noise

    # Instrument only this instance. Keep the pipeline's own scheduler as an independent check.
    pipeline.inner_unet = record
    generated = pipeline.generate(reference, normals, positions, camera_azims=AZIMUTHS,
                                  num_inference_steps=STEPS, guidance_scale=3, seed=0)
    scheduler = MLXUniPCScheduler.from_config(pipeline.scheduler_config)
    scheduler.set_timesteps(STEPS)
    latent = conditions["model_input"][:12, :4]
    records = {
        "initial_latents": latent,
        "timestep": mx.array(scheduler.timesteps, dtype=mx.int32),
        "sigma": mx.array(scheduler.sigmas, dtype=mx.float32),
    }
    for index, (timestep, noise) in enumerate(zip(scheduler.timesteps.tolist(), predictions, strict=True)):
        guided = combine_classifier_free(noise, 3, AZIMUTHS, 2)
        latent = scheduler.step(guided, timestep, latent)
        mx.eval(guided, latent)
        records.update({f"noise_{index}": noise, f"guided_{index}": guided, f"latent_{index}": latent})
    if np.array(latent).tobytes() != generated["final_latents_nchw"].tobytes():
        raise ValueError("Recorded Paint trajectory differs from the live Quality pipeline")

    output.mkdir()
    pixels = output / "reference.rgb8"
    pixels.write_bytes(reference.tobytes())
    inputs = output / "conditions.safetensors"
    trajectory = output / "python-output.safetensors"
    mx.save_safetensors(str(inputs), conditions)
    mx.save_safetensors(str(trajectory), records)
    report = {path.name: sha256(path) for path in (weights, config, pixels, inputs, trajectory)}
    (output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Reference and six normal/position image pairs in Quality order")
    parser.add_argument("output", type=Path, help="New directory outside inputs and model assets")
    args = parser.parse_args()
    images, output = args.images.resolve(strict=True), args.output.resolve()
    artifacts = Path(os.environ.get("HUNYUAN3D_ARTIFACTS_ROOT", ROOT / "artifacts")).resolve()
    bundles = Path(os.environ.get("HUNYUAN3D_MLX_BUNDLES", artifacts / "mlx-bundles")).resolve() / "paint"
    model = artifacts / "Hunyuan3D-2.1-modelscope/hunyuan3d-paintpbr-v2-1"
    dino = artifacts / "dinov2-giant"
    if output.exists() or any(output.is_relative_to(p.resolve()) for p in (images, artifacts, bundles, model, dino)):
        parser.error("choose a fresh output directory outside the input and artifact trees")
    camera_file = images / "cameras.json"
    if camera_file.exists() and json.loads(camera_file.read_text())["azimuths"] != AZIMUTHS:
        parser.error("unexpected Paint camera order")
    capture(images, output, bundles, model, dino)


if __name__ == "__main__":
    main()
