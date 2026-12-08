"""Rebuild and fingerprint the archived occluded512 reference inputs on Torch/MPS."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import AutoencoderKL

from probe_fixed_conditions import fixed_posterior
from validate_mlx_reference_report import EXPECTED_CHECKPOINT_SHA256


IMAGE_SHA = "4260b9a45c39fc4045bae81d27f8eb17127cdb201df614193077268d996ce436"
VAE_SHA = "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc"
INPUT_HASHES = {
    "reference_sample": "b5e9fb3634c1568ae8060365bc6380696af5426819b26c8f7ba7c7aaa6182828",
    "reference_timestep": "867f503d3215fde7cde441e502ae50aa8666855541d12f7fe9611319a618b982",
    "reference_encoder_hidden_states": "3dafa5985144fc2c79c2049efbb4c02cdd9875878629af58506ba7c52499ecf3",
}
BOX = (192, 128, 320, 384)
POSTERIOR_SEED = 20261027


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def restore(model_dir, image_path, output):
    checkpoint = model_dir / "unet/diffusion_pytorch_model.bin"
    for path, expected in ((checkpoint, EXPECTED_CHECKPOINT_SHA256),
                           (model_dir / "vae/diffusion_pytorch_model.bin", VAE_SHA),
                           (image_path, IMAGE_SHA)):
        if sha256(path) != expected:
            raise ValueError(f"source SHA256 mismatch: {path}")
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(image_path) as source:
        image = source.resize((512, 512))
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        image = background
    image = image.convert("RGB")
    ImageDraw.Draw(image).rectangle(BOX, fill="white")
    image.save(output / "reference.png")

    vae = AutoencoderKL.from_pretrained(model_dir / "vae", local_files_only=True,
                                        use_safetensors=False, torch_dtype=torch.float16).eval().to("mps")
    pixels = torch.tensor(np.array(image) / 255.).unsqueeze(0).permute(0, 3, 1, 2).to("mps", torch.float16)
    posterior = vae.encode((pixels - 0.5) * 2.).latent_dist
    latent = fixed_posterior(posterior, POSTERIOR_SEED).sample() * vae.config.scaling_factor
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    arrays = {
        "reference_sample": latent.repeat(3, 1, 1, 1).cpu().numpy(),
        "reference_timestep": np.array(0, dtype=np.int64),
        "reference_encoder_hidden_states": state["unet.learned_text_clip_ref"].half().repeat(3, 1, 1).numpy(),
    }
    records = {}
    for name, value in arrays.items():
        path = output / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        actual = sha256(path)
        records[name] = {"sha256": actual, "expected": INPUT_HASHES[name],
                         "historical_exact": actual == INPUT_HASHES[name],
                         "shape": list(value.shape), "dtype": str(value.dtype)}
    report = {"checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "vae_sha256": VAE_SHA,
              "source_image_sha256": IMAGE_SHA, "occlusion_box": BOX, "posterior_seed": POSTERIOR_SEED,
              "torch": torch.__version__, "inputs": records}
    (output / "inputs.json").write_text(json.dumps(report, indent=2) + "\n")
    return all(rec["historical_exact"] for rec in records.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="paint model containing unet/ and vae/")
    parser.add_argument("--image", type=Path, default=Path(__file__).resolve().parents[2] / "assets/demo.png")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if restore(args.model_dir, args.image, args.output) else 1)
