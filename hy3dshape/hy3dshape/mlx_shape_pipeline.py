"""Torch-free end-to-end MLX Shape Generation Pipeline (R5).

Executes the entire Hunyuan3D-2.1 shape pipeline in MLX without importing
PyTorch, Diffusers, or Transformers:
  1. ImageProcessorV2 recenter/resize + 518x518 DINOv2-Large conditioning
  2. HunYuanDiTPlain (21 blocks, 6 MoE layers) + FlowMatchEulerDiscreteScheduler + CFG
  3. ShapeVAE (post_kl + 16-layer Transformer + KV-cached CrossAttentionDecoder)
  4. Hierarchical octree volume decoding + Marching Cubes -> trimesh.Trimesh
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from PIL import Image
import trimesh

from hy3dpaint.mlx_dinov2 import MLXDinoV2, preprocess_for_shape
from .mlx_dit import MLXHunYuanDiTPlain
from .mlx_shape_vae import MLXShapeVAE


def recenter_image_v2(
    image: Image.Image | str | Path,
    *,
    size: int = 512,
    border_ratio: float = 0.15,
    image_ops=None,
) -> Image.Image:
    """Torch-free equivalent of hy3dshape.preprocessors.ImageProcessorV2."""
    if image_ops is None:
        import cv2

        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {image}")
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            elif img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.asarray(image.convert("RGBA"))
    else:
        if isinstance(image, (str, Path)):
            with Image.open(image) as pil_img:
                img = np.asarray(pil_img.convert("RGBA"))
        else:
            img = np.asarray(image.convert("RGBA"))

    if img.shape[-1] == 4:
        mask = img[..., 3]
    else:
        mask = np.full(img.shape[:2], 255, dtype=np.uint8)
        img = np.concatenate([img, mask[..., None]], axis=-1)

    H, W, C = img.shape
    canvas_size = max(H, W)
    result = np.zeros((canvas_size, canvas_size, C), dtype=np.uint8)

    coords = np.nonzero(mask)
    if coords[0].size == 0:
        raise ValueError("input image alpha mask is empty")
    x_min, x_max = int(coords[0].min()), int(coords[0].max())
    y_min, y_max = int(coords[1].min()), int(coords[1].max())
    h = x_max - x_min
    w = y_max - y_min
    if h == 0 or w == 0:
        raise ValueError("input image foreground bounding box is empty")

    desired_size = int(canvas_size * (1.0 - border_ratio))
    scale = desired_size / float(max(h, w))
    h2 = int(h * scale)
    w2 = int(w * scale)
    x2_min = (canvas_size - h2) // 2
    y2_min = (canvas_size - w2) // 2
    crop = img[x_min:x_max, y_min:y_max]
    if image_ops is None:
        result[x2_min:x2_min + h2, y2_min:y2_min + w2] = cv2.resize(
            crop, (w2, h2), interpolation=cv2.INTER_AREA
        )
    else:
        result[x2_min:x2_min + h2, y2_min:y2_min + w2] = image_ops.resize_area_rgba(
            crop, (w2, h2)
        )

    bg = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    alpha = result[..., 3:4].astype(np.float32) / 255.0
    rgb = np.clip(result[..., :3] * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    if image_ops is None:
        rgb_resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        rgb_resized = image_ops.resize_cubic_rgb(rgb, (size, size))
    return Image.fromarray(rgb_resized, mode="RGB")


class MLXFlowMatchEulerScheduler:
    """Exact Torch-free port of hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0):
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.timesteps: np.ndarray | None = None
        self.sigmas: np.ndarray | None = None
        self.step_index: int = 0

    def set_timesteps(self, num_inference_steps: int, sigmas: np.ndarray | None = None) -> None:
        if sigmas is None:
            sigmas = np.linspace(0.0, 1.0, int(num_inference_steps), dtype=np.float32)
        else:
            sigmas = np.asarray(sigmas, dtype=np.float32)
        sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)
        self.timesteps = sigmas * self.num_train_timesteps
        self.sigmas = np.concatenate([sigmas, np.ones(1, dtype=np.float32)])
        self.step_index = 0

    def step(self, model_output: mx.array, sample: mx.array) -> mx.array:
        sigma = np.float32(self.sigmas[self.step_index])
        sigma_next = np.float32(self.sigmas[self.step_index + 1])
        delta = mx.array(sigma_next - sigma, dtype=model_output.dtype) * model_output
        prev = sample.astype(mx.float32) + delta.astype(mx.float32)
        self.step_index += 1
        return prev.astype(model_output.dtype)


class MLXShapePipeline:
    """Self-contained Torch-free MLX Hunyuan3D-2.1 shape generation pipeline."""

    def __init__(
        self,
        *,
        conditioner_bundle: str | Path,
        dit_bundle: str | Path,
        vae_bundle: str | Path,
        dtype: str = "float16",
        cache_limit_mib: int = 1024,
        image_ops=None,
        staged_loading: bool = False,
    ):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(cache_limit_mib * 1024 * 1024)
        self.dtype = getattr(mx, dtype)
        self.image_ops = image_ops
        self.staged_loading = staged_loading
        self._conditioner_bundle = Path(conditioner_bundle).absolute()
        self._dit_bundle = Path(dit_bundle).absolute()
        self._vae_bundle = Path(vae_bundle).absolute()

        t0 = time.perf_counter()
        self.conditioner = None if staged_loading else self._load_conditioner()
        t_cond = time.perf_counter()
        self.dit = None if staged_loading else self._load_dit()
        t_dit = time.perf_counter()
        self.vae = None if staged_loading else self._load_vae()
        if staged_loading:
            # The sampler needs the latent shape before the decoder weights are loaded.
            from safetensors import safe_open

            with safe_open(self._vae_bundle, framework="np") as bundle:
                self._latent_shape = self._latent_dimensions(bundle.metadata() or {})
        t_vae = time.perf_counter()
        self._setup_timings_s = {
            "conditioner": t_cond - t0,
            "dit": t_dit - t_cond,
            "vae": t_vae - t_dit,
            "total": t_vae - t0,
        }
        self.load_timings_s = self._setup_timings_s.copy()

    @staticmethod
    def _latent_dimensions(metadata):
        return int(metadata.get("num_latents", "4096")), int(metadata.get("embed_dim", "64"))

    def _load_conditioner(self):
        cond_arrays, cond_meta = mx.load(str(self._conditioner_bundle), return_metadata=True)
        cond_config = json.loads(cond_meta["dinov2_config_json"])
        cond_weights = {
            k: (v.astype(mx.float32) if k == "embeddings.position_embeddings" else v.astype(self.dtype))
            for k, v in cond_arrays.items()
        }
        model = MLXDinoV2(cond_weights, cond_config, self.dtype)
        mx.eval(model.weights)
        return model

    def _load_dit(self):
        dit_arrays, dit_meta = mx.load(str(self._dit_bundle), return_metadata=True)
        model = MLXHunYuanDiTPlain(
            input_size=int(dit_meta.get("input_size", "4096")),
            in_channels=int(dit_meta.get("in_channels", "64")),
            hidden_size=int(dit_meta.get("hidden_size", "2048")),
            context_dim=int(dit_meta.get("context_dim", "1024")),
            depth=int(dit_meta.get("depth", "21")),
            num_heads=int(dit_meta.get("num_heads", "16")),
            qk_norm=True,
            qkv_bias=False,
            num_moe_layers=int(dit_meta.get("num_moe_layers", "6")),
            num_experts=int(dit_meta.get("num_experts", "8")),
            moe_top_k=int(dit_meta.get("moe_top_k", "2")),
            evaluate_routed_experts=self.staged_loading,
        )
        model.load_weights([(k, v.astype(self.dtype)) for k, v in dit_arrays.items()], strict=True)
        mx.eval(model.parameters())
        return model

    def _load_vae(self):
        vae_arrays, vae_meta = mx.load(str(self._vae_bundle), return_metadata=True)
        num_latents, embed_dim = self._latent_dimensions(vae_meta)
        model = MLXShapeVAE(
            num_latents=num_latents,
            embed_dim=embed_dim,
            width=int(vae_meta.get("width", "1024")),
            heads=int(vae_meta.get("heads", "16")),
            num_decoder_layers=int(vae_meta.get("num_decoder_layers", "16")),
            qkv_bias=False,
            qk_norm=True,
            scale_factor=float(vae_meta.get("scale_factor", "1.0039506158752403")),
        )
        model.load_weights([(k, v.astype(self.dtype)) for k, v in vae_arrays.items()], strict=False)
        mx.eval(model.parameters())
        return model

    def _encode(self, image, *, border_ratio=0.15, skip_recenter=False):
        if not (skip_recenter and isinstance(image, Image.Image)):
            image = recenter_image_v2(image, size=512, border_ratio=border_ratio, image_ops=self.image_ops)
        pixels = preprocess_for_shape(image, image_size=518, image_ops=self.image_ops)
        conditioner = self.conditioner
        load_s = 0.0
        try:
            if conditioner is None:
                start = time.perf_counter()
                conditioner = self._load_conditioner()
                load_s = time.perf_counter() - start
            features = conditioner.forward_pixel_values(pixels)
            if self.staged_loading:
                mx.eval(features)
            return features, load_s
        finally:
            if self.staged_loading:
                del conditioner
                mx.clear_cache()

    def encode_image(self, image: Image.Image | str | Path, *, border_ratio: float = 0.15) -> mx.array:
        features, _ = self._encode(image, border_ratio=border_ratio)
        return features

    def generate(
        self,
        image: Image.Image | str | Path,
        *,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        octree_resolution: int = 384,
        mc_level: float = 0.0,
        box_v: float = 1.01,
        num_chunks: int = 20000,
        seed: int = 42,
        initial_latents: np.ndarray | None = None,
        skip_recenter: bool = False,
    ) -> dict:
        """Run full Torch-free shape generation from image -> trimesh.Trimesh."""
        mx.clear_cache()
        mx.reset_peak_memory()
        t_start = time.perf_counter()

        # 1. Image conditioning
        t0 = time.perf_counter()
        if self.staged_loading or (skip_recenter and isinstance(image, Image.Image)):
            cond_main, cond_load_s = self._encode(image, skip_recenter=skip_recenter)
        else:
            cond_main = self.encode_image(image)
            cond_load_s = 0.0
        do_cfg = guidance_scale >= 0.0
        if do_cfg:
            uncond = mx.zeros_like(cond_main)
            cond = mx.concatenate([cond_main, uncond], axis=0).astype(self.dtype)
        else:
            cond = cond_main.astype(self.dtype)
        mx.eval(cond)
        t_cond = time.perf_counter() - t0 - cond_load_s

        # 2. Flow-matching Euler sampling with MLX DiT
        t0 = time.perf_counter()
        scheduler = MLXFlowMatchEulerScheduler(num_train_timesteps=1000, shift=1.0)
        scheduler.set_timesteps(num_inference_steps)

        if initial_latents is not None:
            latents = mx.array(initial_latents, dtype=self.dtype)
        else:
            shape = self._latent_shape if self.vae is None else (self.vae.num_latents, self.vae.embed_dim)
            rng = np.random.default_rng(seed)
            latents = mx.array(
                rng.standard_normal((1, *shape)).astype(np.float16),
                dtype=self.dtype,
            )
        mx.eval(latents)

        dit = self.dit
        dit_load_s = 0.0
        try:
            if dit is None:
                start = time.perf_counter()
                dit = self._load_dit()
                dit_load_s = time.perf_counter() - start
            for t_val in scheduler.timesteps.tolist():
                latent_in = mx.concatenate([latents, latents], axis=0) if do_cfg else latents
                t_norm = mx.full((latent_in.shape[0],), float(t_val) / 1000.0, dtype=self.dtype)
                pred = dit(latent_in, t_norm, cond)
                if do_cfg:
                    pred_cond = pred[:1]
                    pred_uncond = pred[1:]
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                latents = scheduler.step(pred, latents)
                mx.eval(latents)
        finally:
            if self.staged_loading:
                del dit
                mx.clear_cache()
        t_dit = time.perf_counter() - t0 - dit_load_s

        # 3. ShapeVAE decoding + octree + Marching Cubes
        t0 = time.perf_counter()
        vae = self.vae
        vae_load_s = 0.0
        try:
            if vae is None:
                vae = self._load_vae()
                vae_load_s = time.perf_counter() - t0
            mesh = vae.latents_to_mesh(
                latents,
                bounds=box_v,
                octree_resolution=octree_resolution,
                mc_level=mc_level,
                num_chunks=num_chunks,
            )
        finally:
            if self.staged_loading:
                del vae
                mx.clear_cache()
        t_vae = time.perf_counter() - t0 - vae_load_s

        deferred_s = cond_load_s + dit_load_s + vae_load_s
        total_s = time.perf_counter() - t_start - deferred_s
        if self.staged_loading:
            self.load_timings_s = self._setup_timings_s.copy()
            self.load_timings_s["conditioner"] += cond_load_s
            self.load_timings_s["dit"] += dit_load_s
            self.load_timings_s["vae"] += vae_load_s
            self.load_timings_s["total"] += deferred_s
        peak_mem = int(mx.get_peak_memory())
        mx.clear_cache()

        return {
            "mesh": mesh,
            "latents": np.array(latents),
            "timings_s": {
                "conditioner": t_cond,
                "dit": t_dit,
                "vae_and_mc": t_vae,
                "total": total_s,
            },
            "mlx_peak_memory_bytes": peak_mem,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
        }
