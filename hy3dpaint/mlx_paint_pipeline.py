"""Torch-free end-to-end MLX multiview PBR paint diffusion pipeline (R4).

Runs the full paint neural stack in MLX without importing PyTorch, Diffusers,
or Transformers:
  1. Paint VAE encoder (reference, normal, position maps)
  2. DINOv2-giant + DINO projector + learned text CLIP embeddings
  3. Multiresolution position voxel indices
  4. Dual-stream reference UNet (fp32) -> 16-layer reference cache
  5. Inner 2.5D UNet (fp16) + 3-branch camera-scaled CFG + 15-step UniPC
  6. Paint VAE decoder (fp16, chunked) -> 12 RGB PIL images (6 albedo + 6 MR)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Sequence

import mlx.core as mx
import numpy as np
from PIL import Image

from .mlx_cfg import combine_classifier_free
from .mlx_condition_bundle import load_bundle as load_condition_bundle
from .mlx_dinov2 import load_dinov2
from .mlx_dino_projector import MLXDinoProjector
from .mlx_paint_vae import load_vae
from .mlx_position_indices import calc_multires_voxel_idxs_mlx
from .mlx_unet import HunyuanInnerUNet
from .mlx_unipc_scheduler import MLXUniPCScheduler
from .mlx_weight_bundle import load_model_weights, load_reference_model_weights


def _to_rgb_pil(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (127, 127, 127))
        bg.paste(image, mask=image.getchannel("A"))
        return bg
    return image.convert("RGB")


def _pil_list_to_01_nhwc(images: Sequence[Image.Image], bg_rgb=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Match HunyuanPaintPipeline.convert_pil_list_to_tensor (alpha composite on white bg)."""
    bg = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    out = []
    for img in images:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] > 3:
            alpha = arr[:, :, 3:4]
            arr = arr[:, :, :3] * alpha + bg * (1.0 - alpha)
        out.append(arr)
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.float32)


def _postprocess_nhwc_to_pil(decoded_nhwc: np.ndarray) -> list[Image.Image]:
    clipped = np.clip(decoded_nhwc.astype(np.float32) / 2.0 + 0.5, 0.0, 1.0)
    uint8 = np.round(clipped * 255.0).astype(np.uint8)
    return [Image.fromarray(uint8[i], mode="RGB") for i in range(uint8.shape[0])]


class MLXPaintPipeline:
    """Self-contained Torch-free MLX multiview PBR paint diffusion pipeline."""

    def __init__(
        self,
        *,
        vae_bundle: str | Path,
        vae_config: str | Path,
        dino_dir: str | Path,
        condition_bundle: str | Path,
        inner_unet_bundle: str | Path,
        reference_unet_bundle: str | Path,
        scheduler_config: str | Path,
        unet_source_sha256: str | None = None,
        unet_config_sha256: str | None = None,
        vae_source_sha256: str | None = None,
        vae_dtype: str = "float16",
        dino_dtype: str = "float16",
        reference_dtype: str = "float32",
        vae_decode_chunk_size: int = 2,
        vae_encode_chunk_size: int = 0,
        lean_reference_unet: bool = False,
        rowwise_reference_linear2: bool = True,
        cache_limit_mib: int = 1024,
        staged_loading: bool = False,
    ):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(cache_limit_mib * 1024 * 1024)

        self.vae_decode_chunk_size = int(vae_decode_chunk_size)
        self.vae_encode_chunk_size = int(vae_encode_chunk_size)
        self.reference_dtype = getattr(mx, reference_dtype)
        self.rowwise_reference_linear2 = bool(rowwise_reference_linear2)
        self.scheduler_config = json.loads(Path(scheduler_config).read_text())
        self.staged_loading = staged_loading
        self._dino_dir = Path(dino_dir).absolute()
        self._dino_dtype = dino_dtype
        self._reference_bundle = Path(reference_unet_bundle).absolute()
        self._lean_reference = lean_reference_unet
        self._inner_bundle = Path(inner_unet_bundle).absolute()
        self._reference_bundle_dtype = reference_dtype
        self._unet_options = {
            "expected_source_sha256": unet_source_sha256,
            "expected_config_sha256": unet_config_sha256,
        }

        t0 = time.perf_counter()
        self.vae = load_vae(
            vae_bundle,
            vae_config,
            source_sha256=vae_source_sha256,
            expected_dtype=vae_dtype,
        )
        mx.eval(self.vae.weights)
        t_vae = time.perf_counter()

        self.dino = None if staged_loading else self._load_dino()
        t_dino = time.perf_counter()

        cond_arrays, _ = load_condition_bundle(
            condition_bundle,
            expected_source_sha256=unet_source_sha256 or _read_meta(condition_bundle, "source_sha256"),
            expected_config_sha256=unet_config_sha256 or _read_meta(condition_bundle, "config_sha256"),
        )
        self.dino_projector = MLXDinoProjector()
        self.dino_projector.proj.weight = cond_arrays["image_proj_model_dino.proj.weight"]
        self.dino_projector.proj.bias = cond_arrays["image_proj_model_dino.proj.bias"]
        self.dino_projector.norm.weight = cond_arrays["image_proj_model_dino.norm.weight"]
        self.dino_projector.norm.bias = cond_arrays["image_proj_model_dino.norm.bias"]
        self.learned_text_clip_albedo = cond_arrays["learned_text_clip_albedo"]
        self.learned_text_clip_mr = cond_arrays["learned_text_clip_mr"]
        self.learned_text_clip_ref = cond_arrays["learned_text_clip_ref"]
        mx.eval(self.dino_projector.parameters(), self.learned_text_clip_albedo,
                self.learned_text_clip_mr, self.learned_text_clip_ref)

        reference_model = HunyuanInnerUNet(
            input_channels=4,
            transformer_norm_eps=1e-6,
            reference_only=lean_reference_unet,
        )
        reference_load_options = {"strict": True} if lean_reference_unet else {}
        self.reference_unet = load_reference_model_weights(
            reference_model,
            reference_unet_bundle,
            expected_source_sha256=unet_source_sha256,
            expected_dtype=reference_dtype,
            expected_config_sha256=unet_config_sha256,
            **reference_load_options,
        )
        if self.rowwise_reference_linear2:
            self.reference_unet._rowwise_time_linear_2 = True
        t_ref = time.perf_counter()

        self.inner_unet = None if staged_loading else self._load_inner()
        t_inner = time.perf_counter()

        self._setup_timings_s = {
            "vae": t_vae - t0,
            "dino": t_dino - t_vae,
            "reference_unet": t_ref - t_dino,
            "inner_unet": t_inner - t_ref,
            "total": t_inner - t0,
        }
        self.load_timings_s = self._setup_timings_s.copy()

    def _load_inner(self):
        return load_model_weights(
            HunyuanInnerUNet(),
            self._inner_bundle,
            expected_dtype="float16",
            **self._unet_options,
        )

    def _load_dino(self):
        model = load_dinov2(self._dino_dir, dtype=self._dino_dtype)
        mx.eval(model.weights)
        return model

    def _load_reference(self):
        model = (
            HunyuanInnerUNet(input_channels=4, reference_only=True)
            if self._lean_reference else HunyuanInnerUNet()
        )
        model = load_reference_model_weights(
            model, self._reference_bundle, strict=self._lean_reference,
            expected_dtype=self._reference_bundle_dtype, **self._unet_options,
        )
        if self.rowwise_reference_linear2:
            model._rowwise_time_linear_2 = True
        return model

    def generate(
        self,
        reference_image: Image.Image | Sequence[Image.Image],
        normal_images: Sequence[Image.Image],
        position_images: Sequence[Image.Image],
        *,
        camera_azims: Sequence[float] = (0, 90, 180, 270, 0, 180),
        num_inference_steps: int = 15,
        guidance_scale: float = 3.0,
        reference_scale: float = 1.0,
        mva_scale: float = 1.0,
        width: int = 512,
        height: int = 512,
        seed: int = 0,
        initial_latents_nchw: np.ndarray | None = None,
        deterministic_vae_encode: bool = True,
    ) -> dict:
        """Run full Torch-free multiview PBR generation and return PIL images + stage ledger."""
        mx.clear_cache()
        mx.reset_peak_memory()
        t_start = time.perf_counter()

        ref_list = [_to_rgb_pil(reference_image)] if isinstance(reference_image, Image.Image) else [_to_rgb_pil(im) for im in reference_image]
        n_ref = len(ref_list)
        n_views = len(normal_images)
        n_pbr = 2
        if len(position_images) != n_views or len(camera_azims) != n_views:
            raise ValueError("normal_images, position_images, and camera_azims must share length")

        rng = np.random.default_rng(seed)

        # 1. VAE encode reference, normal, and position images
        t0 = time.perf_counter()
        ref_01_nhwc = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in ref_list], axis=0)
        ref_neg1 = (ref_01_nhwc - 0.5) * 2.0
        encode_options = {"deterministic": deterministic_vae_encode, "scale": True}
        if deterministic_vae_encode and self.vae_encode_chunk_size:
            encode_options["chunk_size"] = self.vae_encode_chunk_size
        ref_lat_nhwc = self.vae.encode(ref_neg1, **encode_options)

        norm_01_nhwc = _pil_list_to_01_nhwc(normal_images)
        pos_01_nhwc = _pil_list_to_01_nhwc(position_images)
        norm_lat_nhwc = self.vae.encode((norm_01_nhwc - 0.5) * 2.0, **encode_options)
        pos_lat_nhwc = self.vae.encode((pos_01_nhwc - 0.5) * 2.0, **encode_options)

        # Convert to NCHW fp16 for UNet
        ref_lat = ref_lat_nhwc.transpose(0, 3, 1, 2).astype(mx.float16)     # [N_ref, 4, H_r/8, W_r/8]
        norm_lat = norm_lat_nhwc.transpose(0, 3, 1, 2).astype(mx.float16)   # [N_views, 4, H/8, W/8]
        pos_lat = pos_lat_nhwc.transpose(0, 3, 1, 2).astype(mx.float16)     # [N_views, 4, H/8, W/8]
        mx.eval(ref_lat, norm_lat, pos_lat)
        t_vae_enc = time.perf_counter() - t0

        # 2. DINOv2 + projector (with 3-branch CFG: [0, 0, dino_proj])
        dino = self.dino
        dino_load_s = 0.0
        if dino is None:
            t0 = time.perf_counter()
            dino = self._load_dino()
            dino_load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        dino_raw = zeros_dino = dino_cfg = None
        try:
            dino_raw = dino.encode_paint_images(ref_list).astype(mx.float16)  # [1, N_ref*257, 1536]
            zeros_dino = mx.zeros_like(dino_raw)
            dino_cfg = mx.concatenate([zeros_dino, zeros_dino, dino_raw], axis=0)  # [3, N_ref*257, 1536]
            dino_proj = self.dino_projector(dino_cfg).astype(mx.float16)           # [3, N_ref*257*4, 1024]
            mx.eval(dino_proj)
        finally:
            if self.staged_loading:
                del dino, dino_raw, zeros_dino, dino_cfg
                mx.clear_cache()
        t_dino = time.perf_counter() - t0

        # 3. Position voxel indices ([3, N_views, 3, H, W])
        t0 = time.perf_counter()
        pos_nchw = mx.array(np.transpose(pos_01_nhwc, (0, 3, 1, 2))[None, ...], dtype=mx.float16)  # [1, N_views, 3, H, W]
        pos_cfg = mx.repeat(pos_nchw, 3, axis=0)                                                    # [3, N_views, 3, H, W]
        lat_h = height // 8
        position_voxel_indices = calc_multires_voxel_idxs_mlx(
            pos_cfg,
            grid_resolutions=(lat_h, lat_h // 2, lat_h // 4, lat_h // 8),
            voxel_resolutions=(lat_h * 8, lat_h * 4, lat_h * 2, lat_h),
        )
        mx.eval([entry["voxel_indices"] for entry in position_voxel_indices.values()])
        t_pos = time.perf_counter() - t0

        # 4. Dual-stream reference UNet forward (fp32) -> 16-layer fp16 cache
        reference = self.reference_unet
        reference_load_s = 0.0
        if reference is None:
            t0 = time.perf_counter()
            reference = self._load_reference()
            reference_load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref_lat_cfg = enc_ref = ref_out = None
        try:
            ref_lat_cfg = mx.repeat(ref_lat[None, ...], 3, axis=0).reshape(3 * n_ref, 4, ref_lat.shape[2], ref_lat.shape[3])
            enc_ref = mx.broadcast_to(
                self.learned_text_clip_ref[None, None, :, :],
                (3, n_ref, 77, 1024),
            ).reshape(3 * n_ref, 77, 1024)
            reference_cache: dict[str, mx.array] = {}
            ref_out = reference(
                ref_lat_cfg.astype(self.reference_dtype),
                mx.array([0], dtype=self.reference_dtype),
                enc_ref.astype(self.reference_dtype),
                num_in_batch=n_ref,
                condition_embed_dict={},
                dino_hidden_states=None,
                mode="w",
                reference_cache=reference_cache,
            )
            reference_cache = {k: v.astype(mx.float16) for k, v in reference_cache.items()}
            mx.eval(ref_out, *reference_cache.values())
        finally:
            if self.staged_loading:
                del reference, ref_out, enc_ref, ref_lat_cfg
                mx.clear_cache()
        t_ref = time.perf_counter() - t0

        # 5. Prepare constant generation tensors & 15-step resident MLX UniPC loop
        t0 = time.perf_counter()
        # Learned text embeddings: [3, 2, N_views, 77, 1024] -> [3*2*N_views, 77, 1024]
        pbr_tokens = mx.stack([self.learned_text_clip_albedo, self.learned_text_clip_mr], axis=0)  # [2, 77, 1024]
        enc_gen = mx.broadcast_to(
            pbr_tokens[None, :, None, :, :],
            (3, n_pbr, n_views, 77, 1024),
        ).reshape(3 * n_pbr * n_views, 77, 1024).astype(mx.float16)

        # Normal & position latents repeated across [3, 2, N_views, 4, H/8, W/8] -> [3*2*N_views, 4, H/8, W/8]
        norm_cond = mx.broadcast_to(
            norm_lat[None, None, :, :, :, :],
            (3, n_pbr, n_views, 4, lat_h, lat_h),
        ).reshape(3 * n_pbr * n_views, 4, lat_h, lat_h)
        pos_cond = mx.broadcast_to(
            pos_lat[None, None, :, :, :, :],
            (3, n_pbr, n_views, 4, lat_h, lat_h),
        ).reshape(3 * n_pbr * n_views, 4, lat_h, lat_h)
        ref_scale_arr = mx.array([0.0, reference_scale, reference_scale], dtype=mx.float16)

        scheduler = MLXUniPCScheduler.from_config(self.scheduler_config)
        scheduler.set_timesteps(num_inference_steps)

        if initial_latents_nchw is not None:
            latents = mx.array(initial_latents_nchw, dtype=mx.float16)
        else:
            latents = mx.array(
                rng.standard_normal((n_pbr * n_views, 4, lat_h, lat_h)).astype(np.float16),
                dtype=mx.float16,
            )
        if tuple(latents.shape) != (n_pbr * n_views, 4, lat_h, lat_h):
            raise ValueError(f"unexpected initial latents shape: {latents.shape}")
        mx.eval(latents, enc_gen, norm_cond, pos_cond, ref_scale_arr)

        inner = self.inner_unet
        inner_load_s = 0.0
        try:
            if inner is None:
                start_load = time.perf_counter()
                inner = self._load_inner()
                inner_load_s = time.perf_counter() - start_load
            for t_val in scheduler.timesteps.tolist():
                # Expand latents for 3 CFG branches: [3*12, 4, H/8, W/8]
                lat_cfg = mx.concatenate([latents, latents, latents], axis=0)
                model_in = mx.concatenate([lat_cfg, norm_cond, pos_cond], axis=1)  # [36, 12, 64, 64]
                noise_pred = inner(
                    model_in,
                    mx.array([t_val], dtype=mx.float16),
                    enc_gen,
                    num_in_batch=n_views,
                    condition_embed_dict=reference_cache,
                    dino_hidden_states=dino_proj,
                    position_voxel_indices=position_voxel_indices,
                    ref_scale=ref_scale_arr,
                    mva_scale=mva_scale,
                )
                guided = combine_classifier_free(noise_pred, guidance_scale, camera_azims, n_pbr)
                latents = scheduler.step(guided, t_val, latents)
                mx.eval(latents)
        finally:
            if self.staged_loading:
                del inner
                mx.clear_cache()
        t_denoise = time.perf_counter() - t0 - inner_load_s

        # 6. VAE decode (chunked fp16)
        t0 = time.perf_counter()
        scaled_nhwc = (latents / self.vae.scaling_factor).transpose(0, 2, 3, 1)
        decoded_nhwc_mx = self.vae.decode(scaled_nhwc, chunk_size=self.vae_decode_chunk_size)
        mx.eval(decoded_nhwc_mx)
        decoded_nhwc = np.array(decoded_nhwc_mx)
        images = _postprocess_nhwc_to_pil(decoded_nhwc)
        t_vae_dec = time.perf_counter() - t0

        # Account for this call's deferred loads once, even on a reused pipeline.
        deferred_s = dino_load_s + reference_load_s + inner_load_s
        total_s = time.perf_counter() - t_start - deferred_s
        if self.staged_loading:
            self.load_timings_s = self._setup_timings_s.copy()
            self.load_timings_s["dino"] += dino_load_s
            self.load_timings_s["reference_unet"] += reference_load_s
            self.load_timings_s["inner_unet"] += inner_load_s
            self.load_timings_s["total"] += deferred_s
        peak_mem = int(mx.get_peak_memory())
        mx.clear_cache()

        return {
            "images": images,
            "albedo_images": images[:n_views],
            "mr_images": images[n_views:],
            "final_latents_nchw": np.array(latents),
            "timings_s": {
                "vae_encode": t_vae_enc,
                "dino": t_dino,
                "position_indices": t_pos,
                "reference_unet": t_ref,
                "denoise_15steps": t_denoise,
                "vae_decode": t_vae_dec,
                "total": total_s,
            },
            "mlx_peak_memory_bytes": peak_mem,
            "reference_cache_layers": len(reference_cache),
        }


def _read_meta(path: str | Path, key: str) -> str:
    _, meta = mx.load(str(path), return_metadata=True)
    return meta[key]
