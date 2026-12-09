"""Torch-free MLX implementation of DINOv2 (ViT with SwiGLU or GELU MLP) and image preprocessing.

Loads HuggingFace ``model.safetensors`` directly via ``mx.load`` without importing Torch.
Supports both paint (BitImageProcessor 256->224 crop, 16x16 bicubic pos interpolation)
and shape (518x518 native 37x37 grid or custom square resize).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cubic_weights(x: np.ndarray, a: float = -0.75) -> np.ndarray:
    """PyTorch bicubic interpolation kernel (Catmull-Rom with a=-0.75)."""
    ax = np.abs(x)
    w = np.zeros_like(ax, dtype=np.float64)
    m1 = ax <= 1.0
    m2 = (ax > 1.0) & (ax < 2.0)
    t1 = ax[m1]
    w[m1] = ((a + 2.0) * t1 - (a + 3.0)) * t1 * t1 + 1.0
    t2 = ax[m2]
    w[m2] = ((a * t2 - 5.0 * a) * t2 + 8.0 * a) * t2 - 4.0 * a
    return w


def _bicubic_1d_matrix(in_size: int, out_size: int) -> np.ndarray:
    """Exact linear operator matching torch.nn.functional.interpolate(mode='bicubic', align_corners=False)."""
    scale = in_size / float(out_size)
    dst = np.arange(out_size, dtype=np.float64)
    src = (dst + 0.5) * scale - 0.5
    base = np.floor(src).astype(np.int64)
    offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
    coords = base[:, None] + offsets[None, :]
    weights = _cubic_weights(src[:, None] - coords)
    weights /= weights.sum(axis=1, keepdims=True)
    clamped = np.clip(coords, 0, in_size - 1)
    mat = np.zeros((out_size, in_size), dtype=np.float64)
    for k in range(4):
        np.add.at(mat, (np.arange(out_size), clamped[:, k]), weights[:, k])
    return mat.astype(np.float32)


def bicubic_interpolate_pos_grid(grid_hwc: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Separable 2D bicubic resize of [H, W, C] float32 grid matching PyTorch align_corners=False."""
    in_h, in_w, dim = grid_hwc.shape
    if in_h == new_h and in_w == new_w:
        return grid_hwc.astype(np.float32, copy=False)
    x = grid_hwc.astype(np.float32, copy=False)
    mh = _bicubic_1d_matrix(in_h, new_h)
    mw = _bicubic_1d_matrix(in_w, new_w)
    # Apply along H: [new_h, in_h] @ [in_h, in_w * dim] -> [new_h, in_w, dim]
    tmp = (mh @ x.reshape(in_h, in_w * dim)).reshape(new_h, in_w, dim)
    # Apply along W: transpose to [in_w, new_h * dim]
    tmp_w = tmp.transpose(1, 0, 2).reshape(in_w, new_h * dim)
    out = (mw @ tmp_w).reshape(new_w, new_h, dim).transpose(1, 0, 2)
    return np.ascontiguousarray(out)


def _resize_shortest_edge(image: Image.Image, shortest_edge: int, resample: int) -> Image.Image:
    width, height = image.size
    if width <= height:
        new_w = shortest_edge
        new_h = int(round(shortest_edge * height / width))
    else:
        new_h = shortest_edge
        new_w = int(round(shortest_edge * width / height))
    if (new_w, new_h) == (width, height):
        return image
    return image.resize((new_w, new_h), resample=resample)


def _center_crop(image: Image.Image, crop_h: int, crop_w: int) -> Image.Image:
    width, height = image.size
    top = int((height - crop_h) // 2)
    left = int((width - crop_w) // 2)
    return image.crop((left, top, left + crop_w, top + crop_h))


def preprocess_for_paint(
    images: Image.Image | Sequence[Image.Image],
    *,
    shortest_edge: int = 256,
    crop_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Torch-free equivalent of HuggingFace BitImageProcessor for DINOv2 paint conditioning.

    Returns float32 NCHW array [B, 3, crop_size, crop_size].
    """
    if isinstance(images, Image.Image):
        img_list = [images]
    else:
        img_list = list(images)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    batch = []
    for img in img_list:
        rgb = img.convert("RGB")
        resized = _resize_shortest_edge(rgb, shortest_edge, Image.Resampling.BICUBIC)
        cropped = _center_crop(resized, crop_size, crop_size)
        arr = np.asarray(cropped, dtype=np.float32) * (1.0 / 255.0)
        arr = (arr - mean_arr) / std_arr
        batch.append(np.transpose(arr, (2, 0, 1)))
    return np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)


def preprocess_for_shape(
    images: Image.Image | Sequence[Image.Image],
    *,
    image_size: int = 518,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    image_ops=None,
) -> np.ndarray:
    """Torch-free image preprocessing for Shape DinoImageEncoder (float32 bilinear resize + normalize).

    Matches torchvision.transforms.Resize(image_size, BILINEAR) on float32 [0, 1] tensors.
    Returns float32 NCHW array [B, 3, image_size, image_size].
    """
    if isinstance(images, Image.Image):
        img_list = [images]
    else:
        img_list = list(images)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    batch = []
    for img in img_list:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
        h, w = arr.shape[:2]
        if w <= h:
            new_w = image_size
            new_h = int(round(image_size * h / w))
        else:
            new_h = image_size
            new_w = int(round(image_size * w / h))
        if (new_w, new_h) != (w, h):
            if image_ops is None:
                import cv2

                arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                arr = image_ops.resize_linear_rgb(arr, (new_w, new_h))
        top = (new_h - image_size) // 2
        left = (new_w - image_size) // 2
        arr = arr[top:top + image_size, left:left + image_size]
        arr = (arr - mean_arr) / std_arr
        batch.append(np.transpose(arr, (2, 0, 1)))
    return np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    return mx.fast.layer_norm(x, weight, bias, eps)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _gelu(x: mx.array) -> mx.array:
    return x * 0.5 * (1.0 + mx.erf(x * (2.0 ** -0.5)))


class MLXDinoV2:
    """Torch-free MLX DINOv2 ViT backbone (supports SwiGLU and standard GELU MLPs)."""

    def __init__(self, weights: dict[str, mx.array], config: dict, dtype: mx.Dtype):
        self.weights = weights
        self.config = config
        self.dtype = dtype
        self.hidden_size = int(config["hidden_size"])
        self.num_layers = int(config["num_hidden_layers"])
        self.num_heads = int(config["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.patch_size = int(config["patch_size"])
        self.layer_norm_eps = float(config.get("layer_norm_eps", 1e-6))
        self.use_swiglu = bool(config.get("use_swiglu_ffn", False))
        self._pos_cache: dict[tuple[int, int], mx.array] = {}

        # Pre-transpose patch projection weight OIHW -> OHWI once
        proj_w = weights["embeddings.patch_embeddings.projection.weight"]
        if proj_w.shape[1] == int(config.get("num_channels", 3)) and proj_w.shape[-1] == self.patch_size:
            self._patch_weight_ohwi = proj_w.transpose(0, 2, 3, 1)
        else:
            self._patch_weight_ohwi = proj_w
        self._patch_bias = weights["embeddings.patch_embeddings.projection.bias"]
        self._cls_token = weights["embeddings.cls_token"]
        self._pos_embed_raw = weights["embeddings.position_embeddings"]

    def _get_pos_embed(self, height: int, width: int) -> mx.array:
        key = (height, width)
        cached = self._pos_cache.get(key)
        if cached is not None:
            return cached
        new_h = height // self.patch_size
        new_w = width // self.patch_size
        num_positions = int(self._pos_embed_raw.shape[1]) - 1
        if new_h * new_w == num_positions and height == width:
            pos = self._pos_embed_raw.astype(self.dtype)
        else:
            orig_pos = np.array(self._pos_embed_raw.astype(mx.float32))
            cls_pos = orig_pos[:, :1, :]
            sqrt_n = int(round(num_positions ** 0.5))
            patch_grid = orig_pos[0, 1:, :].reshape(sqrt_n, sqrt_n, self.hidden_size)
            interp = bicubic_interpolate_pos_grid(patch_grid, new_h, new_w)
            patch_pos = interp.reshape(1, new_h * new_w, self.hidden_size)
            combined = np.concatenate([cls_pos, patch_pos], axis=1)
            pos = mx.array(combined).astype(self.dtype)
        mx.eval(pos)
        self._pos_cache[key] = pos
        return pos

    def forward_pixel_values(self, pixel_values_nchw: mx.array | np.ndarray) -> mx.array:
        """Run DINOv2 on NCHW normalized pixel values [B, 3, H, W], returning last_hidden_state [B, 1+N, C]."""
        x = mx.array(pixel_values_nchw).astype(self.dtype)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"pixel_values must be NCHW with 3 channels, got {x.shape}")
        batch, _, height, width = x.shape
        x_nhwc = x.transpose(0, 2, 3, 1)
        patches = mx.conv2d(
            x_nhwc,
            self._patch_weight_ohwi,
            stride=self.patch_size,
            padding=0,
        ) + self._patch_bias.reshape(1, 1, 1, -1)
        tokens = patches.reshape(batch, -1, self.hidden_size)
        cls = mx.broadcast_to(self._cls_token, (batch, 1, self.hidden_size))
        hidden = mx.concatenate([cls, tokens], axis=1) + self._get_pos_embed(height, width)

        w = self.weights
        scale = self.head_dim ** -0.5
        eps = self.layer_norm_eps

        for idx in range(self.num_layers):
            prefix = f"encoder.layer.{idx}."
            normed = _layer_norm(hidden, w[prefix + "norm1.weight"], w[prefix + "norm1.bias"], eps)
            ap = prefix + "attention.attention."
            q = normed @ w[ap + "query.weight"].T + w[ap + "query.bias"]
            k = normed @ w[ap + "key.weight"].T + w[ap + "key.bias"]
            v = normed @ w[ap + "value.weight"].T + w[ap + "value.bias"]
            seq = hidden.shape[1]
            q = q.reshape(batch, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(batch, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(batch, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(batch, seq, self.hidden_size)
            attn_out = attn @ w[prefix + "attention.output.dense.weight"].T + w[prefix + "attention.output.dense.bias"]
            hidden = hidden + attn_out * w[prefix + "layer_scale1.lambda1"]

            normed2 = _layer_norm(hidden, w[prefix + "norm2.weight"], w[prefix + "norm2.bias"], eps)
            if self.use_swiglu:
                ff = normed2 @ w[prefix + "mlp.weights_in.weight"].T + w[prefix + "mlp.weights_in.bias"]
                half = ff.shape[-1] // 2
                ff = _silu(ff[..., :half]) * ff[..., half:]
                mlp_out = ff @ w[prefix + "mlp.weights_out.weight"].T + w[prefix + "mlp.weights_out.bias"]
            else:
                ff = _gelu(normed2 @ w[prefix + "mlp.fc1.weight"].T + w[prefix + "mlp.fc1.bias"])
                mlp_out = ff @ w[prefix + "mlp.fc2.weight"].T + w[prefix + "mlp.fc2.bias"]
            hidden = hidden + mlp_out * w[prefix + "layer_scale2.lambda1"]

        return _layer_norm(hidden, w["layernorm.weight"], w["layernorm.bias"], eps)

    def encode_paint_images(self, images: Image.Image | Sequence[Image.Image]) -> mx.array:
        """Encode reference PIL image(s) for paint conditioning -> [1, N*257, 1536]."""
        pixel_values = preprocess_for_paint(images)
        states = self.forward_pixel_values(pixel_values)
        return states.reshape(1, -1, self.hidden_size)

    def encode_shape_images(self, images: Image.Image | Sequence[Image.Image], *,
                            image_size: int = 518, use_cls_token: bool = True,
                            image_ops=None) -> mx.array:
        """Encode PIL image(s) for shape conditioning -> [B, N_tokens, C]."""
        pixel_values = preprocess_for_shape(images, image_size=image_size, image_ops=image_ops)
        states = self.forward_pixel_values(pixel_values)
        if not use_cls_token:
            states = states[:, 1:, :]
        return states

    __call__ = forward_pixel_values


def load_dinov2(model_dir: str | Path, *, dtype: str = "float16") -> MLXDinoV2:
    """Load DINOv2 directly from HuggingFace safetensors + config.json without Torch."""
    if dtype not in {"float16", "float32"}:
        raise ValueError("dtype must be float16 or float32")
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    safetensors_path = model_dir / "model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"missing DINOv2 safetensors: {safetensors_path}")
    target_dtype = getattr(mx, dtype)
    raw = mx.load(str(safetensors_path))
    weights = {}
    for k, v in raw.items():
        if k == "embeddings.position_embeddings":
            # Keep position embeddings in fp32 for exact bicubic interpolation
            weights[k] = v.astype(mx.float32)
        else:
            weights[k] = v.astype(target_dtype)
    return MLXDinoV2(weights, config, target_dtype)
