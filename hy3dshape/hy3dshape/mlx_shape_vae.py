"""Torch-free MLX ShapeVAE decoder (post_kl + 16-layer Transformer + CrossAttentionDecoder + octree MC)."""

from __future__ import annotations

import math
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from skimage import measure
import trimesh

from .mlx_vae_decoder import MLXCrossAttentionDecoder


class MLXShapeResidualAttentionBlock(nn.Module):
    """Exact MLX port of hy3dshape.models.autoencoders.attention_blocks.ResidualAttentionBlock."""

    def __init__(self, width: int = 1024, heads: int = 16, qkv_bias: bool = False, qk_norm: bool = True):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln_1 = nn.LayerNorm(width, eps=1e-6)
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        else:
            self.q_norm = None
            self.k_norm = None

        self.ln_2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp_fc = nn.Linear(width, width * 4)
        self.mlp_proj = nn.Linear(width * 4, width)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.ln_1(x)
        bs, n_ctx, _ = h.shape
        qkv = self.c_qkv(h).reshape(bs, n_ctx, self.heads, 3 * self.head_dim)
        q = qkv[..., :self.head_dim]
        k = qkv[..., self.head_dim:2 * self.head_dim]
        v = qkv[..., 2 * self.head_dim:]
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(bs, n_ctx, self.width)
        x = x + self.c_proj(attn)
        x = x + self.mlp_proj(nn.gelu(self.mlp_fc(self.ln_2(x))))
        return x


def _extract_near_surface_mask_np(grid_logits: np.ndarray, alpha: float) -> np.ndarray:
    """NumPy port of extract_near_surface_volume_fn for 3D octree refinement."""
    val = grid_logits.astype(np.float32) + float(alpha)
    valid = val > -9000.0
    sign = np.sign(val)

    def neighbor(shift: int, axis: int) -> np.ndarray:
        if shift > 0:
            padded = np.pad(val, [(0, 1) if a == axis else (0, 0) for a in range(3)], mode="edge")
            sl = [slice(1, None) if a == axis else slice(None) for a in range(3)]
        else:
            padded = np.pad(val, [(1, 0) if a == axis else (0, 0) for a in range(3)], mode="edge")
            sl = [slice(None, -1) if a == axis else slice(None) for a in range(3)]
        nb = padded[tuple(sl)]
        return np.where(nb > -9000.0, nb, val)

    same_sign = np.ones_like(valid, dtype=bool)
    for axis in (0, 1, 2):
        for shift in (1, -1):
            same_sign &= (np.sign(neighbor(shift, axis)) == sign)
    return ((~same_sign) & valid).astype(np.int32)


def _dilate_3d_box(mask: np.ndarray) -> np.ndarray:
    """3x3x3 binary dilation matching nn.Conv3d(1, 1, 3, padding=1, ones) > 0."""
    m = mask > 0
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    D0, D1, D2 = m.shape
    out = np.zeros_like(m, dtype=bool)
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                out |= padded[dx:dx + D0, dy:dy + D1, dz:dz + D2]
    return out.astype(np.int32)


def _generate_dense_grid_points(bbox_min: np.ndarray, bbox_max: np.ndarray, octree_resolution: int):
    num_cells = int(octree_resolution)
    x = np.linspace(bbox_min[0], bbox_max[0], num_cells + 1, dtype=np.float32)
    y = np.linspace(bbox_min[1], bbox_max[1], num_cells + 1, dtype=np.float32)
    z = np.linspace(bbox_min[2], bbox_max[2], num_cells + 1, dtype=np.float32)
    xs, ys, zs = np.meshgrid(x, y, z, indexing="ij")
    xyz = np.stack((xs, ys, zs), axis=-1)
    grid_size = [num_cells + 1, num_cells + 1, num_cells + 1]
    return xyz, grid_size


def _drop_postmerge_repeated_index_faces(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Remove only triangles collapsed by Trimesh's default vertex merge.

    ``Trimesh(..., process=True)`` may merge coincident Marching Cubes vertices.
    A face that then repeats an index has no surface, and can make an otherwise
    closed mesh fail topology checks.  Do not call Trimesh's generic degenerate
    face removal here: this narrow repair keeps valid thin triangles, vertex
    order, face order, and winding unchanged.
    """
    faces = np.asarray(mesh.faces)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    if not np.all(keep):
        mesh.faces = faces[keep].copy()
    return mesh


class MLXShapeVAE(nn.Module):
    """Torch-free MLX ShapeVAE decoder (post_kl + Transformer + geo_decoder + octree MC)."""

    def __init__(
        self,
        *,
        num_latents: int = 4096,
        embed_dim: int = 64,
        width: int = 1024,
        heads: int = 16,
        num_decoder_layers: int = 16,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        scale_factor: float = 1.0039506158752403,
    ):
        super().__init__()
        self.num_latents = num_latents
        self.embed_dim = embed_dim
        self.width = width
        self.heads = heads
        self.scale_factor = float(scale_factor)

        self.post_kl = nn.Linear(embed_dim, width)
        self.resblocks = [
            MLXShapeResidualAttentionBlock(width=width, heads=heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
            for _ in range(num_decoder_layers)
        ]
        self.geo_decoder = MLXCrossAttentionDecoder(
            width=width,
            heads=heads,
            mlp_expand_ratio=4,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            fourier_out_dim=51,
        )

    def decode_latents(self, latents: mx.array) -> mx.array:
        """Transform diffused latents [B, 4096, 64] -> [B, 4096, 1024] for volume querying."""
        x = self.post_kl(latents * (1.0 / self.scale_factor))
        for blk in self.resblocks:
            x = blk(x)
        return x

    def query_volume_hierarchical(
        self,
        decoded_latents: mx.array,
        *,
        bounds: float = 1.01,
        octree_resolution: int = 384,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
        min_resolution: int = 63,
    ) -> Tuple[np.ndarray, int]:
        """Coarse-to-fine octree volume decoding entirely in MLX (with KV caching)."""
        resolutions = []
        r = int(octree_resolution)
        if r < min_resolution:
            resolutions.append(r)
        while r >= min_resolution:
            resolutions.append(r)
            r = r // 2
        resolutions.reverse()
        final_resolution = resolutions[-1]

        bbox_min = np.array([-bounds, -bounds, -bounds], dtype=np.float32)
        bbox_max = np.array([bounds, bounds, bounds], dtype=np.float32)
        bbox_size = bbox_max - bbox_min

        # Precompute KV cache once for this shape's latents
        self.geo_decoder._cached_kv = None
        self.geo_decoder.cache_kv(decoded_latents)
        lat_dtype = decoded_latents.dtype

        def eval_points(points_np: np.ndarray) -> np.ndarray:
            n_pts = points_np.shape[0]
            out_chunks = []
            for start in range(0, n_pts, num_chunks):
                q = mx.array(points_np[start:start + num_chunks][None, ...], dtype=lat_dtype)
                logits = self.geo_decoder(q)
                mx.eval(logits)
                out_chunks.append(np.array(logits[0, :, 0], dtype=np.float32))
            return np.concatenate(out_chunks, axis=0)

        # Coarse level
        xyz0, grid_size0 = _generate_dense_grid_points(bbox_min, bbox_max, resolutions[0])
        pts0 = xyz0.reshape(-1, 3)
        grid_logits = eval_points(pts0).reshape(tuple(grid_size0))

        # Hierarchical refinement levels
        for octree_depth_now in resolutions[1:]:
            gsize = (octree_depth_now + 1, octree_depth_now + 1, octree_depth_now + 1)
            step = bbox_size / float(octree_depth_now)
            next_index = np.zeros(gsize, dtype=np.int32)
            # Preserve coarse interior/exterior sign for unqueried far-from-surface cells
            # so Marching Cubes produces a clean single-shell watertight manifold.
            coarse_inside = grid_logits > mc_level
            coarse_up = np.repeat(np.repeat(np.repeat(coarse_inside, 2, axis=0), 2, axis=1), 2, axis=2)
            coarse_up = coarse_up[:gsize[0], :gsize[1], :gsize[2]]
            next_logits = np.where(coarse_up, 10000.0, -10000.0).astype(np.float32)

            curr_points = _extract_near_surface_mask_np(grid_logits, mc_level)
            curr_points = curr_points + (np.abs(grid_logits) < 0.95).astype(np.int32)
            expand_num = 0 if octree_depth_now == final_resolution else 1
            for _ in range(expand_num):
                curr_points = _dilate_3d_box(curr_points)

            cx, cy, cz = np.nonzero(curr_points > 0)
            next_index[cx * 2, cy * 2, cz * 2] = 1
            for _ in range(2 - expand_num):
                next_index = _dilate_3d_box(next_index)

            nx, ny, nz = np.nonzero(next_index > 0)
            if nx.size == 0:
                grid_logits = next_logits
                continue
            pts = np.stack([nx, ny, nz], axis=1).astype(np.float32) * step[None, :] + bbox_min[None, :]
            vals = eval_points(pts)
            next_logits[nx, ny, nz] = vals
            grid_logits = next_logits

        self.geo_decoder._cached_kv = None
        return grid_logits, final_resolution

    def latents_to_mesh(
        self,
        latents: mx.array,
        *,
        bounds: float = 1.01,
        octree_resolution: int = 384,
        mc_level: float = 0.0,
        num_chunks: int = 20000,
    ) -> trimesh.Trimesh:
        """Decode latents to a centered trimesh via MLX octree + Lewiner Marching Cubes."""
        decoded = self.decode_latents(latents)
        mx.eval(decoded)
        grid_logits, actual_res = self.query_volume_hierarchical(
            decoded,
            bounds=bounds,
            octree_resolution=octree_resolution,
            mc_level=mc_level,
            num_chunks=num_chunks,
        )
        vertices, faces, _, _ = measure.marching_cubes(grid_logits, mc_level, method="lewiner")
        bbox_min = np.array([-bounds, -bounds, -bounds], dtype=np.float32)
        bbox_size = np.array([2.0 * bounds] * 3, dtype=np.float32)
        grid_size = np.array([actual_res + 1] * 3, dtype=np.float32)
        vertices = (vertices / grid_size * bbox_size + bbox_min).astype(np.float32)
        faces = np.ascontiguousarray(faces[:, ::-1])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return _drop_postmerge_repeated_index_faces(mesh)
