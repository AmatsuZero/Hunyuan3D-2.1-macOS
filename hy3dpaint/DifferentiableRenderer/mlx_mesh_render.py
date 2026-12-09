"""Torch-free Metal + MLX/NumPy mesh renderer and multiview texture baker (R6).

Preserves the exact geometry, camera projection, Metal rasterizer shaders,
back-projection visibility/cosine/border masks, fast weighted texture baking,
vertex/NS UV inpainting, and OBJ/GLB export semantics of ``MeshRender`` without
importing PyTorch or ``custom_rasterizer_kernel``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import numpy as np
from PIL import Image
import trimesh

from .mesh_utils import convert_obj_to_glb, load_mesh, save_mesh

try:
    from .mesh_inpaint_processor import meshVerticeInpaint
except ImportError:
    meshVerticeInpaint = None


def _get_metal_rasterizer():
    from custom_rasterizer.metal_rasterizer import (
        interpolate_numpy,
        metal_available,
        rasterize_image_metal_numpy,
    )
    if not metal_available():
        raise RuntimeError("Native Metal rasterizer is not available on this host")
    return rasterize_image_metal_numpy, interpolate_numpy


def get_mv_matrix_np(elev: float, azim: float, camera_distance: float, center=None) -> np.ndarray:
    """World-to-camera matrix matching DifferentiableRenderer.camera_utils.get_mv_matrix."""
    elev = -elev
    azim = azim + 90
    elev_rad = math.radians(elev)
    azim_rad = math.radians(azim)

    camera_position = np.array([
        camera_distance * math.cos(elev_rad) * math.cos(azim_rad),
        camera_distance * math.cos(elev_rad) * math.sin(azim_rad),
        camera_distance * math.sin(elev_rad),
    ], dtype=np.float64)

    center_arr = np.zeros(3, dtype=np.float64) if center is None else np.asarray(center, dtype=np.float64)
    lookat = center_arr - camera_position
    lookat = lookat / np.linalg.norm(lookat)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(lookat, up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, lookat)
    up = up / np.linalg.norm(up)

    c2w = np.concatenate([np.stack([right, up, -lookat], axis=-1), camera_position[:, None]], axis=-1)
    w2c = np.zeros((4, 4), dtype=np.float64)
    rot_t = c2w[:3, :3].T
    w2c[:3, :3] = rot_t
    w2c[:3, 3:] = -rot_t @ c2w[:3, 3:]
    w2c[3, 3] = 1.0
    return w2c.astype(np.float32)


def get_orthographic_projection_matrix_np(left=-1, right=1, bottom=-1, top=1, near=0, far=2) -> np.ndarray:
    ortho = np.eye(4, dtype=np.float32)
    ortho[0, 0] = 2.0 / (right - left)
    ortho[1, 1] = 2.0 / (top - bottom)
    ortho[2, 2] = -2.0 / (far - near)
    ortho[0, 3] = -(right + left) / (right - left)
    ortho[1, 3] = -(top + bottom) / (top - bottom)
    ortho[2, 3] = -(far + near) / (far - near)
    return ortho


def get_perspective_projection_matrix_np(fovy: float, aspect_wh: float, near: float, far: float) -> np.ndarray:
    fovy_rad = math.radians(fovy)
    return np.array([
        [1.0 / (math.tan(fovy_rad / 2.0) * aspect_wh), 0.0, 0.0, 0.0],
        [0.0, 1.0 / math.tan(fovy_rad / 2.0), 0.0, 0.0],
        [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float32)


def transform_pos_np(mtx: np.ndarray, pos: np.ndarray, keepdim: bool = False) -> np.ndarray:
    t_mtx = np.asarray(mtx, dtype=np.float32)
    p = np.asarray(pos, dtype=np.float32)
    if p.shape[-1] == 3:
        posw = np.concatenate([p, np.ones((p.shape[0], 1), dtype=np.float32)], axis=1)
    else:
        posw = p
    out = posw @ t_mtx.T
    return out if keepdim else out[None, ...]


def _normalize_rows(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norms, eps)


def _ensure_resolution(resolution, default: Tuple[int, int]) -> Tuple[int, int]:
    if resolution is None:
        return default
    if isinstance(resolution, (int, float)):
        return (int(resolution), int(resolution))
    return (int(resolution[0]), int(resolution[1]))


def _dilate_binary_2d(mask_hw: np.ndarray, kernel_size: int, image_ops=None) -> np.ndarray:
    """Match F.conv2d(mask, ones(k, k), padding=k//2) > 0."""
    src = (mask_hw > 0).astype(np.uint8)
    if image_ops is not None:
        dilated = image_ops.dilate_binary(src, kernel_size)
    else:
        import cv2

        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        dilated = cv2.dilate(src, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return np.asarray(dilated, dtype=np.float32)


class MLXMeshRender:
    """Torch-free Metal + MLX/NumPy mesh renderer and texture baker."""

    def __init__(
        self,
        camera_distance: float = 1.45,
        camera_type: str = "orth",
        default_resolution: Union[int, Tuple[int, int]] = 1024,
        texture_size: Union[int, Tuple[int, int]] = 1024,
        bake_mode: str = "back_sample",
        shader_type: str = "face",
        image_ops=None,
    ):
        self.image_ops = image_ops
        self._rasterize_fn, self._interp_fn = _get_metal_rasterizer()
        self.set_default_render_resolution(default_resolution)
        self.set_default_texture_resolution(texture_size)

        self.camera_distance = float(camera_distance)
        self.bake_angle_thres = 75.0
        self.set_boundary_unreliable_scale(2)
        self.bake_mode = bake_mode
        self.shader_type = shader_type

        if camera_type == "orth":
            self.set_orth_scale(1.2)
        elif camera_type == "perspective":
            self.camera_proj_mat = get_perspective_projection_matrix_np(
                49.13, self.default_resolution[1] / self.default_resolution[0], 0.01, 100.0
            )
        else:
            raise ValueError(f"Unsupported camera_type: {camera_type}")

        self.tex = None
        self.tex_mr = None
        self.tex_normalMap = None

    def set_orth_scale(self, ortho_scale: float) -> None:
        self.ortho_scale = float(ortho_scale)
        self.camera_proj_mat = get_orthographic_projection_matrix_np(
            left=-self.ortho_scale * 0.5,
            right=self.ortho_scale * 0.5,
            bottom=-self.ortho_scale * 0.5,
            top=self.ortho_scale * 0.5,
            near=0.1,
            far=100.0,
        )

    def set_default_render_resolution(self, default_resolution) -> None:
        self.default_resolution = _ensure_resolution(default_resolution, (1024, 1024))

    def set_default_texture_resolution(self, texture_size) -> None:
        self.texture_size = _ensure_resolution(texture_size, (1024, 1024))

    def set_boundary_unreliable_scale(self, scale: float) -> None:
        self.bake_unreliable_kernel_size = int(
            (scale / 512.0) * max(self.default_resolution[0], self.default_resolution[1])
        )

    def raster_rasterize(self, pos: np.ndarray, tri: np.ndarray, resolution: Tuple[int, int]):
        h, w = int(resolution[0]), int(resolution[1])
        fi, bc = self._rasterize_fn(pos, tri, w, h)
        rast = np.concatenate([bc, fi[..., None].astype(np.float32)], axis=-1)[None, ...]
        return rast, None

    def raster_interpolate(self, attr: np.ndarray, rast_out: np.ndarray, idx: np.ndarray):
        bc = rast_out[0, ..., :-1]
        fi = rast_out[0, ..., -1].astype(np.int32)
        return self._interp_fn(attr, fi, bc, idx), None

    def load_mesh(self, mesh, scale_factor: float = 1.15, auto_center: bool = True) -> None:
        vtx_pos, pos_idx, vtx_uv, uv_idx, texture_data = load_mesh(mesh)
        self.set_mesh(vtx_pos, pos_idx, vtx_uv=vtx_uv, uv_idx=uv_idx,
                      scale_factor=scale_factor, auto_center=auto_center)
        if texture_data is not None:
            self.set_texture(texture_data)

    def set_mesh(self, vtx_pos, pos_idx, vtx_uv=None, uv_idx=None,
                 scale_factor: float = 1.15, auto_center: bool = True) -> None:
        self.vtx_pos = np.array(vtx_pos, dtype=np.float32, copy=True)
        self.pos_idx = np.array(pos_idx, dtype=np.int32, copy=True)
        if vtx_uv is not None and uv_idx is not None:
            self.vtx_uv = np.array(vtx_uv, dtype=np.float32, copy=True)
            self.uv_idx = np.array(uv_idx, dtype=np.int32, copy=True)
        else:
            self.vtx_uv = None
            self.uv_idx = None

        self.vtx_pos[:, [0, 1]] = -self.vtx_pos[:, [0, 1]]
        self.vtx_pos[:, [1, 2]] = self.vtx_pos[:, [2, 1]]
        if self.vtx_uv is not None:
            self.vtx_uv[:, 1] = 1.0 - self.vtx_uv[:, 1]

        if auto_center:
            max_bb = self.vtx_pos.max(axis=0)
            min_bb = self.vtx_pos.min(axis=0)
            center = (max_bb + min_bb) / 2.0
            scale = float(np.linalg.norm(self.vtx_pos - center, axis=1).max()) * 2.0
            self.vtx_pos = ((self.vtx_pos - center) * (scale_factor / scale)).astype(np.float32)
            self.scale_factor = float(scale_factor)
            self.mesh_normalize_scale_factor = float(scale_factor) / scale
            self.mesh_normalize_scale_center = center[None, :].astype(np.float32)
        else:
            self.scale_factor = 1.0
            self.mesh_normalize_scale_factor = 1.0
            self.mesh_normalize_scale_center = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

        if self.uv_idx is not None:
            self.extract_textiles()

    def get_face_areas(self, from_one_index: bool = False) -> np.ndarray:
        v0 = self.vtx_pos[self.pos_idx[:, 0]]
        v1 = self.vtx_pos[self.pos_idx[:, 1]]
        v2 = self.vtx_pos[self.pos_idx[:, 2]]
        areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1) * 0.5
        if from_one_index:
            areas = np.insert(areas, 0, 0.0)
        return areas

    def get_mesh(self, normalize: bool = True):
        vtx_pos = self.vtx_pos.copy()
        pos_idx = self.pos_idx.copy()
        vtx_uv = self.vtx_uv.copy()
        uv_idx = self.uv_idx.copy()
        if not normalize:
            vtx_pos = vtx_pos / self.mesh_normalize_scale_factor
            vtx_pos = vtx_pos + self.mesh_normalize_scale_center
        vtx_pos[:, [1, 2]] = vtx_pos[:, [2, 1]]
        vtx_pos[:, [0, 1]] = -vtx_pos[:, [0, 1]]
        vtx_uv[:, 1] = 1.0 - vtx_uv[:, 1]
        return vtx_pos, pos_idx, vtx_uv, uv_idx

    def extract_textiles(self) -> None:
        vnum = self.vtx_uv.shape[0]
        vtx_uv4 = np.concatenate(
            [self.vtx_uv, np.zeros((vnum, 1), dtype=np.float32), np.ones((vnum, 1), dtype=np.float32)],
            axis=1,
        )
        vtx_uv_clip = (vtx_uv4.reshape(1, vnum, 4) * 2.0 - 1.0).astype(np.float32)

        rast_out, _ = self.raster_rasterize(vtx_uv_clip, self.uv_idx, resolution=self.texture_size)
        position, _ = self.raster_interpolate(self.vtx_pos, rast_out, self.pos_idx)

        v0 = self.vtx_pos[self.pos_idx[:, 0]]
        v1 = self.vtx_pos[self.pos_idx[:, 1]]
        v2 = self.vtx_pos[self.pos_idx[:, 2]]
        face_normals = _normalize_rows(np.cross(v1 - v0, v2 - v0)).astype(np.float32)
        vertex_normals = trimesh.geometry.mean_vertex_normals(
            vertex_count=self.vtx_pos.shape[0],
            faces=self.pos_idx,
            face_normals=face_normals,
        ).astype(np.float32)
        position_normal, _ = self.raster_interpolate(vertex_normals[None, ...], rast_out, self.pos_idx)

        visible_mask = np.clip(rast_out[0, ..., -1], 0.0, 1.0)
        position = position[0]
        position_normal = position_normal[0].copy()
        tri_ids = rast_out[0, ..., 3].astype(np.int64)
        tri_ids_mask = tri_ids > 0
        tri_ids_zero = (tri_ids - 1) * tri_ids_mask
        position_normal[tri_ids_mask] = face_normals[tri_ids_zero[tri_ids_mask]]

        h, w = position.shape[:2]
        grid_i, grid_j = np.meshgrid(np.arange(h, dtype=np.int64), np.arange(w, dtype=np.int64), indexing="ij")
        mask = visible_mask.reshape(-1) > 0
        pos_valid = position.reshape(-1, 3)[mask]
        norm_valid = position_normal.reshape(-1, 3)[mask]
        pos_valid = np.concatenate([pos_valid, np.ones((pos_valid.shape[0], 1), dtype=np.float32)], axis=-1)
        grid_valid = np.stack([grid_i, grid_j], axis=-1).reshape(-1, 2)[mask]

        texture_indices = np.full((h, w), -1, dtype=np.int64)
        texture_indices.reshape(-1)[grid_valid[:, 0] * w + grid_valid[:, 1]] = np.arange(grid_valid.shape[0], dtype=np.int64)

        self.tex_position = pos_valid
        self.tex_normal = norm_valid
        self.tex_grid = grid_valid
        self.texture_indices = texture_indices

    def _create_view_state(self, elev, azim, camera_distance=None, center=None, resolution=None):
        proj = self.camera_proj_mat
        r_mv = get_mv_matrix_np(
            elev=elev,
            azim=azim,
            camera_distance=self.camera_distance if camera_distance is None else camera_distance,
            center=center,
        )
        pos_camera = transform_pos_np(r_mv, self.vtx_pos, keepdim=True)
        pos_clip = transform_pos_np(proj, pos_camera)
        res = _ensure_resolution(resolution, self.default_resolution)
        return proj, r_mv, pos_camera, pos_clip, res

    def render_alpha(self, elev, azim, camera_distance=None, center=None, resolution=None, return_type="np"):
        _, _, _, pos_clip, res = self._create_view_state(elev, azim, camera_distance, center, resolution)
        rast_out, _ = self.raster_rasterize(pos_clip, self.pos_idx, resolution=res)
        alpha = rast_out[..., -1:].astype(np.int64)
        if return_type == "pl":
            raise ValueError("PIL format not supported for alpha rendering")
        return alpha

    def render_normal(self, elev, azim, camera_distance=None, center=None, resolution=None,
                      bg_color=(1, 1, 1), use_abs_coor=False, normalize_rgb=True, return_type="np"):
        _, _, pos_camera, pos_clip, res = self._create_view_state(elev, azim, camera_distance, center, resolution)
        if use_abs_coor:
            tris = self.vtx_pos[self.pos_idx]
        else:
            cam3 = pos_camera[:, :3] / pos_camera[:, 3:4]
            tris = cam3[self.pos_idx]
        face_normals = _normalize_rows(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])).astype(np.float32)
        rast_out, _ = self.raster_rasterize(pos_clip, self.pos_idx, resolution=res)

        if self.shader_type == "vertex":
            vnorm = trimesh.geometry.mean_vertex_normals(
                vertex_count=self.vtx_pos.shape[0], faces=self.pos_idx, face_normals=face_normals
            ).astype(np.float32)
            normal, _ = self.raster_interpolate(vnorm[None, ...], rast_out, self.pos_idx)
        else:
            tri_ids = rast_out[..., 3].astype(np.int64)
            mask = tri_ids > 0
            tri_z = (tri_ids - 1) * mask
            normal = np.zeros((*rast_out.shape[:3], 3), dtype=np.float32)
            normal[mask] = face_normals[tri_z[mask]]

        vis = np.clip(rast_out[..., -1:], 0.0, 1.0)
        bg = np.asarray(bg_color, dtype=np.float32)
        result = normal * vis + bg * (1.0 - vis)
        if normalize_rgb:
            result = (result + 1.0) * 0.5
        img = result[0]
        if return_type == "pl":
            return Image.fromarray((img * 255.0).astype(np.uint8))
        return img

    def render_position(self, elev, azim, camera_distance=None, center=None, resolution=None,
                        bg_color=(1, 1, 1), return_type="np"):
        _, _, _, pos_clip, res = self._create_view_state(elev, azim, camera_distance, center, resolution)
        rast_out, _ = self.raster_rasterize(pos_clip, self.pos_idx, resolution=res)
        tex_position = (0.5 - self.vtx_pos[:, :3] / self.scale_factor).astype(np.float32)
        position, _ = self.raster_interpolate(tex_position[None, ...], rast_out, self.pos_idx)
        vis = np.clip(rast_out[..., -1:], 0.0, 1.0)
        bg = np.asarray(bg_color, dtype=np.float32)
        img = (position * vis + bg * (1.0 - vis))[0]
        if return_type == "pl":
            return Image.fromarray((img * 255.0).astype(np.uint8))
        return img

    def back_project(self, image, elev, azim, camera_distance=None, center=None, method=None):
        if isinstance(image, Image.Image):
            img_np = np.asarray(image, dtype=np.float32) / 255.0
        else:
            img_np = np.asarray(image, dtype=np.float32)
        if img_np.ndim == 2:
            img_np = img_np[..., None]
        resolution = img_np.shape[:2]
        channel = img_np.shape[-1]

        proj, r_mv, pos_camera, pos_clip, _ = self._create_view_state(
            elev, azim, camera_distance, center, resolution
        )
        cam3 = pos_camera[:, :3] / pos_camera[:, 3:4]
        v0 = cam3[self.pos_idx[:, 0]]
        v1 = cam3[self.pos_idx[:, 1]]
        v2 = cam3[self.pos_idx[:, 2]]
        face_normals = _normalize_rows(np.cross(v1 - v0, v2 - v0)).astype(np.float32)

        tex_depth = cam3[:, 2].reshape(1, -1, 1).astype(np.float32)
        rast_out, _ = self.raster_rasterize(pos_clip, self.pos_idx, resolution=resolution)
        visible_mask = np.clip(rast_out[0, ..., -1:], 0.0, 1.0)

        if self.shader_type == "vertex":
            vnorm = trimesh.geometry.mean_vertex_normals(
                vertex_count=self.vtx_pos.shape[0], faces=self.pos_idx, face_normals=face_normals
            ).astype(np.float32)
            normal = self.raster_interpolate(vnorm[None, ...], rast_out, self.pos_idx)[0][0]
        else:
            tri_ids = rast_out[0, ..., 3].astype(np.int64)
            mask = tri_ids > 0
            tri_z = (tri_ids - 1) * mask
            normal = np.zeros((resolution[0], resolution[1], 3), dtype=np.float32)
            normal[mask] = face_normals[tri_z[mask]]

        depth = self.raster_interpolate(tex_depth, rast_out, self.pos_idx)[0][0]
        vis_bool = visible_mask > 0
        depth_max = float(depth[vis_bool].max())
        depth_min = float(depth[vis_bool].min())
        depth_image = ((depth - depth_min) / (depth_max - depth_min)) * visible_mask

        depth_u8 = (depth_image * 255.0).astype(np.uint8)
        if self.image_ops is not None:
            depth_src = depth_u8[..., 0] if depth_u8.ndim == 3 else depth_u8
            depth_edges = self.image_ops.depth_edges(depth_src)
        else:
            import cv2

            depth_edges = cv2.Canny(depth_u8, 30, 80)
        sketch_image = (depth_edges.astype(np.float32) / 255.0)[..., None]

        # Cosine similarity with lookat = [0, 0, -1]
        norm_len = np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
        cos_image = (-normal[..., 2:3]) / norm_len
        cos_thres = float(np.cos(self.bake_angle_thres / 180.0 * np.pi))
        cos_image[cos_image < cos_thres] = 0.0

        if self.bake_unreliable_kernel_size > 0:
            ksize = self.bake_unreliable_kernel_size * 2 + 1
            inv_dil = _dilate_binary_2d(1.0 - visible_mask[..., 0], ksize, image_ops=self.image_ops)
            visible_mask = (1.0 - inv_dil)[..., None]
            sketch_dil = _dilate_binary_2d(sketch_image[..., 0], ksize, image_ops=self.image_ops)[..., None]
            sketch_image = sketch_dil
            visible_mask = visible_mask * (sketch_image < 0.5)

        cos_image[visible_mask == 0] = 0.0

        bake_method = self.bake_mode if method is None else method
        if bake_method != "back_sample":
            raise ValueError(f"MLXMeshRender currently supports bake_mode='back_sample', got {bake_method!r}")

        # Exact IEEE fp32 projection on MLX GPU (avoid TF32 matmul rounding on 4D clip coords)
        img_proj = np.array([
            [proj[0, 0], 0.0, 0.0, 0.0],
            [0.0, proj[1, 1], 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)
        transform = mx.array(r_mv.T @ img_proj, dtype=mx.float32)
        tex_pos_mx = mx.array(self.tex_position, dtype=mx.float32)
        # Elementwise sum across 4 coords runs in full fp32 precision on Metal (no TF32 truncation)
        v_proj_mx = mx.sum(tex_pos_mx[:, :, None] * transform[None, :, :], axis=1)
        mx.eval(v_proj_mx)
        v_proj = np.array(v_proj_mx)

        inner_mask = (
            (v_proj[:, 0] <= 1.0) & (v_proj[:, 0] >= -1.0)
            & (v_proj[:, 1] <= 1.0) & (v_proj[:, 1] >= -1.0)
        )
        img_x = np.clip(((np.clip(v_proj[:, 0], -1.0, 1.0) * 0.5 + 0.5) * resolution[0]).astype(np.int64), 0, resolution[0] - 1)
        img_y = np.clip(((np.clip(v_proj[:, 1], -1.0, 1.0) * 0.5 + 0.5) * resolution[1]).astype(np.int64), 0, resolution[1] - 1)
        indices = img_y * resolution[0] + img_x

        sampled_z = depth.reshape(-1)[indices]
        sampled_m = visible_mask.reshape(-1)[indices]
        sampled_w = cos_image.reshape(-1)[indices]
        v_z = v_proj[:, 2]
        depth_thres = 3e-3

        valid_mask = (np.abs(v_z - sampled_z) < depth_thres) & ((sampled_m * sampled_w) > 0.0) & inner_mask
        valid_idx = np.nonzero(valid_mask)[0]

        idx_v = indices[valid_idx]
        sampled_b = sketch_image.reshape(-1)[idx_v]
        sampled_w_v = sampled_w[valid_idx]

        wx = (((v_proj[valid_idx, 0] * 0.5 + 0.5) * resolution[0]) - img_x[valid_idx])[:, None]
        wy = (((v_proj[valid_idx, 1] * 0.5 + 0.5) * resolution[1]) - img_y[valid_idx])[:, None]
        ix = img_x[valid_idx]
        iy = img_y[valid_idx]
        ix_r = np.clip(ix + 1, 0, resolution[0] - 1)
        iy_r = np.clip(iy + 1, 0, resolution[1] - 1)
        idx_lr = iy * resolution[0] + ix_r
        idx_rl = iy_r * resolution[0] + ix
        idx_rr = iy_r * resolution[0] + ix_r

        rgb_flat = img_np.reshape(-1, channel)
        sampled_rgb = (
            (rgb_flat[idx_v] * (1.0 - wx) + rgb_flat[idx_lr] * wx) * (1.0 - wy)
            + (rgb_flat[idx_rl] * (1.0 - wx) + rgb_flat[idx_rr] * wx) * wy
        ).astype(np.float32)

        th, tw = self.texture_size
        texture = np.zeros((th * tw, channel), dtype=np.float32)
        cos_map = np.zeros((th * tw,), dtype=np.float32)
        boundary_map = np.zeros((th * tw,), dtype=np.float32)

        valid_tex_indices = self.tex_grid[valid_idx, 0] * tw + self.tex_grid[valid_idx, 1]
        texture[valid_tex_indices] = sampled_rgb
        cos_map[valid_tex_indices] = sampled_w_v
        boundary_map[valid_tex_indices] = sampled_b

        return (
            texture.reshape(th, tw, channel),
            cos_map.reshape(th, tw, 1),
            boundary_map.reshape(th, tw, 1),
        )

    def fast_bake_texture(self, textures: Sequence[np.ndarray], cos_maps: Sequence[np.ndarray]):
        channel = textures[0].shape[-1]
        texture_merge = mx.zeros((*self.texture_size, channel), dtype=mx.float32)
        trust_map_merge = mx.zeros((*self.texture_size, 1), dtype=mx.float32)
        for tex_np, cos_np in zip(textures, cos_maps):
            tex_mx = mx.array(tex_np, dtype=mx.float32)
            cos_mx = mx.array(cos_np, dtype=mx.float32)
            view_sum = float(mx.sum(cos_mx > 0).item())
            if view_sum > 0:
                painted_sum = float(mx.sum((cos_mx > 0) & (trust_map_merge > 0)).item())
                if painted_sum / view_sum > 0.99:
                    continue
            texture_merge = texture_merge + tex_mx * cos_mx
            trust_map_merge = trust_map_merge + cos_mx
            mx.eval(texture_merge, trust_map_merge)
        texture_merge = texture_merge / mx.maximum(trust_map_merge, 1e-8)
        mx.eval(texture_merge)
        return np.array(texture_merge), np.array(trust_map_merge > 1e-8)

    def uv_inpaint(self, texture: np.ndarray, mask: np.ndarray, vertex_inpaint: bool = True, method: str = "NS") -> np.ndarray:
        texture_np = np.ascontiguousarray(texture, dtype=np.float32)
        mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask_u8.ndim == 3:
            mask_u8 = mask_u8[..., 0]
        if vertex_inpaint and meshVerticeInpaint is not None:
            vtx_pos, pos_idx, vtx_uv, uv_idx = self.get_mesh()
            texture_np, mask_u8 = meshVerticeInpaint(
                texture_np, mask_u8,
                np.ascontiguousarray(vtx_pos, dtype=np.float32),
                np.ascontiguousarray(vtx_uv, dtype=np.float32),
                np.ascontiguousarray(pos_idx, dtype=np.int32),
                np.ascontiguousarray(uv_idx, dtype=np.int32),
            )
        if method == "NS":
            texture_u8 = np.clip(texture_np * 255.0, 0, 255).astype(np.uint8)
            if self.image_ops is not None:
                return self.image_ops.inpaint_rgb(texture_u8, 255 - mask_u8)
            import cv2

            return cv2.inpaint(texture_u8, 255 - mask_u8, 3, cv2.INPAINT_NS)
        return np.clip(texture_np * 255.0, 0, 255).astype(np.uint8)

    def _convert_tex(self, tex, force_set: bool = False) -> np.ndarray:
        if not force_set:
            if isinstance(tex, np.ndarray):
                tex_img = Image.fromarray(np.clip(tex * 255.0, 0, 255).astype(np.uint8))
            else:
                tex_img = tex
            tex_img = tex_img.resize(self.texture_size).convert("RGB")
            return np.asarray(tex_img, dtype=np.float32) / 255.0
        return np.asarray(tex, dtype=np.float32)

    def set_texture(self, tex, force_set: bool = False) -> None:
        self.tex = self._convert_tex(tex, force_set=force_set)

    def set_texture_mr(self, mr, force_set: bool = False) -> None:
        self.tex_mr = self._convert_tex(mr, force_set=force_set)

    def set_texture_normal(self, normal, force_set: bool = False) -> None:
        self.tex_normalMap = self._convert_tex(normal, force_set=force_set)

    def get_texture(self) -> np.ndarray:
        return self.tex

    def get_texture_mr(self):
        if self.tex_mr is None:
            return None, None
        metallic = np.repeat(self.tex_mr[:, :, 0:1], repeats=3, axis=2)
        roughness = np.repeat(self.tex_mr[:, :, 1:2], repeats=3, axis=2)
        return metallic, roughness

    def get_texture_normal(self):
        return self.tex_normalMap

    def _downsample_rgb(self, arr: np.ndarray) -> np.ndarray:
        size = (arr.shape[1] // 2, arr.shape[0] // 2)
        if self.image_ops is not None:
            return self.image_ops.resize_linear_rgb(arr, size)
        import cv2

        return cv2.resize(arr, size)

    def save_mesh(self, mesh_path: str, downsample: bool = False) -> None:
        vtx_pos, pos_idx, vtx_uv, uv_idx = self.get_mesh(normalize=False)
        texture_data = self.get_texture()
        texture_metallic, texture_roughness = self.get_texture_mr()
        texture_normal = self.get_texture_normal()
        if downsample:
            texture_data = self._downsample_rgb(texture_data)
            if texture_metallic is not None:
                texture_metallic = self._downsample_rgb(texture_metallic)
            if texture_roughness is not None:
                texture_roughness = self._downsample_rgb(texture_roughness)
            if texture_normal is not None:
                texture_normal = self._downsample_rgb(texture_normal)
        save_mesh(
            mesh_path,
            vtx_pos,
            pos_idx,
            vtx_uv,
            uv_idx,
            texture_data,
            metallic=texture_metallic,
            roughness=texture_roughness,
            normal=texture_normal,
            image_ops=self.image_ops,
        )


class MLXViewProcessor:
    """Torch-free multiview selection, normal/position rendering, baking, and inpainting."""

    def __init__(self, render: MLXMeshRender, bake_exp: float = 4.0):
        self.render = render
        self.bake_exp = float(bake_exp)

    def render_normal_multiview(self, camera_elevs, camera_azims, use_abs_coor=True):
        return [
            self.render.render_normal(elev, azim, use_abs_coor=use_abs_coor, return_type="pl")
            for elev, azim in zip(camera_elevs, camera_azims)
        ]

    def render_position_multiview(self, camera_elevs, camera_azims):
        return [
            self.render.render_position(elev, azim, return_type="pl")
            for elev, azim in zip(camera_elevs, camera_azims)
        ]

    def bake_view_selection(self, candidate_elevs, candidate_azims, candidate_weights, max_selected_view_num):
        original_resolution = self.render.default_resolution
        self.render.set_default_render_resolution(1024)
        face_areas = self.render.get_face_areas(from_one_index=True)
        face_area_ratios = face_areas / face_areas.sum()
        self.render.set_boundary_unreliable_scale(2)

        viewed_tri_idxs = []
        for elev, azim in zip(candidate_elevs, candidate_azims):
            alpha = self.render.render_alpha(elev, azim, return_type="np")
            viewed_tri_idxs.append(set(np.unique(alpha.reshape(-1)).tolist()))

        selected_elevs, selected_azims, selected_weights = [], [], []
        is_selected = [False] * len(candidate_elevs)
        total_viewed = set()
        for idx in range(min(6, len(candidate_elevs))):
            selected_elevs.append(candidate_elevs[idx])
            selected_azims.append(candidate_azims[idx])
            selected_weights.append(candidate_weights[idx])
            is_selected[idx] = True
            total_viewed.update(viewed_tri_idxs[idx])

        for _ in range(max_selected_view_num - len(selected_weights)):
            max_inc = 0.0
            max_idx = -1
            for idx in range(len(candidate_elevs)):
                if is_selected[idx]:
                    continue
                new_tris = viewed_tri_idxs[idx] - total_viewed
                inc = float(face_area_ratios[list(new_tris)].sum()) if new_tris else 0.0
                if inc > max_inc:
                    max_inc = inc
                    max_idx = idx
            if max_inc > 0.01:
                is_selected[max_idx] = True
                selected_elevs.append(candidate_elevs[max_idx])
                selected_azims.append(candidate_azims[max_idx])
                selected_weights.append(candidate_weights[max_idx])
                total_viewed.update(viewed_tri_idxs[max_idx])
            else:
                break

        self.render.set_default_render_resolution(original_resolution)
        return selected_elevs, selected_azims, selected_weights

    def bake_from_multiview(self, views, camera_elevs, camera_azims, view_weights):
        project_textures, project_weighted_cos = [], []
        for view, elev, azim, weight in zip(views, camera_elevs, camera_azims, view_weights):
            tex, cos_map, _ = self.render.back_project(view, elev, azim)
            project_textures.append(tex)
            project_weighted_cos.append(weight * (cos_map ** self.bake_exp))
        texture, trust_mask = self.render.fast_bake_texture(project_textures, project_weighted_cos)
        return texture, trust_mask

    def texture_inpaint(self, texture: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        inpainted_u8 = self.render.uv_inpaint(texture, mask_u8)
        return inpainted_u8.astype(np.float32) / 255.0
