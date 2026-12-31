"""Compare the extracted C ABI smoothing path to the existing Python adapter."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import trimesh

extension, library, fixture = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("mesh_inpaint_processor", extension)
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)
native = ct.CDLL(str(library)).h3d_mesh_inpaint_smooth
fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
native.argtypes = [fp, u8, ct.c_int, ct.c_int, fp, ct.c_int, fp, ct.c_int, i32, i32, ct.c_int, fp, u8]
native.restype = ct.c_int

mesh = trimesh.load(fixture, force="mesh", process=False)
texture = np.ascontiguousarray(mesh.visual.material.baseColorTexture.convert("RGB")
                               .resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
mask = np.full(texture.shape[:2], 255, dtype=np.uint8)
mask[:, 40:72] = 0
pos = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
uv = np.ascontiguousarray(mesh.visual.uv, dtype=np.float32)
faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
actual_tex, actual_mask = np.empty_like(texture), np.empty_like(mask)
expected_tex, expected_mask = binding.meshVerticeInpaint(texture, mask, pos, uv, faces, faces, "smooth")
status = native(texture, mask, texture.shape[1], texture.shape[0], pos, len(pos), uv, len(uv),
                faces, faces, len(faces), actual_tex, actual_mask)
if status:
    raise SystemExit(f"native geometry failed with status {status}")
delta = np.abs(actual_tex - expected_tex)
result = {"faces": len(faces), "new_filled_texels": int(np.sum((mask == 0) & (actual_mask > 0))),
          "mask_identical": bool(np.array_equal(actual_mask, expected_mask)), "max_rgb_error": float(delta.max())}
result["passed"] = result["mask_identical"] and result["max_rgb_error"] <= 1e-6 and result["new_filled_texels"] > 0
print(json.dumps(result, indent=2))
sys.exit(0 if result["passed"] else 1)
