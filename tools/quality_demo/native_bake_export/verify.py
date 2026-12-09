"""Replay macOS mask dilation and material export. Archive mode does not import cv2."""

import argparse
import ctypes
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pixels(path):
    with Image.open(path) as image:
        return np.array(image)


def kernels(tmp):
    folder = Path(__file__).resolve().parent
    mask_library, resize_library = (tmp / name for name in ("mask.dylib", "resize.dylib"))
    flags = ["-O3", "-Wall", "-Wextra", "-Werror", "-pedantic", "-dynamiclib"]
    subprocess.run(["xcrun", "clang", "-std=c11", *flags, str(folder / "mask_dilate.c"),
                    "-framework", "Accelerate", "-o", str(mask_library)], check=True)
    subprocess.run(["xcrun", "clang++", "-std=c++17", *flags, str(folder.parent / "native_shape_input/resize.cpp"),
                    "-o", str(resize_library)], check=True)
    mask = ctypes.CDLL(str(mask_library)).maximum8
    linear = ctypes.CDLL(str(resize_library)).linear_rgb32
    ptr, sz, dim = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    mask.argtypes, mask.restype = [ptr, sz, sz, ptr, sz], dim
    linear.argtypes, linear.restype = [ptr, dim, dim, ptr, dim, dim], dim
    return mask, linear


def dilate(fn, mask, k):
    if (mask.ndim != 2 or mask.dtype != np.uint8 or not mask.size or mask.max() > 1
            or k < 1 or k % 2 != 1):
        raise ValueError("expected a nonempty binary uint8 mask and an odd positive kernel")
    mask = np.ascontiguousarray(mask)
    out = np.empty_like(mask)
    h, w = mask.shape
    if fn(mask.ctypes.data, w, h, out.ctypes.data, k):
        raise RuntimeError("vImageMax_Planar8 failed")
    return out


def downsample(fn, src):
    if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.float32:
        raise ValueError("expected float32 RGB")
    src = np.ascontiguousarray(src)
    h, w = src.shape[:2]
    dst = np.empty((h // 2, w // 2, 3), np.float32)
    if fn(src.ctypes.data, w, h, dst.ctypes.data, w // 2, h // 2):
        raise RuntimeError("native half-size resize failed")
    return dst


def material_bytes(src, gray):
    data = (src * 255).astype(np.uint8)
    if gray:
        if not (np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(data[..., 0], data[..., 2])):
            raise ValueError("expected replicated metallic or roughness values")
        data = np.ascontiguousarray(data[..., 0])
    encoded = BytesIO()
    Image.fromarray(data).save(encoded, format="JPEG", quality=95, optimize=False,
                               progressive=False, **({} if gray else {"subsampling": 2}))
    return data, encoded.getvalue()


def synthetic(mask_fn, resize_fn):
    import cv2  # Oracle only. Not needed for archive replay.
    rng = np.random.default_rng(7610)
    for h, w in ((15, 17), (64, 64), (53, 89)):
        y, x = np.indices((h, w))
        for src in (np.zeros((h, w)), np.ones((h, w)), (x == 0) | (y == h - 1),
                    ((x + y) % 11) == 0, rng.integers(2, size=(h, w))):
            src = src.astype(np.uint8)
            for k in (3, 5, 9):
                ref = cv2.dilate(src, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
                if not np.array_equal(dilate(mask_fn, src, k), ref):
                    raise ValueError("synthetic dilation mismatch")
        for gray in (False, True):
            src = rng.integers(256, size=(h, w, 3), dtype=np.uint8).astype(np.float32) / 255
            if gray:
                src = np.repeat(src[..., :1], 3, axis=-1)
            ref = cv2.resize(src, (w // 2, h // 2))
            dst = downsample(resize_fn, src)
            if dst.tobytes() != ref.tobytes():
                raise ValueError("synthetic resize mismatch")
            _, encoded = material_bytes(dst, gray)
            rgb = (ref * 255).astype(np.uint8)
            buf = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if gray else rgb[..., ::-1]
            ok, expected = cv2.imencode(".jpg", buf)
            if not ok or expected.tobytes() != encoded:
                raise ValueError("synthetic JPEG mismatch")
    print("45 binary masks and six downsampled RGB/grayscale JPEGs matched OpenCV")


def replay(mask_fn, resize_fn, results, atlases):
    cases = set()
    for file in sorted(results.glob("*/result.json")):
        report = json.loads(file.read_text())
        case = report["case"]
        if case not in {"robot", "aloe", "coffee"} or case in cases:
            raise ValueError(f"unexpected or duplicate archived case: {case}")
        cases.add(case)
        for j, row in enumerate(report["native_dilation"]):
            mask = pixels(file.parent / f"mask-{j % 12:02d}.png")
            if sha(mask.tobytes()) != row["input"] or sha(dilate(mask_fn, mask, row["kernel"]).tobytes()) != row["output"]:
                raise ValueError(f"{case}: mask {j} disagrees with the recorded bake")
        if len(report["native_dilation"]) != 24 or len(report["native_downsample"]) != 3:
            raise ValueError(f"{case}: incomplete bake")
        old = atlases / f"{case}-01"
        color = pixels(old / "reference-albedo.png").astype(np.float32) / 255
        mr = pixels(old / "reference-mr.png").astype(np.float32) / 255
        for j, (ch, src) in enumerate((("", color), ("_metallic", np.repeat(mr[..., :1], 3, axis=-1)),
                                       ("_roughness", np.repeat(mr[..., 1:2], 3, axis=-1)))):
            down = report["native_downsample"][j]
            dst = downsample(resize_fn, src)
            if sha(src.tobytes()) != down["input_sha256"] or sha(dst.tobytes()) != down["sha256"]:
                raise ValueError(f"{case}{ch}: float resize mismatch")
            expected = report["jpeg_comparison"][f"textured_mlx_torchfree{ch}.jpg"]
            data, encoded = material_bytes(dst, bool(ch))
            if sha(data.tobytes()) != expected["input"] or sha(encoded) != expected["ref_sha256"]:
                raise ValueError(f"{case}{ch}: encoder input or JPEG differs from archive")
    if cases != {"robot", "aloe", "coffee"}:
        raise ValueError(f"incomplete archive: found {sorted(cases)}")
    print("72 mask calls, nine float texture resizes and nine archived JPEGs matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="bake-export evidence directory containing per-case result.json")
    parser.add_argument("--atlases", type=Path, help="native-bake evidence directory containing original texture PNGs")
    args = parser.parse_args()
    if bool(args.replay) != bool(args.atlases):
        parser.error("pass both --replay and --atlases, or neither for a synthetic OpenCV comparison")
    with tempfile.TemporaryDirectory() as tmp:
        mask, resize = kernels(Path(tmp))
        if args.replay:
            replay(mask, resize, args.replay, args.atlases)
        else:
            synthetic(mask, resize)


if __name__ == "__main__":
    main()
