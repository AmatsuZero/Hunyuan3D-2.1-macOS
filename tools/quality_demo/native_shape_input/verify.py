"""Compare the validation-only arm64 resize kernels with the standalone OpenCV oracle."""

import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


OPERATIONS = {
    "area": ("area_rgba8", 4, np.uint8, cv2.INTER_AREA),
    "cubic": ("cubic_rgb8", 3, np.uint8, cv2.INTER_CUBIC),
    "linear": ("linear_rgb32", 3, np.float32, cv2.INTER_LINEAR),
}


def fixtures(channels, dtype, rng):
    # Include single-pixel axes, row-vector tails, and all directions of scaling.
    sizes = [(1, 1, 1, 1), (8, 7, 8, 7), (1, 7, 5, 3), (7, 1, 4, 9),
             (1, 1, 14, 8), (18, 10, 1, 1), (16, 8, 8, 4), (21, 15, 7, 5),
             (10, 12, 5, 4), (19, 17, 12, 13), (12, 13, 19, 17), (18, 13, 18, 14),
             (9, 13, 15, 7), (13, 9, 7, 15), (32, 27, 17, 17), (31, 26, 15, 15),
             (35, 33, 16, 16), (512, 512, 518, 518), (600, 600, 512, 512),
             (1024, 1024, 512, 512)]
    for sw, sh, dw, dh in sizes:
        y, x = np.indices((sh, sw))
        for name, src in (
            ("flat", np.broadcast_to(np.arange(channels, dtype=np.uint8) * 67, (sh, sw, channels))),
            ("edge", np.stack([255 * (((x+k) % 5 > 2) ^ (y % 7 > 3))
                               for k in range(channels)], axis=-1).astype(np.uint8)),
            ("noise", rng.integers(256, size=(sh, sw, channels), dtype=np.uint8)),
        ):
            if dtype == np.float32:
                src = src.astype(dtype) * np.float32(1 / 255)
            yield name, src, (dw, dh)

    for j in range(1200):
        sw, sh, dw, dh = map(int, rng.integers(1, 65, size=4))
        src = rng.integers(256, size=(sh, sw, channels), dtype=np.uint8)
        if j % 4 == 0:
            src = (src > 127).astype(np.uint8) * 255
        if dtype == np.float32:
            src = src.astype(dtype) * np.float32(1 / 255)
        yield f"random-{j}", src, (dw, dh)


def compare(fn, name, src, ref):
    src = np.ascontiguousarray(src)
    sh, sw = src.shape[:2]
    dh, dw = ref.shape[:2]
    buf = np.full(ref.size + 32, 17, dtype=ref.dtype)
    out = buf[16:-16].reshape(ref.shape)
    before = src.tobytes()
    code = fn(src.ctypes.data, sw, sh, out.ctypes.data, dw, dh)
    if code or src.tobytes() != before or np.any(buf[:16] != 17) or np.any(buf[-16:] != 17):
        raise ValueError(f"{name}: native call returned {code} or overwrote a buffer")
    if out.tobytes() != ref.tobytes():
        delta = np.abs(out.astype(np.float64) - ref)
        raise ValueError(f"{name} {sw}x{sh} -> {dw}x{dh}: {np.count_nonzero(delta)} different, peak {delta.max()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="stage evidence directory containing refs/<case>/*.npy")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        libpath = Path(tmp) / "shape_resize.dylib"
        subprocess.run(["xcrun", "clang++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                        "-pedantic", "-dynamiclib", str(Path(__file__).with_name("resize.cpp")),
                        "-o", str(libpath)], check=True)
        lib = ctypes.CDLL(str(libpath))
        for op, (symbol, channels, dtype, flag) in OPERATIONS.items():
            fn = getattr(lib, symbol)
            ptr, dim = ctypes.c_void_p, ctypes.c_int
            fn.argtypes = [ptr, dim, dim, ptr, dim, dim]
            fn.restype = dim
            a, b = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
            for invalid in [(None, 1, 1, b, 1, 1), (a, 1, 1, None, 1, 1), (a, 1, 1, a, 1, 1),
                            (a, 0, 1, b, 1, 1), (a, 1, 1, b, 8193, 1)]:
                if fn(*invalid) == 0:
                    raise ValueError(f"{op}: accepted an invalid buffer or dimension")
            count = 0
            for name, src, size in fixtures(channels, dtype, np.random.default_rng(7489)):
                compare(fn, f"{op}:{name}", src, cv2.resize(src, size, interpolation=flag))
                count += 1
            if op == "area":
                # This tile sums beyond signed 32-bit range; its mathematical result is white.
                compare(fn, "area:large white tile", np.full((3000, 3000, 4), 255, np.uint8),
                        np.full((1, 1, 4), 255, np.uint8))
            print(f"{op}: {count} synthetic comparisons matched OpenCV {cv2.__version__}", flush=True)
            if args.archive:
                for case in ("robot", "aloe", "coffee", "vision-coffee"):
                    root = args.archive / "refs" / case
                    src, ref = (np.load(root / f"{op}_{suffix}.npy") for suffix in ("in", "out"))
                    if src.dtype != dtype or ref.dtype != dtype or any(
                        arr.ndim != 3 or arr.shape[2] != channels for arr in (src, ref)
                    ):
                        raise ValueError(f"{case}:{op}: invalid saved shape or dtype")
                    live = cv2.resize(src, (ref.shape[1], ref.shape[0]), interpolation=flag)
                    if live.tobytes() != ref.tobytes():
                        raise ValueError(f"{case}:{op}: the current oracle differs from the archive")
                    compare(fn, f"{case}:{op}", src, ref)
                print(f"{op}: all four archived operator inputs matched", flush=True)


if __name__ == "__main__":
    main()
