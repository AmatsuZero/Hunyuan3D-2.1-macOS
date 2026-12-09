"""Compare the isolated native depth operator with OpenCV. No models or GPU needed."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image


def fixtures():
    rng = np.random.default_rng(621411)
    for h, w in ((1, 1), (1, 17), (16, 1), (2, 2), (2, 15), (22, 2), (3, 3),
                 (9, 7), (37, 43), (64, 61)):
        for levels in (2, 8, 64, 256):
            for i in range(4):
                yield f'random-{h}x{w}-{levels}-{i}', rng.integers(levels, size=(h, w), dtype=np.uint8)

    y, x = np.mgrid[:45, :59]
    for angle in (0, 15, 21, 22.5, 23, 44, 45, 46, 67, 67.5, 68, 89, 90, 112, 135, 157):
        angle_rad = np.deg2rad(angle)
        projected = (x - 29) * np.cos(angle_rad) + (y - 22) * np.sin(angle_rad)
        for level in (7, 8, 19, 20, 21, 127, 255):
            yield f'step-{angle}-{level}', np.uint8(projected >= 0) * level

    for pattern in range(512):
        bits = [(pattern >> j) & 1 for j in range(9)]
        yield f'binary-{pattern}', np.array(bits, np.uint8).reshape(3, 3) * 255

    for pos in ((0, 0), (0, 38), (1, 1), (-1, -1), (-1, 5), (30, 76)):
        impulse = np.zeros((64, 77), np.uint8)
        impulse[pos] = 255
        yield f'impulse-{pos}', impulse

    for rows in (3, 9, 30):
        image = np.zeros((64, 77), np.uint8)
        image[:rows, 37:] = 100
        image[rows:, 37:] = 9
        yield f'connected-{rows}', image
        image[rows:rows + 4, 37:] = 0
        yield f'disconnected-{rows}', image

    for sign in (-1, 1):
        yield f'ramp-{sign}', np.uint8(np.clip(x * 2 + y * sign, 0, 255))
    for level in (0, 80, 255):
        yield f'flat-{level}', np.full((16, 16), level, np.uint8)


def check(native, name, image, archived=None):
    src = np.ascontiguousarray(image)
    if src.dtype != np.uint8 or src.ndim != 2:
        raise ValueError(f'{name}: expected a single-channel uint8 depth buffer')
    ref = cv2.Canny(src, 30, 80, apertureSize=3, L2gradient=False)
    if archived is not None and not np.array_equal(ref, archived):
        raise ValueError(f'{name}: current OpenCV differs from the archived edge mask')
    dst = np.empty_like(src)
    h, w = src.shape
    status = native(src.ctypes.data, w, h, dst.ctypes.data)
    if status:
        raise RuntimeError(f'{name}: native operator returned {status}')
    errors = np.count_nonzero(dst != ref)
    if errors:
        raise ValueError(f'{name}: {errors} differing pixels (of {w * h})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='optional three-mesh replay directory')
    args = parser.parse_args()
    cv2.ocl.setUseOpenCL(False)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'depth_canny.dylib'
        subprocess.run(['xcrun', 'clang++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-pedantic', '-dynamiclib', str(Path(__file__).with_name('depth_canny.cpp')),
                        '-o', str(lib)], check=True)
        native = ctypes.CDLL(str(lib)).depth_canny_u8
        native.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        native.restype = ctypes.c_int
        count = 0
        for name, image in fixtures():
            check(native, name, image)
            count += 1
        print(f'{count} synthetic cases matched OpenCV {cv2.__version__}')
        if args.archive:
            for case in ('robot', 'aloe', 'coffee'):
                base = args.archive / f'{case}-01'
                for i in range(6):
                    with Image.open(base / f'depth-{i}.png') as im, \
                            Image.open(base / f'edge-{i}-reference.png') as mask:
                        check(native, f'{case}:{i}', np.asarray(im), np.asarray(mask))
            print('18 real depth maps matched OpenCV and the archived masks')


if __name__ == '__main__':
    main()
