"""Check the isolated macOS radius-3 RGB fill against OpenCV and optional saved bakes."""

import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image


def fixtures():
    rng = np.random.default_rng(312086)
    for size in (2, 3):
        image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        for pattern in range(1 << (size * size)):
            bits = [(pattern >> j) & 1 for j in range(size * size)]
            yield f'{size}x{size}-{pattern}', image, np.array(bits, np.uint8).reshape(size, size)
    for h, w in ((2, 17), (19, 2), (9, 21), (64, 53)):
        y, x = np.mgrid[:h, :w]
        stripe = (x % 3 == 0) | (y % 7 == 0)
        images = {
            'flat': np.full((h, w, 3), (1, 127, 254), np.uint8),
            'ramp': np.stack(((13*x + y) % 256, (x + 17*y) % 256, (x*y) % 256), axis=-1).astype(np.uint8),
            'noise': rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
        }
        masks = {'none': x < 0, 'all': x >= 0, 'stripes': stripe,
                 'corner': (x < w//2) & (y < h//2), 'island': (x != w//2) | (y != h//2),
                 'check': (x + y) % 2 == 0, 'random': rng.integers(2, size=(h, w)) != 0}
        for image_name, image in images.items():
            for mask_name, mask in masks.items():
                values = rng.integers(1, 256, (h, w), dtype=np.uint8)
                yield f'{h}x{w}-{image_name}-{mask_name}', image, np.where(mask, values, 0)


def compare(native, name, image, hole, saved=None):
    image, hole = np.ascontiguousarray(image), np.ascontiguousarray(hole)
    h, w = hole.shape
    if hole.dtype != np.uint8 or image.dtype != np.uint8 or image.shape != (h, w, 3):
        raise ValueError(f'{name}: expected packed RGB8 and a matching uint8 mask')
    oracle = cv2.inpaint(image, hole, 3, cv2.INPAINT_NS)
    if saved is not None and not np.array_equal(oracle, saved):
        raise ValueError(f'{name}: OpenCV no longer reproduces the archived texture')
    src_bytes, mask_bytes = image.tobytes(), hole.tobytes()
    guarded = np.full(image.size + 32, 0xa5, np.uint8)
    result = guarded[16:-16].reshape(image.shape)
    status = native(image.ctypes.data, hole.ctypes.data, w, h, result.ctypes.data)
    if status or (guarded[:16] != 0xa5).any() or (guarded[-16:] != 0xa5).any():
        raise RuntimeError(f'{name}: invalid native result (return {status})')
    if image.tobytes() != src_bytes or hole.tobytes() != mask_bytes:
        raise ValueError(f'{name}: native fill modified an input')
    if not np.array_equal(result[hole == 0], image[hole == 0]):
        raise ValueError(f'{name}: a known texel changed')
    errors = np.count_nonzero(result != oracle)
    if errors:
        delta = np.abs(result.astype(np.int16) - oracle)
        raise ValueError(f'{name}: {errors} differing channel values, peak {delta.max()}/255')


def check_contract(native):
    rgb, mask, dst = (ctypes.create_string_buffer(n) for n in (12, 4, 12))
    for args in ((None, mask, 2, 2, dst), (rgb, None, 2, 2, dst), (rgb, mask, 2, 2, None),
                 (rgb, mask, 1, 2, dst), (rgb, mask, 2, 1, dst), (rgb, mask, 2, 2, rgb),
                 (rgb, mask, 2**31-4, 2, dst), (rgb, mask, 2, 2**31-4, dst)):
        if native(*args) == 0:
            raise ValueError('native fill accepted an unsupported buffer or dimension')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='optional saved three-mesh texture bake directory')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dylib = Path(tmp) / 'uv_fill.dylib'
        src = Path(__file__).with_name('uv_inpaint.cpp')
        subprocess.run(['xcrun', 'clang++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror',
                        '-pedantic', '-dynamiclib', str(src), '-o', str(dylib)], check=True)
        native = ctypes.CDLL(str(dylib)).uv_inpaint_ns3_u8
        native.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        native.restype = ctypes.c_int
        check_contract(native)
        count = 0
        for name, image, hole in fixtures():
            compare(native, name, image, hole)
            count += 1
        print(f'{count} synthetic cases matched OpenCV {cv2.__version__}', flush=True)
        if args.archive:
            for case in ('robot', 'aloe', 'coffee'):
                folder = args.archive / f'{case}-01'
                for channel in ('albedo', 'mr'):
                    with (Image.open(folder / f'{channel}-inpaint-input.png') as image,
                          Image.open(folder / f'{channel}-hole.png') as mask,
                          Image.open(folder / f'reference-{channel}.png') as ref):
                        compare(native, f'{case}:{channel}', image, mask, ref)
            print('All six real albedo and material atlases matched the archived bytes')


if __name__ == '__main__':
    main()
