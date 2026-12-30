"""CPU checks for the six-view conditioning replay boundary."""
import unittest

import numpy as np

from paint_conditions import GROUPS, ROTARY_LENGTHS, mix, reference_shapes, validate


def snapshot(value):
    def filled(shape, dtype=np.float16):
        return np.broadcast_to(np.array(value, dtype=dtype), shape)

    sample = np.zeros((36, 12, 64, 64), dtype=np.float16)
    sample[:, 4:] = value
    arrays = {
        "model_input": sample,
        "paint_text": np.broadcast_to(np.float16(0), (36, 77, 1024)),
        "paint_dino": filled((3, 1028, 1024)),
    }
    for key, shape in reference_shapes().items():
        arrays[key] = filled(shape)
    for length in ROTARY_LENGTHS:
        for axis in ("cos", "sin"):
            arrays[f"{axis}_{length}"] = filled((6, length, 64), np.float32)
    return arrays


class PaintConditionsTest(unittest.TestCase):
    def test_substitutions_are_isolated(self):
        native, quality = snapshot(1), snapshot(2)
        self.assertEqual(len(native), 27)
        for groups in [(key,) for key in GROUPS] + [("geometry", "reference"), GROUPS]:
            with self.subTest(groups=groups):
                result = mix(native, quality, groups)
                self.assertEqual(result.keys(), native.keys())
                self.assertTrue(np.all(result["model_input"][:, :4] == 0))
                expected = 2 if "geometry" in groups else 1
                self.assertTrue(np.all(result["model_input"][:, 4:] == expected))
                self.assertTrue(np.all(native["model_input"][:, 4:] == 1))
                self.assertIs(result["paint_text"], native["paint_text"])
                for key in result:
                    if key in ("model_input", "paint_text"):
                        continue
                    if key == "paint_dino":
                        group = "dino"
                    elif key.startswith(("cos_", "sin_")):
                        group = "rotary"
                    else:
                        group = "reference"
                    source = quality if group in groups else native
                    self.assertIs(result[key], source[key])

    def test_rejects_different_latents_or_text(self):
        native, quality = snapshot(1), snapshot(2)
        for key in ("model_input", "paint_text"):
            with self.subTest(key=key):
                changed = quality[key].copy()
                changed.flat[0] = 1
                with self.assertRaisesRegex(ValueError, "Different"):
                    mix(native, {**quality, key: changed}, ["reference"])

    def test_rejects_invalid_snapshot(self):
        valid = snapshot(1)
        missing = valid.copy()
        del missing["mid_0_0"]
        for invalid in (
            missing,
            {**valid, "extra": np.float16(0)},
            {**valid, "paint_dino": valid["paint_dino"][:1]},
            {**valid, "cos_384": valid["cos_384"].astype(np.float16)},
            {**valid, "up_1_0_0": np.full_like(valid["up_1_0_0"], np.nan)},
        ):
            with self.assertRaises(ValueError):
                validate(invalid)
