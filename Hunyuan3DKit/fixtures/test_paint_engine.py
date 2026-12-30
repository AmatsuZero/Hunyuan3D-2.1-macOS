"""CPU regression tests for captured Paint trajectories."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import paint_engine
from paint_denoise import SHAPES, STEPS
from paint_vae import LATENTS, PIXELS
from safetensors.numpy import save_file


class PaintEngineTrajectoryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.trace = self.output / "trajectory.safetensors"
        self.arrays: dict[str, np.ndarray] = {
            f"{name}_{step}": np.ones(shape, dtype=np.float16)
            for name, shape in SHAPES.items() for step in range(STEPS)
        }
        self.arrays["timestep"] = np.arange(STEPS, dtype=np.int32)
        self.arrays["sigma"] = np.arange(STEPS + 1, dtype=np.float32)
        save_file(self.arrays, self.root / "python-output.safetensors")
        save_file({"latent": np.ones(LATENTS, np.float16), "rgb": np.zeros(PIXELS, np.uint8)},
                  self.output / "diffusion-output.safetensors")
        for folder in (self.root, self.output):
            save_file({"stub": np.ones(1)}, folder / "conditions.safetensors")

    def compare(self, **options):
        # Isolate the trajectory gate from mesh export and large condition tensors.
        with patch.object(paint_engine.paint_geometry, "checked_capture", side_effect=lambda d, n: d / n), \
             patch.object(paint_engine, "validate"), \
             patch.object(paint_engine, "verify", return_value={"passed": True}):
            return paint_engine.compare(self.root, self.root, self.output, None, **options)

    def test_intermediate_failure_rejects_matching_final_latent(self):
        self.arrays["guided_5"] *= -1
        save_file(self.arrays, self.trace)
        report = self.compare()
        self.assertTrue(report["final_latents_bitwise"])
        self.assertFalse(report["passed"])
        metrics = report["trajectory"]["metrics"]
        self.assertEqual(len(metrics), 75)
        self.assertEqual([key for key, value in metrics.items() if not value["passed"]], ["guided_5"])

    def test_optional_and_required_trace(self):
        self.assertTrue(self.compare()["passed"])
        with self.assertRaisesRegex(ValueError, "trajectory"):
            self.compare(require_trajectory=True)
        save_file(self.arrays, self.trace)
        report = self.compare(require_trajectory=True)
        self.assertTrue(report["passed"])
        self.assertEqual(report["swift_trajectory_sha256"], report["trajectory"]["swift_sha256"])

    def test_wrong_schedule_is_rejected(self):
        self.arrays["timestep"][0] += 1
        save_file(self.arrays, self.trace)
        with self.assertRaisesRegex(ValueError, "timestep"):
            self.compare()
