"""The Torch shape generation pipeline selects inference routing for its denoiser."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hy3dshape"))
from hy3dshape.models.denoisers.moe_layers import MoEBlock
from hy3dshape.pipelines import Hunyuan3DDiTPipeline


class ShapeMoEInferenceTests(unittest.TestCase):
    def test_generation_selects_eval_without_changing_routed_output(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            denoiser = MoEBlock(dim=8, num_experts=4, moe_top_k=2)
            tokens = torch.randn(2, 9, 8)
            training_result = denoiser(tokens)
            pipeline = Hunyuan3DDiTPipeline(
                vae=torch.nn.Identity(), model=denoiser, scheduler=None,
                conditioner=torch.nn.Identity(), image_processor=None,
                device="cpu", dtype=torch.float32,
            )

            self.assertFalse(pipeline.model.training)
            self.assertFalse(pipeline.model.gate.training)
            torch.testing.assert_close(pipeline.model(tokens), training_result)
