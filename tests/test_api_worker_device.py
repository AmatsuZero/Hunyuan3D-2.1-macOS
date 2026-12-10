import importlib.util
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("realesrgan"), "requires the hybrid runtime")
class ApiWorkerDeviceTests(unittest.TestCase):
    def test_shape_loader_receives_device_and_subfolder(self):
        from hy3d_api import model_worker

        with (
            tempfile.TemporaryDirectory() as cache,
            patch.object(model_worker, "BackgroundRemover"),
            patch.object(model_worker, "Hunyuan3DPaintPipeline"),
            patch.object(model_worker.Hunyuan3DDiTFlowMatchingPipeline, "from_pretrained") as load,
        ):
            for options, expected_device in [({}, "cuda"), ({"device": "mps"}, "mps")]:
                with self.subTest(device=expected_device):
                    load.reset_mock()
                    model_worker.ModelWorker("models", subfolder="shape", save_dir=cache, **options)
                    load.assert_called_once_with("models", subfolder="shape", device=expected_device)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires Torch")
class DeviceCacheTests(unittest.TestCase):
    def test_only_the_available_gpu_cache_is_cleared(self):
        from hy3dpaint.utils import device_utils

        for device in ["mps", "cuda", "cpu"]:
            with (
                self.subTest(device=device),
                patch.object(device_utils.torch.cuda, "is_available", return_value=device == "cuda"),
                patch.object(device_utils.torch.backends.mps, "is_available", return_value=device == "mps"),
                patch.object(device_utils.torch.cuda, "empty_cache") as cuda_cache,
                patch.object(device_utils.torch.mps, "empty_cache") as mps_cache,
            ):
                device_utils.empty_cache()
                self.assertEqual(cuda_cache.call_count, int(device == "cuda"))
                self.assertEqual(mps_cache.call_count, int(device == "mps"))
