"""Foreground lifecycle contracts, without model downloads or a Torch import."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Barrier, Event
import unittest
from unittest.mock import Mock, patch

from PIL import Image


def load_remover():
    path = Path(__file__).resolve().parents[1] / "hy3dshape/hy3dshape/rembg.py"
    spec = spec_from_file_location("resident_rembg", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BackgroundRemover()


class ResidentRemoverTests(unittest.TestCase):
    def test_transparency_does_not_require_the_backend(self):
        image = Image.new("RGBA", (2, 1), (12, 34, 56, 255))
        image.putpixel((1, 0), (1, 2, 3, 254))
        with patch.dict(sys.modules, {"rembg": None}):
            remover = load_remover()
            self.assertEqual(remover(image).tobytes(), image.tobytes())

    def test_opaque_rgba_runs_the_existing_rgb_pipeline(self):
        image = Image.new("RGBA", (1, 1), (12, 34, 56, 255))
        backend = Mock()
        with patch.dict(sys.modules, {"rembg": backend}):
            remover = load_remover()
            self.assertIs(remover(image), backend.remove.return_value)
        backend.new_session.assert_called_once_with()
        source, = backend.remove.call_args.args
        self.assertEqual(source.mode, "RGB")
        self.assertEqual(source.getpixel((0, 0)), (12, 34, 56))

    def test_failed_init_is_retried_and_success_is_reused(self):
        image = Image.new("RGB", (1, 1))
        backend = Mock()
        session = object()
        backend.new_session.side_effect = [RuntimeError("init failed"), session]
        with patch.dict(sys.modules, {"rembg": backend}):
            remover = load_remover()
            with self.assertRaisesRegex(RuntimeError, "init failed"):
                remover(image)
            backend.remove.assert_not_called()
            for _ in range(2):
                self.assertIs(remover(image), backend.remove.return_value)
                backend.remove.assert_called_with(image, session=session, bgcolor=[255, 255, 255, 0])
        self.assertEqual(backend.new_session.call_count, 2)

    def test_first_concurrent_requests_share_one_session(self):
        backend = Mock()
        ready = Barrier(4, timeout=5)
        entered, release = Event(), Event()
        session = object()

        def initialize():
            entered.set()
            self.assertTrue(release.wait(5))
            return session

        def request():
            ready.wait()
            return remover(Image.new("RGB", (1, 1)))

        backend.new_session.side_effect = initialize
        with patch.dict(sys.modules, {"rembg": backend}), ThreadPoolExecutor(4) as pool:
            remover = load_remover()
            jobs = [pool.submit(request) for _ in range(4)]
            try:
                self.assertTrue(entered.wait(5))
            finally:
                release.set()
            for job in jobs:
                self.assertIs(job.result(timeout=5), backend.remove.return_value)
        backend.new_session.assert_called_once_with()
        self.assertEqual(backend.remove.call_count, 4)
        for call in backend.remove.call_args_list:
            self.assertIs(call.kwargs["session"], session)
