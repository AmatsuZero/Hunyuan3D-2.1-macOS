import base64
from importlib.util import find_spec
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image


class AtShape(BaseException):
    """Stop before inference, outside the worker's generation error handler."""


class ForegroundEntryTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("realesrgan"), "requires the hybrid runtime")
    def test_worker_checks_rgb_before_conversion_and_respects_opt_out(self):
        from hy3d_api.model_worker import ModelWorker

        worker = ModelWorker.__new__(ModelWorker)
        worker.pipeline = Mock(side_effect=AtShape)
        for mode, options, calls in [
            ("RGB", {}, 1),
            ("RGB", {"remove_background": False}, 0),
            ("RGBA", {}, 0),
        ]:
            with self.subTest(mode=mode, options=options):
                image = Image.new(mode, (2, 1))
                data = BytesIO()
                image.save(data, "PNG")
                cutout = Image.new("RGBA", image.size, (4, 3, 2, 1))
                worker.rembg = Mock(return_value=cutout)
                with self.assertRaises(AtShape):
                    worker.generate("test", {"image": base64.b64encode(data.getvalue()), **options})
                self.assertEqual(worker.rembg.call_count, calls)
                actual = worker.pipeline.call_args.kwargs["image"]
                expected = cutout if calls else image.convert("RGBA")
                self.assertEqual(actual.mode, "RGBA")
                self.assertEqual(actual.tobytes(), expected.tobytes())

    @unittest.skipUnless(find_spec("gradio") and find_spec("torch"), "requires hybrid UI")
    def test_gradio_keeps_existing_alpha_with_default_checkbox(self):
        import gradio_app as app
        from hy3dshape.rembg import BackgroundRemover

        image = Image.new("RGBA", (2, 1), (12, 34, 56, 0))
        image.putpixel((1, 0), (7, 8, 9, 255))
        for multi in (False, True):
            shape = Mock(side_effect=AtShape)
            with (
                patch.multiple(app, create=True, MV_MODE=multi, args=Mock(),
                               gen_save_folder=Mock(), rmbg_worker=BackgroundRemover(), i23d_worker=shape),
                patch.dict("sys.modules", {"rembg": None}),
                self.subTest(multi=multi),
            ):
                with self.assertRaises(AtShape):
                    app._gen_shape(image=image, mv_image_front=image, check_box_rembg=True)
                actual = shape.call_args.kwargs["image"]
                if multi:
                    actual = actual["front"]
                self.assertEqual(actual.tobytes(), image.tobytes())

    @unittest.skipUnless(find_spec("gradio") and find_spec("torch"), "requires hybrid UI")
    def test_gradio_converts_legacy_modes_and_honors_widget_opt_out(self):
        import gradio_app as app

        fixtures = (
            (Image.new("L", (2, 1), 102), True, "RGB"),
            (Image.new("RGBA", (2, 1), (1, 2, 3, 255)), True, "RGBA"),
            (Image.new("RGBA", (2, 1), (1, 2, 3, 255)), False, None),
        )
        for image, enabled, remover_input_mode in fixtures:
            with self.subTest(mode=image.mode, enabled=enabled):
                cutout = Image.new("RGBA", image.size, (4, 3, 2, 1))
                worker = Mock(return_value=cutout)
                shape = Mock(side_effect=AtShape)
                with patch.multiple(app, create=True, MV_MODE=False, args=Mock(),
                                    gen_save_folder=Mock(), rmbg_worker=worker, i23d_worker=shape):
                    with self.assertRaises(AtShape):
                        app._gen_shape(image=image, check_box_rembg=enabled)
                if remover_input_mode:
                    worker.assert_called_once()
                    source, = worker.call_args.args
                    self.assertEqual(source.mode, remover_input_mode)
                    self.assertIs(shape.call_args.kwargs["image"], cutout)
                else:
                    worker.assert_not_called()
                    self.assertIs(shape.call_args.kwargs["image"], image)
