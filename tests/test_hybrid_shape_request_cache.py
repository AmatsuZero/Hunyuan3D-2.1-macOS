import gc
import sys
import threading
import types
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

try:
    import torch  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"torch required for host pipeline cache tests: {exc}")

_PKG_ROOT = str(Path(__file__).resolve().parents[1] / "hy3dshape")
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, Hunyuan3DDiTPipeline


class _ProbeResult(Exception):
    def __init__(self, tokens):
        self.tokens = tokens


class _FakeDispatch:
    def __init__(self, tag):
        self.tag = tag
        self.cached = None
        self.fills = 0

    def run(self, token):
        if self.cached is None:
            self.cached = f"{self.tag}:{token}"
            self.fills += 1
        return self.cached

    def reset(self):
        self.cached = None


def _make_pipe(cls, with_dit=True, with_dec=True):
    pipe = object.__new__(cls)
    pipe.model = types.SimpleNamespace()
    pipe.vae = types.SimpleNamespace(geo_decoder=types.SimpleNamespace())

    dit_mod = types.ModuleType("hy3dshape.mlx_dit_utils")
    dec_mod = types.ModuleType("hy3dshape.mlx_vae_decoder_utils")

    def setup_dit(p):
        if not with_dit:
            return None
        d = _FakeDispatch("dit")
        p.model.dispatch = d
        return d

    def setup_dec(p):
        if not with_dec:
            return None
        d = _FakeDispatch("dec")
        p.vae.geo_decoder.dispatch = d
        return d

    dit_mod.setup_mlx_dispatch_dit = setup_dit
    dec_mod.setup_mlx_dispatch_decoder = setup_dec
    with patch.dict(sys.modules, {
        "hy3dshape.mlx_dit_utils": dit_mod,
        "hy3dshape.mlx_vae_decoder_utils": dec_mod,
    }):
        pipe._setup_mlx()

    def probe(spec):
        token, hook = spec if isinstance(spec, tuple) else (spec, None)
        dit = getattr(pipe.model, "dispatch", None)
        dec = getattr(pipe.vae.geo_decoder, "dispatch", None)
        dit_out = [dit.run(token) for _ in range(3)][-1] if dit else None
        if hook is not None:
            hook()
        dec_out = [dec.run(token) for _ in range(3)][-1] if dec else None
        raise _ProbeResult((dit_out, dec_out))

    pipe.set_surface_extractor = probe
    return pipe


def _invoke(pipe, spec):
    try:
        pipe(mc_algo=spec)
    except _ProbeResult as res:
        return res.tokens
    raise AssertionError("boundary probe did not intercept __call__")


class TestHybridShapeRequestCache(unittest.TestCase):
    def test_both_pipelines_aba_and_amortization(self):
        for cls in (Hunyuan3DDiTPipeline, Hunyuan3DDiTFlowMatchingPipeline):
            with self.subTest(pipeline=cls.__name__):
                pipe = _make_pipe(cls)
                self.assertEqual(_invoke(pipe, "COFFEE"), ("dit:COFFEE", "dec:COFFEE"))
                self.assertEqual(_invoke(pipe, "ALOE"), ("dit:ALOE", "dec:ALOE"))
                self.assertEqual(_invoke(pipe, "COFFEE"), ("dit:COFFEE", "dec:COFFEE"))
                self.assertEqual(pipe.model.dispatch.fills, 3)
                self.assertEqual(pipe.vae.geo_decoder.dispatch.fills, 3)

    def test_error_then_retry_and_optional_single_dispatch(self):
        pipe = _make_pipe(Hunyuan3DDiTFlowMatchingPipeline)
        with self.assertRaisesRegex(ValueError, "boom"):
            _invoke(pipe, ("COFFEE", lambda: (_ for _ in ()).throw(ValueError("boom"))))
        self.assertEqual(_invoke(pipe, "ALOE"), ("dit:ALOE", "dec:ALOE"))

        dit_only = _make_pipe(Hunyuan3DDiTPipeline, with_dit=True, with_dec=False)
        self.assertEqual(_invoke(dit_only, "COFFEE"), ("dit:COFFEE", None))
        self.assertEqual(_invoke(dit_only, "ALOE"), ("dit:ALOE", None))

        dec_only = _make_pipe(Hunyuan3DDiTFlowMatchingPipeline, with_dit=False, with_dec=True)
        self.assertEqual(_invoke(dec_only, "COFFEE"), (None, "dec:COFFEE"))
        self.assertEqual(_invoke(dec_only, "ALOE"), (None, "dec:ALOE"))

        pure_torch = _make_pipe(Hunyuan3DDiTPipeline, with_dit=False, with_dec=False)
        self.assertEqual(_invoke(pure_torch, "COFFEE"), (None, None))

    def test_two_thread_overlap_nested_rejection_and_weakref_release(self):
        pipe = _make_pipe(Hunyuan3DDiTFlowMatchingPipeline)
        started, release, b_entered = threading.Event(), threading.Event(), threading.Event()

        def hold_a():
            started.set()
            if not release.wait(timeout=2.0):
                raise TimeoutError("release event timed out")

        b_started = threading.Event()

        def run_b():
            b_started.set()
            return _invoke(pipe, ("ALOE", b_entered.set))

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_invoke, pipe, ("COFFEE", hold_a))
            try:
                self.assertTrue(started.wait(timeout=2.0))
                fut_b = pool.submit(run_b)
                self.assertTrue(b_started.wait(timeout=2.0))
                self.assertFalse(b_entered.wait(timeout=0.05))
            finally:
                release.set()
            self.assertEqual(fut_a.result(timeout=2.0), ("dit:COFFEE", "dec:COFFEE"))
            self.assertEqual(fut_b.result(timeout=2.0), ("dit:ALOE", "dec:ALOE"))

        nested_err = []
        def try_nested():
            try:
                _invoke(pipe, "ALOE")
            except RuntimeError as exc:
                nested_err.append(str(exc))

        self.assertEqual(_invoke(pipe, ("COFFEE", try_nested)), ("dit:COFFEE", "dec:COFFEE"))
        self.assertEqual(len(nested_err), 1)

        old_dec_ref = weakref.ref(pipe.vae.geo_decoder.dispatch)
        pipe.vae = types.SimpleNamespace(geo_decoder=types.SimpleNamespace())
        gc.collect()
        self.assertIsNone(old_dec_ref())
        self.assertEqual(_invoke(pipe, "ALOE"), ("dit:ALOE", None))


if __name__ == "__main__":
    unittest.main()
