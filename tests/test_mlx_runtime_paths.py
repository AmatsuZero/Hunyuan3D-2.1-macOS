"""Unit contracts for standalone MLX runtime model-path resolution."""

import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
QUALITY_DEMO = ROOT / "tools" / "quality_demo"
sys.path.insert(0, str(QUALITY_DEMO))

from mlx_runtime_paths import (  # noqa: E402
    ARTIFACTS_ROOT_ENV,
    BUNDLES_ROOT_ENV,
    DEFAULT_ARTIFACTS_ROOT,
    add_model_path_arguments,
    resolve_model_paths,
)


class MLXRuntimePathsTests(unittest.TestCase):
    def test_default_root_is_inside_checkout(self):
        self.assertEqual(DEFAULT_ARTIFACTS_ROOT, ROOT / "artifacts")

    def make_parser(self):
        parser = argparse.ArgumentParser()
        add_model_path_arguments(parser)
        return parser

    def write_shape(self, shape: Path) -> None:
        shape.mkdir(parents=True, exist_ok=True)
        for name in (
            "shape-conditioner-dinov2l-float16.safetensors",
            "shape-dit-float16.safetensors",
            "shape-vae-decoder-float16.safetensors",
        ):
            (shape / name).write_bytes(b"x")

    def write_fixture(self, root: Path) -> dict[str, Path]:
        bundles = root / "mlx-bundles"
        shape = bundles / "shape"
        paint = bundles / "paint"
        self.write_shape(shape)
        for name in (
            "paint-inner-unet-fp16.safetensors",
            "paint-reference-unet-fp32.safetensors",
            "paint-vae-full-fp16.safetensors",
            "conditions.safetensors",
        ):
            (paint / name).parent.mkdir(parents=True, exist_ok=True)
            (paint / name).write_bytes(b"x")
        model = root / "Hunyuan3D-2.1-modelscope" / "hunyuan3d-paintpbr-v2-1"
        for relative in ("vae/config.json", "scheduler/scheduler_config.json", "unet/config.json"):
            (model / relative).parent.mkdir(parents=True, exist_ok=True)
            (model / relative).write_text("{}")
        dino = root / "dinov2-giant"
        dino.mkdir(parents=True, exist_ok=True)
        (dino / "config.json").write_text("{}")
        (dino / "model.safetensors").write_bytes(b"x")
        return {"bundles": bundles, "shape": shape, "paint": paint, "model": model, "dino": dino}

    def test_shape_only_requires_all_three_shape_bundles_and_no_paint_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            shape = Path(temp) / "mlx-bundles" / "shape"
            self.write_shape(shape)
            env = {ARTIFACTS_ROOT_ENV: temp}
            parser = self.make_parser()
            args = parser.parse_args([])
            args.execution_policy = "shape-only"
            self.assertEqual(resolve_model_paths(args, environ=env).shape_bundles_dir, shape.resolve())
            with self.assertRaisesRegex(argparse.ArgumentTypeError, "paint-inner-unet"):
                resolve_model_paths(parser.parse_args([]), environ=env)
            for bundle in shape.iterdir():
                bundle.unlink()
            with self.assertRaises(argparse.ArgumentTypeError) as raised:
                resolve_model_paths(args, environ=env)
            message = str(raised.exception)
            for name in ("shape-conditioner", "shape-dit", "shape-vae"):
                self.assertIn(name, message)
            self.assertNotIn("paint-", message)
            self.assertNotIn("dinov2-giant", message)

    def test_artifact_root_resolves_default_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "assets with spaces"
            expected = self.write_fixture(root)
            args = resolve_model_paths(self.make_parser().parse_args([]), environ={ARTIFACTS_ROOT_ENV: str(root)})
            self.assertEqual(args.shape_bundles_dir, expected["shape"].resolve())
            self.assertEqual(args.paint_bundles_dir, expected["paint"].resolve())
            self.assertEqual(args.paint_model_dir, expected["model"].resolve())
            self.assertEqual(args.dino_dir, expected["dino"].resolve())

    def test_bundle_root_environment_overrides_only_bundle_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            artifact_root = Path(temp) / "artifacts"
            artifact = self.write_fixture(artifact_root)
            external = self.write_fixture(Path(temp) / "external")
            args = resolve_model_paths(
                self.make_parser().parse_args([]),
                environ={ARTIFACTS_ROOT_ENV: str(artifact_root), BUNDLES_ROOT_ENV: str(external["bundles"])},
            )
            self.assertEqual(args.shape_bundles_dir, external["shape"].resolve())
            self.assertEqual(args.paint_bundles_dir, external["paint"].resolve())
            self.assertEqual(args.paint_model_dir, artifact["model"].resolve())

    def test_explicit_path_overrides_environment_and_expands_home(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "assets"
            alternate = Path(temp) / "alternate"
            fixture = self.write_fixture(root)
            alternate_fixture = self.write_fixture(alternate)
            parser = self.make_parser()
            args = parser.parse_args([
                "--shape-bundles-dir", str(alternate_fixture["shape"]),
                "--paint-bundles-dir", str(alternate_fixture["paint"]),
                "--paint-vae-bundle", str(alternate_fixture["paint"] / "paint-vae-full-fp16.safetensors"),
                "--paint-condition-bundle", str(alternate_fixture["paint"] / "conditions.safetensors"),
                "--paint-model-dir", str(alternate_fixture["model"]),
                "--dino-dir", str(alternate_fixture["dino"]),
            ])
            resolved = resolve_model_paths(args, environ={ARTIFACTS_ROOT_ENV: str(root), BUNDLES_ROOT_ENV: str(fixture["bundles"])})
            self.assertEqual(resolved.shape_bundles_dir, alternate_fixture["shape"].resolve())
            original_expanduser = Path.expanduser

            def expand_from_temp(path):
                text = str(path)
                if text.startswith("~"):
                    return Path(text.replace("~", str(Path(temp)), 1))
                return original_expanduser(path)

            with patch.object(Path, "expanduser", expand_from_temp):
                tilde = parser.parse_args(["--shape-bundles-dir", "~/alternate/mlx-bundles/shape"])
                self.assertEqual(tilde.shape_bundles_dir, Path("~/alternate/mlx-bundles/shape"))
                self.assertEqual(resolve_model_paths(tilde, environ={ARTIFACTS_ROOT_ENV: str(root)}).shape_bundles_dir, alternate_fixture["shape"].resolve())

    def test_missing_assets_are_aggregated_and_explicit_invalid_does_not_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "assets"
            fixture = self.write_fixture(root)
            (fixture["shape"] / "shape-dit-float16.safetensors").unlink()
            args = self.make_parser().parse_args(["--dino-dir", str(Path(temp) / "missing dino")])
            with self.assertRaises(argparse.ArgumentTypeError) as raised:
                resolve_model_paths(args, environ={ARTIFACTS_ROOT_ENV: str(root)})
            text = str(raised.exception)
            self.assertIn("shape-dit-float16.safetensors", text)
            self.assertIn("missing dino/config.json", text)
            self.assertIn("missing dino/model.safetensors", text)


if __name__ == "__main__":
    unittest.main()
