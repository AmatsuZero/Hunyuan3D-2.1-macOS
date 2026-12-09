"""Repository contracts for the macOS uv project and handoff archive."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]
HANDOFFS = ROOT / "docs" / "handoffs"
MARKDOWN_LINK = re.compile(r"\[[^]]*\]\(([^)]+)\)")


class ProjectLayoutTests(unittest.TestCase):
    def test_uv_groups_keep_torch_and_standalone_runtime_separate(self):
        with (ROOT / "pyproject.toml").open("rb") as source:
            config = tomllib.load(source)

        self.assertEqual(config["project"]["requires-python"], ">=3.11,<3.12")
        uv = config["tool"]["uv"]
        self.assertIn("torch", uv["default-groups"])
        self.assertIn(
            [{"group": "torch"}, {"group": "mlx-runtime"}],
            uv["conflicts"],
        )
        self.assertIn(
            [{"group": "shape"}, {"group": "mlx-runtime"}],
            uv["conflicts"],
        )
        self.assertIn(
            [{"group": "paint"}, {"group": "mlx-runtime"}],
            uv["conflicts"],
        )

        groups = config["dependency-groups"]
        self.assertIn({"include-group": "torch-common"}, groups["shape"])
        self.assertIn({"include-group": "torch-common"}, groups["paint"])
        self.assertIn({"include-group": "api"}, groups["ui"])
        self.assertIn({"include-group": "shape"}, groups["torch"])
        self.assertIn({"include-group": "paint"}, groups["torch"])
        self.assertIn({"include-group": "foreground"}, groups["mlx-runtime"])
        self.assertNotIn({"include-group": "foreground-onnx"}, groups["mlx-runtime"])

        from packaging.markers import default_environment
        from packaging.requirements import Requirement

        def packages(group, system, machine):
            env = dict(default_environment(), sys_platform=system, platform_machine=machine)
            result = set()
            for item in groups[group]:
                if isinstance(item, dict):
                    result.update(packages(item["include-group"], system, machine))
                    continue
                requirement = Requirement(item)
                if not requirement.marker or requirement.marker.evaluate(env):
                    result.add(requirement.name.lower())
            return result

        mac = packages("mlx-runtime", "darwin", "arm64")
        self.assertTrue({"mlx", "pyobjc-framework-vision"} <= mac)
        self.assertFalse(
            {
                "torch",
                "torchvision",
                "diffusers",
                "transformers",
                "onnxruntime",
                "rembg",
                "opencv-python",
                "opencv-python-headless",
            }
            & mac
        )
        torch = packages("torch", "darwin", "arm64")
        self.assertTrue({"torch", "torchvision", "diffusers", "opencv-python", "transformers", "basicsr", "realesrgan"} <= torch)
        self.assertEqual(packages("foreground-onnx", "darwin", "arm64"), {"onnxruntime", "rembg"})
        win = packages("foreground", "win32", "AMD64")
        self.assertTrue({"onnxruntime", "rembg", "pillow"} <= win)
        self.assertFalse({"mlx", "pyobjc-framework-vision"} & win)

    def test_handoffs_are_archived_and_relative_links_resolve(self):
        self.assertFalse(list(ROOT.glob("HANDOFF*.md")))
        self.assertTrue((HANDOFFS / "HANDOFF-torch-mps-upgrade.md").is_file())
        self.assertTrue((HANDOFFS / "HANDOFF-r1-mlx-weight-bundle-20261028.md").is_file())

        missing: list[str] = []
        for document in HANDOFFS.glob("*.md"):
            for target in MARKDOWN_LINK.findall(document.read_text()):
                target = target.strip().split("#", 1)[0]
                if not target or target.startswith(("http://", "https://", "mailto:", "/", "~")):
                    continue
                if not (document.parent / target).resolve().exists():
                    missing.append(f"{document.relative_to(ROOT)} -> {target}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
