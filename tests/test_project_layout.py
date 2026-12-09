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
        self.assertIs(uv["package"], False)
        self.assertIn("torch", uv["default-groups"])
        self.assertIn(
            [{"group": "torch"}, {"group": "mlx-runtime"}],
            uv["conflicts"],
        )

        runtime = config["dependency-groups"]["mlx-runtime"]
        for requirement in (
            "mlx==0.32.4",
            "rembg==2.0.59",
            "onnxruntime==1.20.1",
            "opencv-python-headless==4.11.0.86",
        ):
            self.assertIn(requirement, runtime)
        forbidden = ("torch", "torchvision", "diffusers", "transformers", "cupy", "bpy", "deepspeed")
        for requirement in runtime:
            package = requirement.split(";", 1)[0].split("==", 1)[0].lower()
            self.assertNotIn(package, forbidden)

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
