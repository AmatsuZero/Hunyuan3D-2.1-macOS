"""Offline contracts for the mini trainset Hugging Face fetcher."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fetch_mini_trainset", ROOT / "tools" / "fetch_mini_trainset.py")
fetcher = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(fetcher)


def git(repository: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repository, text=True, capture_output=True, check=True).stdout.strip()


class FetchMiniTrainsetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = self.root / "fixture"
        (self.fixture / "sample-a").mkdir(parents=True)
        (self.fixture / "sample-a" / "payload.bin").write_bytes(b"fixture-data\0")
        (self.fixture / "sample-b.txt").write_text("fixture metadata\n")
        oracle = self.root / "oracle"
        oracle.mkdir()
        git(oracle, "init", "-q")
        shutil.copytree(self.fixture, oracle, dirs_exist_ok=True)
        git(oracle, "add", "--all")
        self.tree = git(oracle, "write-tree")

    def tearDown(self):
        self.temporary.cleanup()

    def _download(self, command, **kwargs):
        self.assertEqual(command[:-1], [
            "hf", "download", fetcher.HF_REPOSITORY, "--repo-type", "space", "--revision",
            fetcher.HF_REVISION, "--include", f"{fetcher.UPSTREAM_SUBDIR.as_posix()}/*", "--local-dir",
        ])
        staging = Path(command[-1])
        shutil.copytree(self.fixture, staging / fetcher.UPSTREAM_SUBDIR)
        (staging / ".cache" / "huggingface").mkdir(parents=True)
        return subprocess.CompletedProcess(command, 0, "", "")

    def test_download_is_verified_and_idempotent(self):
        target = self.root / "target" / "preprocessed"
        with mock.patch.object(fetcher, "UPSTREAM_TREE", self.tree), mock.patch.object(fetcher.subprocess, "run", side_effect=self._download) as run:
            self.assertEqual(fetcher.fetch_trainset(target), "huggingface")
            self.assertEqual((target / "sample-a" / "payload.bin").read_bytes(), b"fixture-data\0")
            self.assertEqual(fetcher._tree_id(target), self.tree)
            self.assertFalse((target / ".cache").exists())
            self.assertEqual(fetcher.fetch_trainset(target), "already-present")
        self.assertEqual(run.call_count, 1)

    def test_existing_bad_or_symlink_output_is_never_replaced(self):
        target = self.root / "existing"
        target.mkdir()
        keep = target / "keep.txt"
        keep.write_text("do not replace")
        with mock.patch.object(fetcher, "UPSTREAM_TREE", self.tree):
            with self.assertRaises(fetcher.FetchError):
                fetcher.fetch_trainset(target)
        self.assertEqual(keep.read_text(), "do not replace")
        link = self.root / "link"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            self.skipTest("symbolic links are unavailable")
        with mock.patch.object(fetcher, "UPSTREAM_TREE", self.tree):
            with self.assertRaises(fetcher.FetchError):
                fetcher.fetch_trainset(link)

    def test_failed_download_leaves_no_target(self):
        target = self.root / "failed" / "preprocessed"
        failed = subprocess.CompletedProcess(["hf"], 1, "", "offline")
        with mock.patch.object(fetcher, "UPSTREAM_TREE", self.tree), mock.patch.object(fetcher.subprocess, "run", return_value=failed):
            with self.assertRaises(fetcher.FetchError):
                fetcher.fetch_trainset(target)
        self.assertFalse(target.exists())

    def test_successful_but_corrupt_download_leaves_no_target(self):
        target = self.root / "corrupt" / "preprocessed"

        def corrupt(command, **kwargs):
            staging = Path(command[-1]) / fetcher.UPSTREAM_SUBDIR
            shutil.copytree(self.fixture, staging)
            (staging / "sample-b.txt").write_text("tampered\n")
            return subprocess.CompletedProcess(command, 0, "", "")

        with mock.patch.object(fetcher, "UPSTREAM_TREE", self.tree), mock.patch.object(fetcher.subprocess, "run", side_effect=corrupt):
            with self.assertRaises(fetcher.FetchError):
                fetcher.fetch_trainset(target)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
