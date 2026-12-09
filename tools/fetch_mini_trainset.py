#!/usr/bin/env python3
"""Fetch the verified Hunyuan3D mini trainset from Tencent's pinned Space."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

HF_REPOSITORY = "tencent/Hunyuan3D-2.1"
HF_REVISION = "61d23d8ce7d066d418ed501df7c3ee4329817f14"
UPSTREAM_TREE = "5f6f6582a49cd104d8e701a3dccf3b4993a49390"
UPSTREAM_SUBDIR = Path("hy3dshape/tools/mini_trainset/preprocessed")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FetchError(RuntimeError):
    pass


def _object_id(kind: bytes, body: bytes) -> bytes:
    return hashlib.sha1(kind + b" " + str(len(body)).encode() + b"\0" + body).digest()


def _blob_id(path: Path, size: int) -> bytes:
    digest = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.digest()


def _tree_id(directory: Path) -> str:
    if directory.is_symlink() or not directory.is_dir():
        raise FetchError(f"expected a real directory: {directory}")
    entries = []
    with os.scandir(directory) as scan:
        for entry in scan:
            path, name = Path(entry.path), os.fsencode(entry.name)
            if entry.name == ".git" or entry.is_symlink():
                raise FetchError(f"refusing unsafe dataset entry: {path}")
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                entries.append((name + b"/", b"40000", name, bytes.fromhex(_tree_id(path))))
            elif stat.S_ISREG(info.st_mode) and not info.st_mode & 0o111:
                entries.append((name, b"100644", name, _blob_id(path, info.st_size)))
            else:
                raise FetchError(f"refusing non-100644 dataset entry: {path}")
    body = b"".join(mode + b" " + name + b"\0" + object_id for _, mode, name, object_id in sorted(entries))
    return _object_id(b"tree", body).hex()


def _snapshot_download(**kwargs: object) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise FetchError(
            "asset tools are required; run: uv run --isolated --locked --only-group asset-tools "
            "tools/fetch_mini_trainset.py"
        ) from error
    return snapshot_download(**kwargs)


def _download(staging: Path) -> None:
    try:
        _snapshot_download(
            repo_id=HF_REPOSITORY,
            repo_type="space",
            revision=HF_REVISION,
            allow_patterns=f"{UPSTREAM_SUBDIR.as_posix()}/*",
            local_dir=staging,
        )
    except FetchError:
        raise
    except Exception as error:
        raise FetchError(f"Hugging Face download failed: {error}") from error


def fetch_trainset(output_dir: Path) -> str:
    """Install the pinned preprocessed subtree without replacing existing content."""
    output_dir = output_dir.expanduser()
    if output_dir.is_symlink():
        raise FetchError(f"refusing symbolic-link output: {output_dir}")
    if output_dir.exists():
        actual = _tree_id(output_dir)
        if actual == UPSTREAM_TREE:
            return "already-present"
        raise FetchError(f"refusing to replace existing dataset tree {actual}; expected {UPSTREAM_TREE}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=".mini-trainset-", dir=output_dir.parent))
    staging = temporary_root / "download"
    try:
        _download(staging)
        source = staging / UPSTREAM_SUBDIR
        actual = _tree_id(source)
        if actual != UPSTREAM_TREE:
            raise FetchError(f"downloaded tree {actual}; expected {UPSTREAM_TREE}")
        if output_dir.exists() or output_dir.is_symlink():
            raise FetchError(f"output appeared while fetching: {output_dir}")
        source.rename(output_dir)
        return "huggingface"
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="exact preprocessed directory to install")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or PROJECT_ROOT / UPSTREAM_SUBDIR
    try:
        result = fetch_trainset(output_dir)
    except FetchError as error:
        print(f"mini trainset fetch failed: {error}", file=sys.stderr)
        return 1
    print(f"mini trainset ready: {output_dir} ({result}, tree {UPSTREAM_TREE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
