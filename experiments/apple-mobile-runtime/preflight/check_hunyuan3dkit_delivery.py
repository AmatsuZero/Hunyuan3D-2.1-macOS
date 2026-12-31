#!/usr/bin/env python3
"""Read-only delivery checks for the shared Hunyuan3DKit package.

The checker deliberately treats a missing generated metallib as an environment
blocker. It never rewrites Mach-O load commands or changes deployment targets.
"""

from __future__ import annotations

import argparse
import json
import plistlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


PLATFORM_PATTERNS = {
    "macOS": r"\.macOS\(\.v(\d+)\)",
    "iOS": r"\.iOS\(\.v(\d+)\)",
}


def command_output(*command: str) -> tuple[int, str]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.returncode, result.stdout + result.stderr


def package_platforms(package_file: Path) -> dict[str, int | None]:
    source = package_file.read_text(encoding="utf-8")
    return {
        platform: int(match.group(1)) if (match := re.search(pattern, source)) else None
        for platform, pattern in PLATFORM_PATTERNS.items()
    }


def macho_files(app: Path, executable_name: str | None) -> list[Path]:
    candidates = [app / (executable_name or app.stem)]
    for framework in sorted(app.glob("Frameworks/**/*.framework")):
        candidates.append(framework / framework.stem)
    return [path for path in candidates if path.is_file()]


def inspect_app(app: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(app),
        "info_plist": {},
        "binaries": [],
        "status": "Verified",
    }
    plist = app / "Info.plist"
    if not plist.is_file():
        result["status"] = "Blocked"
        result["error"] = "missing Info.plist"
        return result

    with plist.open("rb") as handle:
        data = plistlib.load(handle)
    executable_name = data.get("CFBundleExecutable")
    result["info_plist"] = {
        "MinimumOSVersion": data.get("MinimumOSVersion"),
        "CFBundleExecutable": executable_name,
        "CFBundleShortVersionString": data.get("CFBundleShortVersionString"),
        "CFBundleVersion": data.get("CFBundleVersion"),
    }
    if not data.get("MinimumOSVersion"):
        result["status"] = "Blocked"
        result["error"] = "Info.plist has no MinimumOSVersion"

    for binary in macho_files(app, executable_name):
        load_code, load_text = command_output("otool", "-l", str(binary))
        deps_code, deps_text = command_output("otool", "-L", str(binary))
        vtool_code, vtool_text = command_output("xcrun", "vtool", "-show-build", str(binary))
        load_commands = re.findall(r"\b(LC_LOAD_(?:WEAK_)?DYLIB)\b", load_text)
        startup_links = [line.strip() for line in deps_text.splitlines() if "mlx" in line.lower()]
        result["binaries"].append(
            {
                "path": str(binary),
                "otool_l_status": load_code,
                "otool_L_status": deps_code,
                "vtool_status": vtool_code,
                "vtool_build": vtool_text.strip(),
                "load_commands": sorted(set(load_commands)),
                "mlx_dependency_lines": startup_links,
                "has_mlx_startup_link": bool(startup_links),
            }
        )
        if load_code or deps_code or vtool_code or startup_links:
            result["status"] = "Blocked"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path("Hunyuan3DKit"))
    parser.add_argument("--app", type=Path)
    parser.add_argument("--require-metallib", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    package_file = package_root / "Package.swift"
    resources = package_root / "Sources" / "Hunyuan3DKit" / "Resources"
    generated = resources / "default.metallib"
    source_files = sorted(path.name for path in resources.glob("*.metal"))
    rasterizer = resources / "rasterizer.metal"
    python_rasterizer = package_root.parent / "hy3dpaint/custom_rasterizer/custom_rasterizer/rasterizer.metal"
    rasterizer_matches = (
        not rasterizer.is_symlink()
        and rasterizer.is_file()
        and python_rasterizer.is_file()
        and rasterizer.read_bytes() == python_rasterizer.read_bytes()
    )
    tracked_result = subprocess.run(
        ["git", "-C", str(package_root.parent), "ls-files", "*.metallib"],
        capture_output=True,
        text=True,
        check=False,
    )
    tracked_code = tracked_result.returncode
    tracked_text = tracked_result.stdout
    tracked_binaries = [line for line in tracked_text.splitlines() if line.strip()]

    report: dict[str, Any] = {
        "schema": "apple-mobile-runtime.hunyuan3dkit-delivery-preflight.v1",
        "classification": "Verified",
        "package": {
            "path": str(package_file),
            "platforms": package_platforms(package_file),
            "metal_sources": source_files,
            "generated_default_metallib": {
                "path": str(generated),
                "exists": generated.is_file(),
            },
            "tracked_metallib": {
                "command_status": tracked_code,
                "paths": tracked_binaries,
                "stderr": tracked_result.stderr.strip(),
            },
        },
        "app": inspect_app(args.app.resolve()) if args.app else None,
        "checks": [],
    }

    platforms = report["package"]["platforms"]
    for name, version in platforms.items():
        report["checks"].append(
            {
                "name": f"{name} minimum version declared",
                "status": "Verified" if version is not None else "Blocked",
                "value": version,
            }
        )
    report["checks"].append(
        {
            "name": "Metal source inventory",
            "status": "Verified" if source_files else "Blocked",
            "count": len(source_files),
        }
    )
    metallib_status = "Verified" if generated.is_file() else (
        "Blocked" if args.require_metallib else "Documented"
    )
    report["checks"].append(
        {
            "name": "Regular rasterizer source matches Python",
            "status": "Verified" if rasterizer_matches else "Blocked",
            "is_symlink": rasterizer.is_symlink(),
        }
    )
    report["checks"].append(
        {
            "name": "Generated default.metallib",
            "status": metallib_status,
            "required": args.require_metallib,
        }
    )
    report["checks"].append(
        {
            "name": "No tracked metallib binaries",
            "status": "Verified" if tracked_code == 0 and not tracked_binaries else "Blocked",
            "command_status": tracked_code,
            "paths": tracked_binaries,
        }
    )

    if args.require_metallib and not generated.is_file():
        report["classification"] = "Blocked"
    if tracked_binaries or any(
        item["status"] == "Blocked"
        and item["name"] != "Generated default.metallib"
        for item in report["checks"]
    ):
        report["classification"] = "Blocked"
    if report["app"] and report["app"]["status"] == "Blocked":
        report["classification"] = "Blocked"

    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["classification"] == "Verified" else 2


if __name__ == "__main__":
    sys.exit(main())
