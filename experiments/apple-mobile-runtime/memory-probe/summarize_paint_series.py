"""Check three ordered Paint runs copied from one MemoryProbe process."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from uuid import UUID

COUNT = 3
OUTPUTS = {"paint.glb", "albedo.rgb8", "material.rgb8", "coverage.u8",
           "trajectory.safetensors", "diffusion-output.safetensors", "conditions.safetensors"}
BRANCHES = [f"step_{step}_branch_{branch}_end" for step in range(15) for branch in range(3)]
STOP_REASONS = {"userCancelled", "leftForeground", "memoryWarning", "lowMemory", "criticalThermal"}
TERMINALS = {"paint_success", "paint_stopped", "paint_failed", "released"}


def identifier(value):
    if not isinstance(value, str) or str(UUID(value)) != value.lower():
        raise ValueError("expected a hyphenated UUID")
    return value.upper()


def regular(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing, empty or irregular file: {path.name}")
    return path


def output_hashes(directory):
    if directory.is_symlink() or {path.name for path in directory.iterdir()} != OUTPUTS:
        raise ValueError("expected exactly seven Paint outputs")
    hashes = {}
    for name in sorted(OUTPUTS):
        with regular(directory / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def telemetry(path, status, reason):
    with regular(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    previous_time = previous_elapsed = 0
    checkpoints = []
    threshold_stop = None
    warned = False
    for row in rows:
        for field in ("timestamp", "elapsedSeconds", "physFootprintMiB", "osProcAvailableMiB",
                      "mlxPeakBytes", "mlxActiveBytes", "mlxCacheBytes"):
            value = row[field]
            types = (int,) if field.endswith("Bytes") else (int, float)
            if type(value) not in types or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {field}")
        if row["timestamp"] < previous_time or row["elapsedSeconds"] < previous_elapsed:
            raise ValueError("telemetry out of order")
        previous_time, previous_elapsed = row["timestamp"], row["elapsedSeconds"]
        if (not row["physFootprintMiB"] or type(row["didReceiveMemoryWarning"]) is not bool
                or row["thermalState"] not in {"nominal", "fair", "serious", "critical"}
                or not isinstance(row["label"], str) or not row["label"]):
            raise ValueError("invalid telemetry sample")
        # ShapeAlphaStop latches warnings independently of the first stop reason.
        if warned and not row["didReceiveMemoryWarning"]:
            raise ValueError("memory warning flag cleared during run")
        warned = row["didReceiveMemoryWarning"]
        if row["label"] != "sample":
            checkpoints.append(row["label"])
            # The host applies safety limits at progress callbacks, not at timer ticks.
            if row["label"] not in TERMINALS:
                if threshold_stop:
                    raise ValueError("unexpected progress after a stop threshold")
                reserve = 5500 if row["label"] == "paint_preflight" else 512
                if row["osProcAvailableMiB"] < reserve:
                    threshold_stop = "lowMemory"
                elif row["thermalState"] == "critical":
                    threshold_stop = "criticalThermal"
    expected = ["paint_" + status, "released"]
    if ([label for label in checkpoints if label in TERMINALS] != expected
            or [row["label"] for row in rows[-2:]] != expected
            or checkpoints[:1] != ["paint_preflight"] or checkpoints.count("paint_preflight") != 1):
        raise ValueError("invalid preflight, terminal or release sequence")
    branches = [key for key in checkpoints if re.fullmatch(r"step_\d+_branch_\d+_end", key)]
    if branches != BRANCHES[:len(branches)]:
        raise ValueError("branch order mismatch")
    final, released = rows[-2:]
    if released["mlxCacheBytes"] != 0:
        raise ValueError("retained MLX cache after release")
    if reason in {"lowMemory", "criticalThermal"} and threshold_stop != reason:
        raise ValueError("stop reason disagrees with last checkpoint")
    if reason == "memoryWarning" and not final["didReceiveMemoryWarning"]:
        raise ValueError("missing memory warning at stop")
    if status == "success" and (branches != BRANCHES or checkpoints[-4:-2] != ["export_end", "output_saved"]
                                or threshold_stop or warned or not released["mlxPeakBytes"]):
        raise ValueError("incomplete generation or memory warning")
    return {
        "samples": len(rows), "branches": len(branches), "seconds": final["elapsedSeconds"],
        "start_timestamp": rows[0]["timestamp"], "released_timestamp": released["timestamp"],
        "preflight_available_mib": next(row["osProcAvailableMiB"] for row in rows if row["label"] == "paint_preflight"),
        "xnu_peak_mib": max(row["physFootprintMiB"] for row in rows),
        "mlx_peak_mib": max(row["mlxPeakBytes"] for row in rows) / 2**20,
        "min_available_mib": min(row["osProcAvailableMiB"] for row in rows),
        "thermal_states": list(dict.fromkeys(row["thermalState"] for row in rows)),
        "start_thermal_state": rows[0]["thermalState"], "end_thermal_state": released["thermalState"],
        "memory_warning": warned,
        "before_release_mib": final["physFootprintMiB"], "released_mib": released["physFootprintMiB"],
        "before_release_cache_bytes": final["mlxCacheBytes"], "released_cache_bytes": released["mlxCacheBytes"],
        "before_release_active_bytes": final["mlxActiveBytes"], "released_active_bytes": released["mlxActiveBytes"],
    }


def summarize(directories):
    runs = []
    report = {"scope": "receipts_and_resources", "passed": False, "completed": 0, "runs": runs, "not_run": []}
    try:
        ids = [identifier(path.name.removeprefix("paint-engine-")) for path in directories]
        if len(ids) != COUNT or len(set(ids)) != COUNT or any(
                path.is_symlink() or not path.name.startswith("paint-engine-") for path in directories):
            raise ValueError("expected three distinct paint-engine-<UUID> directories")
        for index, (path, run_id) in enumerate(zip(directories, ids), 1):
            if runs and runs[-1]["status"] != "success":
                if path.exists() and any(item.name != "fixture" for item in path.iterdir()):
                    raise ValueError("unexpected evidence after a stopped or failed run")
                report["not_run"].append(run_id)
                continue
            receipt = json.loads(regular(path / "receipt.json").read_text(encoding="utf-8"))
            status, reason = receipt["status"], receipt["reason"]
            if (status not in {"success", "stopped", "failed"} or not isinstance(reason, str)
                    or not reason.strip() or (status == "success") != (reason == "completed")
                    or (status == "stopped") != (reason in STOP_REASONS)):
                raise ValueError("inconsistent status and reason")
            if (any(type(receipt[key]) is not int for key in ("pid", "round", "count"))
                    or receipt["pid"] <= 0 or receipt["round"] != index or receipt["count"] != COUNT
                    or identifier(receipt["runID"]) != run_id):
                raise ValueError("invalid run identity or order")
            series = identifier(receipt["seriesID"])
            if not runs:
                report.update(seriesID=series, pid=receipt["pid"])
            if series != report["seriesID"] or receipt["pid"] != report["pid"]:
                raise ValueError("different series or process")
            stats = telemetry(path / "telemetry.jsonl", status, reason)
            if runs and stats["start_timestamp"] < runs[-1]["released_timestamp"]:
                raise ValueError("overlapping runs")
            output = path / "output"
            if status == "success":
                stats["sha256"] = output_hashes(output)
                report["completed"] += 1
            elif output.is_symlink() or output.exists():
                raise ValueError("unsuccessful run has published output")
            runs.append(dict(stats, round=index, runID=run_id, status=status, reason=reason))
        report["passed"] = report["completed"] == COUNT
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        report["error"] = f"round {len(runs) + 1}: {exc}"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs=COUNT)
    result = summarize(parser.parse_args(argv).directories)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
