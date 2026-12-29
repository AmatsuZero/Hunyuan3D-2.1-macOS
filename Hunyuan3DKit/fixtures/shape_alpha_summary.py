"""Verify three consecutive Shape Only Alpha runs using copied device receipts."""

import hashlib
from itertools import zip_longest
import json
import math
import re
from uuid import UUID


SETTINGS = {"steps": 15, "resolution": 32, "seed": 42}
CORE_SECONDS_LIMIT = 900
FOOTPRINT_MIB_LIMIT = 1536
HEADROOM_MIB_RESERVE = 384
PROVENANCE = ("deviceModel", "systemVersion", "inputSHA256", "bundleManifestSHA256", "binarySHA256")
COMPLETED = "shape_generation_complete"
BLOCKS = [f"dit_{step}_{branch}_{block}" for step in range(SETTINGS["steps"])
          for branch in range(2) for block in range(21)]
QUERY_COUNT = (SETTINGS["resolution"] + 1) ** 3
QUERIES = [f"volume_{end}_{QUERY_COUNT}" for end in (*range(1024, QUERY_COUNT, 1024), QUERY_COUNT)]
STAGES = ("validation", "conditioning", "denoising", "decoding", "volume_start", "surface", "export", "publish",
          COMPLETED, "released")
EVENTS = (*STAGES[:3], *BLOCKS, *STAGES[3:5], *QUERIES, *STAGES[5:])
REDUNDANT_EVENTS = {
    "conditioning_start": "conditioning",
    "conditioning_done": "denoising",
    "denoise_done": BLOCKS[-1],
    "vae_start": "decoding",
}
THERMAL_STATES = {"nominal", "fair", "serious", "critical"}


def read_object(text, source):
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{source}: invalid or truncated JSON") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a JSON object")
    return data


def read_run_id(value, source):
    try:
        return str(UUID(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"{source}: invalid run ID") from exc


def require_number(row, field, *, integer=False, positive=False):
    value = row.get(field)
    allowed_types = (int,) if integer else (int, float)
    if (type(value) not in allowed_types
            or (type(value) is float and not math.isfinite(value))
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {field}")
    return value


def require_text(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {field}")
    return value


def summarize_run(directory):
    receipt_path = directory / "receipt.json"
    receipt = read_object(receipt_path.read_text(encoding="utf-8"), receipt_path)
    run_id = read_run_id(receipt.get("runID"), receipt_path)
    if run_id != read_run_id(directory.name, directory) or directory.is_symlink():
        raise ValueError("receipt run ID does not match its run directory")
    pid = require_number(receipt, "pid", integer=True, positive=True)
    if receipt.get("status") != "success":
        raise ValueError("receipt status must be success")
    settings = receipt.get("settings")
    if not isinstance(settings, dict) or any(
        type(settings.get(key)) is not int or settings[key] != value for key, value in SETTINGS.items()
    ):
        raise ValueError("expected 15 steps, resolution 32 and seed 42")
    provenance = {field: require_text(receipt, field) for field in PROVENANCE}
    glb_digest = require_text(receipt, "glbSHA256")
    for field, value in {**provenance, "glbSHA256": glb_digest}.items():
        if field.endswith("SHA256") and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"invalid {field}")

    telemetry_path = directory / "telemetry.jsonl"
    with telemetry_path.open(encoding="utf-8") as stream:
        rows = [read_object(line, f"{telemetry_path}:{index}") for index, line in enumerate(stream, 1)]

    event_positions = {}
    labels = []
    used_redundant_events = set()
    previous_elapsed, previous_timestamp = -1, -1
    for position, row in enumerate(rows):
        source = f"{telemetry_path}:{position + 1}"
        label = require_text(row, "label")
        if read_run_id(row.get("runID"), source) != run_id or require_number(row, "pid", integer=True) != pid:
            raise ValueError(f"{source}: telemetry identity differs from the receipt")
        if label == "shape_generation_resource_stop":
            raise ValueError(f"{source}: resource stop")
        thermal = require_text(row, "thermalState")
        if thermal == "critical":
            raise ValueError(f"{source}: critical thermal state")
        if thermal not in THERMAL_STATES:
            raise ValueError(f"{source}: unknown thermal state")
        if row.get("increasedLimitRequested") is not False:
            raise ValueError(f"{source}: expected Baseline memory entitlement")
        elapsed = require_number(row, "elapsedSeconds")
        timestamp = require_number(row, "timestamp")
        require_number(row, "physFootprintMiB", positive=True)
        require_number(row, "osProcAvailableMiB")
        require_number(row, "mlxPeakBytes", integer=True)
        if elapsed < previous_elapsed or timestamp < previous_timestamp:
            raise ValueError(f"{source}: telemetry timestamps out of order")
        previous_elapsed, previous_timestamp = elapsed, timestamp
        if label in REDUNDANT_EVENTS:
            if labels and labels[-1] == "released":
                raise ValueError(f"{source}: unexpected trailing event {label}")
            if (not labels or labels[-1] != REDUNDANT_EVENTS[label] or label in used_redundant_events):
                raise ValueError(f"{source}: unexpected stage marker {label}")
            used_redundant_events.add(label)
        else:
            event_positions[label] = position
            labels.append(label)

    for expected, observed in zip_longest(EVENTS, labels):
        if observed != expected:
            raise ValueError(f"incomplete event sequence: expected {expected!r}, found {observed!r}")
    conditioning = event_positions["conditioning"]
    completed = event_positions[COMPLETED]
    core = rows[conditioning:completed + 1]
    core_seconds = core[-1]["elapsedSeconds"] - core[0]["elapsedSeconds"]
    peak_footprint = max(row["physFootprintMiB"] for row in core)
    min_headroom = min(row["osProcAvailableMiB"] for row in core)
    if core_seconds > CORE_SECONDS_LIMIT:
        raise ValueError(f"core duration {core_seconds:.3f} s exceeds {CORE_SECONDS_LIMIT} s")
    if peak_footprint > FOOTPRINT_MIB_LIMIT:
        raise ValueError(f"sampled footprint {peak_footprint:.3f} MiB exceeds {FOOTPRINT_MIB_LIMIT} MiB")
    if min_headroom < HEADROOM_MIB_RESERVE:
        raise ValueError(f"sampled headroom {min_headroom:.3f} MiB below {HEADROOM_MIB_RESERVE} MiB")

    digest = hashlib.sha256()
    with (directory / "shape.glb").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != glb_digest:
        raise ValueError("GLB checksum mismatch")

    return {
        "run_id": run_id,
        "pid": pid,
        **provenance,
        "glb_sha256": glb_digest,
        "start_timestamp": rows[0]["timestamp"],
        "released_timestamp": rows[-1]["timestamp"],
        "start_thermal_state": rows[0]["thermalState"],
        "thermal_states": sorted({row["thermalState"] for row in rows}),
        "core_seconds": core_seconds,
        "validation_seconds": core[0]["elapsedSeconds"] - rows[0]["elapsedSeconds"],
        "wait_seconds": core[-1]["elapsedSeconds"] - rows[0]["elapsedSeconds"],
        "peak_sampled_physical_mib": peak_footprint,
        "released_physical_mib": rows[-1]["physFootprintMiB"],
        "mlx_peak_mib": max(row["mlxPeakBytes"] for row in core) / (1024 ** 2),
        "min_available_mib": min_headroom,
        "samples": len(rows),
        "dit_block_samples": len(BLOCKS),
        "dit_step_end_s": [rows[event_positions[event]]["elapsedSeconds"] for event in BLOCKS[41::42]],
        "final_query_count": QUERY_COUNT,
        "stage_elapsed_s": {label: rows[event_positions[label]]["elapsedSeconds"] for label in STAGES},
    }


def summarize(root):
    directories = sorted(path for path in root.iterdir() if path.is_dir())
    if len(directories) != 3:
        raise ValueError("expected exactly three run directories")
    runs = []
    for directory in directories:
        try:
            runs.append(summarize_run(directory))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{directory.name}: {exc}") from exc
    runs.sort(key=lambda run: run["start_timestamp"])
    first = runs[0]
    if len({run["run_id"] for run in runs}) != 3:
        raise ValueError("expected three distinct run IDs")
    if any(run["pid"] != first["pid"] for run in runs[1:]):
        raise ValueError("all runs must use the same PID")
    for field in PROVENANCE:
        if any(run[field] != first[field] for run in runs[1:]):
            raise ValueError(f"all runs must use the same {field}")
    if first["start_thermal_state"] != "nominal":
        raise ValueError("first run must start at nominal thermal state")
    if any(left["released_timestamp"] > right["start_timestamp"] for left, right in zip(runs, runs[1:])):
        raise ValueError("run timelines overlap")
    return {
        "passed": True,
        "pid": first["pid"],
        **{field: first[field] for field in PROVENANCE},
        "settings": SETTINGS,
        "core_seconds_limit": CORE_SECONDS_LIMIT,
        "sampled_footprint_mib_limit": FOOTPRINT_MIB_LIMIT,
        "runs": runs,
    }


def report(root):
    try:
        result = summarize(root)
    except (OSError, ValueError) as exc:
        result = {"passed": False, "error": str(exc)}
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["passed"])
