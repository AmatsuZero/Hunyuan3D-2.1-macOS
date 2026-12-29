"""Collect completed foreground MemoryProbe runs through CoreDevice."""
import argparse
from itertools import count
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import UUID

BUNDLE = "org.hunyuan3d.experiments.MemoryProbe"
COMPLETION = {
    "cpu": {"post_release_cpu"},
    "mlx": {"mlx_cache_cleared", "mlx_cache_probe_unavailable"},
    "thermal": {"mlx_thermal_complete", "mlx_thermal_stopped", "mlx_thermal_probe_unavailable"},
    "rasterizer": {"rasterizer_library_loaded", "rasterizer_library_not_found", "rasterizer_kernel_missing",
                   "rasterizer_library_load_failed"},
    "rasterizer-fixture": {"rasterizer_fixture_passed", "rasterizer_fixture_failed",
                           "rasterizer_library_not_found", "rasterizer_kernel_missing"},
    "block-parity": {"block_fixture_complete", "block_fixture_failed", "block_fixture_output_exists"},
    "shape-packed-block": {"shape-packed-block_complete", "shape-packed-block_failed"},
    "shape-packed-prediction": {"shape-packed-prediction_complete", "shape-packed-prediction_failed"},
}
SHAPE_PROBE = "shape-generate"
SHAPE_RUNS = "Documents/shape-runs"


def collect_shape(args, device, domain):
    raw = args.evidence / "devicectl"
    output = args.evidence / "shape-runs"
    pending = args.evidence / "shape-candidates"
    if output.exists() or pending.exists():
        raise FileExistsError("Shape collection evidence already exists")
    raw.mkdir()
    commands = count(1)

    def call(command, options):
        prefix = raw / f"{next(commands):04d}-{'-'.join(command)}"
        receipt = prefix.with_suffix(".json")
        process = subprocess.run(["xcrun", "devicectl", "device", *command, "--device", device,
                                  *options, "--timeout", "10", "--json-output", str(receipt)],
                                 capture_output=True)
        prefix.with_suffix(".stdout").write_bytes(process.stdout)
        prefix.with_suffix(".stderr").write_bytes(process.stderr)
        prefix.with_suffix(".exit").write_text(f"{process.returncode}\n", encoding="utf-8")
        if process.returncode:
            raise RuntimeError(process.stderr.decode(errors="replace").replace(device, "[device]"))
        return json.loads(receipt.read_bytes())["result"]

    def names(directory):
        result = call(["info", "files"], [*domain, "--subdirectory", directory])
        return {item["name"] for item in result["files"]}

    shape_root_present = False

    def run_names():
        nonlocal shape_root_present
        if not shape_root_present:
            shape_root_present = "shape-runs" in names("Documents")
        directories = {}
        if shape_root_present:
            for name in names(SHAPE_RUNS):
                try:
                    run_id = UUID(name)
                except ValueError:
                    continue
                if name.lower() == str(run_id):
                    if run_id in directories:
                        raise ValueError(f"multiple device directories for run {run_id}")
                    directories[run_id] = name
        return directories

    requested = set(args.run_id or [])
    target_count = len(requested) or args.count or 1
    initial = set() if args.already_running else set(run_names())
    if not args.already_running:
        call(["process", "launch"], ["--terminate-existing", args.bundle_id, f"--probe-{SHAPE_PROBE}"])

    ready = {}
    deadline = time.monotonic() + (args.wait_seconds or 1800 * target_count)
    while time.monotonic() < deadline:
        for run_id, name in sorted(run_names().items()):
            if run_id in initial or run_id in ready or (requested and run_id not in requested):
                continue
            remote = f"{SHAPE_RUNS}/{name}"
            files = names(remote)
            required = {"receipt.json", "telemetry.jsonl"}
            if not required <= files:
                continue
            local = pending / name
            local.mkdir(parents=True)
            for filename in sorted(required):
                call(["copy", "from"], [*domain, "--source", f"{remote}/{filename}",
                                       "--destination", str(local / filename)])
            receipt = json.loads((local / "receipt.json").read_bytes())
            status = receipt["status"]
            pid = receipt["pid"]
            if (UUID(receipt["runID"]) != run_id or type(pid) is not int or pid <= 0
                    or status not in {"success", "failed", "stopped"}):
                raise ValueError(f"{local}: invalid Shape receipt identity or terminal status")
            with (local / "telemetry.jsonl").open(encoding="utf-8") as stream:
                timestamp = json.loads(stream.readline())["timestamp"]
            if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
                raise ValueError(f"{local}: invalid Shape telemetry timestamp")
            has_glb = status == "success" and "shape.glb" in files
            if has_glb:
                call(["copy", "from"], [*domain, "--source", f"{remote}/shape.glb",
                                       "--destination", str(local / "shape.glb")])
            ready[run_id] = {"runID": name, "pid": pid, "status": status, "start_timestamp": timestamp,
                             "has_glb": has_glb}

        selected = sorted(ready.values(), key=lambda run: run["start_timestamp"])[-target_count:]
        if len(selected) == target_count and len({run["pid"] for run in selected}) == 1:
            output.mkdir()
            for run in selected:
                name = run["runID"]
                (pending / name).rename(output / name)
            if not any(pending.iterdir()):
                pending.rmdir()
            print(json.dumps({"probe": SHAPE_PROBE, "directory": str(output), "runs": selected}))
            return
        time.sleep(8)
    raise SystemExit(f"No complete Shape run selection was collected ({len(ready)} ready candidates)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-details", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--probe", choices=[*COMPLETION, SHAPE_PROBE], required=True)
    parser.add_argument("--bundle-id", default=BUNDLE, help="Bundle ID of the installed probe")
    parser.add_argument("--already-running", action="store_true")
    parser.add_argument("--wait-seconds", type=int)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run-id", action="append", type=UUID, help="collect an existing Shape run by ID")
    selection.add_argument("--count", type=int, help="collect the latest count of completed Shape runs from one PID")
    args = parser.parse_args(argv)
    if args.probe != SHAPE_PROBE and (args.run_id is not None or args.count is not None):
        parser.error("--run-id and --count require --probe shape-generate")
    if args.run_id and (not args.already_running or len(set(args.run_id)) != len(args.run_id)):
        parser.error("--run-id requires --already-running and distinct run IDs")
    if args.count is not None and args.count < 1:
        parser.error("--count must be positive")
    if args.wait_seconds is not None and args.wait_seconds < 1:
        parser.error("--wait-seconds must be positive")
    device = json.loads(args.device_details.read_text())["result"]["identifier"]
    args.evidence.mkdir(parents=True, exist_ok=True)
    domain = ["--domain-type", "appDataContainer", "--domain-identifier", args.bundle_id]
    if args.probe == SHAPE_PROBE:
        collect_shape(args, device, domain)
        return

    output = args.evidence / f"{args.probe}.jsonl"
    if output.exists():
        parser.error("probe evidence already exists")
    with tempfile.TemporaryDirectory(prefix="h3d-device-receipt-") as name:
        temp = Path(name)
        receipt = temp / "receipt.json"

        def call(command, options):
            process = subprocess.run(["xcrun", "devicectl", "device", *command, "--device", device,
                                      *options, "--timeout", "10", "--json-output", str(receipt)],
                                     capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(process.stderr.replace(device, "[device]"))
            return json.loads(receipt.read_text())["result"]

        directory = "Documents"
        prefix = "memory-probe-"

        def documents():
            result = call(["info", "files"], [*domain, "--subdirectory", directory])
            return {f["name"] for f in result["files"]
                    if f["name"].startswith(prefix) and f["name"].endswith(".jsonl")}

        initial = set() if args.already_running else documents()
        if not args.already_running:
            call(["process", "launch"], ["--terminate-existing", args.bundle_id, f"--probe-{args.probe}"])
        timeout = args.wait_seconds or {"shape-packed-prediction": 180, "thermal": 165}.get(args.probe, 45)
        deadline = time.monotonic() + timeout
        partial = b""
        while time.monotonic() < deadline:
            for candidate in sorted(documents() - initial):
                path = temp / "samples.jsonl"
                call(["copy", "from"], [*domain, "--source", f"{directory}/{candidate}",
                                       "--destination", str(path)])
                data = path.read_bytes()
                path.unlink()
                # A copy taken while the app is writing can end with a partial line.
                rows = [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith(b"\n")]
                if len(data) > len(partial):
                    partial = data
                if not (COMPLETION[args.probe] & {row["label"] for row in rows}):
                    continue
                with output.open("xb") as stream:
                    stream.write(data)
                print(json.dumps({"probe": args.probe, "samples": len(rows), "final": rows[-1]["label"],
                                  "peak_physical_mib": max(row["physFootprintMiB"] for row in rows),
                                  "last_physical_mib": rows[-1]["physFootprintMiB"],
                                  "thermal_states": sorted({row["thermalState"] for row in rows})}))
                return
            time.sleep(3)
        if partial:
            with output.with_name(output.stem + ".partial.jsonl").open("xb") as stream:
                stream.write(partial)
    raise SystemExit(f"No completed {args.probe} probe was collected")


if __name__ == "__main__":
    main()
