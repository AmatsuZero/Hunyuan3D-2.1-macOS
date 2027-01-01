"""Verify the preserved frozen-condition device/Mac controls for the Winograd experiment."""
import argparse
import json
import re
from pathlib import Path

from paint_denoise import STEPS, BRANCHES, compare, sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_manifest(manifest, directory, paths):
    hashes = {}
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        require(relative not in hashes, f"Duplicate manifest entry: {relative}")
        hashes[relative] = digest
    require(set(hashes) == set(paths), f"Unexpected manifest paths in {manifest}")
    for relative, digest in hashes.items():
        require(sha256(directory / relative) == digest, f"Hash mismatch: {directory / relative}")
    return hashes


def verify_device(run, sample, conditions_digest, override):
    require((run / "sample.txt").read_text().strip() == sample, f"Sample mismatch: {run}")
    run_id = (run / "run-id.txt").read_text().strip()
    require((run / "remote.txt").read_text().strip() == f"Documents/paint-trajectory-{run_id}", "Remote UUID mismatch")
    launch = json.loads((run / "launch.json").read_text())
    opts = launch["result"]["launchOptions"]
    require(launch["info"]["outcome"] == "success", "Device launch did not succeed")
    require(opts["arguments"] == [run_id, "--probe-paint-trajectory"], "Launch UUID or mode mismatch")
    require(opts["environmentVariables"].get("MLX_CONV_WINOGRAD") == override, "Winograd mode mismatch")

    fixture_paths = {"./assets.json", "./conditions.safetensors"}
    local = verify_manifest(run / "fixture.sha256", run / "fixture", fixture_paths)
    download = run / "fixture-readback"
    if override is None and not (download / "conditions.safetensors").exists():
        require((run / "fixture-readback.log").read_text().splitlines() ==
                ["./assets.json: OK", "./conditions.safetensors: OK"], "Missing old readback receipt")
        require(sha256(download / "assets.json") == local["./assets.json"], "Readback assets mismatch")
        readback = "saved_sha256_check_receipt"
    else:
        verify_manifest(run / "fixture.sha256", download, fixture_paths)
        readback = "rehashed_download"
    require(local["./conditions.safetensors"] == conditions_digest, "Not the Python Quality conditions")
    result = run / "result"
    output = "output/trajectory.safetensors"
    hashes = verify_manifest(run / "result.sha256", result, {"receipt.json", "telemetry.jsonl", output})
    require(json.loads((result / "receipt.json").read_text()) == {"status": "success", "reason": "completed"},
            "Missing terminal success")
    logs = [json.loads(line) for line in (result / "telemetry.jsonl").read_text().splitlines()]
    branches = [row["label"] for row in logs if re.fullmatch(r"step_\d+_branch_\d+_end", row["label"])]
    expected = [f"step_{i}_branch_{j}_end" for i in range(STEPS) for j in range(len(BRANCHES))]
    require(branches == expected, "Missing, repeated or out-of-order branch end")
    require(logs[0]["label"] == "paint_preflight", "Missing preflight")
    require(logs[-1]["label"] == "released" and logs[-1]["mlxCacheBytes"] == 0, "Missing final cache release")
    return (result / output, local["./assets.json"], {
        "run_uuid": run_id,
        "process_id": launch["result"]["process"]["processIdentifier"],
        "hashes": hashes,
        "fixture_readback": readback,
        "branches_completed": len(branches),
        "released_cache_bytes": logs[-1]["mlxCacheBytes"],
        "elapsed_s": logs[-1]["elapsedSeconds"],
        "xnu_peak_mib": max(row["physFootprintMiB"] for row in logs),
        "mlx_peak_mib": max(row["mlxPeakBytes"] for row in logs) / 2**20,
        "memory_warning": any(row["didReceiveMemoryWarning"] for row in logs),
        "thermal_states": sorted({row["thermalState"] for row in logs}),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("aloe", "robot"))
    for name in ("capture", "mac_override", "iphone_default", "iphone_override"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    digest = sha256(args.capture / "conditions.safetensors")
    oracle = args.capture / "python-output.safetensors"
    default, default_assets, default_telemetry = verify_device(args.iphone_default, args.sample, digest, None)
    override, override_assets, override_telemetry = verify_device(args.iphone_override, args.sample, digest, "0")
    require(default_assets == override_assets, "The default and override device assets differ")
    require(default_telemetry["run_uuid"] != override_telemetry["run_uuid"], "Expected distinct device runs")
    verify_manifest(args.mac_override / "output.sha256", args.mac_override, {"output.safetensors"})
    require((args.mac_override / "exit.txt").read_text().strip() == "0", "Mac replay did not complete")
    mac = args.mac_override / "output.safetensors"
    report = {
        "classification": "Verified",
        "scope": "frozen conditions and 15-step denoise only; no native conditioning, decoding, PBR or export",
        "sample": args.sample,
        "conditions_sha256": digest,
        "device_assets_manifest_sha256": override_assets,
        "iphone_default_telemetry": default_telemetry,
        "iphone_override_telemetry": override_telemetry,
        "python_vs_mac_override": compare(oracle, mac, scheduler=False),
        "mac_override_vs_iphone_override": compare(mac, override, scheduler=False),
        "python_vs_iphone_override": compare(oracle, override, scheduler=False),
        "python_vs_iphone_default": compare(oracle, default, scheduler=False),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
