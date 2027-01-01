"""Build projection-delta donors and verify Robot step-4 iPhone substitutions."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from uuid import UUID

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save


PREFIX = "first_spatial_all.branch_2.down_0_0_0."
DELTAS = ("reference_attention_delta", "multiview_attention_delta")
MODES = {"control": (), "reference": DELTAS[:1], "multiview": DELTAS[1:], "both": DELTAS}
SHAPE = (12, 4096, 320)
DONOR = "reference-multiview-deltas.safetensors"
FLAG = "substituteFirstReferenceMultiviewDeltas"
HASH_FIELD = "referenceMultiviewDeltasDonorSHA256"
SHARED = {
    "conditions.safetensors", "frozen-trajectory.safetensors", "first-spatial-proj-in.safetensors",
    "self-attention-qkv.safetensors", "assets.json",
}
CAPTURE = "output/frozen-step.safetensors"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, manifest, required):
    hashes = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split("  ", 1)
        relative = Path(name)
        name = relative.as_posix()
        if relative.is_absolute() or ".." in relative.parts or name in hashes:
            raise ValueError(f"Invalid manifest entry in {manifest}: {name}")
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or digest(directory / relative) != sha:
            raise ValueError(f"Hash mismatch: {directory / relative}")
        hashes[name] = sha
    if not required <= hashes.keys():
        raise ValueError(f"Missing manifest entries in {manifest}: {sorted(required - hashes.keys())}")
    return hashes


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view("u1"), b.view("u1"))


def measure(a, b):
    if a.shape != b.shape or a.dtype != np.float16 or b.dtype != np.float16:
        raise ValueError("Expected matching FP16 output tensor signatures")
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite frozen-step results")
    delta = x - y
    nx, ny = float(x @ x), float(y @ y)
    return {
        "nrmse": (float(delta @ delta) / nx) ** 0.5 if nx else None,
        "cosine": float(x @ y) / (nx * ny) ** 0.5 if nx and ny else None,
        "max_abs": float(np.max(np.abs(delta))),
        "different_bits_elements": int(np.count_nonzero(a.view("u2") != b.view("u2"))),
        "elements": int(x.size),
    }


def source_tensor(run, name):
    result = run.get_tensor(PREFIX + name)
    if result.dtype != np.float16 or result.shape != SHAPE or not np.isfinite(result).all():
        raise ValueError(f"Invalid donor source {name}: expected finite FP16 {SHAPE}")
    return result


def make_donor(args):
    path = args.prior_mac / "frozen-step.safetensors"
    hashes = verify(args.prior_mac, args.prior_mac / "output.sha256", {path.name})
    with safe_open(path, framework="np") as mac:
        if len(mac.keys()) != 62:
            raise ValueError("Expected the 62 tensor trace from the prior Mac run")
        tensors = {name: source_tensor(mac, name) for name in MODES[args.mode]}
        with args.output.open("xb") as stream:
            stream.write(save(tensors))
    print(json.dumps({
        "classification": "Verified",
        "source_sha256": hashes[path.name],
        "donor_sha256": digest(args.output),
        "tensors": {name: {"dtype": str(value.dtype), "shape": list(value.shape)} for name, value in tensors.items()},
    }, indent=2))


def device_run(capture, mode):
    run = capture.parent
    hashes = verify(capture, capture / "result.sha256", {"receipt.json", "telemetry.jsonl", CAPTURE})
    fixture = run / "fixture-readback"
    selected = MODES[mode]
    required = SHARED | {"frozen-step.json"} | ({DONOR} if selected else set())
    sent = verify(run / "fixture", run / "fixture.sha256", required)
    readback = verify(fixture, run / "fixture.sha256", required)
    if sent != readback or (fixture / DONOR).exists() != bool(selected) or (DONOR in readback) != bool(selected):
        raise ValueError(f"Unexpected fixture scope: {run}")
    run_id = run.name.removeprefix("device-")
    UUID(run_id)
    receipt = json.loads((capture / "receipt.json").read_text())
    expected = {
        "runID": run_id, "status": "success", "reason": "completed",
        "frozenStep": 4, "traceFirstSpatialTransformerBranch": 2, "traceFirstResNet": False,
        "traceSpatialProjInAll": True, "substituteFirstSpatialProjIn": True,
        "substituteFirstSelfAttentionQKV": True, "traceFirstReferenceMultiview": True,
        "selfAttentionQKVDonorSHA256": readback["self-attention-qkv.safetensors"],
    }
    if (any(receipt.get(k) != v for k, v in expected.items())
        or receipt.get(FLAG, False) is not bool(selected)
        or receipt.get(HASH_FIELD) != readback.get(DONOR)):
        raise ValueError(f"Unexpected terminal receipt: {capture}")
    config = json.loads((fixture / "frozen-step.json").read_text())
    if config.pop(FLAG, False) is not bool(selected):
        raise ValueError(f"Unexpected substitution flag in {fixture}")
    launch = json.loads((run / "launch.json").read_text())
    environment = launch["result"]["launchOptions"]["environmentVariables"]
    if environment.get("MLX_CONV_WINOGRAD") != "0" or "MLX_METAL_SDP_FORCE_STEEL" in environment:
        raise ValueError(f"Unexpected dispatch configuration: {run}")
    records = [json.loads(line) for line in (capture / "telemetry.jsonl").read_text().splitlines()]
    branches = [r["label"] for r in records if re.fullmatch(r"step_4_branch_[012]_end", r["label"])]
    if (branches != [f"step_4_branch_{i}_end" for i in range(3)]
        or any(r["didReceiveMemoryWarning"] for r in records)
        or records[-1]["label"] != "released" or records[-1]["mlxCacheBytes"] != 0):
        raise ValueError(f"Incomplete branch or cleanup telemetry: {capture}")
    return {
        "run_uuid": run_id,
        "capture_sha256": hashes[CAPTURE],
        "inputs": {name: readback[name] for name in sorted(SHARED)},
        "donor_sha256": readback.get(DONOR),
        "config": config,
        "fixture": fixture,
    }


def verify_tensor_routing(sample, mac, control, selected, fixture):
    expected_keys = set(control.keys()) | {PREFIX + name + "_consumed" for name in selected}
    if set(sample.keys()) != expected_keys:
        raise ValueError(f"Unexpected captured tensor keys: {sorted(set(sample.keys()) ^ expected_keys)}")
    for name in DELTAS:
        key = PREFIX + name
        if not exact(sample.get_tensor(key), control.get_tensor(key)):
            raise ValueError(f"The native delta changed during substitution: {name}")
    if selected:
        with safe_open(fixture / DONOR, framework="np") as donor:
            if set(donor.keys()) != set(selected):
                raise ValueError("Unexpected donor keys")
            for name in selected:
                reference = source_tensor(mac, name)
                value = donor.get_tensor(name)
                consumed = sample.get_tensor(PREFIX + name + "_consumed")
                if not exact(reference, value) or not exact(value, consumed):
                    raise ValueError(f"Incorrect donor source or consumption: {name}")
    for i in range(3):
        for label in ("proj_in_consumed",):
            key = f"first_spatial_all.branch_{i}.down_0_0_0.{label}"
            if not exact(control.get_tensor(key), sample.get_tensor(key)):
                raise ValueError(f"Existing spatial donor changed: {key}")
    for material in ("albedo", "material"):
        for qkv in ("q", "k", "v"):
            key = PREFIX + f"self_{material}_{qkv}_consumed"
            if not exact(control.get_tensor(key), sample.get_tensor(key)):
                raise ValueError(f"Existing Q/K/V donor changed: {key}")


def compare(args):
    prior = device_run(args.prior_iphone, "control")
    runs = {mode: device_run(getattr(args, mode), mode) for mode in MODES}
    if len({entry["run_uuid"] for entry in [prior, *runs.values()]}) != 5:
        raise ValueError("Each device control and substitution needs an independent run UUID")
    for mode, entry in runs.items():
        if entry["inputs"] != prior["inputs"] or entry["config"] != prior["config"]:
            raise ValueError(f"Input or config drift outside the substitution flag: {mode}")
    mac_path = args.prior_mac / "frozen-step.safetensors"
    mac_hash = verify(args.prior_mac, args.prior_mac / "output.sha256", {mac_path.name})[mac_path.name]
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(safe_open(path, framework="np"))

        mac = read(mac_path)
        prior_capture = read(args.prior_iphone / CAPTURE)
        samples = {mode: read(getattr(args, mode) / CAPTURE) for mode in MODES}
        control = samples["control"]
        keys = set(prior_capture.keys())
        if len(keys) != 62 or set(mac.keys()) != keys or set(control.keys()) != keys:
            raise ValueError("Unexpected Mac, previous iPhone, or current control tensor keys")
        changed = [k for k in sorted(keys) if not exact(prior_capture.get_tensor(k), control.get_tensor(k))]
        if changed:
            raise ValueError(f"Current iPhone control differs from prior trace: {changed}")
        for mode, sample in samples.items():
            verify_tensor_routing(sample, mac, control, MODES[mode], runs[mode]["fixture"])
            runs[mode]["consumed_exact"] = list(MODES[mode])
            del runs[mode]["config"], runs[mode]["fixture"]
        pairs = {f"mac_to_{mode}": (mac, sample) for mode, sample in samples.items()}
        pairs.update({f"{a}_to_{b}": (samples[a], samples[b]) for a, b in combinations(MODES, 2)})
        metrics = {
            label: {key: measure(a.get_tensor(key), b.get_tensor(key)) for key in ("guided_4", "noise_4")}
            for label, (a, b) in pairs.items()
        }
    with args.output.open("x") as stream:
        json.dump({
            "classification": "Verified",
            "scope": "Robot frozen step 4, CFG 2, down_0_0_0; numerical comparison, not full Paint acceptance",
            "prior_mac_capture_sha256": mac_hash,
            "prior_iphone_capture_sha256": prior["capture_sha256"],
            "control_exact_tensors": len(keys),
            "runs": runs,
            "metrics": metrics,
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    donor = commands.add_parser("donor", help="Extract one or both deltas from the PR #132 Mac trace")
    donor.add_argument("--mode", choices=tuple(MODES)[1:], required=True)
    donor.add_argument("--prior-mac", type=Path, required=True)
    donor.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="Require four successful and independent iPhone runs")
    for name in ("prior-mac", "prior-iphone", *MODES, "output"):
        comparison.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "donor":
        make_donor(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
