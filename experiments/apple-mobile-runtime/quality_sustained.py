"""Measure serial macOS Quality requests. Run each mode separately under an external GPU guard."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "tools/quality_demo/run_mlx_end_to_end.py"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CLI.parent))
import mlx_runtime_paths as paths  # noqa: E402
from mlx_entrypoint import require_torch_free  # noqa: E402

OUTPUTS = ("foreground.png", "shape_mlx_torchfree.glb", "textured_mlx_torchfree.glb",
           "textured_4view_preview.png", *(f"paint_views/generated_{i}.png" for i in range(12)))
PERIOD = 0.05
VM_SIZE, VM_COUNT, FOOTPRINT_OFFSET = 372, 93, 144


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_files(output):
    parser = argparse.ArgumentParser(add_help=False)
    paths.add_model_path_arguments(parser)
    args = paths.resolve_model_paths(parser.parse_args([]))
    assets = Path(os.environ.get(paths.ARTIFACTS_ROOT_ENV, paths.DEFAULT_ARTIFACTS_ROOT))
    bundles = Path(os.environ.get(paths.BUNDLES_ROOT_ENV, assets / "mlx-bundles"))
    roots = [paths.DEFAULT_ARTIFACTS_ROOT, assets, bundles, args.shape_bundles_dir,
             args.paint_bundles_dir, args.paint_model_dir, args.dino_dir]
    files = [
        *(args.shape_bundles_dir / name for name in paths._SHAPE_BUNDLES),
        *(args.paint_bundles_dir / name for name in paths._PAINT_BUNDLES),
        args.paint_vae_bundle, args.paint_condition_bundle, args.dino_dir / "config.json",
        args.dino_dir / "model.safetensors", args.paint_model_dir / "vae/config.json",
        args.paint_model_dir / "scheduler/scheduler_config.json", args.paint_model_dir / "unet/config.json",
    ]
    # Check aliases too, including differently cased paths on default macOS volumes.
    roots.extend(file.resolve().parent for file in files)
    for root in set(roots):
        root = root.expanduser().resolve()
        if output.is_relative_to(root) or (root.exists() and any(root.samefile(p) for p in output.parents)):
            raise ValueError("Choose an output directory outside the model trees")
    return files


def fingerprint(images, files):
    stats = {}
    for path in files:
        info = path.stat()
        stats[str(path)] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    return {"inputs": {name: sha256(path) for name, path in images.items()},
            "cli_sha256": sha256(CLI), "asset_stats": stats}


def host():
    vm = subprocess.check_output(["vm_stat"], text=True)
    usage = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return {"time_ns": time.time_ns(), "page_bytes": int(re.search(r"page size of (\d+) bytes", vm)[1]),
            "swap_used_mib": float(re.search(r"used\s*=\s*([0-9.]+)M", usage)[1]),
            "swapins": int(re.search(r"Swapins:\s+(\d+)", vm)[1]),
            "swapouts": int(re.search(r"Swapouts:\s+(\d+)", vm)[1])}


def measure(log, cli):
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
    lib.task_info.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    stop = threading.Event()
    start = time.perf_counter()
    lock = threading.Lock()

    def sample(stage, **extra):
        with lock:
            if stage == "periodic" and stop.is_set():
                return
            buffer = ctypes.create_string_buffer(VM_SIZE)
            count = ctypes.c_uint32(VM_COUNT)
            status = lib.task_info(task, 22, buffer, ctypes.byref(count))  # TASK_VM_INFO
            footprint = struct.unpack_from("<Q", buffer, FOOTPRINT_OFFSET)[0]
            if status or count.value != VM_COUNT or not footprint:
                raise RuntimeError(f"TASK_VM_INFO failed: status={status}, count={count.value}")
            entry = {"stage": stage, "elapsed_s": time.perf_counter() - start,
                     "returned_count": count.value, "phys_footprint_bytes": footprint, **extra}
            stream.write(json.dumps(entry) + "\n")
            return entry

    def collect():
        while not stop.wait(PERIOD):
            sample("periodic")

    with (log / "telemetry.jsonl").open("x", buffering=1) as stream, ThreadPoolExecutor(1) as pool:
        stream.write(json.dumps({"pid": os.getpid(), "sample_period_s": PERIOD, "task_vm_info_size": VM_SIZE,
                                 "task_vm_info_count": VM_COUNT, "phys_footprint_offset": FOOTPRINT_OFFSET}) + "\n")
        begin = sample("begin")
        sampler = pool.submit(collect)
        try:
            cli.main()
        finally:
            stop.set()
            end = sample("returned", active=cli.mx.get_active_memory(), cache=cli.mx.get_cache_memory())
            gc.collect()
            cli.mx.clear_cache()
            cleared = sample("cleared", active=cli.mx.get_active_memory(), cache=cli.mx.get_cache_memory())
            sampler.result()
    return begin, end, cleared


def request(log, case, image):
    import run_mlx_end_to_end as cli

    if Path(cli.__file__).resolve() != CLI:
        raise RuntimeError("Wrong CLI checkout")
    output = log / "output"
    argv = [str(CLI), "--image", str(image), "--output-dir", str(output), "--execution-policy", "quality"]
    write(log / "command.json", {"argv": argv, "pid": os.getpid()})
    before = host()
    write(log / "before.json", before)
    previous = sys.argv
    try:
        sys.argv = argv
        begin, end, cleared = measure(log, cli)
    finally:
        sys.argv = previous
        after = host()
        write(log / "after.json", after)
    samples = (log / "telemetry.jsonl").read_text().splitlines()[1:]
    peak = max(row["phys_footprint_bytes"] for row in map(json.loads, samples)
               if row["elapsed_s"] <= end["elapsed_s"])
    report = json.loads((output / "report.json").read_text())
    hashes = {name: sha256(output / name) for name in OUTPUTS}
    if (report["config"]["execution_policy"] != "quality" or report["input_image_sha256"] != sha256(image)
            or hashes["shape_mlx_torchfree.glb"] != report["shape"]["glb_sha256"]
            or hashes["textured_mlx_torchfree.glb"] != report["bake_and_export"]["textured_glb_sha256"]):
        raise ValueError("Unexpected Quality report or GLB digest")
    write(log / "result.json", {
        "case": case, "pid": os.getpid(), "hashes": hashes, "peak_bytes": peak,
        "begin_bytes": begin["phys_footprint_bytes"], "returned_bytes": end["phys_footprint_bytes"],
        "cleared_bytes": cleared["phys_footprint_bytes"],
        "released_from_peak_bytes": peak - cleared["phys_footprint_bytes"],
        "cleared_mlx_active_bytes": cleared["active"], "cleared_mlx_cache_bytes": cleared["cache"],
        "swap_used_delta_mib": after["swap_used_mib"] - before["swap_used_mib"],
        "system_swapin_bytes": (after["swapins"] - before["swapins"]) * before["page_bytes"],
        "system_swapout_bytes": (after["swapouts"] - before["swapouts"]) * before["page_bytes"],
        "wall_s": report["total_wall_s"], "entrypoint_s": end["elapsed_s"] - begin["elapsed_s"],
        "stages": {name: {"load_s": report[name]["load_timings_s"]["total"],
                          "infer_s": report[name]["timings_s"]["total"],
                          "mlx_peak_mib": report[name]["mlx_peak_mib"]} for name in ("shape", "paint")},
    })


def run(directory, images, files, mode, rounds):
    before = fingerprint(images, files)
    write(directory / "preflight.json", before)
    jobs = [(n, case) for n in range(1, rounds + 1) for case in images]
    write(directory / "schedule.json", {"mode": mode, "jobs": jobs, "model_reuse": False})
    started = time.perf_counter()
    outcomes, results = [], []
    for index, (n, case) in enumerate(jobs):
        if index % len(images) == 0:
            batch = time.perf_counter()
        log = directory / f"{n}-{case}"
        then = time.perf_counter()
        entry = {"round": n, "case": case, "queue_wait_s": then - batch if mode == "queue" else 0}
        try:
            if mode == "same":
                log.mkdir()
                request(log, case, images[case])
            else:
                subprocess.run([sys.executable, "-I", "-B", "-u", __file__, "--worker", case,
                                "--mode", mode, "--coffee", images["coffee"], "--output-dir", log], check=True)
            results.append(json.loads((log / "result.json").read_text()))
            entry["ok"] = True
        except (Exception, SystemExit):
            log.mkdir(exist_ok=True)
            with (log / "failure.txt").open("x") as stream:
                traceback.print_exc(file=stream)
            entry["ok"] = False
        entry["service_s"] = time.perf_counter() - then
        outcomes.append(entry)
        write(log / "outcome.json", entry)
        print(entry, flush=True)
    elapsed = time.perf_counter() - started
    after = fingerprint(images, files)
    write(directory / "after.json", after)
    failures = len(jobs) - len(results)
    pids = sorted({row["pid"] for row in results})
    valid = len(pids) == (1 if mode == "same" else len(jobs))
    hashes = {row["case"]: row["hashes"] for row in results}
    exact = not failures and all(row["hashes"] == hashes[row["case"]] for row in results)
    if rounds == 1 and not failures:
        exact = None  # A smoke run has no repeated requests.
    write(directory / "summary.json", {
        "mode": mode, "rounds": rounds, "pids": pids, "process_strategy_verified": valid,
        "stable_inputs": before == after, "output_hashes_repeat": exact, "failures": failures,
        "failure_rate": failures / len(jobs), "elapsed_s": elapsed,
        "successful_per_hour": len(results) * 3600 / elapsed, "outcomes": outcomes, "results": results,
    })
    if failures or not valid or exact is False or before != after:
        raise RuntimeError("Review summary.json and per-request evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coffee", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("same", "fresh", "queue"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--worker", choices=("robot", "coffee", "aloe"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("XNU layout requires Darwin arm64")
    images = {"robot": ROOT / "assets/example_images/Camera_1040g34o31hmm0kqa42405np612cg9dc6aqccf38.png",
              "coffee": args.coffee.expanduser().resolve(), "aloe": ROOT / "assets/test_inputs/aloe_plant.png"}
    output = args.output_dir.expanduser()
    if args.rounds < 1 or not all(image.is_file() for image in images.values()):
        parser.error("Supply valid input files and a positive round count")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        parser.error("Choose a fresh output directory with an existing parent")
    output = output.resolve()
    try:
        files = model_files(output)
    except (argparse.ArgumentTypeError, ValueError) as error:
        parser.error(str(error))
    require_torch_free()
    output.mkdir()
    if args.worker:
        request(output, args.worker, images[args.worker])
    else:
        run(output, images, files, args.mode, args.rounds)


if __name__ == "__main__":
    main()
