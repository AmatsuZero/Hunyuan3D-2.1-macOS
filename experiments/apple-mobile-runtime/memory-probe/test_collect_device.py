"""Exercise the CoreDevice collection workflow without a connected phone."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

import collect_device


def make_run(index, *, timestamp, pid=23, status="success"):
    run_id = str(UUID(int=0xCFFE - index)).upper()
    row = {"timestamp": timestamp, "pid": pid, "runID": run_id,
           "label": "shape_generation_complete" if status == "success" else "shape_generation_failed"}
    receipt = {"runID": run_id, "pid": pid, "status": status}
    path = f"Documents/shape-runs/{run_id}"
    files = {f"{path}/receipt.json": json.dumps(receipt).encode(),
             f"{path}/telemetry.jsonl": (json.dumps(row) + "\n").encode()}
    if status == "success":
        files[f"{path}/shape.glb"] = b"GLB fixture"
    return run_id, files


class FakeDevice:
    def __init__(self, files, *, after_launch=None, fail=False):
        self.files = files
        self.after_launch = after_launch
        self.fail = fail
        self.calls = []

    def __call__(self, args, *, capture_output, text=False):
        self.calls.append(args)
        if self.fail:
            return subprocess.CompletedProcess(args, 5, b"partial stdout", b"transport unavailable")
        command = args[3:5]
        result = {}
        if command == ["info", "files"]:
            source = args[args.index("--subdirectory") + 1] + "/"
            result["files"] = [{"name": name} for name in sorted(
                {path.removeprefix(source).split("/")[0] for path in self.files if path.startswith(source)})]
        elif command == ["copy", "from"]:
            source = args[args.index("--source") + 1]
            destination = Path(args[args.index("--destination") + 1])
            destination.write_bytes(self.files[source])
        elif command == ["process", "launch"]:
            self.files = self.after_launch if self.after_launch is not None else self.files
        else:
            raise AssertionError(command)
        output = Path(args[args.index("--json-output") + 1])
        output.write_text(json.dumps({"result": result}), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "ok" if text else b"ok", "" if text else b"")


class CollectDeviceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.evidence = self.root / "evidence"
        self.details = self.root / "device-details.json"
        self.details.write_text('{"result":{"identifier":"fake-device"}}', encoding="utf-8")
        self.output = io.StringIO()

    def collect(self, device, *options, probe="shape-generate", clock=None):
        argv = ["--device-details", str(self.details), "--evidence", str(self.evidence), "--probe", probe,
                *options]
        with patch.object(collect_device.subprocess, "run", device), contextlib.redirect_stdout(self.output):
            if clock:
                with patch.object(collect_device.time, "monotonic", side_effect=clock), patch.object(
                        collect_device.time, "sleep"):
                    collect_device.main(argv)
            else:
                collect_device.main(argv)
        return json.loads(self.output.getvalue())

    def test_fresh_launch_collects_only_a_new_run(self):
        _, old = make_run(0, timestamp=120)
        run_id, new = make_run(1, timestamp=110)
        device = FakeDevice(old, after_launch={**old, **new})
        report = self.collect(device)
        self.assertEqual(report["runs"][0]["runID"], run_id)
        self.assertTrue(any(call[3:5] == ["process", "launch"] for call in device.calls))
        self.assertEqual((self.evidence / "shape-runs" / run_id / "shape.glb").read_bytes(), b"GLB fixture")
        raw = self.evidence / "devicectl"
        commands = list(raw.glob("*.exit"))
        self.assertEqual(len(commands), len(device.calls))
        self.assertEqual(len(list(raw.glob("*.json"))), len(device.calls))
        self.assertTrue(all(path.read_text().strip() == "0" for path in commands))
        self.assertTrue(all(path.read_bytes() == b"ok" for path in raw.glob("*.stdout")))
        self.assertEqual(len(list(raw.glob("*.stderr"))), len(device.calls))

    def test_fresh_launch_creates_shape_root_if_absent_on_device(self):
        run_id, new = make_run(1, timestamp=110)
        report = self.collect(FakeDevice({}, after_launch=new))
        self.assertEqual(report["runs"][0]["runID"], run_id)

    def test_explicit_failed_run_collects_logs_without_glb(self):
        run_id, files = make_run(0, timestamp=101, status="stopped")
        result = self.collect(FakeDevice(files), "--already-running", "--run-id", run_id.lower())
        self.assertEqual(result["runs"][0]["status"], "stopped")
        path = self.evidence / "shape-runs" / run_id
        self.assertTrue((path / "receipt.json").is_file())
        self.assertTrue((path / "telemetry.jsonl").is_file())
        self.assertFalse((path / "shape.glb").exists())

    def test_count_collects_latest_three_in_timestamp_order(self):
        _, files = make_run(0, timestamp=10, pid=20)
        expected = []
        for index in range(1, 4):
            run_id, next_files = make_run(index, timestamp=index * 100)
            expected.append(run_id)
            files.update(next_files)
        result = self.collect(FakeDevice(files), "--already-running", "--count", "3")
        self.assertEqual([run["runID"] for run in result["runs"]], expected)
        self.assertEqual(len(list((self.evidence / "shape-runs").iterdir())), 3)

    def test_count_does_not_combine_processes(self):
        files = {}
        for index in range(4):
            _, next_files = make_run(index, timestamp=index * 100, pid=23 if index < 3 else 24)
            files.update(next_files)
        with self.assertRaisesRegex(SystemExit, "No complete Shape run selection"):
            self.collect(FakeDevice(files), "--already-running", "--count", "3", "--wait-seconds", "1",
                         clock=[0, 0, 2])
        self.assertFalse((self.evidence / "shape-runs").exists())

    def test_preserves_failed_device_command_output(self):
        with self.assertRaisesRegex(RuntimeError, "transport unavailable"):
            self.collect(FakeDevice({}, fail=True), "--already-running")
        raw = self.evidence / "devicectl"
        self.assertEqual(next(raw.glob("*.exit")).read_text().strip(), "5")
        self.assertEqual(next(raw.glob("*.stdout")).read_bytes(), b"partial stdout")
        self.assertEqual(next(raw.glob("*.stderr")).read_bytes(), b"transport unavailable")

    def test_legacy_cpu_collection_keeps_existing_output(self):
        line = b'{"label":"post_release_cpu","physFootprintMiB":55,"thermalState":"nominal"}\n'
        report = self.collect(
            FakeDevice({"Documents/memory-probe-1.jsonl": line}), "--already-running", probe="cpu")
        self.assertEqual(report["final"], "post_release_cpu")
        self.assertEqual((self.evidence / "cpu.jsonl").read_bytes(), line)


if __name__ == "__main__":
    unittest.main()
