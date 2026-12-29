"""Offline regression checks for the Paint series receipt and resource gates."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

import summarize_paint_series as series


class PaintSeriesTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.series_id = str(uuid4())
        self.paths = [Path(root.name) / f"paint-engine-{uuid4()}" for _ in range(3)]

    def run_fixture(self, index, status="success", reason="completed"):
        path = self.paths[index - 1]
        path.mkdir()
        receipt = dict(seriesID=self.series_id, pid=47, round=index, count=3,
                       runID=path.name[-36:], status=status, reason=reason)
        (path / "receipt.json").write_text(json.dumps(receipt))
        labels = ["sample", "paint_preflight"]
        if status == "success":
            labels += series.BRANCHES + ["export_end", "output_saved"]
            output = path / "output"
            output.mkdir()
            for name in series.OUTPUTS:
                (output / name).write_bytes(name.encode())
        labels += [f"paint_{status}", "released"]
        rows = [dict(label=label, timestamp=100 * index + n, elapsedSeconds=n, physFootprintMiB=111 + n,
                     mlxCacheBytes=0 if label == "released" else 7, mlxActiveBytes=6, mlxPeakBytes=2**20,
                     osProcAvailableMiB=6000, thermalState="serious", didReceiveMemoryWarning=False)
                for n, label in enumerate(labels)]
        (path / "telemetry.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def report(self, code):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(series.main([str(path) for path in self.paths]), code)
        return json.loads(output.getvalue())

    def test_success(self):
        for index in range(1, 4):
            self.run_fixture(index)
        result = self.report(0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["completed"], 3)
        last = result["runs"][-1]
        self.assertEqual(last["branches"], 45)
        self.assertEqual(last["mlx_peak_mib"], 1)
        self.assertEqual(last["released_active_bytes"], 6)
        self.assertEqual(last["sha256"]["paint.glb"], hashlib.sha256(b"paint.glb").hexdigest())

    def test_stop_retains_previous_round_and_rejects_later_evidence(self):
        self.run_fixture(1)
        self.run_fixture(2, "stopped", "userCancelled")
        result = self.report(1)
        self.assertNotIn("error", result)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["runs"][-1]["reason"], "userCancelled")
        self.assertEqual(result["not_run"], [self.paths[2].name[-36:].upper()])
        self.run_fixture(3)
        self.assertIn("error", self.report(1))

    def test_failed_run_cannot_publish(self):
        path = self.run_fixture(1, "failed", "write failed")
        self.assertEqual(self.report(1)["runs"][0]["status"], "failed")
        (path / "output").mkdir()
        self.assertIn("error", self.report(1))

    def test_low_memory_preflight_and_truncated_receipt(self):
        self.run_fixture(1)
        path = self.run_fixture(2, "stopped", "lowMemory")
        telemetry = path / "telemetry.jsonl"
        telemetry.write_text(telemetry.read_text().replace("6000", "5300"))
        result = self.report(1)
        self.assertNotIn("error", result)
        self.assertEqual(result["runs"][-1]["preflight_available_mib"], 5300)
        (path / "receipt.json").write_text("{")
        broken = self.report(1)
        self.assertIn("error", broken)
        self.assertEqual(broken["completed"], 1)

    def test_wrong_process_series_or_order(self):
        self.run_fixture(1)
        path = self.run_fixture(2) / "receipt.json"
        self.run_fixture(3)
        original = json.loads(path.read_text())
        for change in (dict(pid=32), dict(seriesID=str(uuid4())), dict(round=1), dict(count=2),
                       dict(pid=True), dict(runID=str(uuid4())), dict(reason="lowMemory")):
            with self.subTest(change=change):
                path.write_text(json.dumps(original | change))
                self.assertIn("error", self.report(1))

    def test_stop_reason_requires_supporting_telemetry(self):
        path = self.run_fixture(1, "stopped", "lowMemory")
        receipt = path / "receipt.json"
        telemetry = path / "telemetry.jsonl"
        original = json.loads(receipt.read_text())
        rows = [json.loads(line) for line in telemetry.read_text().splitlines()]
        for reason, change in (("lowMemory", dict(osProcAvailableMiB=5499)),
                               ("criticalThermal", dict(thermalState="critical")),
                               ("memoryWarning", dict(didReceiveMemoryWarning=True))):
            with self.subTest(reason=reason):
                receipt.write_text(json.dumps(original | dict(reason=reason)))
                for supported in (False, True):
                    sample = rows.copy()
                    index = -2 if reason == "memoryWarning" else 1
                    if supported:
                        sample[index] = rows[index] | change
                        if reason == "memoryWarning":
                            sample[-1] = rows[-1] | change
                    telemetry.write_text("".join(json.dumps(row) + "\n" for row in sample))
                    self.assertEqual("error" not in self.report(1), supported)

    def test_unsuccessful_run_must_release_cache(self):
        for index, (status, reason) in enumerate((("stopped", "userCancelled"), ("failed", "write failed")), 1):
            with self.subTest(status=status):
                path = self.run_fixture(index, status, reason) / "telemetry.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows[-1]["mlxCacheBytes"] = 1
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "retained MLX cache"):
                    series.telemetry(path, status, reason)

    def test_memory_warning_must_persist_through_release(self):
        path = self.run_fixture(1, "stopped", "memoryWarning") / "telemetry.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for flags in ((False, False, True, False), (False, False, False, True), (True, False, True, True)):
            with self.subTest(flags=flags):
                for row, flag in zip(rows, flags, strict=True):
                    row["didReceiveMemoryWarning"] = flag
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                self.assertIn("error", self.report(1))

    def test_late_warning_preserves_first_stop_reason(self):
        path = self.run_fixture(1, "stopped", "userCancelled") / "telemetry.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["didReceiveMemoryWarning"] = True
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        run = self.report(1)["runs"][0]
        self.assertEqual(run["reason"], "userCancelled")
        self.assertTrue(run["memory_warning"])

    def test_bad_telemetry(self):
        self.run_fixture(1)
        path = self.run_fixture(2) / "telemetry.jsonl"
        self.run_fixture(3)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for index, change in ((0, dict(timestamp=100)), (1, dict(osProcAvailableMiB=5499)),
                              (2, dict(label="sample")), (3, dict(label="paint_failed")),
                              (4, dict(mlxPeakBytes=float("nan"))), (-1, dict(mlxCacheBytes=9)),
                              (-1, dict(label="sample")), (-2, dict(label="paint_stopped"))):
            with self.subTest(index=index, change=change):
                broken = rows.copy()
                broken[index] = rows[index] | change
                path.write_text("".join(json.dumps(row) + "\n" for row in broken))
                self.assertIn("error", self.report(1))

    def test_missing_empty_and_linked_output(self):
        path = self.run_fixture(1) / "output" / "paint.glb"
        self.run_fixture(2)
        self.run_fixture(3)
        path.write_bytes(b"")
        self.assertIn("error", self.report(1))
        path.unlink()
        self.assertIn("error", self.report(1))
        path.symlink_to("material.rgb8")
        self.assertIn("error", self.report(1))


if __name__ == "__main__":
    unittest.main()
