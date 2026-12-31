"""CPU fixtures for the Shape Only three-run acceptance check."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from uuid import UUID

from shape_alpha_summary import summarize


def sample_run(index):
    run_id = str(UUID(int=0xCAFE - index))
    geometry = b"Shape GLB fixture"
    receipt = {
        "runID": run_id,
        "pid": 23,
        "status": "success",
        "settings": {"steps": 15, "resolution": 32, "seed": 42},
        "deviceModel": "iPhone17,2",
        "systemVersion": "27.3.1",
        "inputSHA256": "a" * 64,
        "bundleManifestSHA256": "b" * 64,
        "binarySHA256": "c" * 64,
        "glbSHA256": hashlib.sha256(geometry).hexdigest(),
    }
    labels = ["validation", "conditioning", "conditioning_start", "denoising", "conditioning_done"]
    labels += [f"dit_{step}_{branch}_{block}" for step in range(15) for branch in range(2) for block in range(21)]
    labels += ["denoise_done", "decoding", "vae_start", "volume_start"]
    labels += [f"volume_{end}_35937" for end in (*range(1024, 35937, 1024), 35937)]
    labels += ["surface", "export", "publish", "shape_generation_complete", "released"]
    rows = []
    for sample, label in enumerate(labels):
        if label == "validation":
            elapsed = 0
        elif label == "shape_generation_complete":
            elapsed = 901
        elif label == "released":
            elapsed = 902
        else:
            elapsed = sample
        rows.append({
            "runID": run_id,
            "pid": 23,
            "label": label,
            "timestamp": 50_000 + index * 1000 + elapsed,
            "elapsedSeconds": elapsed,
            "physFootprintMiB": 2000 if label in {"validation", "released"} else 1536,
            "thermalState": ("nominal", "fair", "serious")[index],
            "mlxPeakBytes": 8192,
            "osProcAvailableMiB": 384,
            "increasedLimitRequested": False,
        })
    return receipt, rows, geometry


class SummarizeShapeAlphaTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = [sample_run(index) for index in range(3)]

    def write_runs(self):
        for receipt, rows, geometry in reversed(self.runs):
            path = self.root / receipt["runID"].upper()
            path.mkdir()
            (path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            (path / "telemetry.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            (path / "shape.glb").write_bytes(geometry)

    def sample(self, label, run=1):
        return next(row for row in self.runs[run][1] if row["label"] == label)

    def remove_sample(self, label, run=1):
        self.runs[run][1].remove(self.sample(label, run))

    def check_rejected(self, reason):
        self.write_runs()
        with self.assertRaisesRegex(ValueError, reason):
            summarize(self.root)

    def test_accepts_exact_latency_and_peak_limits(self):
        self.write_runs()
        result = summarize(self.root)
        self.assertTrue(result["passed"])
        self.assertEqual(result["pid"], 23)
        self.assertEqual([run["start_thermal_state"] for run in result["runs"]], ["nominal", "fair", "serious"])
        for run in result["runs"]:
            self.assertEqual(run["core_seconds"], 900)
            self.assertEqual(run["peak_sampled_physical_mib"], 1536)
            self.assertEqual(run["released_physical_mib"], 2000)
            self.assertEqual(run["dit_block_samples"], 630)
            self.assertEqual(len(run["dit_step_end_s"]), 15)
            self.assertEqual(run["final_query_count"], 35937)

    def test_cli_runs_without_site_packages(self):
        self.write_runs()
        script = Path(__file__).with_name("shape_port.py")
        completed = subprocess.run(
            [sys.executable, "-S", str(script), "summarize-alpha", str(self.root)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(json.loads(completed.stdout)["passed"])
        (self.root / self.runs[1][0]["runID"].upper() / "shape.glb").write_bytes(b"changed")
        failed = subprocess.run(
            [sys.executable, "-S", str(script), "summarize-alpha", str(self.root)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertFalse(json.loads(failed.stdout)["passed"])
        self.assertIn("GLB checksum mismatch", failed.stdout)

    def test_rejects_changed_process_between_runs(self):
        receipt, rows, _ = self.runs[1]
        receipt["pid"] = 24
        for row in rows:
            row["pid"] = 24
        self.check_rejected("same PID")

    def test_rejects_identity_change_inside_run(self):
        self.sample("dit_0_0_1")["pid"] = 24
        self.check_rejected("telemetry identity")

    def test_rejects_reused_run_id(self):
        run_id = self.runs[1][0]["runID"]
        self.write_runs()
        renamed = self.root / str(UUID(int=100))
        (self.root / run_id.upper()).rename(renamed)
        with self.assertRaisesRegex(ValueError, "run ID"):
            summarize(self.root)

    def test_rejects_changed_input_or_model_provenance(self):
        self.runs[1][0]["bundleManifestSHA256"] = "d" * 64
        self.check_rejected("same.*bundleManifestSHA256")

    def test_rejects_truncated_telemetry(self):
        self.runs[1][1][-3:] = []
        self.check_rejected("incomplete event sequence")

    def test_rejects_missing_release_sample(self):
        self.remove_sample("released")
        self.check_rejected("incomplete event sequence")

    def test_rejects_legacy_marker_after_release(self):
        rows = self.runs[1][1]
        rows.append({**rows[-1], "label": "conditioning_done"})
        self.check_rejected("unexpected trailing event")

    def test_rejects_truncated_jsonl_line(self):
        self.write_runs()
        telemetry = self.root / self.runs[1][0]["runID"].upper() / "telemetry.jsonl"
        with telemetry.open("a", encoding="utf-8") as stream:
            stream.write('{"label":')
        with self.assertRaisesRegex(ValueError, "truncated JSON"):
            summarize(self.root)

    def test_rejects_incomplete_blocks(self):
        self.remove_sample("dit_4_0_20")
        self.check_rejected("incomplete event sequence")

    def test_rejects_reordered_blocks(self):
        left, right = self.sample("dit_8_0_18"), self.sample("dit_8_0_19")
        left["label"], right["label"] = right["label"], left["label"]
        self.check_rejected("incomplete event sequence")

    def test_rejects_incomplete_queries(self):
        self.remove_sample("volume_35937_35937")
        self.check_rejected("incomplete event sequence")

    def test_rejects_latency_over_limit(self):
        self.sample("shape_generation_complete")["elapsedSeconds"] += 0.01
        self.check_rejected("core.*900")

    def test_rejects_peak_over_limit(self):
        self.sample("dit_14_1_20")["physFootprintMiB"] += 0.01
        self.check_rejected("footprint.*1536")

    def test_rejects_critical_thermal_sample_at_release(self):
        self.sample("released")["thermalState"] = "critical"
        self.check_rejected("critical")

    def test_rejects_nonnominal_first_run(self):
        self.sample("validation", run=0)["thermalState"] = "fair"
        self.check_rejected("start.*nominal")

    def test_rejects_resource_stop(self):
        self.sample("dit_10_0_14")["label"] = "shape_generation_resource_stop"
        self.check_rejected("resource stop")

    def test_rejects_bad_terminal_status(self):
        self.runs[1][0]["status"] = "cancelled"
        self.check_rejected("success")

    def test_rejects_headroom_below_reserve(self):
        self.sample("publish")["osProcAvailableMiB"] = 383
        self.check_rejected("headroom.*384")

    def test_rejects_increased_limit_probe(self):
        self.sample("validation")["increasedLimitRequested"] = True
        self.check_rejected("Baseline")

    def test_rejects_overlapping_runs(self):
        for row in self.runs[1][1]:
            row["timestamp"] -= 100
        self.check_rejected("overlap")

    def test_rejects_nonfinite_or_unavailable_counter(self):
        self.sample("dit_0_0_0")["physFootprintMiB"] = -1
        self.check_rejected("physFootprintMiB")


if __name__ == "__main__":
    unittest.main()
