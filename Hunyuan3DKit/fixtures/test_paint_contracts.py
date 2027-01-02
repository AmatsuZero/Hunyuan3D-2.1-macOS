"""Source-level contract checks for bounded Paint Engine integration points.

The package has no XCTest target yet, so these checks keep the public Swift
contracts from regressing while the full MLX/Metal build remains environment
dependent.
"""
import re
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "Sources" / "Hunyuan3DKit"


class PaintContractTest(unittest.TestCase):
    def test_atlas_declares_coverage_resolution_and_populates_it(self):
        baker = (SOURCES / "PaintTextureBaker.swift").read_text(encoding="utf-8")
        export = (SOURCES / "PaintPBRExport.swift").read_text(encoding="utf-8")
        self.assertIn("public let coverageSize: Int", baker)
        self.assertRegex(baker, r"Atlas\(size: atlasSize / 2,.*coverageSize: atlasSize")
        self.assertIn("atlas.coverage.count == atlas.coverageSize * atlas.coverageSize", export)

    def test_trajectory_capture_has_streaming_and_complete_modes(self):
        denoise = (SOURCES / "PaintDenoising.swift").read_text(encoding="utf-8")
        engine = (SOURCES / "PaintEngine.swift").read_text(encoding="utf-8")
        self.assertIn("package struct TrajectoryStep", denoise)
        self.assertIn("trajectoryStep: ((TrajectoryStep) throws -> Void)?", denoise)
        self.assertIn("Choose complete or streaming Paint trajectory capture", denoise)
        self.assertIn("public struct TrajectoryStep", engine)
        self.assertIn("trajectoryStep: ((TrajectoryStep) throws -> Void)?", engine)

    def test_offline_pipeline_persists_white_model_and_gates_paint(self):
        pipeline = (SOURCES / "OfflinePipeline.swift").read_text(encoding="utf-8")
        fixture = (ROOT / "Sources" / "BlockFixture" / "OfflinePipelineFixture.swift").read_text(encoding="utf-8")
        persisted = pipeline.index("surface.writeGLB(to: request.whiteModelGLBURL)")
        cleared = pipeline.index("Memory.clearCache()", persisted)
        unwrapped = pipeline.index("PaintUVUnwrap.unwrap(", cleared)
        gated = pipeline.index("let allowPaint = try canStartPaint()", unwrapped)
        painted = pipeline.index("PaintEngine.generate(", gated)
        exported = pipeline.index("PaintPBRExport.writeGLB(", painted)
        self.assertLess(persisted, cleared)
        self.assertLess(cleared, unwrapped)
        self.assertLess(unwrapped, gated)
        self.assertLess(gated, painted)
        self.assertLess(painted, exported)
        self.assertIn("paintPolicy: PaintEngine.ExecutionPolicy = .quality", pipeline)
        self.assertIn("stoppedBeforePaint", pipeline)
        self.assertIn("OfflinePipeline.run(", fixture)
        app = (ROOT.parent / "experiments" / "apple-mobile-runtime" / "memory-probe" / "MemoryProbeApp.swift").read_text(encoding="utf-8")
        core = (ROOT.parent / "experiments" / "apple-mobile-runtime" / "memory-probe" / "MemoryProbeCore.swift").read_text(encoding="utf-8")
        self.assertIn('"--probe-offline-pipeline"', app)
        self.assertIn('"--probe-offline-pipeline-stop"', app)
        self.assertIn("OfflinePipelineFixture.run(", core)

    def test_uv_unwrap_c_abi_and_swift_wrapper_contracts(self):
        native = ROOT / "Sources" / "NativeGeometry"
        header = (native / "include" / "NativeGeometry.h").read_text(encoding="utf-8")
        wrapper = (SOURCES / "PaintUVUnwrap.swift").read_text(encoding="utf-8")
        self.assertIn("int h3d_uv_unwrap(", header)
        self.assertIn("void h3d_uv_unwrap_free(", header)
        self.assertTrue((native / "third_party" / "xatlas" / "LICENSE").is_file())
        self.assertIn("h3d_uv_unwrap(", wrapper)
        self.assertIn("h3d_uv_unwrap_free(", wrapper)
        self.assertIn("public static func unwrap(surface: ShapeSurface)", wrapper)

    def test_phase2_mesh_simplify_and_paint_bundle_contracts(self):
        native = ROOT / "Sources" / "NativeGeometry"
        header = (native / "include" / "NativeGeometry.h").read_text(encoding="utf-8")
        simplify = (SOURCES / "PaintMeshSimplify.swift").read_text(encoding="utf-8")
        bundle = (SOURCES / "PaintEngineAPI.swift").read_text(encoding="utf-8")
        segmenter = (SOURCES / "ForegroundSegmenter.swift").read_text(encoding="utf-8")
        self.assertIn("int h3d_mesh_simplify(", header)
        self.assertIn("void h3d_mesh_simplify_free(", header)
        self.assertTrue((native / "third_party" / "meshoptimizer" / "LICENSE").is_file())
        self.assertIn("public enum PaintMeshSimplify", simplify)
        self.assertIn("public static func validate(at directory: URL) throws -> PaintBundle", bundle)
        self.assertIn("lstat(", bundle)
        self.assertIn("public static func compositeOnWhite(", segmenter)
        pipeline = (SOURCES / "OfflinePipeline.swift").read_text(encoding="utf-8")
        self.assertIn("shapeBundle: ShapeBundle,", pipeline)
        self.assertIn("paintBundle: PaintBundle,", pipeline)
        self.assertIn("expertRows: shapeConfig.expertRows,", pipeline)

    def test_reference_unet_uses_1e6_transformer_group_norm_while_default_stays_1e5(self):
        unet = (SOURCES / "PaintUNet.swift").read_text(encoding="utf-8")
        reference = (SOURCES / "PaintReferenceUNet.swift").read_text(encoding="utf-8")
        self.assertIn("transformerNormEps: Float = 1e-5", unet)
        self.assertIn('groupNorm(name + ".norm", input, weights: weights, eps: transformerNormEps)', unet)
        self.assertIn("eps: Float = 1e-5", unet)
        self.assertIn("transformerNormEps: 1e-6", reference)

    def test_current_package_does_not_advertise_unimplemented_visionos(self):
        package = (ROOT / "Package.swift").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\.visionOS\(", package))

    def test_model_package_manager_enforces_integrity_space_territory_and_rollback(self):
        source = (SOURCES / "ModelPackageManager.swift").read_text(encoding="utf-8")
        self.assertIn("volumeAvailableCapacityForImportantUsageKey", source)
        self.assertIn("restrictedTerritories", source)
        self.assertIn("func commitStagedFile(", source)
        self.assertIn("func rollback(", source)
        self.assertIn("Darwin.lstat(", source)
        self.assertIn("S_IFREG", source)
        self.assertIn("Darwin.read(", source)
        self.assertNotIn("read(upToCount:", source)
        downloader = (SOURCES / "ResumableModelDownloader.swift").read_text(encoding="utf-8")
        self.assertIn("bytes=\\(existingBytes)-", downloader)
        self.assertIn("case 206:", downloader)
        self.assertIn("ModelPackageManager.commitStagedFile(", downloader)
        app = (ROOT.parent / "experiments/apple-mobile-runtime/memory-probe/MemoryProbeApp.swift").read_text(encoding="utf-8")
        self.assertIn("--probe-model-package", app)
        self.assertIn("--probe-offline-pipeline-cancel", app)

    def test_delivery_preflight_fails_closed_when_git_ls_files_fails(self):
        checker = ROOT.parent / "experiments" / "apple-mobile-runtime" / "preflight" / "check_hunyuan3dkit_delivery.py"
        checker = checker.resolve()
        with tempfile.TemporaryDirectory() as directory:
            fake_git = Path(directory) / "git"
            fake_git.write_text("#!/bin/sh\necho 'fatal: simulated git failure' >&2\nexit 128\n", encoding="utf-8")
            fake_git.chmod(fake_git.stat().st_mode | stat.S_IXUSR)
            environment = os.environ.copy()
            environment["PATH"] = f"{directory}:{environment['PATH']}"
            result = subprocess.run(
                [sys.executable, str(checker), "--package-root", str(ROOT)],
                capture_output=True,
                text=True,
                env=environment,
                check=False,
            )
        report = json.loads(result.stdout)
        self.assertEqual(result.returncode, 2)
        metallib_check = next(
            item for item in report["checks"] if item["name"] == "No tracked metallib binaries"
        )
        self.assertEqual(metallib_check["status"], "Blocked")
        self.assertEqual(metallib_check["command_status"], 128)


if __name__ == "__main__":
    unittest.main()
