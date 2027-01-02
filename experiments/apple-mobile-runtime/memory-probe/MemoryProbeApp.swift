import Foundation
import SwiftUI

@MainActor
@main
struct MemoryProbeApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var probe = MemoryProbeRunner()
    @State private var startedGenerationLaunch = false

    var body: some Scene {
        WindowGroup {
            NavigationStack {
                List {
                    Section {
                        Text(probe.statusMessage)
                        if let snapshot = probe.snapshots.last {
                            LabeledContent("Physical footprint", value: "\(Int(snapshot.physFootprintMiB)) MiB")
                            LabeledContent("Available headroom", value: "\(Int(snapshot.osProcAvailableMiB)) MiB")
                            LabeledContent("Thermal state", value: snapshot.thermalState)
                            LabeledContent("MLX cache", value: "\(snapshot.mlxCacheBytes / 1024 / 1024) MiB")
                        }
                    }
                    Section {
                        action("CPU allocation") { await probe.runSteppedAllocation(mode: "cpu") }
                        action("Metal shared allocation") { await probe.runSteppedAllocation(mode: "metal_shared") }
                        action("Metal private allocation") { await probe.runSteppedAllocation(mode: "metal_private") }
                        action("MLX allocation and cache release") { await probe.runMLXCacheProbe() }
                        action("120-second FP16 GPU test") { await probe.runMLXThermalProbe() }
                    }
                    .disabled(probe.isRunning)
                    Section {
                        action("Generate Shape GLB") { await probe.runShapeGeneration() }
                            .disabled(probe.isRunning || scenePhase != .active)
                        if probe.isRunningPaint {
                            Button("Cancel Paint validation", role: .cancel) { probe.cancelPaintValidation() }
                        }
                        if probe.isGeneratingShape {
                            Button("Cancel Shape generation", role: .cancel) { probe.cancelShapeGeneration() }
                        }
                    }
                    ShareLink(item: probe.logURL, subject: Text("MemoryProbe samples"))
                }
                .navigationTitle("MemoryProbe")
            }
            .onChange(of: scenePhase, initial: true) {
                guard scenePhase == .active else {
                    probe.leaveGenerationForeground()
                    return
                }
                Task { @MainActor in
                    guard !startedGenerationLaunch, UIApplication.shared.applicationState == .active else { return }
                    startedGenerationLaunch = true
                    switch ProcessInfo.processInfo.arguments.last {
                    case "--probe-shape-generate": await probe.runShapeGeneration()
                    case "--probe-offline-pipeline": await probe.runOfflinePipeline(stopBeforePaint: false)
                    case "--probe-offline-pipeline-stop": await probe.runOfflinePipeline(stopBeforePaint: true)
                    case "--probe-offline-pipeline-cancel":
                        await probe.runOfflinePipeline(stopBeforePaint: false, cancelAfterEvent: "uv_unwrap_end")
                    case "--probe-model-package": await probe.runModelPackageProbe()
                    case "--probe-paint-engine", "--probe-paint-engine-series":
                        await probe.runPaintValidation(.engine)
                    case PaintStopTest.cancel.argument:
                        await probe.runPaintValidation(.engine, testStop: .cancel)
                    case PaintStopTest.warning.argument:
                        await probe.runPaintValidation(.engine, testStop: .warning)
                    case "--probe-paint-trajectory": await probe.runPaintValidation(.trajectory)
                    case "--probe-paint-frozen-step": await probe.runPaintValidation(.frozenStep)
                    case "--probe-paint-conv1-frozen": await probe.runPaintValidation(.conv1)
                    case "--probe-paint-spatial-proj-in-frozen": await probe.runPaintValidation(.spatialProjIn)
                    case "--probe-paint-self-attention-output-frozen": await probe.runPaintValidation(.selfAttentionOutput)
                    case "--probe-paint-bake": await probe.runPaintValidation(.bake)
                    default: break
                    }
                }
            }
            .task {
                probe.record("app_ready")
                switch ProcessInfo.processInfo.arguments.last {
                case "--probe-cpu": await probe.runSteppedAllocation(mode: "cpu")
                case "--probe-jetsam": await probe.runJetsamProbe()
                case "--probe-mlx": await probe.runMLXCacheProbe()
                case "--probe-thermal": await probe.runMLXThermalProbe()
                case "--probe-rasterizer": probe.verifyRasterizerLibrary()
                case "--probe-rasterizer-fixture": probe.verifyRasterizerLibrary(runFixture: true)
                case "--probe-block-parity": probe.runBlockFixture()
                case "--probe-shape-packed-block": probe.runPackedShapeFixture(fullPrediction: false)
                case "--probe-shape-packed-prediction": probe.runPackedShapeFixture(fullPrediction: true)
                default: break
                }
            }
        }
    }

    private func action(_ label: String, operation: @escaping @MainActor () async -> Void) -> some View {
        Button(label) { Task { await operation() } }
    }
}
