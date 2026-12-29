import Foundation
import SwiftUI

@MainActor
@main
struct MemoryProbeApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var probe = MemoryProbeRunner()
    @State private var startedShapeLaunch = false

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
                    probe.leaveShapeForeground()
                    return
                }
                if ProcessInfo.processInfo.arguments.last == "--probe-shape-generate", !startedShapeLaunch {
                    startedShapeLaunch = true
                    Task { await probe.runShapeGeneration() }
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
