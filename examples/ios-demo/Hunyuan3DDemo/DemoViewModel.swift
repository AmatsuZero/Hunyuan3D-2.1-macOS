import CoreGraphics
import Foundation
import Hunyuan3DKit
import Metal
import MLX
import SwiftUI
import UIKit
import os

enum GenerationMode: String, CaseIterable, Identifiable {
    case shapeOnly = "Shape 白模"
    case shapeAndPaint = "Shape + Paint"

    var id: String { rawValue }

    var subtitle: String {
        switch self {
        case .shapeOnly:
            return "compact MoE + q8 · 8 GB/12 GB 真机均已验收"
        case .shapeAndPaint:
            return "白模 → UV → 六视角 PBR 贴图（需额外 Paint 权重）"
        }
    }
}

struct ModelFileStatus: Identifiable {
    let id: String
    let name: String
    let expectedNote: String
    let exists: Bool
    let sizeBytes: Int64
}

@MainActor
final class DemoViewModel: ObservableObject {
    // MARK: - Inputs & Settings
    @Published var inputImage: UIImage? = UIImage(named: "DemoSample")
    @Published var mode: GenerationMode = .shapeOnly
    @Published var autoSegment: Bool = true
    @Published var steps: Int = 15
    @Published var resolution: Int = 32
    @Published var seed: UInt64 = 42
    @Published var enableSimplify: Bool = false
    @Published var targetFaceCount: Int = 4000
    @Published var paintPolicy: PaintEngine.ExecutionPolicy = .quality

    // MARK: - Runtime State
    @Published var isGenerating: Bool = false
    @Published var progressStage: String = "待命"
    @Published var progressFraction: Double = 0.0
    @Published var progressDetail: String = ""
    @Published var lastError: String?
    @Published var statusMessage: String?

    // MARK: - Outputs
    @Published var lastSurface: ShapeSurface?
    @Published var lastStats: ShapeMeshStats?
    @Published var lastWhiteModelURL: URL?
    @Published var lastTexturedModelURL: URL?
    @Published var lastElapsedSeconds: Double?
    @Published var wireframeEnabled: Bool = false

    // MARK: - Environment & Bundles
    @Published var shapeBundle: ShapeBundle?
    @Published var shapeBundleSummary: String = "未检测到模型"
    @Published var paintBundle: PaintBundle?
    @Published var paintBundleSummary: String = "未检测到模型"
    @Published var shapeFiles: [ModelFileStatus] = []
    @Published var paintFiles: [ModelFileStatus] = []
    @Published var availableMemoryBytes: UInt64 = 0
    @Published var availableDiskBytes: Int64 = 0
    @Published var activeModelRoot: URL

    var isSimulator: Bool {
        #if targetEnvironment(simulator)
        return true
        #else
        return false
        #endif
    }

    var hasIncreasedMemoryLimit: Bool {
        #if MEMORY_LIMIT_REQUESTED
        return true
        #else
        return false
        #endif
    }

    var currentRegionCode: String {
        Locale.current.region?.identifier ?? "UNKNOWN"
    }

    var isRestrictedRegion: Bool {
        ["EU", "GB", "KR", "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE",
         "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI",
         "ES", "SE"].contains(currentRegionCode.uppercased())
    }

    var outputDirectory: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        return docs.appendingPathComponent("Outputs", isDirectory: true)
    }

    private final class CancelToken: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false

        func reset() {
            lock.lock()
            cancelled = false
            lock.unlock()
        }

        func cancel() {
            lock.lock()
            cancelled = true
            lock.unlock()
        }

        func isCancelled() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }
    }

    private let cancelToken = CancelToken()

    init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        self.activeModelRoot = appSupport.appendingPathComponent("Models/hunyuan3d", isDirectory: true)
        refreshEnvironment()
    }

    func useBuiltInSample() {
        inputImage = UIImage(named: "DemoSample")
        lastError = nil
        statusMessage = "已载入内置示例图（demo.png）"
    }

    func requestCancel() {
        cancelToken.cancel()
        statusMessage = "已请求取消，将在下一个安全检查点停止并释放 MLX 缓存。"
    }

    func refreshEnvironment() {
        availableMemoryBytes = Self.queryAvailableMemory()
        availableDiskBytes = Self.queryAvailableDisk()

        let fm = FileManager.default
        let appSupportRoot = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("Models/hunyuan3d", isDirectory: true)
        let documentsRoot = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
            .appendingPathComponent("Models/hunyuan3d", isDirectory: true)

        if fm.fileExists(atPath: documentsRoot.appendingPathComponent("shape/manifest.json").path) {
            activeModelRoot = documentsRoot
        } else {
            activeModelRoot = appSupportRoot
        }

        let shapeDir = activeModelRoot.appendingPathComponent("shape", isDirectory: true)
        let paintDir = activeModelRoot.appendingPathComponent("paint", isDirectory: true)

        shapeFiles = [
            status(dir: shapeDir, name: "manifest.json", note: "Bundle v2 清单"),
            status(dir: shapeDir, name: "shape-conditioner-dinov2l-float16.safetensors", note: "~583 MB"),
            status(dir: shapeDir, name: "shape-dit-q8-blocks-only.safetensors", note: "~3.05 GiB"),
            status(dir: shapeDir, name: "shape-vae-decoder-float16.safetensors", note: "~409 MB"),
        ]

        paintFiles = [
            status(dir: paintDir, name: "vae.safetensors", note: "VAE 权重"),
            status(dir: paintDir, name: "vae_config.json", note: "VAE 配置"),
            status(dir: paintDir, name: "dino.safetensors", note: "DINO 条件"),
            status(dir: paintDir, name: "dino_config.json", note: "DINO 配置"),
            status(dir: paintDir, name: "conditions.safetensors", note: "视角条件"),
            status(dir: paintDir, name: "reference_unet.safetensors", note: "Reference UNet"),
            status(dir: paintDir, name: "inner_unet.safetensors", note: "Inner UNet"),
            status(dir: paintDir, name: "scheduler.json", note: "调度器配置"),
        ]

        do {
            let validated = try ShapeBundle.validate(at: shapeDir, dit: .q8)
            shapeBundle = validated
            shapeBundleSummary = "已通过 ShapeBundle.validate"
        } catch {
            shapeBundle = nil
            shapeBundleSummary = shapeFiles.contains(where: { $0.exists })
                ? "校验未通过：\(error.localizedDescription)"
                : "待导入（约 4.3 GB）"
        }

        do {
            let validated = try PaintBundle.validate(at: paintDir)
            paintBundle = validated
            paintBundleSummary = "已通过 PaintBundle.validate"
        } catch {
            paintBundle = nil
            paintBundleSummary = paintFiles.contains(where: { $0.exists })
                ? "校验未通过：\(error.localizedDescription)"
                : "待导入（可选，约 9.65 GB）"
        }
    }

    func startGeneration() {
        guard !isGenerating else { return }
        lastError = nil
        statusMessage = nil

        if isSimulator {
            lastError = "当前运行在 iOS 模拟器。Vision 前景抠图与 MLX Metal GPU 推理需在 iOS 17+ 真机上运行；模拟器支持界面浏览、模型目录校验与 3D 示例预览。"
            return
        }

        guard let uiImage = inputImage, let cgImage = uiImage.cgImage else {
            lastError = ShapeEngineError.invalidInput("请先选择输入图片").description
            return
        }
        guard let shape = shapeBundle else {
            lastError = ShapeEngineError.missingFile("未找到已校验的 ShapeBundle（请在“模型与部署”页检查目录）").description
            return
        }
        if mode == .shapeAndPaint && paintBundle == nil {
            lastError = ShapeEngineError.missingFile("Shape + Paint 模式需要先导入并校验 PaintBundle").description
            return
        }

        isGenerating = true
        progressStage = "准备中"
        progressFraction = 0.02
        progressDetail = ""
        cancelToken.reset()
        let token = cancelToken

        let selectedMode = mode
        let doSegment = autoSegment
        let config = ShapeConfig(
            steps: steps,
            resolution: resolution,
            seed: seed,
            expertRows: .compact,
            precision: .q8
        )
        let simplifyTarget = enableSimplify ? targetFaceCount : nil
        let selectedPaintPolicy = paintPolicy
        let paint = paintBundle
        let outDir = outputDirectory
        let startTime = CFAbsoluteTimeGetCurrent()

        Task.detached(priority: .userInitiated) {
            do {
                try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
                let whiteURL = outDir.appendingPathComponent("shape_white.glb")
                let texturedURL = outDir.appendingPathComponent("textured_pbr.glb")

                if selectedMode == .shapeOnly {
                    let result = try ShapeOnly.generate(
                        bundle: shape,
                        image: cgImage,
                        config: config,
                        autoSegment: doSegment,
                        availableMemoryBytes: { Self.queryAvailableMemory() },
                        isCancelled: { token.isCancelled() },
                        progress: { [weak self] event in
                            Task { @MainActor in
                                self?.apply(event)
                            }
                        }
                    )
                    try result.surface.writeGLB(to: whiteURL)
                    let elapsed = CFAbsoluteTimeGetCurrent() - startTime
                    await MainActor.run {
                        self.lastSurface = result.surface
                        self.lastStats = result.stats
                        self.lastWhiteModelURL = whiteURL
                        self.lastTexturedModelURL = nil
                        self.lastElapsedSeconds = elapsed
                        self.progressStage = "已完成"
                        self.progressFraction = 1.0
                        self.progressDetail = String(format: "耗时 %.1f s · 顶点 %d · 面 %d", elapsed, result.stats.vertexCount, result.stats.faceCount)
                        self.statusMessage = "白模已导出至 Documents/Outputs/shape_white.glb"
                        self.isGenerating = false
                        self.refreshEnvironment()
                    }
                } else {
                    guard let paint else {
                        throw ShapeEngineError.missingFile("PaintBundle 缺失")
                    }
                    guard let device = MTLCreateSystemDefaultDevice() else {
                        throw ShapeEngineError.runtimeFailure("Metal 设备不可用")
                    }
                    let preparedImage = doSegment ? try ForegroundSegmenter.segment(image: cgImage) : cgImage
                    let foregroundURL = outDir.appendingPathComponent("foreground.png")
                    try Self.writePNG(preparedImage, to: foregroundURL)
                    let referenceRGB = try ForegroundSegmenter.compositeOnWhite(preparedImage, size: 512)
                    let initialLatents = MLXRandom.normal([12, 4, 64, 64]).asType(.float16)
                    let req = OfflinePipeline.Request(
                        foregroundURL: foregroundURL,
                        referenceRGB: referenceRGB,
                        shapeAssets: .init(conditioner: shape.conditioner, dit: shape.dit, vae: shape.vae),
                        paintAssets: paint.makeAssets(),
                        initialLatents: initialLatents,
                        shapeSteps: config.steps,
                        shapeResolution: config.resolution,
                        shapeSeed: config.seed,
                        paintPolicy: selectedPaintPolicy,
                        targetFaceCount: simplifyTarget,
                        whiteModelGLBURL: whiteURL,
                        texturedGLBURL: texturedURL
                    )
                    let outcome = try OfflinePipeline.run(
                        device: device,
                        request: req,
                        canStartPaint: {
                            if token.isCancelled() { throw ShapeEngineError.cancelled }
                            return Self.queryAvailableMemory() >= 512 * 1024 * 1024
                        },
                        progress: { [weak self] raw in
                            Task { @MainActor in
                                self?.progressStage = raw
                                self?.progressDetail = String(format: "可用内存 %.0f MiB", Double(Self.queryAvailableMemory()) / 1_048_576.0)
                            }
                        }
                    )
                    let elapsed = CFAbsoluteTimeGetCurrent() - startTime
                    await MainActor.run {
                        self.lastElapsedSeconds = elapsed
                        self.progressFraction = 1.0
                        switch outcome {
                        case let .completed(whiteURL, texURL, chartCount, w, h):
                            self.lastWhiteModelURL = whiteURL
                            self.lastTexturedModelURL = texURL
                            self.progressStage = "已完成（带贴图）"
                            self.progressDetail = String(format: "耗时 %.1f s · %d charts · %d×%d", elapsed, chartCount, w, h)
                            self.statusMessage = "已导出带材质 PBR GLB 至 Documents/Outputs/textured_pbr.glb"
                        case let .stoppedBeforePaint(whiteURL, reason):
                            self.lastWhiteModelURL = whiteURL
                            self.lastTexturedModelURL = nil
                            self.progressStage = "已保存白模（跳过 Paint）"
                            self.progressDetail = reason
                            self.statusMessage = "白模已保存；因预算限制停止在 Paint 之前。"
                        }
                        self.isGenerating = false
                        self.refreshEnvironment()
                    }
                }
            } catch {
                await MainActor.run {
                    self.lastError = String(describing: error)
                    self.progressStage = "已中止"
                    self.isGenerating = false
                    self.refreshEnvironment()
                }
            }
        }
    }

    private func apply(_ event: ShapeProgressEvent) {
        switch event.stage {
        case .segmenting:
            progressStage = "Vision 前景抠图"
            progressFraction = event.step == 0 ? 0.05 : 0.10
        case .conditioning:
            progressStage = "DINO 条件编码"
            progressFraction = event.step == 0 ? 0.12 : 0.20
        case .denoising:
            let ratio = event.totalSteps > 0 ? Double(event.step) / Double(event.totalSteps) : 0
            progressStage = "DiT 去噪 (\(event.step)/\(event.totalSteps))"
            progressFraction = 0.20 + ratio * 0.55
        case .decoding:
            let ratio = event.totalSteps > 0 ? Double(event.step) / Double(event.totalSteps) : 0
            progressStage = "VAE 体素解码"
            progressFraction = 0.75 + ratio * 0.20
        case .extractingSurface:
            progressStage = "提取等值面网格"
            progressFraction = 0.96
        case .completed:
            progressStage = "已完成"
            progressFraction = 1.0
        }
        let footprintMiB = Double(event.estimatedFootprintBytes) / 1_048_576.0
        progressDetail = String(format: "MLX 活跃占用 %.0f MiB · 事件 %@", footprintMiB, event.rawEvent)
    }

    private func status(dir: URL, name: String, note: String) -> ModelFileStatus {
        let url = dir.appendingPathComponent(name)
        var size: Int64 = 0
        var exists = false
        if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path) {
            exists = true
            size = (attrs[.size] as? Int64) ?? 0
        }
        return ModelFileStatus(id: name, name: name, expectedNote: note, exists: exists, sizeBytes: size)
    }

    nonisolated private static func queryAvailableMemory() -> UInt64 {
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return ProcessInfo.processInfo.physicalMemory
        #endif
    }

    nonisolated private static func queryAvailableDisk() -> Int64 {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let vals = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return vals?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    nonisolated private static func writePNG(_ image: CGImage, to url: URL) throws {
        guard let data = UIImage(cgImage: image).pngData() else {
            throw ShapeEngineError.runtimeFailure("PNG 编码失败")
        }
        try data.write(to: url, options: .atomic)
    }
}
