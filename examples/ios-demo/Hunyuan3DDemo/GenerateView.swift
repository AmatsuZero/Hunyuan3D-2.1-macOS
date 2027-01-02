import PhotosUI
import SwiftUI

struct GenerateView: View {
    @ObservedObject var viewModel: DemoViewModel
    @Binding var selectedTab: DemoTab
    @State private var pickerItem: PhotosPickerItem?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if viewModel.isSimulator {
                        simulatorBanner
                    }

                    inputImageCard
                    modeAndConfigCard
                    bundleStatusCard
                    actionCard

                    if let error = viewModel.lastError {
                        callout(title: "运行提示", message: error, color: .orange, icon: "exclamationmark.triangle.fill")
                    } else if let status = viewModel.statusMessage {
                        callout(title: "状态", message: status, color: .indigo, icon: "info.circle.fill")
                    }
                }
                .padding()
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Hunyuan3D")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        selectedTab = .preview
                    } label: {
                        Image(systemName: "rotate.3d")
                    }
                    .accessibilityLabel("打开 3D 预览")
                }
            }
            .onChange(of: pickerItem) { _, item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let image = UIImage(data: data) {
                        viewModel.inputImage = image
                        viewModel.lastError = nil
                        viewModel.statusMessage = "已加载相册图片"
                    }
                }
            }
        }
    }

    private var simulatorBanner: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "desktopcomputer")
                .foregroundStyle(.indigo)
                .font(.title3)
            VStack(alignment: .leading, spacing: 2) {
                Text("模拟器预览模式")
                    .font(.subheadline.weight(.semibold))
                Text("UI、模型目录校验与 3D 预览可直接使用；Vision 抠图与 MLX GPU 推理请在 iOS 17+ 真机运行。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(Color.indigo.opacity(0.08), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private var inputImageCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("输入照片", systemImage: "photo")
                    .font(.headline)
                Spacer()
                Button("示例图") {
                    viewModel.useBuiltInSample()
                }
                .font(.subheadline)
                PhotosPicker(selection: $pickerItem, matching: .images) {
                    Label("选图", systemImage: "photo.badge.plus")
                        .font(.subheadline.weight(.medium))
                }
            }

            ZStack {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(Color(.secondarySystemGroupedBackground))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .strokeBorder(Color(.separator).opacity(0.3), lineWidth: 1)
                    )
                if let image = viewModel.inputImage {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .padding(10)
                        .frame(maxHeight: 185)
                } else {
                    VStack(spacing: 8) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.largeTitle)
                            .foregroundStyle(.secondary)
                        Text("选择一张单主体物体照片")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .frame(height: 160)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 185)

            Toggle(isOn: $viewModel.autoSegment) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Vision 自动前景抠图")
                        .font(.subheadline.weight(.medium))
                    Text("零额外权重 · 已有透明通道时保留原像素")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(16)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var modeAndConfigCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("生成配置", systemImage: "slider.horizontal.3")
                .font(.headline)

            Picker("模式", selection: $viewModel.mode) {
                ForEach(GenerationMode.allCases) { item in
                    Text(item.rawValue).tag(item)
                }
            }
            .pickerStyle(.segmented)

            Text(viewModel.mode.subtitle)
                .font(.caption)
                .foregroundStyle(.secondary)

            Divider()

            Stepper(value: $viewModel.steps, in: 5...50, step: 5) {
                HStack {
                    Text("推理步数")
                    Spacer()
                    Text("\(viewModel.steps)")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }

            Stepper(value: $viewModel.resolution, in: 16...64, step: 8) {
                HStack {
                    Text("体素分辨率")
                    Spacer()
                    Text("\(viewModel.resolution)")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }

            if viewModel.mode == .shapeAndPaint {
                Divider()
                Toggle("meshoptimizer 减面（MIT）", isOn: $viewModel.enableSimplify)
                if viewModel.enableSimplify {
                    Stepper(value: $viewModel.targetFaceCount, in: 1000...20000, step: 1000) {
                        HStack {
                            Text("目标面数")
                            Spacer()
                            Text("\(viewModel.targetFaceCount)")
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .padding(16)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var bundleStatusCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("运行环境", systemImage: "cpu")
                    .font(.headline)
                Spacer()
                Button("模型详情") {
                    selectedTab = .models
                }
                .font(.subheadline)
            }

            statusRow(
                title: "ShapeBundle (q8)",
                value: viewModel.shapeBundleSummary,
                ok: viewModel.shapeBundle != nil
            )
            statusRow(
                title: "PaintBundle (dense)",
                value: viewModel.paintBundleSummary,
                ok: viewModel.paintBundle != nil
            )
            statusRow(
                title: "当前可用内存",
                value: (viewModel.isSimulator && viewModel.availableMemoryBytes == 0)
                    ? "模拟器不报告"
                    : formatMiB(viewModel.availableMemoryBytes),
                ok: viewModel.isSimulator || viewModel.availableMemoryBytes >= 2 * 1024 * 1024 * 1024
            )
        }
        .padding(16)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var actionCard: some View {
        VStack(spacing: 12) {
            if viewModel.isGenerating {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(viewModel.progressStage)
                            .font(.subheadline.weight(.semibold))
                        Spacer()
                        Text("\(Int(viewModel.progressFraction * 100))%")
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    ProgressView(value: viewModel.progressFraction)
                    if !viewModel.progressDetail.isEmpty {
                        Text(viewModel.progressDetail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.bottom, 4)
            }

            HStack(spacing: 12) {
                Button {
                    viewModel.startGeneration()
                } label: {
                    HStack {
                        Image(systemName: viewModel.isGenerating ? "hourglass" : "sparkles")
                        Text(viewModel.isGenerating ? "生成中…" : "开始生成 3D")
                            .fontWeight(.semibold)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isGenerating)

                if viewModel.isGenerating {
                    Button(role: .destructive) {
                        viewModel.requestCancel()
                    } label: {
                        Text("取消")
                            .padding(.vertical, 12)
                            .padding(.horizontal, 8)
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
        .padding(16)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func statusRow(title: String, value: String, ok: Bool) -> some View {
        HStack {
            Image(systemName: ok ? "checkmark.circle.fill" : "clock.badge.questionmark")
                .foregroundStyle(ok ? .green : .secondary)
            Text(title)
                .font(.subheadline)
            Spacer()
            Text(value)
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.trailing)
        }
    }

    private func callout(title: String, message: String, color: Color, icon: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(color)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.caption.weight(.semibold))
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(color.opacity(0.08), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func formatMiB(_ bytes: UInt64) -> String {
        String(format: "%.0f MiB", Double(bytes) / 1_048_576.0)
    }
}
