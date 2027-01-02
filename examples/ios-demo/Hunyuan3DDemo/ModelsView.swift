import SwiftUI

struct ModelsView: View {
    @ObservedObject var viewModel: DemoViewModel

    var body: some View {
        NavigationStack {
            List {
                Section("设备与内存预算") {
                    LabeledContent("运行环境", value: viewModel.isSimulator ? "iOS 模拟器" : "物理真机")
                    LabeledContent(
                        "可用进程内存",
                        value: (viewModel.isSimulator && viewModel.availableMemoryBytes == 0)
                            ? "模拟器不报告"
                            : formatBytes(Int64(viewModel.availableMemoryBytes))
                    )
                    LabeledContent("磁盘剩余空间", value: formatBytes(viewModel.availableDiskBytes))
                    LabeledContent("Increased Memory Limit", value: viewModel.hasIncreasedMemoryLimit ? "已启用" : "未启用（Debug）")
                    LabeledContent("地区合规校验 (\(viewModel.currentRegionCode))") {
                        Text(viewModel.isRestrictedRegion ? "受限地区（EU/UK/KR）" : "允许")
                            .foregroundStyle(viewModel.isRestrictedRegion ? .red : .green)
                            .font(.subheadline.weight(.medium))
                    }
                }

                Section {
                    ForEach(viewModel.shapeFiles) { file in
                        fileRow(file)
                    }
                } header: {
                    Text("Shape Bundle v2（必需 · ~4.3 GB）")
                } footer: {
                    Text("目录：\(viewModel.activeModelRoot.appendingPathComponent("shape").path)")
                        .textSelection(.enabled)
                }

                Section {
                    ForEach(viewModel.paintFiles) { file in
                        fileRow(file)
                    }
                } header: {
                    Text("Paint Quality Bundle（可选 · ~9.65 GB）")
                } footer: {
                    Text("可通过 Finder / 文件 App 放入 Documents/Models/hunyuan3d/ 或 Application Support/Models/hunyuan3d/。")
                }

                Section("已验收真机参考边界") {
                    benchmarkRow(device: "iPhone 16 Pro Max (8 GB)", metric: "Shape 607–747s · E2E 32m · 最小余量 3.7 GiB")
                    benchmarkRow(device: "UGH iPhone Duo (12 GB)", metric: "E2E 8m48s · 最小余量 3.6 GiB")
                    benchmarkRow(device: "iPad Air 11\" M4 (12 GB)", metric: "E2E 17m39s · 最小余量 9.6 GiB")
                }

                Section("许可声明") {
                    Text("本 Demo 依赖 Tencent Hunyuan 3D 2.1 Community License（EU/UK/KR 受限，MAU > 1M 需商业授权）与 CreativeML Open RAIL++-M。移动端几何组件采用 MIT 协议的 meshoptimizer 与 xatlas，零 GPL 组件。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("模型与部署")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        viewModel.refreshEnvironment()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .accessibilityLabel("刷新状态")
                }
            }
            .refreshable {
                viewModel.refreshEnvironment()
            }
        }
    }

    private func fileRow(_ file: ModelFileStatus) -> some View {
        HStack(spacing: 10) {
            Image(systemName: file.exists ? "checkmark.circle.fill" : "circle.dashed")
                .foregroundStyle(file.exists ? .green : .secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(file.name)
                    .font(.caption.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(file.exists ? formatBytes(file.sizeBytes) : file.expectedNote)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func benchmarkRow(device: String, metric: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(device)
                .font(.subheadline.weight(.medium))
            Text(metric)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: max(0, bytes), countStyle: .file)
    }
}
