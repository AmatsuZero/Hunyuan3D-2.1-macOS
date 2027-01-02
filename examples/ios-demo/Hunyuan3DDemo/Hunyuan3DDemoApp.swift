import SwiftUI

enum DemoTab: String, Hashable {
    case generate
    case preview
    case models
}

@main
struct Hunyuan3DDemoApp: App {
    @StateObject private var viewModel = DemoViewModel()
    @State private var selectedTab: DemoTab = Self.initialTab()

    var body: some Scene {
        WindowGroup {
            TabView(selection: $selectedTab) {
                GenerateView(viewModel: viewModel, selectedTab: $selectedTab)
                    .tabItem {
                        Label("生成", systemImage: "cube.transparent")
                    }
                    .tag(DemoTab.generate)

                PreviewView(viewModel: viewModel)
                    .tabItem {
                        Label("3D 预览", systemImage: "rotate.3d")
                    }
                    .tag(DemoTab.preview)

                ModelsView(viewModel: viewModel)
                    .tabItem {
                        Label("模型与部署", systemImage: "externaldrive.badge.checkmark")
                    }
                    .tag(DemoTab.models)
            }
            .tint(.indigo)
        }
    }

    private static func initialTab() -> DemoTab {
        let args = ProcessInfo.processInfo.arguments
        if let idx = args.firstIndex(of: "--demo-tab"), idx + 1 < args.count {
            return DemoTab(rawValue: args[idx + 1]) ?? .generate
        }
        return .generate
    }
}
