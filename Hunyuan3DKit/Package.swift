// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Hunyuan3DKit",
    platforms: [.macOS(.v14), .iOS(.v17), .visionOS(.v1)],
    products: [
        .library(name: "Hunyuan3DKit", targets: ["Hunyuan3DKit"]),
        .library(name: "TextureProcessing", targets: ["TextureProcessing"]),
        .library(name: "NativeGeometry", targets: ["NativeGeometry"]),
        .library(name: "BlockFixture", targets: ["BlockFixture"]),
        .executable(name: "BlockParity", targets: ["BlockParity"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.33.1"),
    ],
    targets: [
        .target(name: "TextureProcessing", linkerSettings: [.linkedFramework("Accelerate")]),
        .target(name: "NativeGeometry"),
        .target(name: "Hunyuan3DKit", dependencies: [
            "TextureProcessing", "NativeGeometry",
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
        ], resources: [
            .process("Resources/rasterizer.metal"),
            .process("Resources/ConditionRaster.metal"),
            .process("Resources/NormPow.metal"),
            .process("Resources/RoPE.metal"),
            .process("Resources/ReferenceGelu.metal"),
            .copy("Resources/ReferenceGelu-LICENSE.txt"),
        ]),
        .target(name: "BlockFixture", dependencies: [
            "Hunyuan3DKit", .product(name: "MLX", package: "mlx-swift"),
        ]),
        .executableTarget(name: "BlockParity", dependencies: [
            "BlockFixture", "Hunyuan3DKit", .product(name: "MLX", package: "mlx-swift"),
        ]),
    ],
    cxxLanguageStandard: .cxx17
)
