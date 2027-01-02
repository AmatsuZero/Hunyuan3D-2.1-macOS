# Hunyuan3DDemo (iOS 17+)

Minimal SwiftUI reference app exercising the public Phase 1 & Phase 2 `Hunyuan3DKit` APIs (`ShapeOnly`, `ForegroundSegmenter`, `ShapeBundle.validate`, `PaintBundle.validate`, `PaintMeshSimplify`, `OfflinePipeline`).

## Requirements

- Xcode 16+ / iOS 17.0+
- [XcodeGen](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`)
- Physical iPhone/iPad for Vision foreground segmentation and MLX Metal GPU inference (Simulator runs UI, bundle inspection, and 3D preview only).

## Generate Project & Build

```bash
cd examples/ios-demo
xcodegen generate

# Simulator (UI & 3D preview)
xcodebuild -project Hunyuan3DDemo.xcodeproj -scheme Hunyuan3DDemo \
  -destination 'platform=iOS Simulator,name=iPhone 18 Pro' build

# Device (unsigned Release with increased-memory-limit entitlement)
xcodebuild -project Hunyuan3DDemo.xcodeproj -scheme Hunyuan3DDemoDevice \
  -configuration DeviceRelease -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO build
```

For full Paint support on physical devices, inject the `-fno-fast-math` `default.metallib` before signing:

```bash
bash prepare_app.sh /path/to/unsigned/Hunyuan3DDemo.app /path/to/prepared/Hunyuan3DDemo.app
```

## Model Layout

Place validated weights under `Documents/Models/hunyuan3d/` (accessible via Finder / Files app) or `Application Support/Models/hunyuan3d/`:

- `shape/`: `manifest.json`, `shape-conditioner-dinov2l-float16.safetensors`, `shape-dit-q8-blocks-only.safetensors`, `shape-vae-decoder-float16.safetensors` (~4.3 GB)
- `paint/` (optional): 8 dense Quality files (~9.65 GB)

See `Hunyuan3DKit/docs/EMBED_FRAMEWORK_CONTRACT.md` and the project Wiki page **iOS Demo 与部署指南** for full deployment notes and licensing restrictions (`EU`/`UK`/`KR` excluded).
