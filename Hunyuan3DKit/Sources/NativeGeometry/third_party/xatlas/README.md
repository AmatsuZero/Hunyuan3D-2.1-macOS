# Vendored `jpcy/xatlas`

- Upstream: `https://github.com/jpcy/xatlas`
- Pinned commit: `f700c7790aaa030e794b52ba7791a05c085faf0c` (recorded in `UPSTREAM-COMMIT`)
- License: MIT (see `LICENSE`)
- Files included: `xatlas.h`, `xatlas.cpp` (zero external dependencies)
- Integration: wrapped behind pure C ABI `h3d_uv_unwrap` / `h3d_uv_unwrap_free` in `Hunyuan3DKit/Sources/NativeGeometry/include/NativeGeometry.h` and `uv_unwrap_core.cpp`, consumed by `Hunyuan3DKit/Sources/Hunyuan3DKit/PaintUVUnwrap.swift`.
- Purpose: offline UV parameterization bridging `ShapeSurface` to `PaintEngine` on macOS and iOS 17+ (Issue #25 / Milestone #9).
