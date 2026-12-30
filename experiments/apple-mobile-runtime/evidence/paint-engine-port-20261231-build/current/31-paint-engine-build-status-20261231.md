# Paint Engine build status on 2026-12-31

## Verified

- Python fixture and launcher regressions passed.
- Python `compileall`, Swift parse, and shell syntax checks passed.
- `TextureProcessing` and `NativeGeometry` built for `arm64-apple-macos14.0` and `arm64-apple-ios17.0`.
- Paint MSL compiled directly with the mounted Apple MetalToolchain cryptex. The macOS and iPhoneOS outputs are kept outside the repository and identified by SHA256 in `current-progress-20261231.json`.

## Blocked

- The current-source SwiftPM `BlockParity` build reaches MLX Metal compilation, but its generated command invokes `/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal`.
- Passing `swift build --toolchain` changes Swift compiler discovery and does not change that Metal command path.
- A temporary toolchain directory and a temporary developer directory were tested without modifying Xcode. SwiftPM still emitted the Xcode default wrapper.
- `xcodebuild -downloadComponent MetalToolchain` was retried. It returned exit code 70 while fetching the Apple catalog, so no official component registration was completed in this run.

## Delivery boundary

No generated `.metallib` was copied into the repository or committed. No current-source macOS or iPhone Paint replay is claimed until `BlockParity` builds from this checkout.

## Drive evidence

Selective JSON and log files were uploaded. The broad 338 MiB archive containing device output and provenance was rejected by the upload safety review and remains local. The individual Drive URLs are recorded in `current-progress-20261231.json`.
