# Paint Engine Round 2 handoff

Date: 2026-12-31
Branch: `feat/apple-mobile-runtime`
HEAD at handoff start: `79128f0`
Scope: shared `Hunyuan3DKit` Paint Engine and the independent MemoryProbe acceptance path.

## Current verified state

- Current-source unsigned `MemoryProbeIncreased` builds for iOS 17.0 with local `Hunyuan3DKit`, `mlx-swift 0.33.1`, and `swift-numerics` checkouts. The latest receipt is under `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/current-source-rerun5/`.
- The app bundle layout fix is present. `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib` is injected from an external AOT input by `build_paint_app.sh`.
- A previously signed personal artifact completed Paint on iPhone 16 Pro Max. That receipt proves the resource lookup fix, but it is not a replay of the latest unsigned source checkout.
- macOS Aloe Paint replay from the current source was recorded with a 140.52 second elapsed time, 2711.94 MiB sampled physical footprint peak, 2526.71 MiB MLX peak, and 0.999999 coverage IoU. The raw receipt is in `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/macos-aloe-engine-20261231/`.
- The Paint fixture and contract suite passes 10/10. Shell syntax, Swift parse, Python compile, diff checks and delivery preflight pass. Generated `.metallib` files remain external and are not Git-tracked.
- The follow-up contract hardening is recorded in `33-paint-engine-contract-fix-20261231.md`. Atlas coverage dimensions are explicit, Paint trajectory capture has a bounded streaming callback, and visionOS is no longer advertised until its resource path is implemented.
- `build_blockparity_local.sh` now checks local dependency rewriting, duplicate Metal basenames, and fails early when the Apple MetalToolchain cannot execute. `build_paint_metallib.sh` now validates explicit tool overrides and reports an actionable failure when `xcrun` cannot resolve `metallib`.

## Current blockers

- `security find-identity -v -p codesigning` returns `0 valid identities found`. A new current-source signed replay cannot be claimed until a valid personal or team signing identity is available.
- `xcrun devicectl list devices` fails with `Unable to connect to CoreDeviceService`. The current-source iPhone replay therefore remains blocked.
- `xcodebuild -downloadComponent MetalToolchain` fails while fetching the catalog for `com.apple.MobileAsset.MetalToolchain` with requested build `27C47`. In the current shell, `metal --version` reports that the Metal Toolchain is missing and `xcrun --find metallib` cannot resolve a tool.
- The macOS MLX binary cannot be run in the current restricted session when no Metal device is exposed. Existing macOS replay evidence was captured earlier on a Metal-capable foreground session and is preserved separately.

## Exact resume sequence

1. Recheck `security find-identity -v -p codesigning` and `xcrun devicectl list devices`.
2. Once signing is available, run `experiments/apple-mobile-runtime/memory-probe/build_paint_app.sh` with the current-source app, external `default.metallib`, a fixed `DERIVED_DATA_PATH`, and local package checkout overrides. Sign the resulting app without modifying `artifacts`.
3. Install the new package on iPhone 16 Pro Max over USB, run Paint, and preserve a new UUID directory containing the receipt, telemetry, output hashes, GLB, textures, and trajectory. Do not reuse the earlier v4 receipt as current-source acceptance.
4. When the MetalToolchain is available, run `Hunyuan3DKit/fixtures/build_paint_metallib.sh macos` and `iphoneos`, then rerun `Hunyuan3DKit/fixtures/build_blockparity_local.sh` in both platforms. Record SHA-256 values outside Git and rerun delivery preflight.
5. Update `docs/research/apple-mobile-runtime/31-paint-engine-build-status-20261231.md`, the current progress JSON, Milestone #8, and the wiki or Drive index with the new receipt links.
6. Before opening a PR, stage only source, scripts, and concise reports. Keep large replay archives and generated binaries out of Git, retain their local receipts until Drive upload succeeds, then clean only confirmed-reconstructible temporary files.

## Evidence index

- Script hardening receipt: `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/build-script-hardening-20261231.json`
- Current source build receipt: `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/current-source-rerun5/receipt.json`
- Current macOS replay receipt: `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/macos-aloe-engine-20261231/macos-aloe-engine-20261231-receipt.json`
- Current-source iOS build log: `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/memoryprobe-current-source-localdeps-build-rerun5-20261231.log`
- MetalToolchain download log: `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/metaltoolchain-download-after-script-fix-20261231.log`

Classification remains `Verified` for the listed local checks, `Documented` for prior signed-artifact replay context, and `Blocked` for current-source signing, CoreDevice, and MetalToolchain recovery.
