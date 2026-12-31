# Runtime blocker classification (2026-12-31)

## Conclusion

The current blockers are mixed. Several failures are specific to the Codex shell sandbox or its host-service boundary. The q8 quality failure, missing signing identity, missing device coverage, and GitHub connector authorization are independent of that sandbox.

## Evidence matrix

| Item | Classification | Evidence | Release impact |
| --- | --- | --- | --- |
| MLX reports `No Metal device available` in the Codex shell | **Verified / Sandbox or headless host** | `31-paint-engine-build-status-20261231.md`; resource-mode target builds already passed | Re-run on a GPU-visible macOS session before claiming runtime parity |
| `sandbox_apply: Operation not permitted` during SwiftPM replay | **Verified / Sandbox permission** | `paint-engine-usb-20261231-provenance/macos-blockparity-replay-build.log` | Use the temporary-path/resource-mode build path |
| SwiftPM diagnostics or Clang module cache cannot write to protected paths | **Verified / Sandbox permission** | `31-paint-engine-build-status-20261231.md` | Keep caches and manifests under writable temporary paths |
| `xcrun devicectl` cannot connect to CoreDeviceService | **Verified / Sandbox or host-service boundary** | Ordinary Codex shell returned `Unable to connect to CoreDeviceService`; a read-only permission-elevated `devicectl device info files` / `device copy from` path succeeded and preserved the Aloe files | Normal shell retrieval remains restricted. The completed Aloe run is already recovered and does not need a rerun |
| Aloe UI reaches `Paint validation finished` | **Verified / device bridge** | `ios-aloe-run/mobile-mcp-finished-state-20261231.json` and screenshot, followed by recovered `receipt.json` and telemetry | UI state was an early observation. The recovered Documents receipt and telemetry now provide the authoritative terminal evidence |
| MetalToolchain catalog download fails | **Verified / Apple MobileAsset or network** | `metaltoolchain-download-after-script-fix-20261231.log` | The mounted cryptex resource-mode path already built both targets |
| No valid signing identities | **Verified / host Keychain** | `current-source-rerun5/receipt.json`; `security find-identity` returned 0 | New current-source signed replay cannot be produced on this host |
| iPhone 17 Pro Max and physical iPad unavailable | **Blocked / external hardware** | `17-device-feasibility-matrix.md` | Coverage gap remains even after sandbox recovery |
| q8 Paint strict quality gates fail | **Verified / actual numerical quality** | `35-paint-matched-precision-replay-20261231.md` | Requires precision/runtime investigation, not sandbox changes |
| GitHub connector returns HTTP 403 on comment write | **Verified / connector authorization** | `paint-engine-usb-20261231-github-sync.json` | Use a separately authorized GitHub write path |

## Current Aloe state

Run `E6FB9387-1D57-429D-AC0B-9A9BFF491536` finished on iPhone 16 Pro Max and was recovered through the read-only permission-elevated `devicectl` path. The raw directory contains `receipt.json`, `telemetry.jsonl`, the complete fixture and all seven output files. The recovered telemetry reports a sampled XNU peak of 2,642.74 MiB, minimum available process memory of 3,500.56 MiB, MLX peak of 2,341.55 MiB, release footprint of 373.58 MiB, MLX cache 0 bytes and thermal state `serious`. The run completed successfully and must not be restarted solely because the ordinary Codex shell cannot access CoreDeviceService.

The recovered Aloe output has been compared against the historical Python Quality capture and the macOS Dense Quality GLB. Geometry, UV order, embedded texture presence, coverage structure and GLB export passed. The q8 candidate matched 9/27 condition tensors and 49/75 trajectory metrics, with final latent NRMSE 0.02232 and cosine 0.999751. This numerical failure is independent of the shell sandbox. The macOS Dense GLB is the previously verified Python Quality-equivalent reference. Its geometry matched the iPhone GLB exactly with symmetric 20k-sample Chamfer 0.0, while albedo and metallic-roughness atlas pixels differed as expected for the q8 path.

## Next actions

1. Keep the recovered Aloe receipt, telemetry, copy receipts and output hashes as the authoritative device evidence.
2. Continue precision investigation at the first q8 trajectory divergence. Do not spend another device run on the shell-access problem.
3. Keep q8 outside the default Quality policy until Robot and Aloe trajectory and atlas gates pass.
4. Treat MetalToolchain, signing, device coverage and GitHub write access as separate operational gates.
