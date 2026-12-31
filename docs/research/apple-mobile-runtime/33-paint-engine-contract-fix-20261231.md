# Paint Engine contract hardening

Date: 2026-12-31
Branch: `feat/paint-contract-hardening` (based on `origin/main`)
Scope: shared `Hunyuan3DKit` Paint Engine contracts and delivery preflight

## Verified

- `PaintTextureBaker.Atlas` now exposes `coverageSize`. The baker records the rasterization resolution explicitly while exported albedo and material textures keep their downsampled `size`.
- PBR export and the fixture writer validate coverage dimensions and the binary 0/255 mask contract.
- `PaintDenoising` and public `PaintEngine` expose a bounded `trajectoryStep` callback. Complete trajectory capture remains available for parity fixtures, while streaming mode does not build the full `records` dictionary. The two modes are mutually exclusive.
- The current package declaration is macOS 14 and iOS 17. visionOS is no longer advertised until xros Metal resources and runtime acceptance exist.
- Delivery preflight now fails closed if `git ls-files '*.metallib'` itself fails. A fake-git regression covers the non-zero exit path.

## Evidence

- `experiments/apple-mobile-runtime/evidence/paint-engine-contract-fix-20261231/paint-engine-contract-fix-20261231.json` records the contract scope and environment boundaries.
- `experiments/apple-mobile-runtime/evidence/paint-engine-contract-fix-20261231/toolchain-and-build-20261231.json` records the successful MetalToolchain installation, macOS/iPhoneOS `.metallib` compilation, and macOS BlockParity build.
- `experiments/apple-mobile-runtime/evidence/paint-engine-contract-fix-20261231/delivery-preflight-after-contract-fix-20261231.json` records `classification=Verified`, macOS 14, iOS 17, five Metal sources, and no tracked `.metallib`.
- The focused Python contract suite passed 4/4, all Swift sources passed `swiftc -parse`, Python compilation passed, shell syntax passed, and `git diff --check` passed on 2026-12-31.
- Generated macOS and iPhoneOS `default.metallib` files were compiled into `/tmp` after the MetalToolchain was installed. The macOS BlockParity target also built successfully. These outputs remain outside Git.

## Remaining blockers

- The restricted Codex shell cannot access the host GPU, Keychain, or CoreDeviceService. An authorized host-shell probe restored all three capabilities.
- Current-source signed iPhone replay remains pending. The MetalToolchain, standalone macOS/iPhoneOS `.metallib` compilations, and macOS MLX/Metal BlockParity link are verified.
