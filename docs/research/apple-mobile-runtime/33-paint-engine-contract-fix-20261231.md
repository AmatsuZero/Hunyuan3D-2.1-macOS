# Paint Engine contract hardening

Date: 2026-12-31
Branch: `feat/apple-mobile-runtime`
Scope: shared `Hunyuan3DKit` Paint Engine contracts and delivery preflight

## Verified

- `PaintTextureBaker.Atlas` now exposes `coverageSize`. The baker records the rasterization resolution explicitly while exported albedo and material textures keep their downsampled `size`.
- PBR export and the fixture writer validate coverage dimensions and the binary 0/255 mask contract.
- `PaintDenoising` and public `PaintEngine` expose a bounded `trajectoryStep` callback. Complete trajectory capture remains available for parity fixtures, while streaming mode does not build the full `records` dictionary. The two modes are mutually exclusive.
- The current package declaration is macOS 14 and iOS 17. visionOS is no longer advertised until xros Metal resources and runtime acceptance exist.
- Delivery preflight now fails closed if `git ls-files '*.metallib'` itself fails. A fake-git regression covers the non-zero exit path.

## Evidence

- `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/python-paint-fixtures-after-contract-fix-20261231.log` — 10/10 tests passed.
- `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/python-compile-after-contract-fix-20261231.log` — Python compile checks passed.
- `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/swift-parse-after-contract-fix-20261231.log` — all Swift sources parsed successfully.
- `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/delivery-preflight-after-contract-fix-20261231.json` — `classification=Verified`, macOS 14, iOS 17, five Metal sources, no tracked `.metallib`; generated `default.metallib` remains `Documented` because it is a build artifact.
- `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/git-diff-check-after-contract-fix-20261231.log` — no whitespace errors.

## Remaining blockers

- Current-source signed iPhone replay still requires a valid signing identity and a working CoreDevice connection.
- Full MLX/Metal link and current-source macOS/iPhone replay still require the local MetalToolchain and a Metal-capable execution session.
