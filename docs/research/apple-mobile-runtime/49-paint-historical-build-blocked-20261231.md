# Paint Historical Swift Build Probe — 2026-12-31

## Result

- **Documented**: A read-only probe attempted to build `BlockParity` from the preserved dirty checkout `/Users/daubert/Github/Hunyuan3D-2.1-paint-engine` at HEAD `c072def0fe68a30d920eaa46a4477529b445ab98`.
- **Blocked**: The probe did not reach Swift compilation or replay. SwiftPM resolved `mlx-swift` 0.33.1, then stalled while cloning its nested `mlx` submodule.
- **Verified**: The old checkout was not modified. The scratch build was isolated under `/private/tmp/hy3d-historical-blockparity-build-20261231-B1EABA1A-9CD3-42F1-B48D-72CF54EC1BAB` and the process was terminated after the clone remained live without advancing.

## Evidence

The preserved local evidence is:

- `experiments/apple-mobile-runtime/evidence/paint-baseline-drift-historical-build-20261231/build.log`
- `experiments/apple-mobile-runtime/evidence/paint-baseline-drift-historical-build-20261231/receipt.json`

The build log SHA-256 is `88082b5a438cae210d5b3d546548de3ed17e747189ea299bd9a8267aa79e83b7` and the receipt SHA-256 is `cd6547cda35bb00ce8828cf588845f6a019689d11d1d4af5e1be74af4d8f1ce1`.

## Impact on baseline drift

- **Hypothesis**: The historical dense root cause remains narrowed to the `up_3_2_0` transformer interior, with first strict trajectory mismatch `guided_11`.
- **Blocked**: No historical Swift internal tensors were produced by this attempt, so it does not identify an individual attention, feed-forward, GELU, Metal kernel, or source revision as the cause.
- **Verified**: Existing current-source control replay and current-source iPhone evidence remain valid and unchanged.

## Recovery path

Reuse a complete, already cached `mlx-swift` dependency checkout or provide a local mirror for the nested `mlx` submodule, then rerun the same read-only build in a fresh UUID scratch directory. Do not modify or clean the preserved dirty checkout, and do not repeat a full 18-minute Paint replay until the historical binary can be built.
