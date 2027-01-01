# Paint dense AddMM dispatch screen

Use disposable source snapshots of `6912e68` and mlx-swift 0.33.1
(`4838dd67987ffb10bfa75005cdf5f8766171d3e8`, MLX core
`cfc675e9e59cb6ee29a647cf8fe87ef844eff879`). Export `Hunyuan3DKit` and
`tools/quality_demo` from the application commit. Copy the pinned packages as
`deps/mlx-swift` and `deps/swift-numerics` relative to that source root, and
resolve swift-numerics as a local path in the copied MLX manifest. Run:

```sh
python3 instrument.py <scratch-source-root> <new-evidence-dir>
# From <scratch-source-root>/Hunyuan3DKit:
xcodebuild -scheme BlockParity -configuration Debug -destination platform=macOS,arch=arm64 \
  -derivedDataPath <scratch-build-dir> -skipPackageUpdates MTL_FAST_MATH=NO CODE_SIGNING_ALLOWED=NO build
```

The patch records the regular, thin or split-K AddMM dispatch taken by MLX.
`replay.sh` selects `native` (FP16), `steel-fp16` (skip NAX for FP16 AddMM), or
`steel-fp32` (FP32 fused dense AddMM with one cast back to FP16). Each mode sets
TF32 and Winograd to zero and writes to a new directory. Keep the original
fixture inputs and the saved outputs from studies 87, 88 and 95.

```sh
./replay.sh native <BlockParity> <new-dir> --paint-denoise-frozen \
  <conditions> <inner_unet> <scheduler> <frozen-trajectory>
./replay.sh steel-fp16 <BlockParity> <new-dir> --paint-spatial-proj-in-frozen <projection-operands>
./replay.sh steel-fp16 <BlockParity> <new-dir> --paint-self-attention-output-frozen <attention-operands>
```

See `compare.py --help` for the three frozen-step replays, both saved device
references, and both isolated replay groups. The comparator accepts combined
dispatch/telemetry logs, checks the executed routes and the three CFG branch
completions, and rejects changed frozen inputs or changed native control
outputs. For a local lock or queue check, pass an existing `GPU_GUARD` to
`replay.sh`; the guard must retain the combined log and run receipt. Otherwise
combine the separately recorded telemetry and dispatch logs for the comparator.
