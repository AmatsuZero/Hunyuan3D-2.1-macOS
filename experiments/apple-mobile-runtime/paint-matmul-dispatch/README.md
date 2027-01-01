# Paint Metal matmul dispatch screen

The diagnostic compares native, AddMM-only Steel, matmul-only Steel, and both
Steel routes on one frozen Robot step. It also measures Q/K/V in two runs
with the same first spatial projection donor, with and without the matmul
switch. The matmul switch is backend-wide for FP16 operations entering this
GEMM function; it does not isolate Q/K/V or change SDPA dispatch.

1. Export `Hunyuan3DKit` and `tools/quality_demo` from `3be21b2`, then stage
   mlx-swift `4838dd67987ffb10bfa75005cdf5f8766171d3e8`, MLX core
   `cfc675e9e59cb6ee29a647cf8fe87ef844eff879` and swift-numerics
   `0c0290ff6b24942dadb83a929ffaaa1481df04a2`. Follow the [AddMM build
   instructions](../paint-dense-dispatch/README.md), passing
   `--include-matmul` as the final argument to `instrument.py`.
2. Run `replay.sh --help` for the explicit inputs. Use the study #99 Robot
   conditions and trajectory for the plain matrix; for the matched screen
   use the study #92 device fixture, including the first spatial projection
   donor. Both families use the dense Inner UNet and its scheduler.
3. Run `compare.py --help` with the four saved Mac/iPhone trace files
   (studies #87 and #92). The comparator checks actual dispatch, all three
   branch completions, zero released cache, saved native controls and
   bit-identical Q/K/V operands before reporting output evidence.

The replay wrapper requires a GPU guard that produces `.log` and `.run.json`
files beside itself and serializes work on the local GPU. It makes a new
evidence folder for each run. The diagnostic does not change production
runtime flags, and the comparison does not constitute a new device run.
