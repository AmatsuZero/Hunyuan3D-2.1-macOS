# Historical Handoffs

This directory archives the Torch/MPS upgrade and MLX migration handoffs that were formerly at
the repository root. They record the evidence and open gates at their original dates; they are
not current product acceptance claims.

Start with [HANDOFF-torch-mps-upgrade.md](HANDOFF-torch-mps-upgrade.md), then follow the
linked stage handoffs for the relevant experiment.

## Early Shape demos (October–November 2026)

- October 26: [Torch CPU/MPS Shape baseline](2026-shape-demos/shape_baseline_notes.md) and [measurements](2026-shape-demos/shape_baseline_results.json). The matching GLBs and Blender project are in the Git tag `archive/macos-shape-baseline`, under `artifacts/`.
- October 26: [MLX acceleration evaluation](2026-shape-demos/HANDOFF-mlx-evaluation.md) and [textured Shape demo](2026-shape-demos/HANDOFF-quality-texture.md).
- November 20: [Local asset recovery notes](2026-shape-demos/RESTORE-local-artifacts.md). Paths, branches and download instructions in these notes describe the original machine. To set up the current runtime, use the [standalone MLX guide](../mlx-torch-free-runtime.md).

## P2, P3, P5, R1, and R2

- [HANDOFF-p2-metal-trace-20261027.md](HANDOFF-p2-metal-trace-20261027.md)
- [HANDOFF-p3-bake-mps-20261027.md](HANDOFF-p3-bake-mps-20261027.md)
- [HANDOFF-p5-performance-memory-20261028.md](HANDOFF-p5-performance-memory-20261028.md)
- [HANDOFF-r1-mlx-weight-bundle-20261028.md](HANDOFF-r1-mlx-weight-bundle-20261028.md)
- [HANDOFF-r2-realesrgan-20261028.md](HANDOFF-r2-realesrgan-20261028.md)

## R3 integration and numerical diagnostics

- [HANDOFF-r3-bundle-dispatch-20261028.md](HANDOFF-r3-bundle-dispatch-20261028.md)
- [HANDOFF-r3-cache-contract-20261028.md](HANDOFF-r3-cache-contract-20261028.md)
- [HANDOFF-r3-cfg-scheduler-20261028.md](HANDOFF-r3-cfg-scheduler-20261028.md)
- [HANDOFF-r3-condition-bundle-20261028.md](HANDOFF-r3-condition-bundle-20261028.md)
- [HANDOFF-r3-dino-projector-20261028.md](HANDOFF-r3-dino-projector-20261028.md)
- [HANDOFF-r3-dino-projector-consumer-20261028.md](HANDOFF-r3-dino-projector-consumer-20261028.md)
- [HANDOFF-r3-direct-first-output-20261028.md](HANDOFF-r3-direct-first-output-20261028.md)
- [HANDOFF-r3-first-step-20261028.md](HANDOFF-r3-first-step-20261028.md)
- [HANDOFF-r3-mlx-dual-reference-forward-20261028.md](HANDOFF-r3-mlx-dual-reference-forward-20261028.md)
- [HANDOFF-r3-mlx0324-winograd-source-direct-off-20261029.md](HANDOFF-r3-mlx0324-winograd-source-direct-off-20261029.md)
- [HANDOFF-r3-position-indices-20261028.md](HANDOFF-r3-position-indices-20261028.md)
- [HANDOFF-r3-reference-cache-boundary-20261028.md](HANDOFF-r3-reference-cache-boundary-20261028.md)
- [HANDOFF-r3-reference-coarse-boundary-20261028.md](HANDOFF-r3-reference-coarse-boundary-20261028.md)
- [HANDOFF-r3-reference-conv1-split-probe-20261028.md](HANDOFF-r3-reference-conv1-split-probe-20261028.md)
- [HANDOFF-r3-reference-coverage-20261028.md](HANDOFF-r3-reference-coverage-20261028.md)
- [HANDOFF-r3-reference-down0-conv1-20261028.md](HANDOFF-r3-reference-down0-conv1-20261028.md)
- [HANDOFF-r3-reference-epsilon-config-20261028.md](HANDOFF-r3-reference-epsilon-config-20261028.md)
- [HANDOFF-r3-reference-epsilon-replay-20261028.md](HANDOFF-r3-reference-epsilon-replay-20261028.md)
- [HANDOFF-r3-reference-ff-attribution-20261028.md](HANDOFF-r3-reference-ff-attribution-20261028.md)
- [HANDOFF-r3-reference-fp32-consumer-20261028.md](HANDOFF-r3-reference-fp32-consumer-20261028.md)
- [HANDOFF-r3-reference-fp32-diagnostic-20261028.md](HANDOFF-r3-reference-fp32-diagnostic-20261028.md)
- [HANDOFF-r3-reference-fp32-resident-20261028.md](HANDOFF-r3-reference-fp32-resident-20261028.md)
- [HANDOFF-r3-reference-group-variance-20261028.md](HANDOFF-r3-reference-group-variance-20261028.md)
- [HANDOFF-r3-reference-input-sensitivity-20261028.md](HANDOFF-r3-reference-input-sensitivity-20261028.md)
- [HANDOFF-r3-reference-norm-epsilon-20261028.md](HANDOFF-r3-reference-norm-epsilon-20261028.md)
- [HANDOFF-r3-reference-producer-precision-20261029.md](HANDOFF-r3-reference-producer-precision-20261029.md)
- [HANDOFF-r3-reference-resnet-boundary-20261028.md](HANDOFF-r3-reference-resnet-boundary-20261028.md)
- [HANDOFF-r3-reference-split-all-conv-20261028.md](HANDOFF-r3-reference-split-all-conv-20261028.md)
- [HANDOFF-r3-reference-time-embedding-20261029.md](HANDOFF-r3-reference-time-embedding-20261029.md)
- [HANDOFF-r3-reference-tolerance-20261028.md](HANDOFF-r3-reference-tolerance-20261028.md)
- [HANDOFF-r3-reference-up2-stage-trace-20261028.md](HANDOFF-r3-reference-up2-stage-trace-20261028.md)
- [HANDOFF-r3-reference-winograd-controls-20261208.md](HANDOFF-r3-reference-winograd-controls-20261208.md)
- [HANDOFF-r3-reference-winograd-fallback-20261028.md](HANDOFF-r3-reference-winograd-fallback-20261028.md)
- [HANDOFF-r3-reference-winograd-optin-20261028.md](HANDOFF-r3-reference-winograd-optin-20261028.md)
- [HANDOFF-r3-reference384-cache-groups-20261208.md](HANDOFF-r3-reference384-cache-groups-20261208.md)
- [HANDOFF-r3-reference384-step5-20261208.md](HANDOFF-r3-reference384-step5-20261208.md)
- [HANDOFF-r3-resident-loop-20261028.md](HANDOFF-r3-resident-loop-20261028.md)
- [HANDOFF-r3-unipc-scheduler-20261028.md](HANDOFF-r3-unipc-scheduler-20261028.md)

## R3 occluded512 investigations

- [HANDOFF-r3-occluded512-cache-joint-swap-20261029.md](HANDOFF-r3-occluded512-cache-joint-swap-20261029.md)
- [HANDOFF-r3-occluded512-cache-single-layer-20261029.md](HANDOFF-r3-occluded512-cache-single-layer-20261029.md)
- [HANDOFF-r3-occluded512-cache-swap-causal-20261029.md](HANDOFF-r3-occluded512-cache-swap-causal-20261029.md)
- [HANDOFF-r3-occluded512-cd-reference-boundary-20261029.md](HANDOFF-r3-occluded512-cd-reference-boundary-20261029.md)
- [HANDOFF-r3-occluded512-conv1-policy-source-20261029.md](HANDOFF-r3-occluded512-conv1-policy-source-20261029.md)
- [HANDOFF-r3-occluded512-four-way-boundary-split-20261029.md](HANDOFF-r3-occluded512-four-way-boundary-split-20261029.md)
- [HANDOFF-r3-occluded512-four-way-reference-winograd-20261029.md](HANDOFF-r3-occluded512-four-way-reference-winograd-20261029.md)
- [HANDOFF-r3-occluded512-full-down0-oracle-20261029.md](HANDOFF-r3-occluded512-full-down0-oracle-20261029.md)
- [HANDOFF-r3-occluded512-generation-winograd-conv-in-20261029.md](HANDOFF-r3-occluded512-generation-winograd-conv-in-20261029.md)
- [HANDOFF-r3-occluded512-late-step-20261029.md](HANDOFF-r3-occluded512-late-step-20261029.md)
- [HANDOFF-r3-occluded512-local-layer-capture-20261029.md](HANDOFF-r3-occluded512-local-layer-capture-20261029.md)
- [HANDOFF-r3-occluded512-metal-precision-20261208.md](HANDOFF-r3-occluded512-metal-precision-20261208.md)
- [HANDOFF-r3-occluded512-true-step1-conv1-20261029.md](HANDOFF-r3-occluded512-true-step1-conv1-20261029.md)
- [HANDOFF-r3-occluded512-view-mapping-20261029.md](HANDOFF-r3-occluded512-view-mapping-20261029.md)
- [HANDOFF-r3-occluded512-view5-step-localization-20261029.md](HANDOFF-r3-occluded512-view5-step-localization-20261029.md)

## Main historical upgrade handoff

- [HANDOFF-torch-mps-upgrade.md](HANDOFF-torch-mps-upgrade.md)
