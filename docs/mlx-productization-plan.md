# MLX runtime productization · 2026-12-09

Source of requirements: `/Users/daubert/Downloads/Hunyuan3D-MLX-交接-2026-12-08.md`, latest-status section dated 2026-12-09, and the user's ordered execution request.

Worktree: `~/Github/hy3d-mlx-productization`, branch `codex/mlx-runtime-productization`, base `main@7e06d62`.

## Constraints and verification

- Keep the default Torch/MPS hybrid dispatch, existing environments, model inputs and delivered GLBs.
- All GPU execution, including GPU-dependent tests, uses the existing `20261208/run_checked.py` and its `.gpu.lock`; never run competing GPU jobs.
- Preserve existing parity gates (cache NRMSE <=0.01, write <=0.03, per-step latent <=0.01, PNG mean <=0.25/255 and peak <=32/255). Generalization measurements describe end-to-end differences separately; do not relabel them operator parity or relax a failed gate.
- Report process RSS and framework GPU allocations separately. Capture actual settings, input/model hashes and raw logs. Never claim visual quality from successful export alone.
- Implementation candidates come from free CBC `hy4flash-free`; primary agent reviews, integrates and runs acceptance. Native assistance, if used, is limited to read-only code/evidence review.

## 1. Long-term model storage and discovery

- [ ] Verify and relocate seven required safetensors plus associated conversion manifests into `~/Github/hunyuan3d-artifacts/mlx-bundles/`, using `shape/` and `paint/` subdirectories.
- [ ] Hash before/after relocation; retain old evidence paths as symlinks and save a migration manifest outside the repository.
- [ ] Add a standard-library-only resolver: explicit CLI path > explicit environment root > default `~/Github/hunyuan3d-artifacts`; validate required paths before GPU work and give actionable missing-file errors.
- [ ] Add targeted tests for defaults, explicit overrides, invalid/missing files and paths containing spaces. Run focused runtime tests and full host regression, then update the original handoff.

## 2. Paired generalization measurements

- [ ] Select 2–3 existing, distinct images (include nonwhite photographic background and complex geometry/material); save input identity and label provenance honestly.
- [ ] Use the same foreground, inference settings and frozen random inputs where supported, one backend at a time. Run complete MLX and Torch/MPS image-to-textured-GLB paths, or record a concrete failure with partial evidence.
- [ ] Record load/inference/export/wall time, process max RSS, MLX/MPS memory, geometry statistics, multiview previews and paired image/mesh quality measurements. Review actual images and preserve failures.
- [ ] Run regression and update the original handoff before product integration.

## 3. Explicit opt-in product entrypoints and setup

- [ ] Add lazy ONNX CPU foreground removal (`auto` preserves meaningful alpha, `always`, `never`), apply the same RGBA image to shape and paint, and record preprocessing in report.json.
- [ ] Dispatch an explicit standalone MLX backend before importing the Torch stack in the CLI and Gradio entrypoint. Run inference in the dedicated interpreter; expose supported controls and reject unsupported combinations.
- [ ] Add idempotent environment/native-extension setup, preserve an existing venv, validate platform/ABI and audit zero libtorch. Keep rembg and UI dependencies in the standalone environment only.
- [ ] Test no-Torch imports/dispatch, foreground modes, subprocess failure propagation, asset preflight and setup behavior; run full host regression and fresh standalone E2E smoke. Update the original handoff with evidence and remaining boundaries.

## Shared execution pitfalls

Before work and on errors, consult `docs/agent-pitfalls.md` in the starting ondevice-ai-kit checkout. Candidate-only helpers receive the relevant excerpts in their prompt: preserve other edits; do not recursively delegate; do not retry known quota failures; exit zero is not proof of candidate delivery; inspect complete result/error events and real file bytes; create task TMPDIR before CBC launch. No credentials, signing material, provider changes or paid fallback.
