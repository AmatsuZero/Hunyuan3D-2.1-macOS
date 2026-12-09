# MLX runtime productization · 2026-12-09

Source of requirements: `/Users/daubert/Downloads/Hunyuan3D-MLX-交接-2026-12-08.md`, latest-status section dated 2026-12-09, and the user's ordered execution request.

Implementation and initial validation used worktree `~/Github/hy3d-mlx-productization`, branch `codex/mlx-runtime-productization`, base `main@7e06d62`.

## Constraints and verification

- Keep the default Torch/MPS hybrid dispatch, existing environments, model inputs and delivered GLBs.
- All GPU execution, including GPU-dependent tests, uses the existing `20261208/run_checked.py` and its `.gpu.lock`; never run competing GPU jobs.
- Preserve existing parity gates (cache NRMSE <=0.01, write <=0.03, per-step latent <=0.01, PNG mean <=0.25/255 and peak <=32/255). Generalization measurements describe end-to-end differences separately; do not relabel them operator parity or relax a failed gate.
- Report process RSS and framework GPU allocations separately. Capture actual settings, input/model hashes and raw logs. Never claim visual quality from successful export alone.
- CBC returned HTTP401 without a candidate; the user explicitly selected native Codex subagents for implementation in this continuation. Primary agent owns integration and acceptance. No CBC retry, paid fallback or credential changes.

## 1. Long-term model storage and discovery

- [x] Verify and relocate seven required safetensors plus associated conversion manifests into `~/Github/hunyuan3d-artifacts/mlx-bundles/`, using `shape/` and `paint/` subdirectories.
- [x] Hash before/after relocation; retain old evidence paths as symlinks and save a migration manifest outside the repository.
- [x] Add a standard-library-only resolver: explicit CLI path > explicit environment root > default `~/Github/hunyuan3d-artifacts`; validate required paths before GPU work and give actionable missing-file errors.
- [x] Add targeted tests for defaults, explicit overrides, invalid/missing files and paths containing spaces. Run focused runtime tests and full host regression, then update the original handoff.

## 2. Paired generalization measurements

- [x] Save image provenance and hashes for coffee (scikit-image photograph), aloe (white-background repository photograph), and robot (complex metallic repository example with alpha).
- [x] Run all three original inputs through both backends, with foreground removal off, paired NumPy initial noise, deterministic Paint VAE posterior mode, and matching production resolution/step settings.
- [x] Record wall/stage times, process RSS, framework memory, mesh/PBR checks and four-view comparisons. Preserve failed harness attempts and GPU lock receipts.
- [x] Verify regressions and record the paired comparison in the original handoff before final product integration.

## 3. Explicit opt-in product entrypoints and setup

- [x] Add lazy ONNX CPU foreground removal (`auto` preserves meaningful alpha, `always`, `never`), share the prepared RGBA image between shape and paint, and record preprocessing in `report.json`.
- [x] Dispatch `--backend mlx-standalone` before the default Torch stack in the CLI and Gradio. Run in the dedicated interpreter and reject contamination before generation.
- [x] Add idempotent uv/native-extension setup. Default to a new project-local environment, validate the platform and ABI, and verify zero libtorch links.
- [x] Run the host and standalone regressions, a full CLI generation on an opaque photograph, and a queued Gradio generation using a transparent reference. Update the original handoff.

## Shared execution pitfalls

Before work and on errors, consult `docs/agent-pitfalls.md` in the starting ondevice-ai-kit checkout. Candidate-only helpers receive the relevant excerpts in their prompt: preserve other edits; do not recursively delegate; do not retry known quota failures; exit zero is not proof of candidate delivery; inspect complete result/error events and real file bytes; create task TMPDIR before CBC launch. No credentials, signing material, provider changes or paid fallback.

## Step 1 evidence

Commit `de40548`; standalone 14 tests and host 115 tests passed under GPU lock. Relocation manifest: `~/Github/hy3d-upgrade-evidence/20261209/productization/bundle-relocation.json`. Migrated-bundle E2E `relocation-smoke/report.json`: 163.95 seconds, zero forbidden installs/imports, shape GLB SHA256 identical to R7.

## Step 2 evidence

Evidence root: `~/Github/hy3d-upgrade-evidence/20261209/productization/`. See `inputs/manifest.json`, `paired-summary.json`, the three `*-paired-review.png` sheets, and each backend's `report.json`. Torch reports are under `robot-torch-raw-03/`, `coffee-torch-raw-02/` and `aloe-torch-raw-02/`. The completed runs include shape/load/remesh/UV, six views, paint/load, bake/inpaint, PBR export and preview. The comparison is against pure Torch/MPS fp16 with MLX disabled and MPS CPU fallback disabled; both use the Metal rasterizer. It is not a benchmark of the default hybrid dispatch. Times are one run per pair, excluding lock wait.

| Input | Wall s, MLX / Torch | Process max RSS GiB, MLX / Torch | Four-view silhouette IoU proxy | Quality observation |
| --- | ---: | ---: | ---: | --- |
| Robot | 154.26 / 317.88 | 7.91 / 17.59 | 0.983–0.987 | Both capture the shield, segmented body and oxidized metal; local texture details differ. |
| Coffee | 178.12 / 318.98 | 7.91 / 16.46 | 0.9990–0.9993 | Both capture the cup and saucer and include a flat patch of tabletop. Spoon detail is incomplete. |
| Aloe | 175.01 / 319.20 | 7.94 / 17.95 | 0.858–0.895 | Both capture the pot and thin leaves. Leaf/pot contours differ, and the MLX shape fails the watertightness check. |

Each exported PBR GLB contains 1024×1024 base color and metallic/roughness textures. MLX shape/paint allocator peaks were 8,208.5 / 17,435.1 MiB; Torch/MPS driver memory maxima sampled after stages were 19.35, 18.34 and 19.28 GiB (robot, coffee, aloe). RSS, allocator peaks and driver samples are different measurements. The silhouette proxy uses non-gray pixels from the four rendered views. Preview color differences include changes in shape, UV and material; these comparisons do not measure or replace the existing cache/write/step/image parity gates.

GPU preflight receipts are `20261208/product-generalization-*.run.json`. The post-comparison host and standalone regressions passed 129 and 28 tests respectively in the locked uv environments.

## Step 3 and repository maintenance evidence

- `b256616` adds the explicit standalone CLI/UI, ONNX foreground preparation, setup tool and uv project. `958fc65` moves 59 historical handoffs to `docs/handoffs/`; the index and local links pass the layout check.
- Python 3.11.16 and the 148-package uv lock produce separate Apple Silicon environments. Verified the default Torch group with UI and a locally built editable rasterizer, and the standalone group with UI in both an isolated validation venv and a new checkout-local `.venv-mlx-runtime`. Both passed `uv pip check`. The standalone setup ran again against the existing validation venv without pruning, and audited the rebuilt native extension with `otool -L` and a real import. Existing runtime directories were retained; the earlier ONNX probe added its needed packages to the original standalone venv.
- Stock full settings via `demo.py --backend mlx-standalone` on coffee: **165.30 s** total, **0.92 s** foreground time, 7.96 GiB process RSS, no Torch stack installs/imports and no libtorch dependencies. Evidence: `coffee-mlx-auto-uv-final/`. Visual review of the ONNX run shows that removing the background prevents the large flat tabletop geometry seen in both raw-input comparisons; the generated spoon still differs from the input.
- The Gradio `/generate` queue accepted the RGBA robot and used the auto-discovered project-local venv. It preserved the alpha matte and returned the 3D model, four-view preview, downloadable GLB and report. Runner time **68.02 s** using smoke settings (12/5 steps, octree 128), so this is functional acceptance and does not belong in the performance comparison. See `gradio-queue-result-final.json`.
- Final locked regressions: 129 host tests and 28 standalone tests; logs are `20261208/productization-uv-*-regression-final.log`. Both explicit standalone launchers reject the uv Torch environment before generation (`productization-uv-torch-contamination-final.log`). The original R7 delivered shape and textured GLBs match their recorded SHA-256 digests.

## macOS Vision and Windows dependencies

The three paired 3D comparisons above deliberately disabled background removal. The first opaque-input CLI acceptance used ONNX U2NET. The standalone Mac default now uses [Apple Vision foreground instance masks](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest), while an explicit U2NET selection reproduces the earlier preprocessing.

- On this M5 Pro, fresh standalone MLX + UI installed **72 packages**, compared with **87** in the previous ONNX + UI checkout. The fresh environment contains neither rembg nor ONNX Runtime and does not need U2NET weights. A locked Windows x64 dry run of the foreground group selected rembg and ONNX Runtime without PyObjC or MLX. Windows hardware and the CUDA pipeline were not tested in this release.
- On the coffee and aloe inputs, Vision and U2NET masks overlap at **0.994** and **0.981** IoU respectively (alpha threshold 128). Both keep the cup and saucer and the individual aloe leaves. These are comparisons between engines, not accuracy scores against hand-labeled masks. Auto mode returned the exact original RGBA pixels for the robot.
- Evidence: `20261209/productization/vision-release/` under the existing evidence root. See `deps-diff.json`, the platform dry runs, and `float-masks-01/{mask-comparison.json,foreground-comparison.jpg}`. Reported hardware measurements used `run_checked.py` and the shared GPU lock. A helper's earlier unguarded exploratory call is excluded.
- Full default-settings generation on the main checkout with the native Vision coffee cutout: **158.90 s** from input to textured GLB, including **0.38 s** for foreground preparation; **8.03 GiB** process peak RSS. The exported GLB contains 1024×1024 base-color and metallic/roughness maps. No forbidden packages were present or imported and the native inpaint extension had no libtorch link. See `vision-release/coffee-main-full/report.json`. Locked regressions passed **135 host tests** and **34 standalone tests**. These timings are single-run observations.

## Torch branch review and remaining mesh quality work

The standalone coffee report records `Device(gpu, 0)`, no Torch imports, and MLX allocator peaks of 8,208.5 MiB for Shape and 17,435.1 MiB for Paint. Vision handles foreground extraction; remeshing and UV unwrapping still use CPU libraries.

- **Torch DiT (`0144bc0`):** generation now sets the denoiser to eval; the MoE route adds weighted expert results by row. Compared with the previous constructor on MPS (Torch 2.14.1, fp16, CPU fallback off, same aloe image and initial noise), the conditioner, 30-step final latents, decoded latents, and Shape GLB all matched byte for byte. GLB SHA-256: `93a356ef643fd171c9c42e0e60b3b8044ac1df3e9df9c2e049aa74b50dd9ec03`. This is inference correctness evidence, not a speedup or CUDA acceptance claim. Tests: 136 host and 34 standalone.
- **Historical branches:** `macos-shape-baseline@0277381` contains early Torch CPU/MPS GLBs, Blender files, and the earlier `macos-baseline@b0507d6` planning commit. `quality-shape-demo@698ef84` contains a recovery guide and historical notes, including two not present by name in the current handoff archive. Its full merge would conflict with two current roadmaps and empty an example PNG. Keep these archives separate from the runtime.
- **Next MLX quality check:** On the original aloe MLX Shape GLB, there were no open boundary edges; two edges had four incident faces. Two triangles each referenced one vertex twice. Excluding only those triangles in memory restored watertightness with the same vertices; the robot and coffee had no such triangles. The delivered GLBs are untouched. Validate the removal at the Shape export boundary on fresh runs before changing shipped geometry. This finding does not explain the broader leaf silhouette difference.

Raw comparison, mesh counts and guarded run outputs: `~/Github/hy3d-upgrade-evidence/20261209/branch-disposition-xKvtkd/` (measurement receipts in the sibling `20261208/` directory).
