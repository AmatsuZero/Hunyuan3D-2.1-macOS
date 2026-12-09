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
| Aloe | 175.01 / 319.20 | 7.94 / 17.95 | 0.858–0.895 | Both captured the pot and thin leaves with different contours. The original MLX shape failed the watertightness check; see the [export fix and rerun](#standalone-shape-export). |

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
- **Original aloe diagnosis:** Two triangles each referenced one vertex twice. Two edges had four incident faces, with no open boundary edges. Excluding those triangles in memory restored watertightness; neither control had repeated-index triangles.

Raw comparison, mesh counts and guarded run outputs: `~/Github/hy3d-upgrade-evidence/20261209/branch-disposition-xKvtkd/` (measurement receipts in the sibling `20261208/` directory).

## Standalone Shape export

`dab7757` filters triangles that reference the same vertex twice after Trimesh merges coincident vertices. The export keeps the vertex buffer and all other face indices in order, including thin triangles. This happens after Shape inference and before remeshing. The historical GLBs and Torch path are unchanged.

The standalone CLI regenerated all three inputs at the original settings (background removal off, seed 42, 30 Shape and 15 Paint steps, octree 256). Reloading the exported Shape GLBs with mesh processing disabled gave:

| Input | Vertices | Faces, original → new | New Shape vs original | Wall time | Peak process RSS |
| --- | ---: | ---: | --- | ---: | ---: |
| Aloe | 143,455 | 286,920 → 286,918 | Only the two collapsed triangles were removed. | 169.98 s | 7.10 GiB |
| Robot | 277,668 | 555,568 → 555,568 | Byte-identical Shape GLB. | 172.03 s | 6.89 GiB |
| Coffee | 238,381 | 476,770 → 476,770 | Byte-identical Shape GLB. | 172.47 s | 6.85 GiB |

All three raw meshes are watertight: every edge has exactly two incident faces. Each final GLB includes 1024×1024 base-color and metallic/roughness textures. Each run recorded `Device(gpu, 0)`, MLX allocator peaks of 8,208.5 / 17,435.1 MiB (Shape / Paint), no Torch packages or imports, and no libtorch linkage. The guarded host suite passed 138 tests; the standalone suite passed 36.

**Aloe contours:** The raw Shape silhouette before and after the fix matches pixel for pixel at four fixed orthographic views (512×512). Comparing the fresh MLX and archived Torch raw shapes in the same coordinate frame gives IoU 0.964–0.990, with visible differences along several leaf edges. This measures geometry before remeshing and texturing. It is a separate measure from the colored preview IoU above and has no ground-truth shape.

**Paint reproducibility:** The decoded previews and both embedded textures for aloe and coffee matched the archived MLX runs pixel for pixel. For the robot, a fresh run of pre-fix `d5ca315` and the fixed version in the same interpreter produced identical Shape GLBs, remeshed geometry and UVs, but their previews differed (mean 0.241/255; peak 87/255). Repeatedly rendering the **same in-memory robot mesh on pre-fix main**, without running Shape or Paint, yielded two sets of conditioning images over 12 trials. They differed in three pixels of the rear normal map (maximum channel difference 2/255). All six position images matched. The historical 32/255 PNG peak limit was not relaxed; the Shape acceptance here does not establish pixel-exact Paint parity.

Replaying those two saved inputs through **pre-fix Paint** with identical weights, seed and settings reproduced all 12 generated images from the pre-fix run with one input, and all 12 from the fixed run with the other (exact decoded RGB). This isolates the observed robot variation to the conditioning render, independently of Shape export. See the [Metal fix and repeatability checks](#standalone-metal-depth-ties) below.

Evidence: `~/Github/hy3d-upgrade-evidence/20261209/shape-topology-ofSVr6/` contains the GLBs, per-input `comparison.json`, decoded texture comparison, `aloe-raw-silhouettes.{json,png}` and `robot-condition-replay.json`. Guard receipts and logs are under `20261208/topology-ofSVr6-*`.

## Standalone Metal depth ties

When several triangles cover a pixel at the same nearest quantized depth, standalone Metal now uses a 32-bit atomic minimum to select the lowest 1-based face ID. Previously the result depended on which GPU thread wrote last. The Torch wrapper keeps its original assignment kernel. A depth-prior fixture exercised both public wrappers and produced the same face IDs and barycentrics where the winning depth was unique.

| Check | Result on the M5 Pro |
| --- | --- |
| 513 coplanar triangles, eight runs | Old main selected IDs 193, 225 or 449 at the center. Standalone now selects ID 1 for all 288 covered pixels every time. Moving face 513 closer makes it win all 288 pixels. Background and barycentrics passed. |
| Conditioning images from frozen meshes | On old main the robot yielded two sets over 12 runs; with the fix all 12 matched the same archived set. Only three pixels in the rear normal map differed from the other set (peak 2/255). Coffee and aloe each matched the old render in three of three runs. |
| Coffee and aloe texture export | Replaying their saved Paint views through the new bake and export reproduced both embedded textures and the four-view preview pixel for pixel. These were bake replays, not new diffusion runs. |
| Archived Torch renderer fixture (R6) | All six normal and position images matched exactly; alpha coverage matched and bake-mask IoU was 1.0. Baked albedo / metallic-roughness NRMSE was 4.60e-8 / 5.30e-8; after inpaint it was 0.00631 / 0.00967. |

Two separate standalone CLI processes generated the robot from the original input (seed 42, 30 Shape / 15 Paint steps, foreground off) in **155.33 s** and **161.22 s**, with peak process RSS **6.69 GiB** and **7.58 GiB**. Both reported `Device(gpu, 0)`, with no Torch packages, imports or libtorch linkage. Their Shape files and the binary chunks of the textured GLBs matched byte for byte. All 12 decoded Paint views, both embedded 1024×1024 textures and the four-view preview matched pixel for pixel. The only difference between the final GLBs was the output-specific source OBJ path in `meshes[0].extras.file_path`.

The resulting views and materials also match the archived `robot-before` variant exactly. The other historical variant still differs (preview peak 87/255). This test establishes reproducibility for this input, configuration and machine; it does not establish pixel parity between the two backends or change the existing operator gates.

The GPU preflight and exclusive lock covered the hardware comparisons and both test suites (139 host, 37 standalone). Evidence: `~/Github/hy3d-upgrade-evidence/20261209/metal-ties-Q5rvRG/`; guard receipts and logs: `20261208/metal-ties-Q5rvRG-*`.

## Portable standalone GLB

The standalone exporter removes the source OBJ's absolute `file_path` from scene and mesh metadata immediately before writing the textured GLB. It retains the filename, other metadata, geometry and PBR materials. The default Torch exporter still emits its original metadata.

Two independent processes re-exported the robot OBJ, MTL and three texture files from the preceding runs under different directories. With the previous exporter the GLB hashes differed. With the portable exporter both **3,032,316-byte** files had SHA-256 `cb0b4324bf88a3aeea01c8573c0c4a0e324ce0285879e5261026fa6f5abb4932`. Compared with the archived GLBs, the binary chunks and every JSON field other than the source path matched. The default exporter also reproduced the old file byte for byte when given the same source path.

A fresh standalone CLI run from the original robot image (seed 42, 30 Shape / 15 Paint steps, no cutout) produced the same whole-file hash as both re-exports. The Shape GLB, all 12 decoded Paint views and four-view preview also matched the previous run. Wall time was 144.71 s and peak process RSS was 6.51 GiB on the M5 Pro. The runtime reported `Device(gpu, 0)`, no Torch packages or imports and no libtorch linkage.

The R6 renderer run retained the same parity metrics and identical geometry and texture bytes as the previous phase. The original R7 Shape and textured GLBs still match their delivery hashes. Regression tests passed: 143 in the host environment and 41 in the standalone environment. Evidence: `~/Github/hy3d-upgrade-evidence/20261209/portable-glb-P8pWYU/` (`baseline.json`, `fixed.json`, `legacy-default.json`, `r6-and-originals.json`, `cli-verified.json`); GPU preflight receipts are under `20261208/portable-glb-P8pWYU-*`.
