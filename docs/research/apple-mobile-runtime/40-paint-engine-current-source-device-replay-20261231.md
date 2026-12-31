# Current-source Paint Engine device replay: iPhone 16 Pro Max

Date: 2026-12-31 18:39 CST  
Classification: **Verified** for execution, telemetry, export structure and coverage; **Verified** that strict q8 cross-host numerical parity remains failed.

## Result

The current checkout (`f2e5951781c640601492c6fcf7bf58af17ad161f`) was built, personally signed and installed as `org.hunyuan3d.experiments.MemoryProbe.personal` on the physical iPhone 16 Pro Max (`00008140-0008703436D3001C`). The replay used a new run UUID `C9BA57BD-9D3B-48BA-9E02-AC0FC892D324` and completed with:

```json
{"reason":"completed","status":"success"}
```

The recovered output contains `paint.glb`, `albedo.rgb8`, `material.rgb8`, `coverage.u8`, `conditions.safetensors`, `diffusion-output.safetensors` and `trajectory.safetensors`. The raw remote directory was copied without overwriting earlier evidence into:

`experiments/apple-mobile-runtime/evidence/paint-engine-current-source-device-BAF55054-DF09-4CD0-A40B-45147369AB98/recovered-device-copy-C9BA57BD-9D3B-48BA-9E02-AC0FC892D324/`

## Telemetry

- **Verified**: 23,023 telemetry samples.
- **Verified**: 1,108.726 seconds end-to-end.
- **Verified**: peak sampled XNU `phys_footprint` 2,615.83 MiB.
- **Verified**: peak MLX bytes 2,341.55 MiB.
- **Verified**: minimum `osProcAvailableMiB` 3,527.86 MiB.
- **Verified**: thermal states were `nominal`, `fair`, and `serious`; no memory warning was recorded.
- **Verified**: released footprint 388.53 MiB and released MLX cache 0 bytes.

## Export and coverage

The independent structure check passed:

- ordered geometry exact: `true`
- ordered UV exact: `true`
- embedded albedo exact: `true`
- embedded metallic/roughness exact: `true`
- coverage IoU against the preserved macOS reference: `0.9999990920411506`

The output GLB SHA-256 is `383b4377b3bb661c80c08e53652c9d35e31996aebb4d5b5374ca9dc69f89f8b5`. These checks establish a successful current-source device export and do not establish numerical Quality parity.

## Numerical boundary

The same q8 macOS Robot output was used for a cross-host Swift comparison. Initial latent channels were bitwise identical. The first recorded failed condition was `up_3_2_0`; trajectory maximum NRMSE was `0.0381421511`, minimum cosine `0.9992724624`, and final latent NRMSE/cosine were `0.0173470242` / `0.9998495319`. The strict trajectory gate therefore remains failed. This is consistent with the existing q8 policy: **q8 stays opt-in and must not become the default Quality strategy**.

The comparison does not isolate whether the remaining error is caused by q8 precision, device math, or an interaction between them. The current dense macOS baseline drift remains a separate **Hypothesis** whose first strict historical mismatch is `guided_11`.

## Evidence and commands

- Receipt: `.../recovered-device-copy-C9BA57BD-9D3B-48BA-9E02-AC0FC892D324/receipt.json`
- Telemetry: `.../recovered-device-copy-C9BA57BD-9D3B-48BA-9E02-AC0FC892D324/telemetry.jsonl`
- Original copy log and exit: `devicectl-copy-from-C9BA57BD-9D3B-48BA-9E02-AC0FC892D324.log`, `.exit`
- Cross-host comparison: `current-device-vs-matched-mac-q8-compare.json`
- Structure and coverage check: `current-device-structure-verify.json`
- Output hashes are recorded in the same evidence directory.

No model weights under `./artifacts` and no macOS default Python/MLX inference entry were modified. No temporary evidence was deleted.
