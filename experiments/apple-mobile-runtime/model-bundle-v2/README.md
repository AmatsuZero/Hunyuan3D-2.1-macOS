# Mobile Model Bundle v2

Run the offline converter with MLX on macOS. All inputs are existing local weights. The output directory must be new and outside the shared artifacts directory. The converter opens source payloads read-only and writes a manifest after the selected components have been written and their Safetensors headers checked.

```sh
python experiments/apple-mobile-runtime/model-bundle-v2/convert.py \
  --artifacts artifacts --output /tmp/hunyuan-mobile-bundle-v2
```

Use one or more `--component` flags to choose a subset and `--device gpu` to opt into GPU conversion. Keep the source DINO config with its variant. The manifest records byte sizes, content hashes, preserved source metadata, the list of quantized module prefixes and a producer version for diagnostics. Compatibility is declared using format/version and the `mlx-affine-v1` encoding. It has no MLX patch-version requirement. Shape DiT preserves `t_embedder`, `x_embedder`, `final_layer` and the MoE gate in FP16. The lean reference bundles use the existing filtered tensor list and keep or cast the weights to the selected precision.

The optional `producer.device` records where conversion ran. CPU and GPU affine
packing can yield different weights from the same FP16 source. To compare two
implementations, reuse the same payload and verify its SHA-256. Older manifests
without this field remain readable.

The manifest precision describes the default dense dtype. The DINO position embedding stays FP32 for interpolation, and packed layer tensors use their declared uint32 storage and FP16 affine parameters. Consumers read the actual tensor dtypes from Safetensors.

The offline verifier binds each component ID to its source, precision and quantization settings. It recomputes eligible Linear modules from the source shapes and requires each prefix exactly once. Bundle payloads and configs must be direct children of the bundle directory. Both DINO Giant variants require a config matching the source `config.json`. Run the declaration and tampering tests without MLX or model weights using `python -B experiments/apple-mobile-runtime/model-bundle-v2/test_contract.py`.

For Shape Only Alpha, explicitly select the three runtime components. The default command above still builds the six prototype variants.

```sh
python experiments/apple-mobile-runtime/model-bundle-v2/convert.py \
  --artifacts artifacts --output /tmp/hunyuan-shape-alpha-v2 \
  --component shape-conditioner-dinov2l-float16 \
  --component shape-dit-q8-blocks-only \
  --component shape-vae-decoder-float16
python experiments/apple-mobile-runtime/model-bundle-v2/verify.py \
  /tmp/hunyuan-shape-alpha-v2 --artifacts artifacts
```

The Shape conditioner keeps its embedded `dinov2_config_json` and FP32 position embeddings. The Shape VAE decoder uses FP16 weights and retains its architecture metadata. Both read the existing standalone MLX bundles and are recorded as dense components in the v2 manifest.

For a Paint Inner UNet diagnostic bundle, select the transformer-only q8 variant explicitly.

```sh
python experiments/apple-mobile-runtime/model-bundle-v2/convert.py \
  --artifacts artifacts --output /tmp/hunyuan-paint-inner-v2 \
  --component paint-inner-q8-transformers
python experiments/apple-mobile-runtime/model-bundle-v2/verify.py \
  /tmp/hunyuan-paint-inner-v2 --artifacts artifacts
```

The source is `mlx-bundles/paint/paint-inner-unet-fp16.safetensors` with schema `hy3d-inner-unet-mlx-v1` and 1,054 FP16 tensors. The converter packs 480 two-dimensional `.weight` tensors under `.attentions.` or `mid_attn.` using affine q8 with groups of 64. Time projections, convolutions, normalization and ordinary biases stay FP16. The 2,014-tensor payload uses the shared v2 metadata and records the original schema in `source_schema`. The verifier checks all module paths against the dense source and runs a single Linear smoke test. Full Paint trajectory and PBR quality require separate evaluation.

The [manifest schema](manifest.schema.json) validates component structure. A packed layer stores its original `.weight` key as uint32 plus `.scales` and `.biases`; a linear layer's original `.bias` stays separate. Existing Python loaders continue to use the original bundles. A v2 consumer needs to select a kernel by format and validate the requested component, checksum and supported group size before use.

**Verified**. Six actual payloads were written outside the repository, with measured hashes and sizes in the manifest (`real-manifest.json` in the research worktree) and conversion log (`conversion.log` in the research worktree). This prototype uses one Safetensors file per component. Per-layer/multi-shard streaming, mobile download and interrupted-update recovery remain separate acceptance work. Treat the measured payloads as local artifacts subject to the original model license.

**Verified**. All six payloads reloaded. The verifier checks source digests, payload digests, tensor keys and shapes, dtype and affine sidecar layouts. Dense checks matched the appropriately cast source tensors. The CPU packed Linear checks returned NRMSE 0.00713 for DINO q8, 0.00667 for Shape q8 and 0.11743 for Shape q4. These checks use one representative layer per component. See reload receipts (`reload-01.jsonl` in the research worktree) and the downstream quality evidence (`../round2-quantization/README.md` in the research worktree).

```sh
python experiments/apple-mobile-runtime/model-bundle-v2/verify.py \
  /tmp/hunyuan-mobile-bundle-v2 --artifacts artifacts
```
