# Paint dense projection K-order screen

Use the original `proj-in.safetensors` and `self-attention-output.safetensors`
fixtures from studies [88](../../../docs/research/apple-mobile-runtime/88-paint-spatial-proj-in-isolation-20270101.md)
and [95](../../../docs/research/apple-mobile-runtime/95-paint-self-attention-output-projection-20270102.md).
Keep each fixture paired with its saved Mac and iPhone replays.

Run the screen on a Mac with Metal and a Python environment containing MLX.
Run the comparison in the existing Python environment with NumPy and
safetensors. Use a new evidence directory and keep the source paths and hashes.

```sh
./run.sh "$MLX_PYTHON" "$NEW_EVIDENCE_DIR" "$PROJ_INPUT" "$ATTENTION_INPUT"
"$NUMPY_PYTHON" compare.py "$NEW_EVIDENCE_DIR" \
  --spatial "$PROJ_INPUT" "$PROJ_MAC" "$PROJ_IPHONE" \
  --attention "$ATTENTION_INPUT" "$ATTENTION_MAC" "$ATTENTION_IPHONE" \
  --prior-spatial-oracle "$PROJ_FP64_ROUNDED"
```

Each process runs one pre-import TF32 setting. The comparison checks the
complete variant matrix, bitwise FP16 differences, and an independent
FP64 projection rounded once to FP16. Saved iPhone results are references,
so matching them here does not verify a new device run.
