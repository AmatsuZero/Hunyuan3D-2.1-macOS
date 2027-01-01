# Frozen Paint self-attention output projection

From the Robot step 4, branch 2 captures in study 94, extract identical
attention outputs and the dense output projection weights. The tool refuses
to proceed if the two attention outputs differ by even one FP16 bit.

```sh
python compare.py extract MAC_CAPTURE IPHONE_CAPTURE INNER_UNET NEW_FIXTURE_DIR
BlockParity --paint-self-attention-output-frozen \
  NEW_FIXTURE_DIR/self-attention-output.safetensors MAC_REPLAY.safetensors
python compare.py compare NEW_FIXTURE_DIR/graph-outputs.safetensors \
  MAC_REPLAY.safetensors IPHONE_REPLAY.safetensors NEW_REPORT.json
```

For iPhone, stage only `self-attention-output.safetensors` in the signed
MemoryProbe's `Documents/paint-self-attention-output-frozen-UUID/fixture/`
directory and launch it with `UUID --probe-paint-self-attention-output-frozen`.
Read back the staged input and compare its SHA-256 before launch. On success
collect `receipt.json`, `telemetry.jsonl`, and
`output/self-attention-output.safetensors` from the UUID directory.

Each replay emits fused FP16, split bias FP16, and fused FP32 cast to FP16.
Compare each against its own device's in-graph result as well as the other device.
This runs the projection only, without a Paint model load or changes to Quality.
