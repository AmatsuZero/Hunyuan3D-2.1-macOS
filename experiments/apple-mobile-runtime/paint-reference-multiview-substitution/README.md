# Reference / Multiview delta substitution

`compare.py` keeps the next controlled experiment small. It extracts only the
two FP16 deltas from the PR #132 Mac trace and checks four same-candidate iPhone
16 Pro Max frozen-step runs:

```sh
.venv/bin/python compare.py donor \
  --mode both \
  --prior-mac ../evidence/paint-reference-multiview-15A28E1F-F00B-4905-904F-BC0FB12AFE48/mac-trace-9B6F62A2-E068-4830-B5BA-4387F169EC26 \
  --output /tmp/reference-multiview-deltas.safetensors

.venv/bin/python compare.py compare \
  --prior-mac <PR-132-MAC-TRACE> --prior-iphone <PR-132-IPHONE-TRACE> \
  --control <CURRENT-CONTROL> --reference <REFERENCE-DONOR-RUN> \
  --multiview <MULTIVIEW-DONOR-RUN> --both <BOTH-DONOR-RUN> \
  --output <NEW-COMPARISON.json>
```

The donor file has exactly `reference_attention_delta` and
`multiview_attention_delta`, both finite FP16 `[12,4096,320]` tensors. The
comparator requires each substituted run to expose the consumed tensor under
`first_spatial_all.branch_2.down_0_0_0.<name>_consumed`, and verifies the
fixture hash, donor hash, existing spatial/QKV donor consumption, three CFG
branch completions, no memory warning, and zero MLX cache after release. It
reports bitwise donor consumption and `guided_4` / `noise_4` NRMSE and cosine.

This is a frozen-step diagnostic. It does not claim full 15-step or PBR
acceptance.
