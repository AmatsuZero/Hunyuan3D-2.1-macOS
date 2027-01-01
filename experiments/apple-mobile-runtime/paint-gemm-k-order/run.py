"""Mac GPU projection screen, isolated from production."""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

fixture, output = map(Path, sys.argv[1:])
output.mkdir(exist_ok=False)
if mx.default_device() != mx.gpu or not mx.metal.is_available():
    raise RuntimeError("This experiment requires the Metal GPU")
values = mx.load(str(fixture))
lanes = {"spatial": ("norm", "weight", "bias")} if "norm" in values else {
    lane: (f"{lane}.attention", f"{lane}.weight", f"{lane}.bias")
    for lane in ("albedo", "material")
}
if set(values) != {key for keys in lanes.values() for key in keys}:
    raise ValueError("Unexpected projection fixture keys")
report = {"mlx": mx.__version__, "device": str(mx.default_device()), "tf32": os.environ["MLX_ENABLE_TF32"], "lanes": {}}
for lane, keys in lanes.items():
    x, weight, bias = (values[key] for key in keys)
    if x.shape[-1] != 320 or weight.shape != (320, 320) or bias.shape != (320,) or any(a.dtype != mx.float16 for a in (x, weight, bias)):
        raise ValueError(f"Unexpected FP16 fixture: {lane}")
    wide_x, wide_w, wide_b = (a.astype(mx.float32) for a in (x, weight, bias))
    mx.eval(wide_x, wide_w, wide_b)
    report["lanes"][lane] = {"shape": list(x.shape), "seconds": {}}

    def write(name, value):
        started = time.perf_counter()
        mx.eval(value)
        report["lanes"][lane]["seconds"][name] = time.perf_counter() - started
        mx.save_safetensors(str(output / f"{lane}-{name}.safetensors"), {"output": value})

    write("native", mx.addmm(bias, x, weight.T))
    write("full-wide", mx.addmm(wide_b, wide_x, wide_w.T).astype(mx.float16))
    for chunk in (16, 32, 64, 80, 160):
        for reverse in (False, True):
            starts = range(0, 320, chunk)
            acc = None
            for k in reversed(starts) if reverse else starts:
                # Weights are [out, K]. Slice K, retain all output channels.
                part = mx.matmul(wide_x[..., k:k+chunk], wide_w[:, k:k+chunk].T)
                acc = part if acc is None else acc + part
                mx.eval(acc)
            write(f"k{chunk}-{int(reverse)}", (acc + wide_b).astype(mx.float16))
(output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
