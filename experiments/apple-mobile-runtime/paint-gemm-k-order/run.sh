#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: run.sh MLX_PYTHON NEW_EVIDENCE_DIR PROJ_IN_FIXTURE ATTENTION_FIXTURE" >&2
    exit 64
fi
python=$1
out=$2
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -- "$out"
for tf32 in 0 1; do
    MLX_ENABLE_TF32="$tf32" PYTHONDONTWRITEBYTECODE=1 "$python" "$here/run.py" "$3" "$out/proj-in-tf32-$tf32"
    MLX_ENABLE_TF32="$tf32" PYTHONDONTWRITEBYTECODE=1 "$python" "$here/run.py" "$4" "$out/self-attention-output-tf32-$tf32"
done
