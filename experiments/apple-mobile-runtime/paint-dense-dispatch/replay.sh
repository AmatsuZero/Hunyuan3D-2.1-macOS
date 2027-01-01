#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo "Usage: replay.sh native|steel-fp16|steel-fp32 BLOCKPARITY NEW_DIR COMMAND [ARGS...]" >&2
    exit 64
fi
variant=$1 binary=$2 directory=$3 command=$4
shift 4
[[ -x "$binary" && ! -e "$directory" ]] || exit 65
case "$command" in
    --paint-spatial-proj-in-frozen|--paint-self-attention-output-frozen)
        [[ $# -eq 1 && -f "$1" ]] || exit 65
        args=("$1" "$directory/output.safetensors")
        ;;
    --paint-denoise-frozen)
        [[ $# -eq 4 ]] || exit 65
        for f in "$@"; do [[ -f "$f" ]] || exit 65; done
        args=("$1" "$2" "$3" "$directory/output.safetensors" "$4"
              --stream-inner-weights --step=4 --trace-first-spatial)
        ;;
    *) exit 64 ;;
esac
unset HY3D_DIAG_NO_NAX_ADDMM HY3D_DIAG_WIDE_PAINT_DENSE
export MLX_ENABLE_TF32=0 MLX_CONV_WINOGRAD=0 HY3D_DIAG_ADDMM_DISPATCH=1
case "$variant" in
    native) ;;
    steel-fp16) export HY3D_DIAG_NO_NAX_ADDMM=1 ;;
    steel-fp32) export HY3D_DIAG_WIDE_PAINT_DENSE=1 ;;
    *) exit 64 ;;
esac
mkdir "$directory"
printf '%q ' "$binary" "$command" "${args[@]}" > "$directory/command.txt"
printf '\n' >> "$directory/command.txt"
set +e
if [[ -n "${GPU_GUARD:-}" ]]; then
    guard_dir=$(cd "$(dirname "$GPU_GUARD")" && pwd -P)
    tag="paint-dense-dispatch-$(uuidgen)"
    "$GPU_GUARD" "$tag" "$binary" "$command" "${args[@]}" \
        > "$directory/driver.log" 2>&1
    code=$?
    for ext in log run.json; do
        if [[ -f "$guard_dir/$tag.$ext" ]]; then
            cp "$guard_dir/$tag.$ext" "$directory/guard.$ext" || code=74
        fi
    done
else
    "$binary" "$command" "${args[@]}" > "$directory/telemetry.jsonl" 2> "$directory/dispatch.log"
    code=$?
fi
set -e
printf '%s\n' "$code" > "$directory/exit.txt"
exit "$code"
