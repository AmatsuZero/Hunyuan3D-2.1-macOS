#!/usr/bin/env bash
set -eo pipefail

if [[ $# != 9 || $1 == --help ]]; then
    echo "Usage: replay.sh BLOCKPARITY EVIDENCE GPU_GUARD WEIGHT SCHEDULER PLAIN_CONDITIONS PLAIN_TRAJECTORY MATCHED_FIXTURE FAMILY" >&2
    echo "FAMILY: plain (four variants), matched (two variants), all" >&2
    [[ $1 == --help ]] && exit 0
    exit 64
fi
binary=$1 evidence=$2 guard=$3 weight=$4 scheduler=$5 conditions=$6 trajectory=$7 matched=$8 family=$9
[[ -x "$binary" && -d "$evidence" && -x "$guard" && -f "$weight" && -f "$scheduler" ]] || exit 65
guard_root=$(cd "$(dirname "$guard")" && pwd -P)
run() {
    local name=$1 fixture_input=$2 fixture_trajectory=$3; shift 3
    local tag="paint-matmul-$(uuidgen)"
    local out="$evidence/$name-$tag" envs=()
    [[ $name == addmm || $name == both ]] && envs+=(HY3D_DIAG_NO_NAX_ADDMM=1)
    [[ $name == matmul || $name == both || $name == matched-matmul ]] && envs+=(HY3D_DIAG_NO_NAX_MATMUL=1)
    mkdir "$out"
    local cmd=(/usr/bin/env -u HY3D_DIAG_WIDE_PAINT_DENSE -u HY3D_DIAG_NO_NAX_ADDMM
        -u HY3D_DIAG_NO_NAX_MATMUL -u HY3D_PAINT_DIAGNOSTIC_DIR MLX_CONV_WINOGRAD=0 MLX_ENABLE_TF32=0
        HY3D_DIAG_ADDMM_DISPATCH=1 "${envs[@]}" "$binary" --paint-denoise-frozen
        "$fixture_input" "$weight" "$scheduler" "$out/frozen-step.safetensors" "$fixture_trajectory"
        --stream-inner-weights --step=4 "$@")
    printf '%q ' "${cmd[@]}" > "$out/command.txt"
    printf '\n' >> "$out/command.txt"

    local code=0
    "$guard" "$tag" "${cmd[@]}" > "$out/driver.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$out/exit.txt"
    [[ ! -f "$guard_root/$tag.log" ]] || cp "$guard_root/$tag.log" "$out/dispatch.log"
    [[ ! -f "$guard_root/$tag.run.json" ]] || cp "$guard_root/$tag.run.json" "$out/guard.run.json"
    [[ $code == 0 && -f "$out/dispatch.log" && -f "$out/guard.run.json" ]]
}

case $family in plain|matched|all) ;; *) exit 64 ;; esac
if [[ $family != matched ]]; then
    [[ -f "$conditions" && -f "$trajectory" ]] || exit 65
    for variant in native addmm matmul both; do
        run "$variant" "$conditions" "$trajectory" --trace-first-spatial
    done
fi
if [[ $family != plain ]]; then
    matched=$(cd "$matched" && pwd -P)
    for f in conditions.safetensors frozen-trajectory.safetensors first-spatial-proj-in.safetensors; do
        [[ -f "$matched/$f" ]] || exit 65
    done
    for variant in matched-native matched-matmul; do
        run "$variant" "$matched/conditions.safetensors" "$matched/frozen-trajectory.safetensors" \
            --trace-first-spatial-transformer=2 "--substitute-first-spatial-proj-in=$matched/first-spatial-proj-in.safetensors"
    done
fi
