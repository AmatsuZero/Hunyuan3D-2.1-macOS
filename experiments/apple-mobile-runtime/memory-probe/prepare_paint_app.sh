#!/usr/bin/env bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 2 ]] || fail 'Usage: prepare_paint_app.sh UNSIGNED_IPHONEOS_APP NEW_OUTPUT_APP'

input=$1
output=$2
[[ "$input" == *.app && -d "$input" && -f "$input/Info.plist" ]] || fail 'Expected an unsigned iPhoneOS .app as input'
[[ "$output" == *.app && ! -e "$output" && ! -L "$output" ]] || fail 'Output must be a new .app path'
[[ ! -e "$input/_CodeSignature" && ! -e "$input/embedded.mobileprovision" ]] || fail 'Package the app before signing'
[[ "$(/usr/libexec/PlistBuddy -c 'Print :DTPlatformName' "$input/Info.plist")" == iphoneos ]] || fail 'Expected an iphoneos build'

kit_bundle=Hunyuan3DKit_Hunyuan3DKit.bundle
mlx_lib=mlx-swift_Cmlx.bundle/default.metallib
[[ -d "$input/$kit_bundle" ]] || fail 'Missing Hunyuan3DKit resource bundle'
[[ -s "$input/$mlx_lib" ]] || fail 'Missing the original MLX Metal library'

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
# The Paint library is compiled from the kit sources, with no MLX sources added.
unset MLX_METAL_ROOT
parent=$(cd "$(dirname "$output")" && pwd)
output="$parent/$(basename "$output")"
work=$(mktemp -d "$parent/.paint-app.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
bash "$root/Hunyuan3DKit/fixtures/build_paint_metallib.sh" iphoneos "$work/paint.metallib"

# Check the compiled library, including the condition pass that first loads it.
strings "$work/paint.metallib" > "$work/functions.txt"
for prefix in '' condition_; do
    for kernel in rasterize_depth assign_faces_tiebreak compute_barycentric; do
        grep -Fxq "$prefix$kernel" "$work/functions.txt" || fail "Paint library is missing $prefix$kernel"
    done
done

ditto "$input" "$work/MemoryProbe.app"
paint_lib="$kit_bundle/default.metallib"
if [[ -e "$work/MemoryProbe.app/$kit_bundle/Resources/default.metallib" || -L "$work/MemoryProbe.app/$kit_bundle/Resources/default.metallib" ]]; then
    printf 'Removing stale nested Resources/default.metallib from %s\n' "$kit_bundle" >&2
    rm -f "$work/MemoryProbe.app/$kit_bundle/Resources/default.metallib"
fi
cp -p "$work/paint.metallib" "$work/MemoryProbe.app/$paint_lib"
cmp "$input/$mlx_lib" "$work/MemoryProbe.app/$mlx_lib"
if cmp -s "$work/MemoryProbe.app/$paint_lib" "$work/MemoryProbe.app/$mlx_lib"; then
    fail 'Expected distinct Paint and MLX Metal libraries'
fi

mv -n "$work/MemoryProbe.app" "$output"
[[ ! -e "$work/MemoryProbe.app" ]] || fail 'Output appeared while packaging'
shasum -a 256 "$output/$paint_lib" "$output/$mlx_lib"
printf 'Prepared unsigned Paint app: %s\n' "$output"
