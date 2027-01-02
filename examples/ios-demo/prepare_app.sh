#!/usr/bin/env bash
set -euo pipefail

# Injects the iOS Paint metallib into an unsigned iphoneos Hunyuan3DDemo.app
# before code signing, matching Hunyuan3DKit's EMBED_FRAMEWORK_CONTRACT.md.
if [[ $# -ne 2 ]]; then
    echo "Usage: prepare_app.sh UNSIGNED_IPHONEOS_APP OUTPUT_APP" >&2
    exit 1
fi

input="$1"
output="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kit_bundle="Hunyuan3DKit_Hunyuan3DKit.bundle"

[[ -d "$input/$kit_bundle" ]] || { echo "Missing $kit_bundle in $input" >&2; exit 1; }
[[ ! -e "$output" ]] || { echo "Output already exists: $output" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

bash "$root/Hunyuan3DKit/fixtures/build_paint_metallib.sh" iphoneos "$work/default.metallib"
ditto "$input" "$work/Hunyuan3DDemo.app"
rm -f "$work/Hunyuan3DDemo.app/$kit_bundle/Resources/default.metallib"
cp -p "$work/default.metallib" "$work/Hunyuan3DDemo.app/$kit_bundle/default.metallib"
mv "$work/Hunyuan3DDemo.app" "$output"
shasum -a 256 "$output/$kit_bundle/default.metallib"
echo "Prepared unsigned Hunyuan3DDemo app: $output"
