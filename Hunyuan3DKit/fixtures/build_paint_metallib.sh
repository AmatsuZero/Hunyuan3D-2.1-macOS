#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: build_paint_metallib.sh <macos|iphoneos> [output]

Compile the Paint AOT Metal bundle from the checked-in MSL sources. The output
is a generated default.metallib and is intentionally ignored by git.
USAGE
  exit 2
}

[[ $# -ge 1 && $# -le 2 ]] || usage
platform=$1
case "$platform" in
  macos)
    sdk=macosx
    target=air64-apple-macos14.0
    ;;
  iphoneos)
    sdk=iphoneos
    target=air64-apple-ios17.0
    ;;
  *)
    usage
    ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
resources="$root/Sources/Hunyuan3DKit/Resources"
out=${2:-"$resources/default.metallib"}
mkdir -p "$(dirname "$out")"

metal=$(xcrun --find metal)
metallib=$(xcrun --find metallib)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hunyuan-paint-metal.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

sources=(
  rasterizer.metal
  ConditionRaster.metal
  NormPow.metal
  RoPE.metal
  ReferenceGelu.metal
)
air=()
for source in "${sources[@]}"; do
  input="$resources/$source"
  output="$tmp/${source%.metal}.air"
  "$metal" -c -target "$target" -I "$resources" -isysroot "$(xcrun --sdk "$sdk" --show-sdk-path)" \
    "$input" -o "$output"
  air+=("$output")
done

"$metallib" "${air[@]}" -o "$out"
printf 'Generated %s\n' "$out"
