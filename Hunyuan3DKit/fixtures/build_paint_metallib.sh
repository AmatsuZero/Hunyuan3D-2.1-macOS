#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: build_paint_metallib.sh <macos|iphoneos> [output]

Compile the Paint AOT Metal bundle from the checked-in MSL sources. The output
is a generated default.metallib and is intentionally ignored by git.

When xcrun cannot resolve Apple's installed MetalToolchain cryptex, set
METAL_TOOL and METALLIB_TOOL to the absolute tool paths.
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

resolve_tool() {
  local name=$1
  local override=${2:-}
  local env_name
  case "$name" in
    metal) env_name=METAL_TOOL ;;
    metallib) env_name=METALLIB_TOOL ;;
    *) env_name=METAL_TOOL ;;
  esac
  if [[ -n "$override" ]]; then
    [[ -x "$override" ]] || {
      echo "Configured $name is not executable: $override" >&2
      exit 1
    }
    printf '%s\n' "$override"
    return
  fi
  local resolved
  if ! resolved=$(xcrun --find "$name" 2>/dev/null); then
    echo "Apple MetalToolchain is unavailable: xcrun cannot resolve $name" >&2
    echo "Install the MetalToolchain component or set $env_name to an executable path." >&2
    exit 1
  fi
  [[ -x "$resolved" ]] || {
    echo "xcrun resolved a non-executable $name path: $resolved" >&2
    exit 1
  }
  printf '%s\n' "$resolved"
}

metal=$(resolve_tool metal "${METAL_TOOL:-}")
metallib=$(resolve_tool metallib "${METALLIB_TOOL:-}")
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hunyuan-paint-metal.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
module_cache="$tmp/module-cache"
mkdir -p "$module_cache"

sources=(
  "$resources/rasterizer.metal"
  "$resources/ConditionRaster.metal"
  "$resources/NormPow.metal"
  "$resources/RoPE.metal"
  "$resources/ReferenceGelu.metal"
)
includes=("$resources")
if [[ -n "${MLX_METAL_ROOT:-}" ]]; then
  [[ -d "$MLX_METAL_ROOT" ]] || { echo "Missing MLX Metal source root: $MLX_METAL_ROOT" >&2; exit 1; }
  while IFS= read -r source; do
    sources+=("$source")
  done < <(find "$MLX_METAL_ROOT" -name '*.metal' -type f | sort)
  includes+=("$MLX_METAL_ROOT")
fi
air=()
for source in "${sources[@]}"; do
  name=$(basename "${source%.metal}")
  output="$tmp/${#air[@]}-${name}.air"
  include_args=()
  for include in "${includes[@]}"; do
    include_args+=("-I" "$include")
  done
  # Match MLX's upstream arithmetic for LayerNorm and the custom Paint math kernels.
  if [[ "$source" == "$resources/NormPow.metal" ||
        "$source" == "$resources/RoPE.metal" ||
        "$source" == "$resources/ReferenceGelu.metal" ||
        ( -n "${MLX_METAL_ROOT:-}" && "$source" == "$MLX_METAL_ROOT/layer_norm.metal" ) ]]; then
    include_args+=(-fno-fast-math)
  fi
  "$metal" -c -target "$target" "${include_args[@]}" -isysroot "$(xcrun --sdk "$sdk" --show-sdk-path)" \
    "-fmodules-cache-path=$module_cache" \
    "$source" -o "$output"
  air+=("$output")
done

"$metallib" "${air[@]}" -o "$out"
printf 'Generated %s\n' "$out"
