#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: build_blockparity_local.sh <macos|iphoneos> [output]

Build BlockParity with local mlx-swift and swift-numerics checkouts. The
temporary path-dependency manifest is removed when the command exits.

Environment overrides:
  MLX_SWIFT_CHECKOUT     mlx-swift 0.33.1 checkout
  SWIFT_NUMERICS_CHECKOUT swift-numerics 1.1.1 checkout
  SWIFT_TOOLCHAIN        optional absolute Swift toolchain path. This controls
                         Swift compiler discovery and does not replace Xcode's
                         Metal compiler registration.
USAGE
  exit 2
}

[[ $# -ge 1 && $# -le 2 ]] || usage
platform=$1
case "$platform" in
  macos)
    sdk=macosx
    triple=arm64-apple-macos14.0
    configuration=debug
    ;;
  iphoneos)
    sdk=iphoneos
    triple=arm64-apple-ios17.0
    configuration=debug
    ;;
  *)
    usage
    ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mlx_checkout=${MLX_SWIFT_CHECKOUT:-"$HOME/Library/Caches/org.swift.swiftpm/checkouts/mlx-swift"}
numerics_checkout=${SWIFT_NUMERICS_CHECKOUT:-"$HOME/Library/Caches/org.swift.swiftpm/checkouts/swift-numerics"}
[[ -f "$mlx_checkout/Package.swift" ]] || { echo "Missing mlx-swift checkout: $mlx_checkout" >&2; exit 1; }
[[ -f "$numerics_checkout/Package.swift" ]] || { echo "Missing swift-numerics checkout: $numerics_checkout" >&2; exit 1; }

tmp=$(mktemp -d "${TMPDIR:-/tmp}/hunyuan-blockparity-local.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
package="$tmp/package"
mlx="$tmp/mlx-swift"
mkdir -p "$package" "$mlx"
export SWIFTPM_MODULECACHE_OVERRIDE="${SWIFTPM_MODULECACHE_OVERRIDE:-$tmp/module-cache}"
swift_toolchain=${SWIFT_TOOLCHAIN:-}
swift_toolchain_args=()
if [[ -n "$swift_toolchain" ]]; then
  swift_toolchain_args+=(--toolchain "$swift_toolchain")
fi

for entry in "$mlx_checkout"/* "$mlx_checkout"/.[!.]*; do
  [[ -e "$entry" ]] || continue
  name=$(basename "$entry")
  [[ "$name" == ".git" || "$name" == "Package.swift" ]] && continue
  ln -s "$entry" "$mlx/$name"
done
sed \
  -e "s|\.package(url: \"https://github.com/apple/swift-numerics\", from: \"1.0.0\")|.package(path: \"$numerics_checkout\")|" \
  -e '/\.package(url: "https:\/\/github.com\/apple\/swift-docc-plugin", from: "1.3.0")/d' \
  "$mlx_checkout/Package.swift" | awk '
    BEGIN { skip = 0 }
    /^if Context\.environment\["MLX_SWIFT_BUILD_DOC"\]/ { skip = 1 }
    !skip { print }
  ' > "$mlx/Package.swift"

sed "s|\.package(url: \"https://github.com/ml-explore/mlx-swift.git\", exact: \"0.33.1\")|.package(path: \"$mlx\")|" \
  "$root/Package.swift" > "$package/Package.swift"
ln -s "$root/Sources" "$package/Sources"

swift build \
  --disable-sandbox \
  --package-path "$package" \
  --scratch-path "$tmp/build" \
  "${swift_toolchain_args[@]}" \
  --sdk "$(xcrun --sdk "$sdk" --show-sdk-path)" \
  --triple "$triple" \
  --configuration "$configuration" \
  --target BlockParity

bin=$(swift build \
  --disable-sandbox \
  --package-path "$package" \
  --scratch-path "$tmp/build" \
  "${swift_toolchain_args[@]}" \
  --sdk "$(xcrun --sdk "$sdk" --show-sdk-path)" \
  --triple "$triple" \
  --configuration "$configuration" \
  --show-bin-path)
output=${2:-"$root/.build/$platform/BlockParity"}
mkdir -p "$(dirname "$output")"
cp "$bin/BlockParity" "$output"
printf 'Built %s\n' "$output"
