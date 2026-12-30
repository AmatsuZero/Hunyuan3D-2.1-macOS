#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: build_native_targets_local.sh <macos|iphoneos> [output-root]

Build the shared TextureProcessing and NativeGeometry targets without resolving
the MLX dependency. The temporary package is deleted when the command exits.
USAGE
  exit 2
}

[[ $# -ge 1 && $# -le 2 ]] || usage
platform=$1
case "$platform" in
  macos)
    sdk=macosx
    triple=arm64-apple-macos14.0
    ;;
  iphoneos)
    sdk=iphoneos
    triple=arm64-apple-ios17.0
    ;;
  *)
    usage
    ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hunyuan-native-targets.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
package="$tmp/package"
export SWIFTPM_MODULECACHE_OVERRIDE="${SWIFTPM_MODULECACHE_OVERRIDE:-$tmp/module-cache}"
mkdir -p "$package/Sources"

ln -s "$root/Sources/TextureProcessing" "$package/Sources/TextureProcessing"
ln -s "$root/Sources/NativeGeometry" "$package/Sources/NativeGeometry"
cat > "$package/Package.swift" <<'SWIFT'
// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Hunyuan3DKitNativeTargets",
    products: [
        .library(name: "TextureProcessing", targets: ["TextureProcessing"]),
        .library(name: "NativeGeometry", targets: ["NativeGeometry"]),
    ],
    targets: [
        .target(name: "TextureProcessing", linkerSettings: [.linkedFramework("Accelerate")]),
        .target(name: "NativeGeometry"),
    ],
    cxxLanguageStandard: .cxx17
)
SWIFT

build_root=${2:-"$root/.build/native-$platform"}
mkdir -p "$(dirname "$build_root")"
build_root="$(cd "$(dirname "$build_root")" && pwd)/$(basename "$build_root")"
swift build \
  --disable-sandbox \
  --package-path "$package" \
  --scratch-path "$build_root" \
  --sdk "$(xcrun --sdk "$sdk" --show-sdk-path)" \
  --triple "$triple" \
  --configuration debug

printf 'Built native targets for %s under %s\n' "$platform" "$build_root"
