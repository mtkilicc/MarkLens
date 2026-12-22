#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/MarkLens.app"
HELPER_BIN="$ROOT/src-tauri/target/release/marklens-pdf"

echo "==> [1/4] Building offline web bundle..."
npm --prefix "$ROOT/web" run build

echo "==> [2/4] Compiling macOS Tier-2 WKWebView PDF helper..."
mkdir -p "$ROOT/src-tauri/target/release"
swiftc -O -swift-version 5 \
  -target arm64-apple-macosx14.0 \
  -framework AppKit \
  -framework WebKit \
  "$ROOT/scripts/macos_pdf_helper.swift" \
  -o "$HELPER_BIN"
strip -x "$HELPER_BIN"

echo "==> [3/4] Building Tauri v2 macOS bundle (.app)..."
export RUSTFLAGS="--remap-path-prefix=$HOME=/build --remap-path-prefix=$ROOT=/src ${RUSTFLAGS:-}"
cd "$ROOT/src-tauri"
"$ROOT/web/node_modules/.bin/tauri" build --bundles app

echo "==> [4/4] Assembling & signing $APP ..."
BUILT_APP="$ROOT/src-tauri/target/release/bundle/macos/MarkLens.app"
rm -rf "$APP"
cp -R "$BUILT_APP" "$APP"
rm -f "$APP/Contents/MacOS/marklens-cli"
cp "$HELPER_BIN" "$APP/Contents/MacOS/marklens-pdf"
chmod +x "$APP/Contents/MacOS/marklens-pdf"
codesign --force --deep --sign - "$APP"

SIZE="$(du -sh "$APP" | awk '{print $1}')"
echo "DONE: $APP ($SIZE)"
