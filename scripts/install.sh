#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/MarkLens.app"
DST="/Applications/MarkLens.app"

if [[ ! -d "$SRC" ]]; then
  echo "MarkLens.app not found — running build.sh first..."
  "$ROOT/scripts/build.sh"
fi

echo "==> Installing to $DST ..."
rm -rf "$DST"
cp -R "$SRC" "$DST"

LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [[ -x "$LSREG" ]]; then
  "$LSREG" -f "$DST"
fi

# Symlink CLI / MCP binary into PATH
CLI_TARGET="$DST/Contents/MacOS/marklens"
if [[ -w /usr/local/bin ]]; then
  ln -sf "$CLI_TARGET" /usr/local/bin/marklens
  echo "==> Linked CLI/MCP: /usr/local/bin/marklens"
else
  mkdir -p "$HOME/.local/bin"
  ln -sf "$CLI_TARGET" "$HOME/.local/bin/marklens"
  echo "==> Linked CLI/MCP: $HOME/.local/bin/marklens"
fi
echo "    Tip: Run 'marklens mcp-config' to print MCP client configuration."

if command -v duti >/dev/null 2>&1; then
  echo "==> Setting MarkLens as default handler for .md and .markdown ..."
  duti -s com.marklens.desktop .md all
  duti -s com.marklens.desktop .markdown all
  echo "Default handler: $(duti -x md | head -n 1)"
else
  echo ""
  echo "Installed! To set MarkLens as default for .md files:"
  echo "  Option A (Terminal): brew install duti && duti -s com.marklens.desktop .md all && duti -s com.marklens.desktop .markdown all"
  echo "  Option B (Finder):   Right-click any .md -> Get Info -> Open with: MarkLens -> Change All..."
fi
