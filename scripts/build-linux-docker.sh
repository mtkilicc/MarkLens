#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist-linux"
mkdir -p "$OUT"

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not running. Start Docker Desktop and retry." >&2
  exit 1
fi

echo "==> Building MarkLens Linux image (deb + AppImage)..."
docker build -f "$ROOT/docker/Dockerfile.linux" -t marklens-linux-builder "$ROOT"

echo "==> Extracting packages to $OUT ..."
docker run --rm -v "$OUT:/out" marklens-linux-builder
ls -lh "$OUT"
