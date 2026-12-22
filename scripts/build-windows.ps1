# Build MarkLens for Windows x64 (.msi and NSIS .exe installers)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    Write-Host "==> [1/2] Installing & building web frontend..." -ForegroundColor Cyan
    npm --prefix web ci --no-audit --no-fund
    npm --prefix web run build

    Write-Host "==> [2/3] Building Tauri v2 Windows bundles (msi, nsis)..." -ForegroundColor Cyan
    npx --prefix web tauri build --bundles msi,nsis

    Write-Host "==> [3/3] Building Windows console CLI/MCP helper (marklens-cli.exe)..." -ForegroundColor Cyan
    cargo build --release --manifest-path src-tauri\Cargo.toml --bin marklens-cli

    $Out = Join-Path $Root "dist-windows"
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Copy-Item "src-tauri\target\release\bundle\msi\*.msi" $Out -Force -ErrorAction SilentlyContinue
    Copy-Item "src-tauri\target\release\bundle\nsis\*.exe" $Out -Force -ErrorAction SilentlyContinue
    Copy-Item "src-tauri\target\release\marklens-cli.exe" $Out -Force -ErrorAction SilentlyContinue
    Write-Host "DONE! Artifacts in: $Out" -ForegroundColor Green
    Get-ChildItem $Out
} finally {
    Pop-Location
}
