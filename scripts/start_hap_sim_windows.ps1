param(
    [string]$IsaacSimPath = "E:\isaac-sim-standalone-6.0.1-windows-x86_64",
    [int]$Port = 18080,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$workspaceRoot = Split-Path -Parent $PSScriptRoot
$sageLauncher = Join-Path $workspaceRoot "sage\scripts\start_isaac_windows.ps1"
$hapProjectRoot = Join-Path $workspaceRoot "hap"

if (-not (Test-Path -LiteralPath $sageLauncher)) {
    throw "SAGE HAP-Sim launcher not found: $sageLauncher"
}

& $sageLauncher `
    -IsaacSimPath $IsaacSimPath `
    -HapProjectRoot $hapProjectRoot `
    -Port $Port `
    -Headless:$Headless
