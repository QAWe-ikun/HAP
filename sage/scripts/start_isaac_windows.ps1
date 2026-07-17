param(
    [string]$IsaacSimPath = "E:\isaac-sim-standalone-6.0.1-windows-x86_64",
    [string]$HapProjectRoot = "E:\project\HAP\hap",
    [int]$Port = 18080,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$extensionRoot = Join-Path $repoRoot "server\isaacsim"
$launcher = Join-Path $IsaacSimPath "isaac-sim.bat"

if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Isaac Sim launcher not found: $launcher"
}
$hapWorker = Join-Path $HapProjectRoot "script\pretreatment\run_isaac_settle.py"
if (-not (Test-Path -LiteralPath $hapWorker)) {
    throw "HAP-Sim settle worker not found: $hapWorker"
}

$env:ISAAC_MCP_BIND_HOST = "0.0.0.0"
$env:ISAAC_MCP_PORT = $Port.ToString()
$env:HAP_SIM_PROJECT_ROOT = $HapProjectRoot
$env:HAP_SIM_RUNTIME_NAME = "HAP-Sim"

$arguments = @(
    "--ext-folder", $extensionRoot,
    "--enable", "isaac.sim.mcp_extension"
)
if ($Headless) {
    $arguments += "--no-window"
}

Write-Host "Starting HAP-Sim unified runtime on 0.0.0.0:$Port"
Write-Host "Extension root: $extensionRoot"
Write-Host "HAP project root: $HapProjectRoot"
& $launcher @arguments
