[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$baselineRoot = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $baselineRoot 'storage.paths.json'
$storage = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json

$targets = [ordered]@{
    'checkpoints' = [string]$storage.model_root
    'data' = [string]$storage.dataset_root
    'outputs' = [string]$storage.output_root
}

foreach ($cachePath in @([string]$storage.hf_home, [string]$storage.torch_home)) {
    $resolved = [System.IO.Path]::GetFullPath($cachePath)
    if (-not $resolved.StartsWith('F:\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Baseline caches must remain on F:, got $resolved"
    }
    New-Item -ItemType Directory -Force -Path $resolved | Out-Null
}

foreach ($entry in $targets.GetEnumerator()) {
    $target = [System.IO.Path]::GetFullPath($entry.Value)
    if (-not $target.StartsWith('F:\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Baseline storage must remain on F:, got $target"
    }
    New-Item -ItemType Directory -Force -Path $target | Out-Null

    $link = Join-Path $baselineRoot $entry.Key
    if (Test-Path -LiteralPath $link) {
        $item = Get-Item -LiteralPath $link -Force
        if (-not ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) {
            throw "$link already exists and is not a junction. Move it manually before setup."
        }
        Write-Host "READY $link -> $target"
        continue
    }

    New-Item -ItemType Junction -Path $link -Target $target | Out-Null
    Write-Host "LINK  $link -> $target"
}

$methodNames = @(
    'placeit3d',
    'robopoint',
    'anyplace',
    'layoutvlm',
    'metaspatial',
    'scenesmith'
    'holodeck'
)
foreach ($methodName in $methodNames) {
    foreach ($root in @(
        [string]$storage.model_root,
        [string]$storage.dataset_root,
        [string]$storage.output_root
    )) {
        New-Item -ItemType Directory -Force -Path (Join-Path $root $methodName) | Out-Null
    }
}

Write-Host 'F-drive baseline storage is ready.'
