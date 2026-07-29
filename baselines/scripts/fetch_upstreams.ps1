[CmdletBinding()]
param(
    [string]$Destination
)

$ErrorActionPreference = 'Stop'

$baselineRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = Join-Path $baselineRoot 'upstreams'
}

$destinationFull = [System.IO.Path]::GetFullPath($Destination)
$baselineFull = [System.IO.Path]::GetFullPath($baselineRoot)
if (-not $destinationFull.StartsWith($baselineFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Destination must remain under $baselineFull"
}

New-Item -ItemType Directory -Force -Path $destinationFull | Out-Null

$repositories = [ordered]@{
    'placeit3d'  = 'https://github.com/nianticlabs/placeit3d.git'
    'robopoint'  = 'https://github.com/wentaoyuan/RoboPoint.git'
    'anyplace'   = 'https://github.com/ac-rad/anyplace.git'
    'layoutvlm'  = 'https://github.com/sunfanyunn/LayoutVLM.git'
    'metaspatial'= 'https://github.com/PzySeere/MetaSpatial.git'
    'sage'       = 'https://github.com/NVlabs/sage.git'
    'scenesmith' = 'https://github.com/nepfaff/scenesmith.git'
    'holodeck'   = 'https://github.com/allenai/Holodeck.git'
}

foreach ($entry in $repositories.GetEnumerator()) {
    $target = Join-Path $destinationFull $entry.Key
    if (Test-Path -LiteralPath $target) {
        Write-Host "SKIP $($entry.Key): already exists at $target"
        continue
    }

    Write-Host "CLONE $($entry.Key) -> $target"
    git clone --filter=blob:none $entry.Value $target
    if ($LASTEXITCODE -ne 0) {
        throw "git clone failed for $($entry.Key)"
    }
}

Write-Host 'Official baseline working trees are ready.'
