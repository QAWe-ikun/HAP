[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$baselineRoot = Split-Path -Parent $PSScriptRoot
$lock = Get-Content -LiteralPath (Join-Path $baselineRoot 'UPSTREAM_LOCK.json') -Raw | ConvertFrom-Json
$storage = Get-Content -LiteralPath (Join-Path $baselineRoot 'storage.paths.json') -Raw | ConvertFrom-Json
$upstreamRoot = Join-Path $baselineRoot 'upstreams'

function Test-DirectoryHasFiles {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return $false
    }
    return $null -ne (Get-ChildItem -LiteralPath $Path -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1)
}

$rows = foreach ($property in $lock.repositories.PSObject.Properties) {
    $method = $property.Name
    $expected = [string]$property.Value.revision
    $sourcePath = Join-Path $upstreamRoot $method
    $sourceReady = Test-Path -LiteralPath (Join-Path $sourcePath '.git')
    $revision = ''
    if ($sourceReady) {
        $safeDirectory = $sourcePath.Replace('\', '/')
        $revision = git -c "safe.directory=$safeDirectory" -C $sourcePath rev-parse HEAD
    }

    $modelPath = Join-Path ([string]$storage.model_root) $method
    $dataPath = Join-Path ([string]$storage.dataset_root) $method
    [pscustomobject]@{
        Method = $method
        Source = if ($sourceReady -and $revision -eq $expected) { 'ready' } elseif ($sourceReady) { 'revision-mismatch' } else { 'missing' }
        Models = if (Test-DirectoryHasFiles $modelPath) { 'present' } else { 'missing' }
        Data = if (Test-DirectoryHasFiles $dataPath) { 'present' } else { 'missing' }
    }
}

$rows | Sort-Object Method | Format-Table -AutoSize

if (Test-Path -LiteralPath 'F:\models\sam3\sam3.pt') {
    Write-Host 'Reusable local SAM3 checkpoint detected at F:\models\sam3\sam3.pt.'
}

Write-Host 'Source=ready only verifies the pinned official checkout; it does not imply that dependencies, weights, datasets, API access, or native evaluation are ready.'
