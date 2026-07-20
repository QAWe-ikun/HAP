[CmdletBinding()]
param(
    [string]$Root
)

$ErrorActionPreference = 'Stop'

$baselineRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = Join-Path $baselineRoot 'upstreams'
}

$rootFull = [System.IO.Path]::GetFullPath($Root)
$baselineFull = [System.IO.Path]::GetFullPath($baselineRoot)
if (-not $rootFull.StartsWith($baselineFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Root must remain under $baselineFull"
}

if (-not (Test-Path -LiteralPath $rootFull)) {
    Write-Host "No upstream directory found at $rootFull"
    exit 0
}

$rows = foreach ($directory in Get-ChildItem -LiteralPath $rootFull -Directory) {
    $gitDirectory = Join-Path $directory.FullName '.git'
    if (-not (Test-Path -LiteralPath $gitDirectory)) {
        [pscustomobject]@{
            Method = $directory.Name
            Revision = 'not-a-git-worktree'
            Branch = ''
            Dirty = ''
        }
        continue
    }

    # `-c safe.directory=...` is scoped to this invocation. This keeps the
    # script usable from sandboxed runners without changing global Git config.
    $safeDirectory = $directory.FullName.Replace('\', '/')
    $gitScope = @('-c', "safe.directory=$safeDirectory")
    $revision = git @gitScope -C $directory.FullName rev-parse HEAD
    $branch = git @gitScope -C $directory.FullName branch --show-current
    $dirtyLines = @(git @gitScope -C $directory.FullName status --porcelain)
    [pscustomobject]@{
        Method = $directory.Name
        Revision = $revision
        Branch = $branch
        Dirty = if ($dirtyLines.Count -eq 0) { 'no' } else { 'yes' }
    }
}

$rows | Sort-Object Method | Format-Table -AutoSize
