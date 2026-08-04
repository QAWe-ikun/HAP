[CmdletBinding()]
param(
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'

$baselineRoot = Split-Path -Parent $PSScriptRoot
$storage = Get-Content -LiteralPath (Join-Path $baselineRoot 'storage.paths.json') -Raw | ConvertFrom-Json
$placeItData = Join-Path ([string]$storage.dataset_root) 'placeit3d'
$placeItModels = Join-Path ([string]$storage.model_root) 'placeit3d'
$layoutVlmData = Join-Path ([string]$storage.dataset_root) 'layoutvlm'

function Invoke-GDown {
    param(
        [Parameter(Mandatory)] [string]$Id,
        [Parameter(Mandatory)] [string]$Destination,
        [switch]$Folder
    )

    $parent = if ($Folder) { $Destination } else { Split-Path -Parent $Destination }
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    $arguments = @('-m', 'gdown', '--continue')
    if ($Folder) {
        $arguments += '--folder'
        $Destination = $Destination.TrimEnd('\') + '\'
    }
    $arguments += @($Id, '--output', $Destination)

    Write-Host "DOWNLOAD $Id -> $Destination"
    & $PythonExecutable @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "gdown failed for $Id"
    }
}

Invoke-GDown -Id '1A-_FI9TrrFPetmj1BSlydrALkt6kT5fD' -Destination (Join-Path $placeItData 'PlaceIt3D') -Folder
Invoke-GDown -Id '1m-9G8OoORjDqd4_OSR5ds3Xnj9WlEDdN' -Destination (Join-Path $placeItData 'uniform_superpoints.zip')
Invoke-GDown -Id '1np25zSZTAla_z1pJI6TDkfTykV-GihF1' -Destination (Join-Path $placeItData 'pointbert_PartObjaverseTiny_embeddings.zip')
Invoke-GDown -Id '1NsNG3mvdiWmiLB_wlitYjd50U6lfnfMZ' -Destination (Join-Path $placeItData 'aligned_assets') -Folder
Invoke-GDown -Id '1h8a_vp7rwhUX34e3xeOcTsKlGYO1k6JQ' -Destination (Join-Path $placeItModels 'scene_encoder') -Folder
Invoke-GDown -Id '1z6Z6BQLUrlmzpsgO3qqrQtqqTX3xLwsn' -Destination (Join-Path $placeItModels 'placewizard') -Folder
Invoke-GDown -Id '1WGbj8gWn-f-BRwqPKfoY06budBzgM0pu' -Destination (Join-Path $layoutVlmData 'layoutvlm_dataset.zip')

Write-Host 'DOWNLOAD_COMPLETE PlaceIt3D and LayoutVLM Google Drive artifacts'
