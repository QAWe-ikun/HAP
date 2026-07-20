$baselineRoot = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $baselineRoot 'storage.paths.json'
$storage = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json

$env:HAP_BASELINE_MODEL_ROOT = [string]$storage.model_root
$env:HAP_BASELINE_DATA_ROOT = [string]$storage.dataset_root
$env:HAP_BASELINE_OUTPUT_ROOT = [string]$storage.output_root
$env:HF_HOME = [string]$storage.hf_home
$env:HUGGINGFACE_HUB_CACHE = Join-Path ([string]$storage.hf_home) 'hub'
$env:TORCH_HOME = [string]$storage.torch_home

Write-Host "HAP_BASELINE_MODEL_ROOT=$env:HAP_BASELINE_MODEL_ROOT"
Write-Host "HAP_BASELINE_DATA_ROOT=$env:HAP_BASELINE_DATA_ROOT"
Write-Host "HAP_BASELINE_OUTPUT_ROOT=$env:HAP_BASELINE_OUTPUT_ROOT"
Write-Host "HF_HOME=$env:HF_HOME"
Write-Host "TORCH_HOME=$env:TORCH_HOME"
