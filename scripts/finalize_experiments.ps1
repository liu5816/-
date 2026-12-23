param([string]$Results='results',[switch]$WaitForTraining)
$ErrorActionPreference='Stop'
$repoPath=Split-Path -Parent $PSScriptRoot
Push-Location $repoPath
try {
    $manifestPath=Join-Path $Results 'metrics\run_manifest.json'
    if ($WaitForTraining) {
        while ($true) {
            $state=Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            if ($state.status -eq 'completed') { break }
            if ($state.status -eq 'failed') { throw "Training failed: $($state.error)" }
            Start-Sleep -Seconds 30
        }
    }
    & .\scripts\python_local.ps1 scripts/generate_figures.py --results $Results
    & .\scripts\python_local.ps1 scripts/verify_results.py --results $Results
    & .\scripts\python_local.ps1 scripts/build_results_index.py --results $Results
    Write-Output 'Experiment outputs, numerical verification and figure index completed.'
} finally {
    Pop-Location
}
