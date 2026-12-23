# Convenience launcher for the verified runtime on this machine.
# For another machine, use a normal Python environment with requirements.txt.
$ErrorActionPreference = 'Stop'
$repoPath = Split-Path -Parent $PSScriptRoot
$packagePath = Join-Path (Split-Path -Parent $repoPath) 'branch3-runtime-packages'
$tempPath = Join-Path (Split-Path -Parent $repoPath) 'tmp'
$runtimePath = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1216-1161-0_26.1216.1161.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
if (-not (Test-Path -LiteralPath $runtimePath)) {
    $runtimePath = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
}
if (-not (Test-Path -LiteralPath $runtimePath) -or -not (Test-Path -LiteralPath $packagePath)) {
    throw 'Local runtime is unavailable. Use Python with requirements.txt in a configured environment.'
}
$savedEnvironment = @{}
foreach ($name in @('PYTHONPATH', 'TEMP', 'TMP', 'PYTHONUTF8', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    New-Item -ItemType Directory -Path $tempPath -Force | Out-Null
    $cudaPackages = Join-Path (Split-Path -Parent $repoPath) 'branch3-cuda-packages'
    $env:PYTHONPATH = if (Test-Path (Join-Path $cudaPackages 'torch')) { "$cudaPackages;$packagePath" } else { $packagePath }
    $env:TEMP = $tempPath
    $env:TMP = $tempPath
    $env:PYTHONUTF8 = '1'
    $env:OMP_NUM_THREADS = '4'
    $env:MKL_NUM_THREADS = '4'
    & $runtimePath @args
    $pythonExitCode = $LASTEXITCODE
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
}
if ($pythonExitCode -ne 0) { throw "Python exited with code $pythonExitCode" }
