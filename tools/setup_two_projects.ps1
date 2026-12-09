$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$basePython = Join-Path $projectRoot ".venv\Scripts\python.exe"
foreach ($project in @("trading", "training")) {
    $projectPython = Join-Path $projectRoot "$project\.venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $projectPython)) {
        & $basePython -m venv --system-site-packages "$project\.venv"
        if ($LASTEXITCODE -ne 0) { throw "Cannot create $project environment" }
    }
    & $projectPython -m pip install --no-deps -r shared/dependencies.lock
    if ($LASTEXITCODE -ne 0) { throw "Cannot install locked dependencies" }
    & $projectPython -m pip install --no-deps --no-build-isolation -e . -e common -e $project
    if ($LASTEXITCODE -ne 0) { throw "Cannot install $project" }
    & $projectPython "$project/main.py" --validate-config
    if ($LASTEXITCODE -ne 0) { throw "Invalid shared configuration" }
}
