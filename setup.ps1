$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.10 or newer is required.' }
}
& .\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple --upgrade pip swig
if ($LASTEXITCODE -ne 0) { throw 'Could not install pip / SWIG.' }
& .\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& .\.venv\Scripts\python.exe -c "import gymnasium, stable_baselines3, torch, Box2D; print('Rocket dependencies ready')"
if ($LASTEXITCODE -ne 0) { throw 'Import verification failed.' }
