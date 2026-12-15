[CmdletBinding()]
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Venv = Join-Path $ProjectRoot '.venv'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    if (Test-Path -LiteralPath $Venv) { throw 'Incomplete .venv exists; preserved for inspection.' }
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
& $VenvPython -m pip --cache-dir (Join-Path $ProjectRoot '.tools\pip-cache') install -r (Join-Path $ProjectRoot 'requirements.lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed.' }
& $VenvPython -c 'import sys,numpy,matplotlib; print(sys.executable); print(numpy.__version__, matplotlib.__version__)'
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
