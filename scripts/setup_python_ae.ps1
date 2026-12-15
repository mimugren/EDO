[CmdletBinding()]
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Venv = Join-Path $ProjectRoot '.venv-ae'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    if (Test-Path -LiteralPath $Venv) { throw 'Incomplete .venv-ae exists; preserved.' }
    & $Python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'AE virtual environment creation failed.' }
}
& $VenvPython -m pip --cache-dir (Join-Path $ProjectRoot '.tools\pip-cache') install -r (Join-Path $ProjectRoot 'requirements-ae.lock.txt') --extra-index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU AE dependency installation failed.' }
& $VenvPython -c "import torch,numpy; assert torch.version.cuda is None, 'CPU-only PyTorch required'; print(torch.__version__, numpy.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'CPU-only environment verification failed.' }
