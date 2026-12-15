[CmdletBinding()]
param(
    [string]$RunName = ('heightmap_ae_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')),
    [string]$DatasetPath = '',
    [string]$Config = '',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Python = Join-Path $ProjectRoot '.venv-ae\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'AE Python environment missing. See docs/HEIGHTMAP_AE_KO.md.' }
if ($RunName -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run name.' }
if (-not $Config) { $Config = Join-Path $ProjectRoot 'configs\heightmap_ae.json' }
if (-not $DatasetPath) { $DatasetPath = Join-Path $ProjectRoot ('data\' + $RunName) }
$CasePath = Join-Path $ProjectRoot ('runs\' + $RunName)
$OutputPath = Join-Path $ProjectRoot ('outputs\' + $RunName)
if (-not $Resume -and ((Test-Path -LiteralPath $CasePath) -or (Test-Path -LiteralPath $OutputPath))) { throw 'Choose a new RunName; existing results are preserved.' }
if (-not (Test-Path -LiteralPath $DatasetPath)) {
    if ($Resume) { throw 'Resume dataset is missing.' }
    & $Python (Join-Path $PSScriptRoot 'heightmap_ae\generate.py') --config $Config --output $DatasetPath
    if ($LASTEXITCODE -ne 0) { throw 'Heightmap generation failed.' }
}
$TrainArgs = @((Join-Path $PSScriptRoot 'heightmap_ae\train.py'), '--config', $Config, '--dataset', $DatasetPath, '--run', $CasePath, '--output', $OutputPath)
if ($Resume) { $TrainArgs += '--resume' }
& $Python @TrainArgs
if ($LASTEXITCODE -ne 0) { throw "AE training failed; inspect $CasePath\training.log" }
