[CmdletBinding()]
param(
    [string]$RunName = ('basic_fin_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')),
    [string]$Config = '',
    [switch]$MeshOnly
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw 'Project Python missing. Run scripts/setup_python.ps1 first.'
}
if (-not $Config) { $Config = Join-Path $ProjectRoot 'configs\basic_fin.json' }
$PipelineArgs = @((Join-Path $PSScriptRoot 'run_pipeline.py'), '--run-name', $RunName, '--config', $Config)
if ($MeshOnly) { $PipelineArgs += '--mesh-only' }
& $Python @PipelineArgs
if ($LASTEXITCODE -ne 0) { throw "Pipeline failed (exit $LASTEXITCODE). Inspect runs\$RunName\pipeline.json and logs." }
