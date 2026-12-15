# Project-local OpenFOAM runtime installation and verification. No administrator rights required.
[CmdletBinding()]
param(
    [switch]$VerifyOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$InstallRoot = Join-Path $ProjectRoot '.tools\OpenFOAM-v2606'
$DownloadRoot = Join-Path $ProjectRoot '.tools\downloads'
$InstallerPath = Join-Path $DownloadRoot 'OpenFOAM-v2606-windows-mingw.exe'
$InstallerHashRecord = Join-Path $DownloadRoot 'installer_sha256.json'
$FoamRoot = Join-Path $InstallRoot 'msys64\home\ofuser\OpenFOAM\OpenFOAM-v2606'
$BinaryRoot = Join-Path $FoamRoot 'platforms\win64MingwDPInt32Opt\bin'
$OfficialSource = 'https://dl.openfoam.com/source/latest/OpenFOAM-v2606-windows-mingw.exe'
$DownloadSource = 'https://netix.dl.sourceforge.net/project/openfoam/v2606/OpenFOAM-v2606-windows-mingw.exe'
$ExpectedBytes = [long]203083004
$ExpectedSha256 = '020321D58B42E1D2AD0B616CDDE17F92503608EDD902388FB8C73E94E9CB1E25'
$ExpectedDummySha256 = '5E9E24016DF0CA1DE1A2B8B78979E088CDA46406A2F084A0777C59778614605D'
$ExpectedMpiSha256 = '310E14BEBB7A902976F49F794CEC12F79479B1039FEE2213A3F0B608FEF78811'
$ExpectedBuild = '34e226dfe3-20211220'
$StartedUtc = [DateTime]::UtcNow.ToString('o')

function Assert-Sha256([string]$Path, [string]$Expected) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required file is missing: $Path"
    }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -ne $Expected) {
        throw "SHA256 mismatch for $Path. Expected $Expected; got $actual. File preserved."
    }
    return $actual
}

function Assert-Installer([string]$Path) {
    if ((Get-Item -LiteralPath $Path).Length -ne $ExpectedBytes) {
        throw "Installer size differs from pinned $ExpectedBytes bytes: $Path. File preserved."
    }
    return (Assert-Sha256 $Path $ExpectedSha256)
}

if ($ProjectRoot.Contains(' ')) {
    throw 'Use a project path without spaces for this native OpenFOAM installation.'
}

# An existing runtime is never reinstalled or silently overwritten.
$RuntimeExisted = Test-Path -LiteralPath $InstallRoot
if ($RuntimeExisted) {
    foreach ($tool in @('blockMesh.exe', 'splitMeshRegions.exe', 'chtMultiRegionSimpleFoam.exe')) {
        if (-not (Test-Path -LiteralPath (Join-Path $BinaryRoot $tool) -PathType Leaf)) {
            throw "Existing runtime is incomplete ($tool missing). It was preserved: $InstallRoot"
        }
    }
    Write-Host 'Existing OpenFOAM runtime found; skipping installer and verifying it.'
} elseif ($VerifyOnly) {
    throw "No runtime to verify: $InstallRoot"
}

# The recorded hash came from the official download observed on 2026-11-02.
# It is a pinned local integrity record, not a vendor-published signature.
if (Test-Path -LiteralPath $InstallerHashRecord -PathType Leaf) {
    $recordedHash = Get-Content -LiteralPath $InstallerHashRecord -Raw | ConvertFrom-Json
    if ($recordedHash.Algorithm -ne 'SHA256' -or $recordedHash.Hash -ne $ExpectedSha256) {
        throw "Existing installer hash record disagrees with this pinned release: $InstallerHashRecord"
    }
}
$InstallerVerified = $false
if (Test-Path -LiteralPath $InstallerPath -PathType Leaf) {
    $null = Assert-Installer $InstallerPath
    $InstallerVerified = $true
}

if (-not $RuntimeExisted) {
    New-Item -ItemType Directory -Path $DownloadRoot -Force | Out-Null
    if (-not $InstallerVerified) {
        $partialPath = "$InstallerPath.partial.$PID"
        if (Test-Path -LiteralPath $partialPath) {
            throw "An earlier partial download exists and was preserved: $partialPath"
        }
        Write-Host 'Downloading the pinned official OpenFOAM Windows runtime (203,083,004 bytes).'
        $savedProgress = $ProgressPreference
        try {
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri $DownloadSource -OutFile $partialPath -UseBasicParsing
        } finally {
            $ProgressPreference = $savedProgress
        }
        $null = Assert-Installer $partialPath
        Move-Item -LiteralPath $partialPath -Destination $InstallerPath
        $InstallerVerified = $true
    }
    if (-not (Test-Path -LiteralPath $InstallerHashRecord)) {
        [ordered]@{ Algorithm = 'SHA256'; Hash = $ExpectedSha256; Path = $InstallerPath } |
            ConvertTo-Json | Set-Content -LiteralPath $InstallerHashRecord -Encoding UTF8
    }
    # NSIS requires /D last, with no quotes around its value. The project path has no spaces.
    # No RunAs elevation, WSL setup, global environment edits, or driver installation is used.
    $installerProcess = Start-Process -FilePath $InstallerPath `
        -ArgumentList @('/S', "/D=$InstallRoot") -WindowStyle Hidden -Wait -PassThru
    if ($installerProcess.ExitCode -ne 0) {
        throw "OpenFOAM installer failed with exit code $($installerProcess.ExitCode). Existing output preserved."
    }
    foreach ($tool in @('blockMesh.exe', 'splitMeshRegions.exe', 'chtMultiRegionSimpleFoam.exe')) {
        if (-not (Test-Path -LiteralPath (Join-Path $BinaryRoot $tool) -PathType Leaf)) {
            throw "Installer completed but $tool was not found: $BinaryRoot"
        }
    }
}

# Select the package's serial communication library and retain the MPI original.
$ActivePstream = Join-Path $BinaryRoot 'libPstream.dll'
$DummyPstream = Join-Path $BinaryRoot 'libPstream.dll-dummy'
$MpiPstream = Join-Path $BinaryRoot 'libPstream.dll-msmpi'
$null = Assert-Sha256 $DummyPstream $ExpectedDummySha256
$activeHash = (Get-FileHash -LiteralPath $ActivePstream -Algorithm SHA256).Hash
if ($activeHash -ne $ExpectedDummySha256 -and $activeHash -ne $ExpectedMpiSha256) {
    throw 'The active libPstream.dll is not a recognized file from the pinned package. It was preserved.'
}
if (Test-Path -LiteralPath $MpiPstream -PathType Leaf) {
    $null = Assert-Sha256 $MpiPstream $ExpectedMpiSha256
} elseif ($activeHash -eq $ExpectedMpiSha256 -and -not $VerifyOnly) {
    Copy-Item -LiteralPath $ActivePstream -Destination $MpiPstream
} else {
    throw 'The original MPI library backup is missing. No library was overwritten.'
}
$SerialLibraryChanged = $false
if ($activeHash -ne $ExpectedDummySha256) {
    if ($VerifyOnly) {
        throw 'Runtime still uses the MPI library. Run without -VerifyOnly to select the packaged serial library.'
    }
    Copy-Item -LiteralPath $DummyPstream -Destination $ActivePstream -Force
    $SerialLibraryChanged = $true
}
$null = Assert-Sha256 $ActivePstream $ExpectedDummySha256

$RunId = 'openfoam_install_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + $PID
$RunRoot = Join-Path $ProjectRoot ('runs\' + $RunId)
New-Item -ItemType Directory -Path $RunRoot | Out-Null

# Only the child process receives OpenFOAM environment variables.
$processInfo = [Diagnostics.ProcessStartInfo]::new()
$processInfo.FileName = Join-Path $BinaryRoot 'chtMultiRegionSimpleFoam.exe'
$processInfo.Arguments = '-help'
$processInfo.WorkingDirectory = $ProjectRoot
$processInfo.UseShellExecute = $false
$processInfo.CreateNoWindow = $true
$processInfo.RedirectStandardOutput = $true
$processInfo.RedirectStandardError = $true
$processInfo.EnvironmentVariables['WM_PROJECT'] = 'OpenFOAM'
$processInfo.EnvironmentVariables['WM_PROJECT_VERSION'] = 'v2606'
$processInfo.EnvironmentVariables['WM_PROJECT_DIR'] = $FoamRoot.Replace('\', '/')
$processInfo.EnvironmentVariables['FOAM_ETC'] = (Join-Path $FoamRoot 'etc').Replace('\', '/')
$processInfo.EnvironmentVariables['FOAM_APPBIN'] = $BinaryRoot.Replace('\', '/')
$processInfo.EnvironmentVariables['FOAM_LIBBIN'] = $BinaryRoot.Replace('\', '/')
$processInfo.EnvironmentVariables['FOAM_FILEHANDLER'] = 'uncollated'
$processInfo.EnvironmentVariables['PATH'] = $BinaryRoot + [IO.Path]::PathSeparator + $env:PATH
$solverProcess = [Diagnostics.Process]::new()
$solverProcess.StartInfo = $processInfo
$null = $solverProcess.Start()
$stdoutTask = $solverProcess.StandardOutput.ReadToEndAsync()
$stderrTask = $solverProcess.StandardError.ReadToEndAsync()
$solverProcess.WaitForExit()
$helpOutput = $stdoutTask.GetAwaiter().GetResult() + $stderrTask.GetAwaiter().GetResult()
$helpExit = $solverProcess.ExitCode
$solverProcess.Dispose()
$helpOutput | Set-Content -LiteralPath (Join-Path $RunRoot 'solver_help.log') -Encoding UTF8
if ($helpExit -ne 0 -or $helpOutput -notmatch 'OpenFOAM-v2606 \(2606\)' -or
    $helpOutput -notmatch [regex]::Escape("Build: $ExpectedBuild")) {
    throw "Runtime verification failed. Exit code $helpExit. See $RunRoot\solver_help.log"
}

$manifest = [ordered]@{
    record_kind = 'installation_or_existing_runtime_verification'
    started_utc = $StartedUtc
    finished_utc = [DateTime]::UtcNow.ToString('o')
    project_root = $ProjectRoot
    installation_root = $InstallRoot
    runtime_existed = $RuntimeExisted
    installer_executed = (-not $RuntimeExisted)
    verify_only = [bool]$VerifyOnly
    official_source = $OfficialSource
    download_source = $DownloadSource
    installer = [ordered]@{
        path = $InstallerPath; bytes = $ExpectedBytes; sha256 = $ExpectedSha256
        cache_verified_this_run = $InstallerVerified
        hash_basis = 'Pinned hash of official package downloaded on 2026-11-02; not a vendor signature'
    }
    serial_library = [ordered]@{
        active = $ActivePstream; packaged_dummy = $DummyPstream; preserved_mpi_original = $MpiPstream
        dummy_sha256 = $ExpectedDummySha256; mpi_sha256 = $ExpectedMpiSha256
        active_library_changed_this_run = $SerialLibraryChanged
    }
    binary_reported_version = 'OpenFOAM-v2606 (2606)'
    binary_reported_build = $ExpectedBuild
    binary_reported_architecture = 'LSB;label=32;scalar=64'
    help_exit_code = $helpExit
    parallel = $false
    solver_source_modified = $false
    global_environment_modified = $false
    wsl_or_drivers_modified = $false
}
$manifest | ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath (Join-Path $RunRoot 'install_manifest.json') -Encoding UTF8
Write-Host "OpenFOAM serial runtime verified. Record: $RunRoot\install_manifest.json"
