$ErrorActionPreference = 'Stop'
$documentPath = Join-Path $PSScriptRoot '..\outputs\team_handoff_20261110\EDO_team_handoff_20261110.docx'
$pdfPath = [IO.Path]::ChangeExtension($documentPath, '.pdf')
$wordInstance = $null
$taskDocument = $null
try {
    $wordInstance = New-Object -ComObject Word.Application
    $wordInstance.Visible = $false
    $wordInstance.DisplayAlerts = 0
    $wordInstance.AutomationSecurity = 3
    $taskDocument = $wordInstance.Documents.Open($documentPath, $false, $true, $false)
    $taskDocument.Repaginate()
    $pageCount = $taskDocument.ComputeStatistics(2)
    $taskDocument.ExportAsFixedFormat($pdfPath, 17)
    Write-Output "Exported $pageCount pages to $pdfPath"
} finally {
    if ($null -ne $taskDocument) { $taskDocument.Close(0); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskDocument) }
    if ($null -ne $wordInstance) { $wordInstance.Quit(); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordInstance) }
}
