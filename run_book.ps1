param([switch]$Worker, [switch]$InstallOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$active = Join-Path $PSScriptRoot 'workspace\production.active'
$name = 'Note-Reader-' + (Get-FileHash -InputStream ([IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($PSScriptRoot)))).Hash.Substring(0,12)
if ($Worker) {
    while (Test-Path -LiteralPath $active) {
        $p = Start-Process -FilePath $python -ArgumentList '-X utf8 -u supervise.py' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
        $p.WaitForExit()
        if (Test-Path -LiteralPath $active) { Start-Sleep -Seconds 15 }
    }
    if (Test-Path 'workspace\supervisor.json') {
        $phase = (Get-Content -Encoding UTF8 -Raw 'workspace\supervisor.json' | ConvertFrom-Json).phase
        if ($phase -in 'complete','git_full') {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
        }
    }
    exit 0
}
if (!(Test-Path $python) -or !(Test-Path 'workspace\queue.json') -or !(Test-Path 'state.json')) {
    throw 'Run .venv\Scripts\python.exe main.py --prepare-only first.'
}
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -WorkingDirectory $PSScriptRoot -Argument ('-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -Worker')
$login = New-ScheduledTaskTrigger -AtLogOn -User $user
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 2)
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($login,$repeat) -Principal $principal -Settings $settings -Force | Out-Null
if (!$InstallOnly) {
    New-Item -ItemType File -Force -Path $active | Out-Null
    Start-ScheduledTask -TaskName $name
}
Write-Output $name
