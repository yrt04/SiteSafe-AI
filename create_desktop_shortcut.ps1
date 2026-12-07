$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DashboardDir = Join-Path $RepoRoot "dashboard"
$ElectronExe = Join-Path $DashboardDir "node_modules\electron\dist\electron.exe"
$IconPath = Join-Path $DashboardDir "assets\icon.ico"
$OutIndex = Join-Path $DashboardDir "out\index.html"

if (-not (Test-Path $ElectronExe)) {
    throw "Electron binary not found at: $ElectronExe (run 'npm install' inside dashboard/)."
}
if (-not (Test-Path $IconPath)) {
    throw "Application icon not found at: $IconPath"
}
if (-not (Test-Path $OutIndex)) {
    Write-Host "[INFO] Static UI export missing; building dashboard..."
    Push-Location $DashboardDir
    try {
        npm run build
    } finally {
        Pop-Location
    }
}

$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "SiteSafe AI.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $ElectronExe
$Shortcut.Arguments = "."
$Shortcut.WorkingDirectory = $DashboardDir
$Shortcut.IconLocation = "$IconPath,0"
$Shortcut.WindowStyle = 1
$Shortcut.Description = "SiteSafe AI - Industrial PPE & Hazard Command Center"
$Shortcut.Save()

Write-Host "[OK] Desktop shortcut created: $ShortcutPath"
