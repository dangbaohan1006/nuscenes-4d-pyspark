# Extract the nuScenes archives into the standard devkit layout:
#   data\nuscenes\{maps, samples, sweeps, can_bus, v1.0-trainval}
# Safe to run again: archives already extracted (see .extracted) are skipped. Archives are kept.
param(
    [string]$Root = 'data\nuscenes',
    [switch]$WaitForDownload,
    [switch]$IncludeRadar,        # 1.1 million small files, many hours on a hard drive; Silver reads radar from the .tgz files
    [string[]]$Only
)

$src = "$Root\archives"; $marks = "$Root\.extracted"; $drive = [IO.Path]::GetPathRoot($Root)
$tar = "$env:SystemRoot\System32\tar.exe"     # bsdtar: reads tgz and zip, refuses paths outside the target

function Write-Log($m) { Write-Output ('{0:HH:mm:ss} {1}' -f (Get-Date), $m) }

function Wait-Drive {
    if (Test-Path $drive) { return $true }
    Write-Log "WARN drive $drive disappeared, waiting up to 30 min"
    $until = (Get-Date).AddMinutes(30)
    while (-not (Test-Path $drive) -and (Get-Date) -lt $until) { Start-Sleep 5 }
    Test-Path $drive
}

# Metadata, map and CAN bus first; keyframes next; radar only when asked for.
$names = @('v1.0-trainval_meta.tgz', 'nuScenes-map-expansion-v1.3.zip', 'can_bus.zip')
1..10 | ForEach-Object { $names += 'v1.0-trainval{0:00}_keyframes.tgz' -f $_ }
if ($IncludeRadar) { 1..10 | ForEach-Object { $names += 'v1.0-trainval{0:00}_blobs_radar.tgz' -f $_ } }
if ($Only) { $names = @($names | Where-Object { $Only -contains $_ }) }

if ($WaitForDownload) {
    Write-Log 'waiting for the download to finish'
    while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'download_nuscenes\.ps1' }) { Start-Sleep 15 }
}

if (-not (Wait-Drive)) { Write-Log 'ERROR drive not found'; exit 2 }

# The downloader renames a file from .part only after its checksum matched.
$missing = @($names | Where-Object { -not (Test-Path -LiteralPath "$src\$_") })
if ($missing.Count) { Write-Log "ERROR not downloaded yet: $($missing -join ', ')"; exit 5 }

New-Item -ItemType Directory -Force $marks, "$Root\maps" | Out-Null
Write-Log ('start: {0} archives, {1:N0} GB free' -f $names.Count, ((New-Object IO.DriveInfo $drive).AvailableFreeSpace / 1e9))

$k = 0
foreach ($n in $names) {
    $k++
    if (Test-Path -LiteralPath "$marks\$n.done") { Write-Log "[$k/$($names.Count)] skip $n (already extracted)"; continue }
    $to = if ($n -like 'nuScenes-map-expansion*') { "$Root\maps" } else { $Root }
    $ok = $false
    foreach ($try in 1..3) {
        if (-not (Wait-Drive)) { Write-Log 'ERROR drive did not come back'; exit 2 }
        $t = Get-Date
        & $tar -xf "$src\$n" -C $to
        if ($LASTEXITCODE -eq 0 -and (Test-Path $drive)) { $ok = $true; break }
        Write-Log "WARN $n failed (exit $LASTEXITCODE, attempt $try)"; Start-Sleep 15
    }
    if (-not $ok) { Write-Log "ERROR could not extract $n"; exit 1 }
    New-Item -ItemType File -Force "$marks\$n.done" | Out-Null
    Write-Log ('[{0}/{1}] OK {2} in {3:N1} min' -f $k, $names.Count, $n, ((Get-Date) - $t).TotalMinutes)
}
Write-Log ('FINISHED, {0:N0} GB free' -f ((New-Object IO.DriveInfo $drive).AvailableFreeSpace / 1e9))
exit 0
