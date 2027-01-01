# Download the ~49 GB nuScenes package (keyframes + radar + metadata + CAN bus + HD map).
# Safe to run again at any time: finished files are skipped, partial files are resumed.
# Dataset terms: CC BY-NC-SA 4.0 plus nuScenes Terms of Use (non-commercial use only).
param(
    [string]$Dest = 'data\nuscenes\archives',
    [int]$Parallel = 4,
    [int]$MaxAttempts = 40,
    [string[]]$Only
)

$base = 'https://d36yt3mvayqw5m.cloudfront.net/public/v1.0'   # official mirror listed on registry.opendata.aws
$drive = [IO.Path]::GetPathRoot($Dest)

function Write-Log($m) { Write-Output ('{0:HH:mm:ss} {1}' -f (Get-Date), $m) }

function Get-Size($path) {
    $i = New-Object IO.FileInfo $path
    if ($i.Exists) { $i.Length } else { 0L }
}

# Small files first, so the metadata and map are usable early.
$names = @('nuScenes-map-expansion-v1.3.zip', 'v1.0-trainval_meta.tgz', 'can_bus.zip')
1..10 | ForEach-Object { $names += 'v1.0-trainval{0:00}_blobs_radar.tgz' -f $_ }
1..10 | ForEach-Object { $names += 'v1.0-trainval{0:00}_keyframes.tgz' -f $_ }
if ($Only) { $names = @($names | Where-Object { $Only -contains $_ }) }

if (-not (Test-Path $drive)) { Write-Log "ERROR drive $drive not found"; exit 2 }
New-Item -ItemType Directory -Force $Dest | Out-Null

# Files are checked against the S3 ETag: MD5 of the MD5s of each 8 MiB part, then "-<parts>".
# The published md5.checksum is not used: its entry for v1.0-trainval_meta.tgz is out of date.
$hashScript = {
    param($p)
    $md5 = [Security.Cryptography.MD5]::Create(); $size = 8MB
    $buf = [byte[]]::new($size); $all = New-Object IO.MemoryStream; $parts = 0
    $fs = [IO.File]::OpenRead($p)
    try {
        while ($true) {
            $n = 0
            while ($n -lt $size) { $k = $fs.Read($buf, $n, $size - $n); if ($k -le 0) { break }; $n += $k }
            if ($n -eq 0) { break }
            $d = $md5.ComputeHash($buf, 0, $n); $all.Write($d, 0, 16); $parts++
        }
    } finally { $fs.Close() }
    [BitConverter]::ToString($md5.ComputeHash($all.ToArray())).Replace('-', '').ToLower() + "-$parts"
}

$items = foreach ($n in $names) {
    $len = 0L; $etag = ''
    (& curl.exe -sfI --retry 5 "$base/$n") | ForEach-Object {
        if ($_ -match '^Content-Length:\s*(\d+)') { $len = [int64]$Matches[1] }
        if ($_ -match '^ETag:\s*"([0-9a-f]{32}-\d+)"') { $etag = $Matches[1] }
    }
    if ($len -le 0 -or -not $etag) { Write-Log "ERROR no size or ETag for $n"; exit 3 }
    [pscustomobject]@{ Name = $n; Size = $len; ETag = $etag; Final = "$Dest\$n"; Part = "$Dest\$n.part"; State = 'wait'; Tries = 0; BadHash = 0; Proc = $null; Job = $null; NotBefore = (Get-Date) }
}
foreach ($i in $items) { if ((Get-Size $i.Final) -eq $i.Size) { $i.State = 'done' } }

$all = ($items | Measure-Object Size -Sum).Sum
$need = $all - ($items | ForEach-Object { [math]::Max((Get-Size $_.Final), (Get-Size $_.Part)) } | Measure-Object -Sum).Sum
$free = (New-Object IO.DriveInfo $drive).AvailableFreeSpace
Write-Log ('{0} files, {1:N1} GB total, {2:N1} GB to download, {3:N0} GB free' -f @($items).Count, ($all / 1e9), ($need / 1e9), ($free / 1e9))
if ($free -lt $need + 5GB) { Write-Log 'ERROR not enough free space'; exit 4 }

$lastLog = Get-Date; $lastBytes = $null
try {
    while ($items | Where-Object { $_.State -notin 'done', 'failed' }) {

        # The external drive has dropped before: wait for it instead of failing.
        if (-not (Test-Path $drive)) {
            Write-Log "WARN drive $drive disappeared, waiting up to 30 min"
            $until = (Get-Date).AddMinutes(30)
            while (-not (Test-Path $drive) -and (Get-Date) -lt $until) { Start-Sleep 5 }
            if (-not (Test-Path $drive)) { Write-Log 'ERROR drive did not come back'; exit 2 }
            Write-Log 'drive is back, resuming'
        }

        foreach ($i in $items) {
            if ($i.State -eq 'load' -and $i.Proc.HasExited) {
                $s = Get-Size $i.Part
                if ($s -eq $i.Size) { $i.State = 'loaded' }
                elseif ($i.Tries -ge $MaxAttempts) { $i.State = 'failed'; Write-Log "FAILED $($i.Name): too many attempts" }
                else {
                    if ($s -gt $i.Size) { Remove-Item -LiteralPath $i.Part }
                    Write-Log ('retry {0} at {1:N0} MB (attempt {2})' -f $i.Name, ($s / 1e6), $i.Tries)
                    $i.State = 'wait'; $i.NotBefore = (Get-Date).AddSeconds(10)
                }
            }
            elseif ($i.State -eq 'hash' -and $i.Job.State -ne 'Running') {
                $h = Receive-Job $i.Job -ErrorAction SilentlyContinue; Remove-Job $i.Job -Force; $i.Job = $null
                if (-not $h) { $i.State = 'loaded' }                       # could not read it, try again
                elseif ($h -eq $i.ETag) {
                    Move-Item -LiteralPath $i.Part -Destination $i.Final; $i.State = 'done'; Write-Log "OK checksum $($i.Name)"
                }
                else {
                    $i.BadHash++; Write-Log "BAD checksum $($i.Name)"
                    if ($i.BadHash -ge 2) { $i.State = 'failed' } else { Remove-Item -LiteralPath $i.Part; $i.State = 'wait' }
                }
            }
        }

        # Hash one file at a time, to spare the hard drive.
        if (-not ($items | Where-Object State -eq 'hash')) {
            $i = $items | Where-Object State -eq 'loaded' | Select-Object -First 1
            if ($i) {
                $i.Job = Start-Job -ArgumentList $i.Part -ScriptBlock $hashScript
                $i.State = 'hash'
            }
        }

        while (@($items | Where-Object State -eq 'load').Count -lt $Parallel) {
            $i = $items | Where-Object { $_.State -eq 'wait' -and $_.NotBefore -le (Get-Date) } | Select-Object -First 1
            if (-not $i) { break }
            if ((Get-Size $i.Part) -eq $i.Size) { $i.State = 'loaded'; continue }
            $i.Tries++
            $i.Proc = Start-Process curl.exe -PassThru -WindowStyle Hidden -ArgumentList @(
                '-sf', '-C', '-', '--connect-timeout', '20', '--speed-limit', '20000', '--speed-time', '60', '-o', "`"$($i.Part)`"", "$base/$($i.Name)")
            $i.State = 'load'
        }

        if (((Get-Date) - $lastLog).TotalSeconds -ge 120 -or $null -eq $lastBytes) {
            $have = ($items | ForEach-Object { [math]::Max((Get-Size $_.Final), (Get-Size $_.Part)) } | Measure-Object -Sum).Sum
            if ($null -ne $lastBytes) {
                $rate = ($have - $lastBytes) / ((Get-Date) - $lastLog).TotalSeconds
                $eta = if ($rate -gt 0) { '{0:N0} min' -f (($all - $have) / $rate / 60) } else { '?' }
                Write-Log ('{0:N1}/{1:N1} GB ({2:P0}), {3:N1} MB/s, about {4} left, {5} files verified' -f ($have / 1e9), ($all / 1e9), ($have / $all), ($rate / 1e6), $eta, @($items | Where-Object State -eq 'done').Count)
            }
            $lastBytes = $have; $lastLog = Get-Date
        }
        Start-Sleep 2
    }
}
finally {
    foreach ($i in $items) {
        if ($i.Proc -and -not $i.Proc.HasExited) { $i.Proc.Kill() }
        if ($i.Job) { Remove-Job $i.Job -Force }
    }
}

$bad = @($items | Where-Object State -eq 'failed')
Write-Log ('FINISHED: {0} ok, {1} failed' -f @($items | Where-Object State -eq 'done').Count, $bad.Count)
if ($bad.Count) { $bad | ForEach-Object { Write-Log "failed: $($_.Name)" }; exit 1 }
exit 0
