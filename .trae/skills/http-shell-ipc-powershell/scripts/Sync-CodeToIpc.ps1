<#
.SYNOPSIS
  Hard-sync local git HEAD to the industrial-PC working tree (force-overwrite,
  ignoring any local edits on the IPC), verify every file by hash, then optionally
  run build.py. Designed so that after sync, `build.py --kill` compiles directly.

.DESCRIPTION
  Source of truth = local repo HEAD. Flow:
    1. verify local working tree is clean (so working tree == HEAD)
    2. `git ls-tree -r -l HEAD` -> path + blob hash + size (instant, no disk read)
    3. drop non-build dirs (Reference/, docs/, .trae/, ...) and oversize files
    4. IPC computes `git hash-object` per kept path; compare with blob hash
    5. files that differ / are missing -> force-overwrite via /rfb/file/upload
       (local file is copied to an ASCII temp path first, because the local repo
        path contains Chinese and curl -F file=@<chinese> corrupts bytes)
    6. re-hash on IPC to verify; all must match
    7. with -Build: run build.py in background, poll every 15s
  Files that exist only on the IPC are NOT deleted (safe for build output / configs).

.PARAMETER Url         IPC HTTP Shell address (default this project 192.168.1.99:10022)
.PARAMETER LocalRepo   local git repo root (auto-detected under <workspace>/CodeBase if empty)
.PARAMETER RemoteRepo  IPC repo root
.PARAMETER Exclude     regex list matched against repo-relative '/'-paths; default skips non-build dirs
.PARAMETER All         sync every tracked file (clears -Exclude)
.PARAMETER MaxSizeMb   skip tracked files larger than this (default 50)
.PARAMETER Include     extra pathspecs passed to git ls-tree (narrow the set)
.PARAMETER Build       after sync, run build.py --kill on the IPC
.PARAMETER BuildNoKill after sync, run build.py (no --kill)
.PARAMETER StartApp    after a successful build, launch JustSmart.App.exe on the IPC
.PARAMETER AppExe      override the App exe path
.PARAMETER PollSeconds build poll interval, default 15 (IPC build takes ~15-20s)
.PARAMETER AllowDirty  allow syncing even if the local working tree has uncommitted changes
.PARAMETER WhatIf      only list files that would be overwritten; do not upload
.PARAMETER NoVerify    skip the post-upload hash verification
#>
[CmdletBinding()]
param(
    [string]$Url = "http://192.168.1.99:10022",
    [string]$LocalRepo = "",
    [string]$RemoteRepo = "D:\JustSmartAuto\SeatBeltInspection_2611161012",
    [string[]]$Exclude = @(
        '^Reference/', '^docs/', '^\.trae/', '^screenshots/', '^cad_drawing/',
        '^placeholder_image', '^inovance_plc/', '^vproj/',
        '(^|/)\.zig-cache/', '(^|/)bin/', '(^|/)obj/',
        '(^|/)AssemblyInfo\.cs$'   # build.py rewrites the version every build; always differs
    ),
    [switch]$All,
    [int]$MaxSizeMb = 50,
    [string[]]$Include,
    [switch]$Build,
    [switch]$BuildNoKill,
    [switch]$StartApp,
    [string]$AppExe,
    [string]$Python = "python",
    [int]$PollSeconds = 15,
    [int]$BuildTimeoutSec = 240,
    [switch]$AllowDirty,
    [switch]$WhatIf,
    [switch]$NoVerify
)

$ErrorActionPreference = 'Stop'
$base = $Url.Trim().TrimEnd('/')
if ($base -notmatch '^https?://') { $base = "http://$base" }

function Write-Step($m)  { Write-Host "==> $m" -ForegroundColor Cyan }
function Write-Ok($m)    { Write-Host "    [ok] $m" -ForegroundColor Green }
function Write-Warn2($m) { Write-Host "    [warn] $m" -ForegroundColor Yellow }
function Write-Fail($m)  { Write-Host "    [FAIL] $m" -ForegroundColor Red }

# ---------- 0. auto-detect local repo ----------
if (-not $LocalRepo) {
    $searchRoots = @()
    if ($PSScriptRoot) { $searchRoots += (Split-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent) -Parent) }
    $searchRoots += (Get-Location).Path
    foreach ($sr in $searchRoots) {
        $cb = Join-Path $sr 'CodeBase'
        if (Test-Path -LiteralPath $cb) {
            $found = Get-ChildItem -LiteralPath $cb -Directory -Filter 'SeatBeltInspection_*' -ErrorAction SilentlyContinue |
                Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName '.git') } |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($found) { $LocalRepo = $found.FullName; break }
        }
    }
}
if (-not $LocalRepo -or -not (Test-Path -LiteralPath (Join-Path $LocalRepo '.git'))) {
    Write-Fail "cannot auto-detect local repo; pass -LocalRepo explicitly"; exit 1
}
Write-Ok ("local repo = $LocalRepo")

# ---------- 1. health ----------
Write-Step "health check $base/health"
try {
    $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 8
    if ($h.status -ne 'running' -and $h.status -ne 'ok') { throw "status=$($h.status)" }
    Write-Ok "shell=$($h.shell)"
} catch { Write-Fail "IPC unreachable: $($_.Exception.Message)"; exit 1 }

# ---------- 2. clean working tree check ----------
$env:GIT_PAGER = 'cat'
$dirty = & git -C $LocalRepo status --porcelain
if ($dirty -and -not $AllowDirty) {
    Write-Fail "local working tree is dirty (uncommitted changes). Commit/stash first, or pass -AllowDirty."
    Write-Host "--- changed files ---"
    $dirty | Select-Object -First 30 | ForEach-Object { Write-Host "  $_" }
    exit 1
}
if ($dirty) { Write-Warn2 "working tree dirty; -AllowDirty set, syncing working tree (not strictly HEAD)" }

# ---------- 3. ls-tree HEAD -> path + blob hash + size ----------
Write-Step "git ls-tree -r -l HEAD"
$lsArgs = @('-C', $LocalRepo, 'ls-tree', '-r', '-l', 'HEAD')
if ($Include -and $Include.Count -gt 0) { $lsArgs += '--'; $lsArgs += $Include }
if ($All) { $Exclude = @() }
$maxBytes = $MaxSizeMb * 1MB
$localMap = @{}   # rel (/) -> blob hash
$localSize = @{}
$skipped = 0
$lines = & git @lsArgs
foreach ($line in $lines) {
    if ($line -match '^\d+\s+blob\s+([0-9a-f]+)\s+(\d+)\t(.+)$') {
        $hash = $matches[1]; $size = [int64]$matches[2]
        $path = $matches[3].Trim('"')
        # core.quotePath escapes non-ASCII bytes as \xxx; those are docs/assets with
        # Chinese names (and would also break path handling on the IPC). Keep ASCII only.
        if ($path -match '\\[0-7]{3}') { continue }
        $excluded = $false
        foreach ($pat in $Exclude) { if ($path -match $pat) { $excluded = $true; break } }
        if ($excluded) { continue }
        if ($size -gt $maxBytes) { $skipped++; continue }
        $localMap[$path] = $hash
        $localSize[$path] = $size
    }
}
Write-Ok ("kept " + $localMap.Count + " files" + $(if ($skipped) { " (skipped $skipped oversize)" }))
if ($localMap.Count -eq 0) { Write-Fail "no files to sync (all excluded?)"; exit 1 }

# ---------- 4. staging: paths.txt + helper ----------
$staging = 'D:\JustSmartAuto\_sync'
$pathsRemote = "$staging\paths.txt"
$preRemote   = "$staging\hashes_pre.txt"
$postRemote  = "$staging\hashes_post.txt"
$helperRemote = "$staging\_sync_hash.ps1"

$tmpRoot = Join-Path $env:TEMP ("sync_ipc_" + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$pathsLocal = Join-Path $tmpRoot 'paths.txt'
$localMap.Keys | Sort-Object | Set-Content -LiteralPath $pathsLocal -Encoding ASCII

# helper: per path -> Test-Path + git hash-object (autocrlf-normalized, == blob hash)
$helper = @'
param($Mode,$Repo,$PathsFile,$OutFile)
$ErrorActionPreference='Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$paths = Get-Content -LiteralPath $PathsFile
$sb = New-Object System.Text.StringBuilder
foreach ($rel in $paths) {
  $rel = $rel.Trim()
  if ($rel -eq '') { continue }
  $full = Join-Path $Repo $rel
  if (Test-Path -LiteralPath $full -PathType Leaf) {
    $h = (& git hash-object -- $full)
    [void]$sb.AppendLine("$rel`t$h")
  } else { [void]$sb.AppendLine("$rel`tMISSING") }
}
[IO.File]::WriteAllText($OutFile, $sb.ToString(), [Text.Encoding]::ASCII)
Write-Host ("HASH_DONE count=" + $paths.Count + " mode=" + $Mode)
'@
$helperLocal = Join-Path $tmpRoot '_sync_hash.ps1'
Set-Content -LiteralPath $helperLocal -Value $helper -Encoding ASCII

function Send-File($local, $remote) {
    # /rfb/file/upload returns {"status":"success",...}; curl exit 0 even on server-side
    # rejection, so we MUST check the response body (otherwise missing-dir uploads lie).
    $resp = curl.exe -sS -X POST "$base/rfb/file/upload" -F "file=@$local" -F "path=$remote"
    if ($LASTEXITCODE -ne 0) { throw "upload curl failed: $local -> $remote" }
    if ("$resp" -notmatch '"status"\s*:\s*"success"') { throw "upload rejected: $remote ; resp=$resp" }
}
function Recv-File($remote, $local) {
    # /rfb/file/download requires a JSON body, NOT multipart -F (multipart downloads empty)
    $body = @{ path = $remote } | ConvertTo-Json -Compress
    $jsonFile = Join-Path $tmpRoot ("dl_" + [guid]::NewGuid().ToString('N').Substring(0,6) + '.json')
    [IO.File]::WriteAllText($jsonFile, $body, [Text.Encoding]::ASCII)
    curl.exe -sS -X POST "$base/rfb/file/download" -H "Content-Type: application/json" --data-binary "@$jsonFile" -o $local
    if ($LASTEXITCODE -ne 0) { throw "download failed: $remote" }
}
function Run-Remote($cmd, $timeout = 60) {
    $payload = @{ command = $cmd; timeout = $timeout } | ConvertTo-Json -Compress
    $body = [Text.Encoding]::UTF8.GetBytes($payload)
    $resp = Invoke-RestMethod -Uri "$base/exec" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec ($timeout + 20)
    if ($resp.stdout) { [Console]::Out.Write($resp.stdout) }
    if ($resp.stderr) { [Console]::Error.WriteLine($resp.stderr) }
    if ($resp.timeout) { throw "remote command timed out (>${timeout}s)" }
    return $resp
}

Write-Step "upload paths.txt + helper to IPC $staging"
Run-Remote "New-Item -ItemType Directory -Force -Path '$staging' | Out-Null; Write-Host OK" 15 | Out-Null
Send-File $pathsLocal $pathsRemote
Send-File $helperLocal $helperRemote
Write-Ok "staging ready"

function Get-RemoteHashes($outRemote, $outLocal, $mode) {
    $cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File '$helperRemote' -Mode '$mode' -Repo '$RemoteRepo' -PathsFile '$pathsRemote' -OutFile '$outRemote'"
    Run-Remote $cmd 180 | Out-Null
    Recv-File $outRemote $outLocal
    $map = @{}
    Get-Content -LiteralPath $outLocal | ForEach-Object {
        $i = $_.IndexOf("`t")
        if ($i -gt 0) { $map[$_.Substring(0,$i)] = $_.Substring($i+1) }
    }
    return $map
}

# ---------- 5. pre-check ----------
Write-Step "compute IPC hashes (pre-check)"
$preLocal = Join-Path $tmpRoot 'pre.txt'
$remoteMap = Get-RemoteHashes $preRemote $preLocal 'pre'
Write-Ok ("remote returned " + $remoteMap.Count + " entries")

$need = @()
foreach ($rel in ($localMap.Keys | Sort-Object)) {
    $rh = $remoteMap[$rel]
    if (-not $rh -or $rh -eq 'MISSING' -or $rh -ne $localMap[$rel]) { $need += $rel }
}
Write-Host ("    diffs: " + $need.Count + " / " + $localMap.Count + " files")
if ($need.Count -gt 0) {
    $need | Select-Object -First 25 | ForEach-Object { Write-Host "      - $_" }
    if ($need.Count -gt 25) { Write-Host "      ... $($need.Count) total" }
}

if ($WhatIf) {
    Write-Warn2 "-WhatIf: not uploading. Cleaning temp."
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    exit 0
}
if ($need.Count -eq 0) {
    Write-Ok "no diffs; IPC already matches HEAD."
} else {
    # ---------- 6. upload differing files ----------
    Write-Step "force-overwrite $($need.Count) file(s)"
    # ensure every target parent dir exists on the IPC first; /rfb/file/upload does NOT
    # create parent dirs and silently fails to write when they're missing.
    $parents = $need | ForEach-Object { Split-Path (Join-Path $RemoteRepo ($_ -replace '/','\')) -Parent } | Sort-Object -Unique
    if ($parents.Count -gt 0) {
        $parentsArg = ($parents | ForEach-Object { "'$_'" }) -join ','
        Run-Remote "New-Item -ItemType Directory -Force -Path @($parentsArg) | Out-Null; Write-Host 'dirs_created_ok'" 30 | Out-Null
    }
    $upDir = Join-Path $tmpRoot 'up'; New-Item -ItemType Directory -Force -Path $upDir | Out-Null
    $ok = 0; $fail = @()
    $i = 0
    foreach ($rel in $need) {
        $i++
        $src = Join-Path $LocalRepo ($rel -replace '/','\')
        $tmpName = "f_{0:D5}.bin" -f $i
        $tmpSrc = Join-Path $upDir $tmpName
        try {
            Copy-Item -LiteralPath $src -Destination $tmpSrc -Force
            $dst = Join-Path $RemoteRepo ($rel -replace '/','\')
            Send-File $tmpSrc $dst
            $ok++
        } catch { $fail += "$rel : $($_.Exception.Message)" }
    }
    Write-Host ("    uploaded " + $ok + " ok, " + $fail.Count + " failed")
    foreach ($f in $fail) { Write-Fail $f }
    if ($fail.Count -gt 0) { Write-Fail "upload failures, aborting"; exit 1 }

    # ---------- 7. verify ----------
    if (-not $NoVerify) {
        Write-Step "recompute IPC hashes (verify)"
        $postLocal = Join-Path $tmpRoot 'post.txt'
        $postMap = Get-RemoteHashes $postRemote $postLocal 'verify'
        $mismatch = @()
        foreach ($rel in $localMap.Keys) {
            if ($postMap[$rel] -ne $localMap[$rel]) { $mismatch += $rel }
        }
        if ($mismatch.Count -gt 0) {
            Write-Fail ("verify failed: " + $mismatch.Count + " file(s) hash mismatch")
            $mismatch | Select-Object -First 25 | ForEach-Object { Write-Host "      - $_" }
            exit 1
        }
        Write-Ok ("all " + $localMap.Count + " file(s) hash match")
    } else { Write-Warn2 "-NoVerify: skipped verification" }
}

# ---------- 8. optional build ----------
if ($Build -or $BuildNoKill) {
    $argList = if ($Build) { @('build.py','--kill') } else { @('build.py') }
    $outLog = "$staging\build_out.txt"; $errLog = "$staging\build_err.txt"
    Write-Step ("background build on IPC: " + ($argList -join ' ') + " (poll every ${PollSeconds}s)")
    $argJoined = ($argList | ForEach-Object { "'$_'" }) -join ','
    Run-Remote "Start-Process -FilePath '$Python' -ArgumentList @($argJoined) -WorkingDirectory '$RemoteRepo' -RedirectStandardOutput '$outLog' -RedirectStandardError '$errLog' -NoNewWindow; Write-Host 'BUILD_STARTED'" 20 | Out-Null

    $deadline = (Get-Date).AddSeconds($BuildTimeoutSec)
    $done = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds $PollSeconds
        $r = Run-Remote @"
`$p = Get-Process -Name python -ErrorAction SilentlyContinue
if (`$p) { Write-Host ('RUNNING pid=' + (`$p.Id -join ',')) } else { Write-Host 'DONE' }
if (Test-Path '$outLog') { Get-Content '$outLog' -Tail 8 }
if (Test-Path '$errLog') { Write-Host '---ERR---'; Get-Content '$errLog' -Tail 8 }
"@ 25
        if ($r.stdout -match 'DONE') { $done = $true; break }
    }
    if (-not $done) { Write-Fail "build timed out (>${BuildTimeoutSec}s)"; exit 1 }

    $check = Run-Remote @"
`$o = if (Test-Path '$outLog') { Get-Content '$outLog' -Raw } else { '' }
`$e = if (Test-Path '$errLog') { Get-Content '$errLog' -Raw } else { '' }
# build.py prints "编译成功" on success; build the pattern from codepoints so this
# script stays pure-ASCII (PS5 reads no-BOM .ps1 as GBK and would mangle inline CJK).
`$okPat = -join @([char]0x7F16,[char]0x8BD1,[char]0x6210,[char]0x529F)
`$okBuild = (`$o -match `$okPat) -and (`$o -notmatch 'Build FAILED') -and (`$o -notmatch 'error CS') -and (`$e -notmatch 'error CS')
Write-Host ('BUILD_OK=' + `$okBuild)
if (-not `$okBuild) { Write-Host '--- out tail ---'; Get-Content '$outLog' -Tail 30; Write-Host '--- err tail ---'; Get-Content '$errLog' -Tail 30 }
"@ 25
    if ($check.stdout -match 'BUILD_OK=True') { Write-Ok "build succeeded" } else { Write-Fail "build failed, see log above"; exit 1 }

    if ($StartApp) {
        $exe = if ($AppExe) { $AppExe } else { Join-Path $RemoteRepo 'JustSmart.App\bin\x64\Release\JustSmart.App.exe' }
        Write-Step "launch App: $exe"
        Run-Remote "Start-Process -FilePath '$exe' -WorkingDirectory (Split-Path '$exe' -Parent); Start-Sleep 2; Get-Process -Name JustSmart.App -ErrorAction SilentlyContinue | Select-Object Id,ProcessName | Format-Table -AutoSize" 25 | Out-Null
    }
}

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Step "sync done."
exit 0
