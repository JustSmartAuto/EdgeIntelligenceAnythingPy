<#
.SYNOPSIS
  Force a Chromium-based browser/Electron app onto the AMD discrete GPU for WebGPU,
  optionally verify adapter.info, and roll back the registry preference.

.DESCRIPTION
  On hybrid-graphics Windows laptops Chromium often defaults to the Intel iGPU for
  WebGPU, and older AMD cards (Polaris/GCN) may be on the GPU blocklist. This script:
    1. Detects AMD discrete GPUs via WMI.
    2. Backs up and writes HKCU:\Software\Microsoft\DirectX\UserGpuPreferences
       value = <full exe path>  ->  "GpuPreference=2;"  (High performance = dGPU).
    3. (Verify mode) Starts a localhost HttpListener probe, launches the exe with
       blocklist-bypass + Vulkan flags, collects navigator.gpu adapter.info via POST,
       and reports vendor/architecture. Cleans up the probe process and restores the
       registry afterwards (unless -Keep).
    4. (Restore mode) Reverts the registry value from backup.

  No Python dependency; uses only built-in PowerShell + .NET.

.PARAMETER ExePath
  Full path to the browser/Electron executable (e.g. chrome.exe or your app.exe).

.PARAMETER Mode
  Force   = set registry + print required launch flags (persistent; use -Launch to also start).
  Verify  = set -> probe -> report -> restore (temporary verification).
  Restore = undo from backup.
  Default = Force.

.PARAMETER Url
  URL to open in Force -Launch mode. Ignored in Verify (probe URL is used).

.PARAMETER ExtraFlags
  Additional Chromium switches appended in Force -Launch / Verify launch.

.PARAMETER Port
  Localhost port for the probe HttpListener (Verify mode). Default 8765.

.PARAMETER WaitSec
  Seconds to wait for the probe report. Default 12.

.PARAMETER Launch
  Force mode: also start the exe with the recommended flags.

.PARAMETER Keep
  Verify mode: do NOT restore the registry after probing (leave it forced).

.EXAMPLE
  # Verify this machine can do AMD WebGPU (uses Chrome, restores after)
  powershell -ExecutionPolicy Bypass -File .\Invoke-WebGpuAmdForce.ps1 `
    -ExePath "C:\Program Files\Google\Chrome\Application\chrome.exe" -Mode Verify

.EXAMPLE
  # Persistently force your Electron app onto the AMD dGPU
  powershell -ExecutionPolicy Bypass -File .\Invoke-WebGpuAmdForce.ps1 `
    -ExePath "C:\MyApp\MyApp.exe" -Mode Force -Launch

.EXAMPLE
  # Undo
  powershell -ExecutionPolicy Bypass -File .\Invoke-WebGpuAmdForce.ps1 `
    -ExePath "C:\MyApp\MyApp.exe" -Mode Restore
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ExePath,

    [ValidateSet('Force', 'Verify', 'Restore')]
    [string]$Mode = 'Force',

    [string]$Url = 'about:blank',

    [string[]]$ExtraFlags = @(),

    [int]$Port = 8765,

    [int]$WaitSec = 12,

    [switch]$Launch,

    [switch]$Keep
)

$ErrorActionPreference = 'Stop'

# --- Paths ---
$ExePath = [System.IO.Path]::GetFullPath($ExePath)
$TempProfile = Join-Path $env:TEMP ('webgpu-amd-probe-' + [System.IO.Path]::GetRandomFileName())

# --- GPU detection ---
function Get-AmdGpus {
    try {
        $gpus = Get-CimInstance Win32_VideoController -ErrorAction Stop
    } catch {
        Write-Warning "WMI query failed: $_"
        return @()
    }
    $amd = @()
    foreach ($g in $gpus) {
        $name = [string]$g.Name
        if ($name -match 'AMD|ATI|Radeon') {
            # skip virtual display adapters that impersonate AMD names
            if ($name -match 'Parsec|Oray|Sunshine|Idd|Virtual') { continue }
            $amd += [pscustomobject]@{
                Name        = $name
                Vendor      = [string]$g.AdapterCompatibility
                Driver      = [string]$g.DriverVersion
                VideoProc   = [string]$g.VideoProcessor
            }
        }
    }
    return $amd
}

Write-Host "=== Detecting GPUs ===" -ForegroundColor Cyan
$amd = Get-AmdGpus
if ($amd.Count -eq 0) {
    Write-Warning "No AMD physical GPU detected on this machine (WMI Win32_VideoController)."
    Write-Warning "WebGPU cannot be forced to AMD. Aborting."
    exit 2
}
$amd | Format-Table -AutoSize | Out-String | Write-Host

# --- Registry helpers (.NET API; avoids PS provider quirks with exe-path value names) ---
$RegSubKey = 'Software\Microsoft\DirectX\UserGpuPreferences'
$RegName   = $ExePath
$RegVal    = 'GpuPreference=2;'   # 2 = High performance (discrete GPU)

function Open-RegKey([switch]$Write) {
    return [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($RegSubKey, [bool]$Write)
}

# Backup is stored in a per-exe file named by an MD5 of the exe path, so we never
# need JSON or dynamic property names (those break when the name contains
# backslashes or colons, as a full exe path does).
function Get-BackupFile {
    $md5 = [System.Security.Cryptography.MD5]::Create()
    $hash = -join ($md5.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($RegName)) | ForEach-Object { $_.ToString('x2') })
    return (Join-Path $env:TEMP ("webgpu-amd-pref-$hash.txt"))
}

function Backup-Original {
    $rk = Open-RegKey -Write
    $existing = $rk.GetValue($RegName, $null)
    $bf = Get-BackupFile
    if ($null -eq $existing) { Set-Content -Path $bf -Value '__ABSENT__' -Encoding UTF8 }
    else { Set-Content -Path $bf -Value ([string]$existing) -Encoding UTF8 }
    Write-Host "Backed up original value for [$RegName] -> [$((Get-Content -Path $bf -Raw).Trim())]"
    $rk.Close()
}

function Set-HighPerf {
    $rk = Open-RegKey -Write
    $rk.SetValue($RegName, $RegVal, [Microsoft.Win32.RegistryValueKind]::String)
    $rk.Close()
    Write-Host "Set [$RegName] = '$RegVal' (High performance / dGPU)" -ForegroundColor Green
}

function Restore-Pref {
    $bf = Get-BackupFile
    $rk = Open-RegKey -Write
    if (Test-Path $bf) {
        $orig = (Get-Content -Path $bf -Raw).Trim()
        if ($orig -eq '__ABSENT__' -or [string]::IsNullOrWhiteSpace($orig)) {
            $rk.DeleteValue($RegName, $false)
            Write-Host "Restored: removed [$RegName] (was unset originally)" -ForegroundColor Yellow
        } else {
            $rk.SetValue($RegName, $orig, [Microsoft.Win32.RegistryValueKind]::String)
            Write-Host "Restored: [$RegName] = '$orig'" -ForegroundColor Yellow
        }
        Remove-Item -Path $bf -Force -ErrorAction SilentlyContinue
    } else {
        $rk.DeleteValue($RegName, $false)
        Write-Host "No backup found; removed [$RegName] if present." -ForegroundColor Yellow
    }
    $rk.Close()
}

# --- Probe HTML (embedded, single-quoted here-string: no expansion) ---
$ProbeHtml = @'
<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>WebGPU AMD Probe</title></head>
<body><pre id="out" style="font-size:16px;white-space:pre-wrap;">Loading...</pre>
<script>
(async () => {
  const out = document.getElementById('out');
  const report = { userAgent: navigator.userAgent, hasGpu: !!navigator.gpu, adapters: [] };
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  try {
    if (navigator.gpu) {
      for (const pp of ['high-performance','low-power', undefined]) {
        const label = pp || 'default';
        const opts = pp ? { powerPreference: pp } : {};
        try {
          const a = await navigator.gpu.requestAdapter(opts);
          if (!a) { report.adapters.push({label, adapter:null}); continue; }
          let info = {};
          try { const i = await a.info; info = {vendor:i.vendor, architecture:i.architecture, device:i.device, description:i.description}; }
          catch(e){ info = {infoError: String(e)}; }
          report.adapters.push({
            label, isFallbackAdapter: a.isFallbackAdapter, info,
            maxBufferSize: a.limits.maxBufferSize,
            features: [...a.features]
          });
        } catch (e) { report.adapters.push({label, error: String(e)}); }
      }
    }
  } catch (e) { report.topError = String(e); }
  out.textContent = JSON.stringify(report, null, 2);
  let posted = false;
  for (let i = 0; i < 3 && !posted; i++) {
    try {
      await fetch('/report', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(report) });
      posted = true;
      out.textContent += '\n\n[reported to server]';
    } catch (e) { await sleep(800); }
  }
})();
</script></body></html>
'@

function Get-ChromiumFlags($probeUrl, [switch]$ForProbe) {
    # Core flags that unblock AMD WebGPU. -ForProbe adds an isolated temp profile
    # so the verification launch never touches the user's real browser profile.
    $flags = @('--ignore-gpu-blocklist', '--disable-gpu-blocklist', '--enable-unsafe-webgpu')
    if ($ForProbe) {
        $flags = @("--user-data-dir=$TempProfile", '--no-first-run', '--no-default-browser-check') + $flags
    }
    if ($ExtraFlags) { $flags += $ExtraFlags }
    if ($probeUrl) { $flags += $probeUrl }
    return $flags
}

function Close-ProbeProcess {
    # Kill only the processes launched for THIS probe (identified by the temp profile path).
    Get-CimInstance Win32_Process -Filter "Name='$(Split-Path $ExePath -Leaf)'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like "*$TempProfile*" } |
        ForEach-Object {
            Write-Host "  stopping probe PID $($_.ProcessId)"
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
}

# --- Verify: start probe listener, launch, collect ---
function Invoke-Verify {
    $listener = New-Object System.Net.HttpListener
    $prefix = "http://127.0.0.1:$Port/"
    $listener.Prefixes.Add($prefix)
    try { $listener.Start() }
    catch {
        Write-Error "HttpListener failed to start on $prefix (need free port / no urlacl conflict). $_"
        exit 3
    }
    Write-Host "Probe server listening on $prefix" -ForegroundColor Cyan

    $reportFile = Join-Path $env:TEMP ('webgpu-report-' + [guid]::NewGuid().ToString('N') + '.json')
    $done = $false

    $probeUrl = "http://127.0.0.1:$Port/"
    $flags = Get-ChromiumFlags $probeUrl -ForProbe
    Write-Host "Launching: $ExePath" -ForegroundColor Cyan
    Write-Host "  flags: $($flags -join ' ')"
    $proc = Start-Process -FilePath $ExePath -ArgumentList $flags -PassThru

    # In-process async context handling. Do NOT use Start-Job here: it cannot
    # marshal a live HttpListener .NET object across the job process boundary.
    $deadline = (Get-Date).AddSeconds($WaitSec)
    $ctxTask = $listener.GetContextAsync()
    while ((Get-Date) -lt $deadline -and -not $done) {
        if ($ctxTask.Wait(500)) {
            $ctx = $ctxTask.Result
            $req = $ctx.Request; $res = $ctx.Response
            if ($req.HttpMethod -eq 'GET') {
                $buf = [System.Text.Encoding]::UTF8.GetBytes($ProbeHtml)
                $res.ContentType = 'text/html; charset=utf-8'
                $res.ContentLength64 = $buf.Length
                $res.OutputStream.Write($buf, 0, $buf.Length)
                $res.OutputStream.Close()
                $ctxTask = $listener.GetContextAsync()
            } elseif ($req.HttpMethod -eq 'POST' -and $req.Url.AbsolutePath -eq '/report') {
                $ms = New-Object System.IO.MemoryStream
                $req.InputStream.CopyTo($ms)
                [System.IO.File]::WriteAllBytes($reportFile, $ms.ToArray())
                $res.StatusCode = 200
                $res.OutputStream.Close()
                $done = $true
            } else {
                $res.StatusCode = 404
                $res.OutputStream.Close()
                $ctxTask = $listener.GetContextAsync()
            }
        }
        if (Test-Path $reportFile) { $done = $true }
    }

    Close-ProbeProcess
    if ($listener.IsListening) { $listener.Stop() }
    $listener.Close()

    Write-Host ""
    Write-Host "=== Probe Result ===" -ForegroundColor Cyan
    if (-not $done -or -not (Test-Path $reportFile)) {
        Write-Warning "No probe report received within $WaitSec s."
        Write-Warning "The app may not be Chromium-based, may have blocked the localhost probe, or flags were ignored."
        return $false
    }
    $raw = Get-Content $reportFile -Raw
    Remove-Item $reportFile -Force -ErrorAction SilentlyContinue
    try {
        $json = $raw | ConvertFrom-Json
    } catch {
        Write-Warning "Report is not valid JSON:"
        Write-Host $raw
        return $false
    }
    Write-Host ("userAgent: " + $json.userAgent)
    Write-Host ("navigator.gpu present: " + $json.hasGpu)
    $anyAmd = $false
    foreach ($a in $json.adapters) {
        $line = "  [$($a.label)] "
        if ($a.adapter -eq $null -or -not $a.info) {
            $line += "adapter=null"
        } else {
            $v = $a.info.vendor; $ar = $a.info.architecture
            $line += "vendor=$v architecture=$ar fallback=$($a.isFallbackAdapter) maxBuffer=$($a.maxBufferSize)"
            if ($v -eq 'amd') { $anyAmd = $true }
        }
        Write-Host $line
    }
    Write-Host ""
    if ($anyAmd) {
        Write-Host "RESULT: WebGPU backend is AMD (vendor=amd)." -ForegroundColor Green
        return $true
    } else {
        Write-Host "RESULT: WebGPU backend is NOT AMD (still iGPU or fallback)." -ForegroundColor Red
        return $false
    }
}

# --- Main dispatch ---
switch ($Mode) {
    'Restore' {
        Restore-Pref
        exit 0
    }
    'Force' {
        Backup-Original
        Set-HighPerf
        Write-Host ""
        Write-Host "Recommended launch flags (append to $ExePath):" -ForegroundColor Cyan
        (Get-ChromiumFlags) -join ' ' | Write-Host
        Write-Host "  (Electron apps must append these in main process: app.commandLine.appendSwitch(...), or pass as args if forwarded.)"
        if ($Launch) {
            $flags = Get-ChromiumFlags
            Write-Host "Launching $ExePath ..."
            Start-Process -FilePath $ExePath -ArgumentList $flags
        } else {
            Write-Host "(-Launch not specified; registry is set, app is NOT started.)"
        }
        Write-Host "To undo:  -Mode Restore" -ForegroundColor DarkGray
        exit 0
    }
    'Verify' {
        Backup-Original
        Set-HighPerf
        $ok = Invoke-Verify
        if (-not $Keep) { Restore-Pref } else { Write-Host "-Keep specified: registry preference left in place." -ForegroundColor Yellow }
        if ($ok) { exit 0 } else { exit 1 }
    }
}
