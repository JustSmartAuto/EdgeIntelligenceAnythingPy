$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$project = Join-Path $root "PatchCoreBrowser.csproj"
$dist = Join-Path $root "dist"

$required = @(
    "web\index.html",
    "web\demo.js",
    "web\vendor\tf.min.js",
    "web\vendor\tf-backend-webgpu.min.js",
    "web\model\model.json",
    "web\model\bank.bin",
    "Assets\patchcore.ico"
)
foreach ($rel in $required) {
    $path = Join-Path $root $rel
    if (!(Test-Path $path) -or (Get-Item $path).Length -eq 0) {
        throw "Missing asset: $rel (sync the web folder from reference/patchcore-tfjs first)"
    }
}

& dotnet restore $project --ignore-failed-sources
if ($LASTEXITCODE -ne 0) { throw "NuGet restore failed" }

& dotnet build $project -c Release --no-restore
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

New-Item -ItemType Directory -Force -Path $dist | Out-Null
$built = Join-Path $root "bin\Release\net48\PatchCoreBrowser.exe"
$target = Join-Path $dist "PatchCoreBrowser.exe"
Copy-Item $built $target -Force
Write-Host "Single-file tool: $target"
