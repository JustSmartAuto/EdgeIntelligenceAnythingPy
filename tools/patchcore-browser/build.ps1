$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$project = Join-Path $root "PatchCoreBrowser.csproj"
$dist = Join-Path $root "dist"

# Copy the animated AVIF dataset into the embedded site without duplicating it in Git.
$datasetSource = Join-Path $root "..\..\tests\mvtec_ad1\grid"
$datasetTarget = Join-Path $root "web\dataset\grid"
if (!(Test-Path (Join-Path $datasetSource "train__good.avif"))) {
    throw "Missing dataset: $datasetSource"
}
if (Test-Path $datasetTarget) { Remove-Item $datasetTarget -Recurse -Force }
New-Item -ItemType Directory -Force -Path $datasetTarget | Out-Null
Copy-Item (Join-Path $datasetSource "*") $datasetTarget -Recurse -Force

$required = @(
    "web\index.html",
    "web\demo.js",
    "web\vendor\tf.min.js",
    "web\vendor\tf-backend-webgpu.min.js",
    "web\model\model.json",
    "web\model\bank.bin",
    "web\dataset\grid.json",
    "web\dataset\grid\train__good.avif",
    "web\dataset\grid\test__good.avif",
    "web\dataset\grid\test__bent.avif",
    "web\dataset\grid\test__broken.avif",
    "web\dataset\grid\test__glue.avif",
    "web\dataset\grid\test__metal_contamination.avif",
    "web\dataset\grid\test__thread.avif",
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
