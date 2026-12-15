$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$project = Join-Path $root "Sam3SegmentationStudio.csproj"
$models = [System.IO.Path]::GetFullPath((Join-Path $root "..\..\pretrain_models\sam3_onnx\onnx"))
$dist = Join-Path $root "dist"
$required = @(
    "vision_encoder_q4f16.onnx",
    "vision_encoder_q4f16.onnx_data",
    "prompt_encoder_mask_decoder_q4f16.onnx",
    "prompt_encoder_mask_decoder_q4f16.onnx_data"
)

foreach ($name in $required) {
    $path = Join-Path $models $name
    if (!(Test-Path $path) -or (Get-Item $path).Length -eq 0) {
        throw "Missing model file: $path"
    }
}

& dotnet restore $project --ignore-failed-sources
if ($LASTEXITCODE -ne 0) { throw "NuGet restore failed" }
& dotnet build $project -c Release --no-restore
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

New-Item -ItemType Directory -Force -Path $dist | Out-Null
$built = Join-Path $root "bin\Release\net48\Sam3SegmentationStudio.exe"
$target = Join-Path $dist "Sam3SegmentationStudio.exe"
Copy-Item $built $target -Force
Write-Host "Single-file EXE: $target"
