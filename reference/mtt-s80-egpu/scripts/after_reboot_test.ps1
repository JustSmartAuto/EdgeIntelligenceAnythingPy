# after_reboot_test.ps1 — 重启(测试签名生效)后的一键验证脚本
# 用法(管理员 PowerShell):
#   powershell -ExecutionPolicy Bypass -File .\scripts\after_reboot_test.ps1
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $root
$sys  = Join-Path $root 'drivers\signed\didriver64.sys'

Write-Host '=== 1. 加载 didriver64 内核通道 ===' -ForegroundColor Cyan
python -m mtt_egpu.driver init --sys $sys

Write-Host '=== 2. 综合探测 ===' -ForegroundColor Cyan
python -m mtt_egpu.driver probe

Write-Host '=== 3. 配置空间全树扫描 ===' -ForegroundColor Cyan
python -m mtt_egpu.driver scan

Write-Host '=== 4. MTT GPU 详情 ===' -ForegroundColor Cyan
python -m mtt_egpu.driver gpu

Write-Host '=== 5. bringup (MEM|BUS MASTER) ===' -ForegroundColor Cyan
python -m mtt_egpu.driver bringup
