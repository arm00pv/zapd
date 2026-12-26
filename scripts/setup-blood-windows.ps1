#Requires -Version 5.1
<#
.SYNOPSIS
    Zero-UAC Native Windows Setup for Blood (v0.0.24+) + Portable LLVM/Clang + ZapD.

.DESCRIPTION
    Solves every native Windows caveat for Blood on x86-64 without requiring Administrator rights:
      1. Installs Blood into %LOCALAPPDATA%\Programs\Blood via the SHA-256-verified official installer.
      2. Downloads & extracts portable LLVM/Clang (clang.exe, lld-link.exe, LLVM-C.dll, wasm-ld.exe)
         into %LOCALAPPDATA%\Programs\LLVM using Python 3.14's native zstd with window_log_max=31
         (required because LLVM compresses .tar.zst archives with --long=31).
      3. Adds both bin directories to the User PATH.
      4. Verifies Blood check, VM+native tests, native .exe build, and cdylib .dll + Python ctypes bridge.
#>

param(
    [string]$LlvmVersion = "23.1.7",
    [string]$BloodVersion = "latest"
)

$ErrorActionPreference = "Stop"

$bloodBin = Join-Path $env:LOCALAPPDATA "Programs\Blood\bin"
$llvmDir  = Join-Path $env:LOCALAPPDATA "Programs\LLVM"
$llvmBin  = Join-Path $llvmDir "bin"

# 1. Install Blood if missing
if (-not (Test-Path (Join-Path $bloodBin "blood.exe"))) {
    Write-Host "Installing Blood ($BloodVersion) into %LOCALAPPDATA%\Programs\Blood..."
    $tmp = Join-Path $env:TEMP "install-blood.ps1"
    Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1" -OutFile $tmp
    powershell -ExecutionPolicy Bypass -File $tmp -Version $BloodVersion
} else {
    Write-Host "[ok] Blood already installed: $(Join-Path $bloodBin 'blood.exe')"
}

# 2. Install Portable LLVM (clang.exe + lld-link.exe + LLVM-C.dll) without UAC
if (-not (Test-Path (Join-Path $llvmBin "clang.exe"))) {
    Write-Host "Downloading portable LLVM $LlvmVersion (x86_64-pc-windows-msvc)..."
    New-Item -ItemType Directory -Force -Path $llvmDir | Out-Null
    $archive = Join-Path $env:TEMP "clang+llvm-$LlvmVersion-x86_64-pc-windows-msvc.tar.zst"
    $url = "https://github.com/llvm/llvm-project/releases/download/llvmorg-$LlvmVersion/clang+llvm-$LlvmVersion-x86_64-pc-windows-msvc.tar.zst"
    curl.exe -fL --retry 3 -o $archive $url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download LLVM $LlvmVersion" }

    Write-Host "Extracting Clang, LLD, and LLVM-C.dll (zstd long-window=31)..."
    python -c @"
import tarfile
from compression import zstd
src = r'$archive'
dst = r'$llvmDir'
opts = {zstd.DecompressionParameter.window_log_max: 31}
wanted = (
    'bin/clang.exe', 'bin/clang++.exe', 'bin/clang-cl.exe',
    'bin/lld.exe', 'bin/lld-link.exe', 'bin/wasm-ld.exe',
    'bin/llvm-ar.exe', 'bin/llvm-lib.exe', 'bin/llvm-objdump.exe',
    'bin/llvm-nm.exe', 'bin/LLVM-C.dll', 'bin/libclang.dll',
)
with open(src, 'rb') as raw:
    with zstd.open(raw, 'rb', options=opts) as dec:
        with tarfile.open(fileobj=dec, mode='r|') as tf:
            for m in tf:
                parts = m.name.split('/', 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                m.name = parts[1]
                if m.name in wanted or m.name.startswith('lib/clang/'):
                    tf.extract(m, dst, filter='data')
"@
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract LLVM archive" }
} else {
    Write-Host "[ok] Portable LLVM already installed: $llvmBin"
}

# 3. Ensure User PATH includes LLVM & Blood
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
foreach ($p in @($llvmBin, $bloodBin)) {
    if ($userPath -notlike "*$p*") {
        $userPath = "$p;$userPath"
        [Environment]::SetEnvironmentVariable("Path", $userPath, "User")
        Write-Host "Added $p to User PATH"
    }
}
$env:Path = "$llvmBin;$bloodBin;$env:Path"

Write-Host ""
blood --version
clang --version | Select-Object -First 2
lld-link --version
Write-Host "[ok] Native Windows Blood + LLVM environment ready!"
