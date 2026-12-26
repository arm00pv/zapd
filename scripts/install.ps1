#Requires -Version 5.1
<#
.SYNOPSIS
    One-command SHA-256-verified Windows installer for ZapD (`zapd.exe` + `zapd.dll` + `zapd.h`).
#>
param(
    [string]$Version = "latest",
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA "Programs\ZapD")
)
$ErrorActionPreference = "Stop"
$repo = "arm00pv/zapd"

if ($Version -eq "latest") {
    $rel = Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/$repo/releases/latest"
    $tag = $rel.tag_name
} else {
    $tag = $Version
}

$archive = "zapd-$tag-windows-x86_64.zip"
$base = "https://github.com/$repo/releases/download/$tag"
$tmp = Join-Path $env:TEMP ("zapd-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

try {
    Write-Host "Downloading $archive ($tag)..."
    $zipPath = Join-Path $tmp $archive
    $sumsPath = Join-Path $tmp "SHA256SUMS.txt"
    Invoke-WebRequest -UseBasicParsing "$base/$archive" -OutFile $zipPath
    Invoke-WebRequest -UseBasicParsing "$base/SHA256SUMS.txt" -OutFile $sumsPath

    $expected = (Get-Content $sumsPath | Where-Object { $_ -match "\s+$archive$" } | Select-Object -First 1) -split '\s+' | Select-Object -First 1
    $actual = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if (-not $expected -or $actual -ne $expected.ToLowerInvariant()) {
        throw "SHA-256 mismatch! expected=$expected actual=$actual"
    }
    Write-Host "[ok] Verified SHA-256: $actual"

    New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
    Expand-Archive -Path $zipPath -DestinationPath $InstallRoot -Force

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($userPath -notlike "*$InstallRoot*") {
        [Environment]::SetEnvironmentVariable("Path", "$InstallRoot;$userPath", "User")
        Write-Host "Added $InstallRoot to User PATH"
    }
    $env:Path = "$InstallRoot;$env:Path"
    Write-Host "[ok] ZapD $tag installed to $InstallRoot"
    & (Join-Path $InstallRoot "zapd.exe") version
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
