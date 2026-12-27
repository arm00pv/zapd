# BloodStack 60-Second Unified Control Plane (Windows PowerShell)
# Usage:
#   .\bloodstack.ps1 status                          # Check health of all native Blood pillars (:8791-:8797)
#   .\bloodstack.ps1 pull-models                     # Download BLAKE3-verified .pnet/.btok weights from GitHub Releases
#   .\bloodstack.ps1 up                              # Start any stopped BloodStack daemons cleanly
#   .\bloodstack.ps1 demo                            # Run 60-second live end-to-end 5-pillar smoke test
#   .\bloodstack.ps1 bench                           # Run shareable BloodStack Hardware Benchmark Scorecard
#   .\bloodstack.ps1 install-mcp [claude|cursor|windsurf|print]  # Wire VaultIR + CageMCP MCP servers automatically
#   .\bloodstack.ps1 down                            # Stop all BloodStack daemons

param(
    [ValidateSet("status", "up", "down", "demo", "bench", "pull-models", "install-mcp")]
    [string]$Action = "status",
    [string]$Target = "print",
    [string]$BinDir = "$env:LOCALAPPDATA\Programs\ZapD\bin",
    [string]$DataDir = "$env:LOCALAPPDATA\Programs\ZapD"
)

$Services = @(
    @{ Name = "ZapD (Speculative Proxy)";       Port = 8791; Exe = "zapd.exe" },
    @{ Name = "VaultIR (Hybrid Graph-RAG)";     Port = 8792; Exe = "vaultir.exe" },
    @{ Name = "CageMCP (Capability Firewall)";  Port = 8793; Exe = "cagemcp.exe" },
    @{ Name = "BloodTok (Byte-Level BPE)";      Port = 8794; Exe = "bloodtok.exe" },
    @{ Name = "PulseNet (1.58b Code/Draft)";    Port = 8795; Exe = "pulsenet.exe" },
    @{ Name = "PulseNet (1.58b MRL Embedder)";  Port = 8796; Exe = "pulsenet.exe" },
    @{ Name = "PulseNet Edge (SIMD --serve)";   Port = 8797; Exe = "pulsenet-edge-avx2.exe" }
)

function Test-PortHealth([int]$Port) {
    try {
        $raw = curl.exe -sf --max-time 2 "http://127.0.0.1:$Port/health" 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw) {
            return ($raw | ConvertFrom-Json)
        }
        return $null
    } catch {
        return $null
    }
}

if ($Action -eq "pull-models") {
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
    $baseUrl = "https://github.com/arm00pv/pulsenet/releases/download/models-v2.1"
    $files = @(
        "pulse_embed_v2_3_beir_768d.pnet",
        "pulse_embed_v2_8k.btok",
        "pulse_code_25M_v2.pnet",
        "pulse_code_2k.btok"
    )
    Write-Host "`n=== Downloading BLAKE3-Verified PulseNet Specialist Weights -> $DataDir ===" -ForegroundColor Cyan
    foreach ($f in $files) {
        $dst = Join-Path $DataDir $f
        Write-Host "  Fetching $f ..." -NoNewline
        curl.exe -sSL "$baseUrl/$f" -o $dst
        if ($LASTEXITCODE -eq 0 -and (Test-Path $dst)) {
            $mb = [math]::Round((Get-Item $dst).Length / 1MB, 2)
            Write-Host " OK ($mb MiB)" -ForegroundColor Green
        } else {
            Write-Host " FAILED" -ForegroundColor Red
        }
    }
    exit 0
}

if ($Action -eq "install-mcp") {
    $vaultirCmd = if (Test-Path "$BinDir\vaultir.exe") { "$BinDir\vaultir.exe" } else { "vaultir" }
    $cagemcpCmd = if (Test-Path "$BinDir\cagemcp.exe") { "$BinDir\cagemcp.exe" } else { "cagemcp" }
    $vaultFile = Join-Path $DataDir "zapd_codebase_mrl256.vir"
    if (-not (Test-Path $vaultFile)) { $vaultFile = Join-Path $DataDir "memory.vir" }
    $auditFile = Join-Path $DataDir "cagemcp_audit.b3log"

    $mcpPatch = [ordered]@{
        "vaultir-memory" = [ordered]@{
            command = $vaultirCmd
            args = @("mcp", "--vault", $vaultFile)
        }
        "cagemcp-firewall" = [ordered]@{
            command = $cagemcpCmd
            args = @("mcp", "--root", (Get-Location).Path, "--audit-log", $auditFile)
        }
    }

    if ($Target -eq "print") {
        @{ mcpServers = $mcpPatch } | ConvertTo-Json -Depth 6
        exit 0
    }

    $cfgPath = switch ($Target) {
        "claude"   { Join-Path $env:USERPROFILE ".claude.json" }
        "cursor"   { Join-Path $env:USERPROFILE ".cursor\mcp.json" }
        "windsurf" { Join-Path $env:USERPROFILE ".codeium\windsurf\mcp_config.json" }
        default    { throw "Unknown target '$Target'. Use: claude, cursor, windsurf, or print" }
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $cfgPath -Parent) | Out-Null
    $cfg = if (Test-Path $cfgPath) { Get-Content $cfgPath -Raw | ConvertFrom-Json } else { [PSCustomObject]@{} }
    if (-not ($cfg.PSObject.Properties.Name -contains "mcpServers")) {
        $cfg | Add-Member -NotePropertyName "mcpServers" -NotePropertyValue ([PSCustomObject]@{})
    }
    foreach ($k in $mcpPatch.Keys) {
        $cfg.mcpServers | Add-Member -Force -NotePropertyName $k -NotePropertyValue $mcpPatch[$k]
    }
    $cfg | ConvertTo-Json -Depth 8 | Set-Content -Path $cfgPath -Encoding UTF8
    Write-Host "Installed BloodStack MCP servers (vaultir-memory + cagemcp-firewall) into $cfgPath" -ForegroundColor Green
    exit 0
}

if ($Action -eq "status") {
    Write-Host "`n=== BloodStack 5-Pillar Native Blood Control Plane ===" -ForegroundColor Cyan
    $up = 0
    foreach ($s in $Services) {
        $h = Test-PortHealth $s.Port
        if ($h) {
            $ver = if ($h.version) { "v$($h.version)" } else { "ok" }
            $extra = if ($h.backend) { " [$($h.backend)]" } else { "" }
            Write-Host ("  [ONLINE ] :{0}  {1,-32} ({2}{3})" -f $s.Port, $s.Name, $ver, $extra) -ForegroundColor Green
            $up++
        } else {
            Write-Host ("  [OFFLINE] :{0}  {1,-32}" -f $s.Port, $s.Name) -ForegroundColor Red
        }
    }
    Write-Host ("`nActive Daemons: {0}/{1} | OpenAI Embed: http://127.0.0.1:8796/v1/embeddings | SIMD: :8797 | Proxy: :8791`n" -f $up, $Services.Count)
    exit 0
}

if ($Action -eq "down") {
    foreach ($proc in @("zapd", "vaultir", "cagemcp", "bloodtok", "pulsenet", "pulsenet-edge-avx2")) {
        Get-Process -Name $proc -ErrorAction SilentlyContinue | Stop-Process -Force
    }
    Write-Host "Stopped all BloodStack native daemons." -ForegroundColor Yellow
    exit 0
}

if ($Action -eq "up") {
    if (-not (Test-PortHealth 8792)) {
        $vir = if (Test-Path "$DataDir\zapd_codebase_mrl256.vir") { "$DataDir\zapd_codebase_mrl256.vir" } else { "$DataDir\zapd_codebase.vir" }
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\vaultir.exe" -ArgumentList @("serve", "--port", "8792", "--vault", $vir, "--embed-model", "pulse-embed-v2.1", "--embed-port", "8797", "--embed-dimensions", "256")
    }
    if (-not (Test-PortHealth 8793)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\cagemcp.exe" -ArgumentList @("serve", "--port", "8793", "--audit-log", "$DataDir\cagemcp_audit.b3log")
    }
    if (-not (Test-PortHealth 8794)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\bloodtok.exe" -ArgumentList @("serve", "--port", "8794")
    }
    if (-not (Test-PortHealth 8795)) {
        $codeModel = "$DataDir\pulse_code_25M_v2.pnet"
        $codeTok = "$DataDir\pulse_code_2k.btok"
        if (Test-Path $codeModel) {
            Start-Process -WindowStyle Hidden -FilePath "$BinDir\pulsenet.exe" -ArgumentList @("serve", "--port", "8795", "--model", $codeModel, "--tokenizer", $codeTok)
        } else {
            Start-Process -WindowStyle Hidden -FilePath "$BinDir\pulsenet.exe" -ArgumentList @("serve", "--port", "8795")
        }
    }
    $embModel = if (Test-Path "$DataDir\pulse_embed_v2_3_beir_768d.pnet") { "$DataDir\pulse_embed_v2_3_beir_768d.pnet" } elseif (Test-Path "$DataDir\pulse_embed_v2_2_beir_768d.pnet") { "$DataDir\pulse_embed_v2_2_beir_768d.pnet" } elseif (Test-Path "$DataDir\pulse_embed_v2_1_beir_768d.pnet") { "$DataDir\pulse_embed_v2_1_beir_768d.pnet" } else { "$DataDir\pulse_embed_14M_768d.pnet" }
    $embTok = if (Test-Path "$DataDir\pulse_embed_v2_8k.btok") { "$DataDir\pulse_embed_v2_8k.btok" } else { "$DataDir\pulse_code_2k.btok" }
    if (-not (Test-PortHealth 8796) -and (Test-Path $embModel)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\pulsenet.exe" -ArgumentList @("serve", "--port", "8796", "--model", $embModel, "--tokenizer", $embTok)
    }
    if (-not (Test-PortHealth 8797) -and (Test-Path "$BinDir\pulsenet-edge-avx2.exe") -and (Test-Path $embModel)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\pulsenet-edge-avx2.exe" -ArgumentList @($embModel, "--btok", $embTok, "--threads", "4", "--serve", "8797")
    }
    if (-not (Test-PortHealth 8791)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\zapd.exe" -ArgumentList @(
            "proxy", "--port", "8791",
            "--upstream", "http://127.0.0.1:11434",
            "--upstream", "http://127.0.0.1:8795",
            "--vaultir", "http://127.0.0.1:8792",
            "--cagemcp", "http://127.0.0.1:8793",
            "--bloodtok", "http://127.0.0.1:8794",
            "--pulsenet", "http://127.0.0.1:8795",
            "--rag-top-k", "3", "--rag-max-tokens", "384", "--draft-k", "8"
        )
    }
    Start-Sleep -Seconds 2
    & $PSCommandPath -Action status -BinDir $BinDir -DataDir $DataDir
    exit 0
}

if ($Action -eq "demo") {
    python "$PSScriptRoot\quickstart.py"
}

if ($Action -eq "bench") {
    python "$PSScriptRoot\bench_showcase.py"
}
