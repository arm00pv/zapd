# BloodStack 60-Second Unified Control Plane (Windows PowerShell)
# Usage:
#   .\bloodstack.ps1 status   # Check health of all 5 native Blood pillars (:8791-:8796)
#   .\bloodstack.ps1 up       # Start any stopped BloodStack daemons cleanly
#   .\bloodstack.ps1 demo     # Run 60-second live end-to-end 5-pillar smoke test
#   .\bloodstack.ps1 down     # Stop all BloodStack daemons

param(
    [ValidateSet("status", "up", "down", "demo")]
    [string]$Action = "status",
    [string]$BinDir = "$env:LOCALAPPDATA\Programs\ZapD\bin",
    [string]$DataDir = "$env:LOCALAPPDATA\Programs\ZapD"
)

$Services = @(
    @{ Name = "ZapD (Speculative Proxy)";       Port = 8791; Exe = "zapd.exe" },
    @{ Name = "VaultIR (Hybrid Graph-RAG)";     Port = 8792; Exe = "vaultir.exe" },
    @{ Name = "CageMCP (Capability Firewall)";  Port = 8793; Exe = "cagemcp.exe" },
    @{ Name = "BloodTok (Byte-Level BPE)";      Port = 8794; Exe = "bloodtok.exe" },
    @{ Name = "PulseNet (1.58b Code/Draft)";    Port = 8795; Exe = "pulsenet.exe" },
    @{ Name = "PulseNet (1.58b MRL Embedder)";  Port = 8796; Exe = "pulsenet.exe" }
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

if ($Action -eq "status") {
    Write-Host "`n=== BloodStack 5-Pillar Native Blood Control Plane ===" -ForegroundColor Cyan
    $up = 0
    foreach ($s in $Services) {
        $h = Test-PortHealth $s.Port
        if ($h) {
            $ver = if ($h.version) { "v$($h.version)" } else { "ok" }
            Write-Host ("  [ONLINE ] :{0}  {1,-32} ({2})" -f $s.Port, $s.Name, $ver) -ForegroundColor Green
            $up++
        } else {
            Write-Host ("  [OFFLINE] :{0}  {1,-32}" -f $s.Port, $s.Name) -ForegroundColor Red
        }
    }
    Write-Host ("`nActive Daemons: {0}/{1} | OpenAI Embed: http://127.0.0.1:8796/v1/embeddings | Proxy: http://127.0.0.1:8791/v1`n" -f $up, $Services.Count)
    exit 0
}

if ($Action -eq "down") {
    foreach ($proc in @("zapd", "vaultir", "cagemcp", "bloodtok", "pulsenet")) {
        Get-Process -Name $proc -ErrorAction SilentlyContinue | Stop-Process -Force
    }
    Write-Host "Stopped all BloodStack native daemons." -ForegroundColor Yellow
    exit 0
}

if ($Action -eq "up") {
    if (-not (Test-PortHealth 8792)) {
        Start-Process -WindowStyle Hidden -FilePath "$BinDir\vaultir.exe" -ArgumentList @("serve", "--port", "8792", "--vault", "$DataDir\zapd_codebase.vir")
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
    if (-not (Test-PortHealth 8796)) {
        $embModel = if (Test-Path "$DataDir\pulse_embed_v2_1_beir_768d.pnet") { "$DataDir\pulse_embed_v2_1_beir_768d.pnet" } elseif (Test-Path "$DataDir\pulse_embed_v2_beir_768d.pnet") { "$DataDir\pulse_embed_v2_beir_768d.pnet" } elseif (Test-Path "$DataDir\pulse_embed_v1_1_beir_768d.pnet") { "$DataDir\pulse_embed_v1_1_beir_768d.pnet" } else { "$DataDir\pulse_embed_14M_768d.pnet" }
        $embTok = if (Test-Path "$DataDir\pulse_embed_v2_8k.btok") { "$DataDir\pulse_embed_v2_8k.btok" } elseif (Test-Path "$DataDir\pulse_embed_beir_4k.btok") { "$DataDir\pulse_embed_beir_4k.btok" } else { "$DataDir\pulse_code_2k.btok" }
        if (Test-Path $embModel) {
            Start-Process -WindowStyle Hidden -FilePath "$BinDir\pulsenet.exe" -ArgumentList @("serve", "--port", "8796", "--model", $embModel, "--tokenizer", $embTok)
        }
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
