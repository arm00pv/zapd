# One-click Windows launcher for the complete 4-Pillar Native Blood AI Agent Stack:
#   1. VaultIR  (:8792) — Hybrid Vector + BM25 + Episodic Memory Engine
#   2. CageMCP  (:8793) — Capability Firewall + Secret Redactor + BLAKE3 .b3log
#   3. BloodTok (:8794) — Byte-Level BPE Tokenizer + Exact Budget Truncator
#   4. ZapD     (:8791) — Speculative Decoder + Auto-Healing 4-Pillar Proxy + /stack Control Room

$binDir = "$env:LOCALAPPDATA\Programs\ZapD\bin"
$dataDir = "$env:LOCALAPPDATA\Programs\ZapD"

Start-Process -NoNewWindow -FilePath "$binDir\vaultir.exe" -ArgumentList @("serve", "--port", "8792", "--vault", "$dataDir\zapd_codebase.vir")
Start-Process -NoNewWindow -FilePath "$binDir\cagemcp.exe" -ArgumentList @("serve", "--port", "8793", "--audit-log", "$dataDir\cagemcp_audit.b3log", "--root", "$PSScriptRoot\..")
Start-Process -NoNewWindow -FilePath "$binDir\bloodtok.exe" -ArgumentList @("serve", "--port", "8794")
Start-Sleep -Milliseconds 600
Start-Process -NoNewWindow -FilePath "$binDir\zapd.exe" -ArgumentList @("proxy", "--port", "8791", "--upstream", "http://127.0.0.1:11434", "--vaultir", "http://127.0.0.1:8792", "--cagemcp", "http://127.0.0.1:8793", "--bloodtok", "http://127.0.0.1:8794", "--rag-top-k", "3", "--rag-max-tokens", "384", "--snapshot", "$dataDir\warm.zsam")

Write-Host "BloodStack 4-Pillar Control Room -> http://127.0.0.1:8791/stack"
