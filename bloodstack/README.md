# BloodStack — 60-Second Drop-In Native Blood AI Infrastructure Backbone

Run all **5 zero-dependency native Blood (`v0.0.24`) AI pillars** together in under **50 MiB total RAM** — zero Docker, zero `std.Unsafe`, formally verified via `pkg/verify`, and drop-in compatible with **OpenAI SDK, Ollama, Claude Code, Cursor, and Windsurf**:

| Port | Pillar | Role | Version |
| :--- | :--- | :--- | :--- |
| `:8791` | **[ZapD](https://github.com/arm00pv/zapd)** | Lossless Block-Parallel Speculative Proxy + `ctxir` KV-Cache Integrity | `v1.7.0` |
| `:8792` | **[VaultIR](https://github.com/arm00pv/vaultir)** | Hybrid `int8` Vector + BM25 + Auto-Triple Temporal Graph-RAG + MRL | `v0.4.0` |
| `:8793` | **[CageMCP](https://github.com/arm00pv/cagemcp)** | Capability-Verified MCP Firewall + Secret Redactor + BLAKE3 `.b3log` | `v0.2.0` |
| `:8794` | **[BloodTok](https://github.com/arm00pv/bloodtok)** | Byte-Level BPE Tokenizer + Tiktoken Loader + `.btok` | `v0.1.0` |
| `:8795` / `:8796` | **[PulseNet](https://github.com/arm00pv/pulsenet)** | 1.58-bit Non-Transformer `Tri-LDS` Draft/Chat + `O(1)` MRL Embeddings | `v1.1.0` |

## 1. Install All 5 Native Binaries (One Line)

**Windows (Scoop):**
```powershell
scoop bucket add arm00pv https://github.com/arm00pv/scoop-bucket
scoop install arm00pv/zapd arm00pv/vaultir arm00pv/cagemcp arm00pv/bloodtok arm00pv/pulsenet
```

**macOS / Linux / Raspberry Pi 4 (Homebrew):**
```bash
brew tap arm00pv/tap
brew install zapd vaultir cagemcp bloodtok pulsenet
```

## 2. Boot & Verify in 60 Seconds

```powershell
# Windows
.\bloodstack\bloodstack.ps1 up
.\bloodstack\bloodstack.ps1 demo
```

```bash
# Linux / macOS / Raspberry Pi 4
./bloodstack/bloodstack.sh up
./bloodstack/bloodstack.sh demo
```

## 3. Drop-In OpenAI Python SDK (Zero Code Changes)

```python
from openai import OpenAI

# 1.58-bit O(1)-RAM Matryoshka Embeddings (128 / 256 / 768-D, 0 KV Cache!)
embed_client = OpenAI(base_url="http://127.0.0.1:8796/v1", api_key="local")
vec = embed_client.embeddings.create(
    model="pulse-embed",
    input="BloodStack verifies every memory slice with BLAKE3.",
    dimensions=256,
).data[0].embedding

# Lossless Speculative + Auto-RAG + CageMCP-Protected Chat Gateway
chat_client = OpenAI(base_url="http://127.0.0.1:8791/v1", api_key="local")
```

## 4. Drop-In MCP Config (Claude Code / Cursor / Antigravity)

Copy [`mcp_config.json`](mcp_config.json) into your MCP host config to give any agent persistent **VaultIR Graph-RAG memory** and **CageMCP capability-verified sandboxing** over JSON-RPC 2.0 `stdio`.
