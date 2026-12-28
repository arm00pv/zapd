# BloodStack (`v1.0.0`) — The Verified Native Blood AI Infrastructure Backbone

[![Language: Blood](https://img.shields.io/badge/language-Blood%20v0.0.24-dc2626.svg)](https://blood-lang.org/)
[![Zero Unsafe](https://img.shields.io/badge/std.Unsafe-0-10b981.svg)](https://blood-lang.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)

**5 Zero-Dependency Native Binaries • `<36 MiB` Combined RAM • `0` KV Cache • `3,100+` Formal `pkg/verify` Proofs • Drop-In OpenAI SDK & MCP**

```mermaid
flowchart LR
    Agent["IDE / Agent / OpenAI SDK<br/>(Claude Code • Cursor • Python)"]
    ZapD["ZapD v1.7.0 (:8791)<br/>Lossless Speculative Proxy + ctxir"]
    VaultIR["VaultIR v0.5.0 (:8792)<br/>Calibrated Hybrid + Auto-Triple Graph-RAG"]
    CageMCP["CageMCP v0.2.0 (:8793)<br/>Capability Firewall + Secret Redactor"]
    BloodTok["BloodTok v0.1.0 (:8794)<br/>Byte-Level BPE Tokenizer"]
    PulseChat["PulseNet v1.3.0 (:8795)<br/>1.58-bit Tri-LDS Draft/Chat"]
    PulseEmb["PulseNet v1.3.0 (:8796 / :8797 SIMD)<br/>Bi-Pulse MRL Embedder (0 KV Cache)"]
    LLM["Any LLM Backend<br/>(Ollama • vLLM • Cloud)"]

    Agent --> ZapD
    Agent -. MCP stdio .-> VaultIR
    Agent -. MCP stdio .-> CageMCP
    ZapD --> VaultIR
    ZapD --> CageMCP
    ZapD --> BloodTok
    ZapD --> PulseChat
    ZapD --> LLM
    VaultIR --> PulseEmb
```

---

## 1. The 5 Native Blood Pillars

| Port | Pillar | Release | Role & Highlights |
| :--- | :--- | :--- | :--- |
| `:8791` | **[ZapD](https://github.com/arm00pv/zapd)** | `v1.7.0` | Universal lossless block-parallel speculative proxy (`2.5–7.0×` pass reduction) + `ctxir` auto-healing (`-63%` TTFT) |
| `:8792` | **[VaultIR](https://github.com/arm00pv/vaultir)** | `v0.5.0` | Zero-float **Score-Calibrated Hybrid** (`4×`-unrolled `int8` + BM25) + auto-triple Temporal Graph-RAG + MRL client |
| `:8793` | **[CageMCP](https://github.com/arm00pv/cagemcp)** | `v0.2.0` | Capability-verified MCP firewall + zero-regex secret redactor + BLAKE3-chained `.b3log` audit trail |
| `:8794` | **[BloodTok](https://github.com/arm00pv/bloodtok)** | `v0.1.0` | Native byte-level BPE tokenizer, trainer, tiktoken loader, and BLAKE3 `.btok` format |
| `:8795–8797` | **[PulseNet](https://github.com/arm00pv/pulsenet)** | `v1.3.0` | **1.58-bit Non-Transformer `Bi-Pulse` / `Tri-LDS`** (`O(1)` RAM, `0` KV cache) + `5.5×` Pure-Blood kernel + bundled AVX2/NEON `--serve` |

---

## 2. Official Public BEIR Benchmark (Zero Test Leakage, Zero Pre-Training)

| Retrieval System | Model Size | SciFact `NDCG@10` (`R@10`) | SciFact `256D / 128D` MRL | NFCorpus `NDCG@10` (`R@10`) |
| :--- | ---: | ---: | ---: | ---: |
| `nomic-embed-text` (137M Transformer Teacher) | 274.0 MiB | 61.61 (`76.3%`) | 59.29 / — | 32.97 (`15.4%`) |
| `VaultIR` Okapi BM25 Only | 0 MiB | 50.15 (`63.1%`) | — | 26.90 (`12.6%`) |
| `Pulse-Embed-v2.3` Dense (EMA, 2L, 1.58-bit `Tri-LDS`) | **21.82 MiB** | **58.21 (`66.2%`)** | **57.06 / 55.32** *(beats BM25 even at 128-D!)* | **23.50 (`10.6%`)** (`256D=23.48`) |
| `Pulse-Embed-v2.4` (`max_len=160` + `XBM=256`, Hybrid RRF) | **21.82 MiB** | **58.66 (`74.6%`)** | **95.2% NDCG / 97.8% R@10 of 137M!** | 28.16 (`13.4%`) |
| `Bi-Pulse-v3` Dense (Weight-Tied `--bidir`, experimental) | 21.82 MiB | 48.97 (`57.3%`) | 47.32 / 46.08 | 21.09 (`9.1%`) (`256D=21.18`) |
| **Pure-Blood Calibrated Hybrid (`VaultIR v0.5` + `v2.3`)** | **21.82 MiB** | **58.39 (`71.9%`)** | **94.8% of 137M teacher** | **29.73 (`13.8%`)** *(90.2% of 137M teacher)* |

*(Controlled ablations: `v2.4`'s `max_len=160` + `XBM=256` sets our all-time SciFact Hybrid record `58.66` / `74.6%` R@10, while `v2.3` leads standalone dense `58.21` and NFCorpus Hybrid `29.73`. All `.pnet v3` checkpoints are bit-exact across **AMD RX 9060 XT**, **Windows x86-64**, and **Raspberry Pi 4 ARM64 NEON**; native **`BloodHIP`** RDNA4 kernels hit **`2,013,040 tok/s`** bit-exact with zero PyTorch!)*

### Real-Codebase IDE Retrieval Benchmark (5 BloodStack Repos, 68 Real Files, 36 Developer Queries)

| Retrieval Engine (`PulseNet/python/bench_code_retrieval.py`) | NDCG@10 | MRR@10 | Recall@1 | Recall@5 |
| :--- | ---: | ---: | ---: | ---: |
| `VaultIR v0.5.0` Code-Aware Okapi BM25 Only | 71.47 | 70.23 | 55.6% | 91.7% |
| Pure-Blood Calibrated Hybrid (`VaultIR v0.5` + `Pulse-Embed-v2.3`, *zero code training*) | 71.77 | 70.14 | 55.6% | 91.7% |
| **Pure-Blood Calibrated Hybrid (`VaultIR v0.5` + `Pulse-Embed-Code-v1`, 256-D MRL)** | **74.59** | **74.93** | **63.9%** *(+8.3% R@1!)* | **88.9%** |

---

## 3. Live Hardware Scorecard (`bloodstack bench`)

Measured live on Windows 11 x86-64 (all 7 native daemons running simultaneously, zero Docker, zero KV cache):

| Pillar / Live Endpoint | Measured Latency | Notes |
| :--- | ---: | :--- |
| **Combined Live Stack RAM** | **`< 36 MiB`** | All 7 native binaries combined (`8.4 MiB` idle) |
| **PulseNet Edge SIMD `:8797` (AVX2-4T)** | **`35.0 ms`** | `21.88M` `256-D` MRL `/v1/embeddings` (`156.9 ms` on Pi 4 NEON) |
| **PulseNet Pure-Blood `:8796` (`5.5×` Kernel)** | **`183.6 ms`** | 100% pure Blood, `0` C, `0` `std.Unsafe` |
| **VaultIR `v0.5.0` `:8792` Neural Hybrid Search** | **`34.8 ms`** | Score-calibrated `int8` + BM25 + Auto-Triple Graph |
| **CageMCP `:8793` Secret Redaction** | **`6.8 ms`** | Zero-regex API key/PII scrubber + `.b3log` |
| **BloodTok `:8794` Byte-Level BPE** | **`1.8 ms`** | `551` tokens/req native Blood BPE |

---

## 4. Install & Boot in 60 Seconds

### Step A — Install All 5 Native Binaries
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

### Step B — Pull BLAKE3-Verified Pre-Trained Weights, Boot & Benchmark
```powershell
# Windows PowerShell
.\bloodstack\bloodstack.ps1 pull-models
.\bloodstack\bloodstack.ps1 up
.\bloodstack\bloodstack.ps1 demo
.\bloodstack\bloodstack.ps1 bench
```

```bash
# Linux / macOS / Raspberry Pi 4
./bloodstack/bloodstack.sh pull-models
./bloodstack/bloodstack.sh up
./bloodstack/bloodstack.sh demo
./bloodstack/bloodstack.sh bench
```

### Step C — Zero-Config MCP Setup (Claude Code / Cursor / Windsurf)
```powershell
# Automatically merges vaultir-memory + cagemcp-firewall into your IDE config:
.\bloodstack\bloodstack.ps1 install-mcp claude    # or: cursor | windsurf | print
```

### Step D — Drop-In OpenAI Python SDK
```python
from openai import OpenAI

# 1.58-bit O(1)-RAM Matryoshka Embeddings (128 / 256 / 768-D, 0 KV Cache!)
embed = OpenAI(base_url="http://127.0.0.1:8797/v1", api_key="local")
vec = embed.embeddings.create(
    model="pulse-embed",
    input="BloodStack verifies every memory slice with BLAKE3.",
    dimensions=256,
).data[0].embedding

# Lossless Speculative + Auto-RAG + CageMCP-Protected Chat Gateway
chat = OpenAI(base_url="http://127.0.0.1:8791/v1", api_key="local")
```
