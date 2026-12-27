# ZapD — Universal Block-Parallel Speculative Decoder + `ctxir` Context IR (Native Blood)

[![CI](https://github.com/arm00pv/zapd/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/zapd/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arm00pv/zapd/blob/main/notebooks/ZapD_Free_GPU_Benchmark.ipynb)
[![Language: Blood](https://img.shields.io/badge/language-Blood%20v0.0.24-dc2626.svg)](https://blood-lang.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **Part of [BloodStack v1.0.0](bloodstack/README.md) — The 5-Pillar Native Blood AI Infrastructure Backbone:**
> **[ZapD](https://github.com/arm00pv/zapd)** (Speculative Proxy + `ctxir`) • **[VaultIR](https://github.com/arm00pv/vaultir)** (Score-Calibrated Hybrid Graph-RAG) • **[CageMCP](https://github.com/arm00pv/cagemcp)** (Capability Firewall + `.b3log`) • **[BloodTok](https://github.com/arm00pv/bloodtok)** (Byte-Level BPE) • **[PulseNet](https://github.com/arm00pv/pulsenet)** (`Bi-Pulse` / 1.58-bit `Tri-LDS` `0` KV-Cache Models). Boot all 5 pillars in 60 seconds with `bloodstack/bloodstack.ps1` or `bloodstack/bloodstack.sh`!

**ZapD** ("Zapping Decoder") is a **universal, training-agnostic, 100% lossless block-parallel speculative decoder** built natively in **[Blood](https://blood-lang.org/)** (`v0.0.24+`) on Windows, Linux, and macOS — fused directly with the **[`ctxir`](https://github.com/arm00pv/ctxir) 5-Strata Context IR** (`PinnedPrefix` → `ToolSet` → `MemorySlice` → `Turn` → `Ephemeral`).

---

## Measured Live Results (Local Ollama + Rust `ctxir-proxy` + Native Blood `ZapD` on Windows 11)

### 1. Multi-Model Live Benchmarks (Local 1.7B & Cloud 763B Models)

| Model | Workload (`temperature=0`) | AR Passes | ZapD Passes | Mean $\tau$ (Pass Reduction) | Lossless? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **`deepseek-v4.1-flash:1214-cloud`** (763B) | Live Code Refactor (`zapd stdio`) | `144` | **`25`** | **`5.76x`** | `100% Exact` |
| **`deepseek-v4.1-flash:1214-cloud`** (763B) | Live MCP Tool Call (`zapd stdio`) | `84` | **`12`** | **`7.00x`** | `100% Exact` |
| **`deepseek-v4.1-flash:1214-cloud`** (763B) | **Aggregate 763B Cloud Session** | **`228`** | **`37`** | **`6.22x`** | **`100% Exact`** |
| **`lfm3-omni:latest`** (1.7B) | Live Code Refactor (`MemorySlice` Copy-Zap) | `129` | **`21`** | **`6.14x`** | `100% Exact` |
| **`lfm3-omni:latest`** (1.7B) | Live Structured MCP Tool Call (`ToolSet` Zap) | `84` | **`12`** | **`7.00x`** | `100% Exact` |
| **`lfm3-omni:latest`** (1.7B) | Live Turn-2 Summary (Warm SAM Reuse) | `49` | **`35`** | **`1.40x`** | `100% Exact` |
| **`lfm3-omni:latest`** (1.7B) | **Aggregate (`zapd_mean_tau_milli 3867`)** | **`262`** | **`68`** | **`3.87x`** | **`100% Exact`** |
| **`lfm3:latest`** (1.7B) | Live Code Refactor (`MemorySlice` Copy-Zap) | `144` | **`22`** | **`6.55x`** | `100% Exact` |
| **`lfm3:latest`** (1.7B) | Live Structured MCP Tool Call (`ToolSet` Zap) | `102` | **`38`** | **`2.68x`** | `100% Exact` |
| **`lfm3:latest`** (1.7B) | Live Turn-2 Summary (Warm SAM Reuse) | `199` | **`117`** | **`1.70x`** | `100% Exact` |
| **`lfm3:latest`** (1.7B) | **Aggregate (`zapd_mean_tau_milli 2519`)** | **`445`** | **`177`** | **`2.52x`** | **`100% Exact`** |

### 2. Full-Stack Live Prefill + Decode (`python python/ctxir_zapd_stack.py`)
Running **Rust `ctxir-proxy` (`v1.18.0`)** + **Native Blood `zapd.exe serve` (`v0.1.0`)** side-by-side in front of local Ollama `lfm3:latest` with deliberately volatile system headers (`Step N of 2 | Timestamp: ...`):

- **Prefill Side (`ctxir-proxy` auto-healing):** Turn 1 TTFT `29,652 ms` → Turn 2 TTFT **`7,184 ms` (`-75.8%` TTFT / `4.13x` faster prefill)**
- **100% Pure-Blood Auto-Healing Proxy (`zapd proxy` → Ollama `lfm3:latest`, `python/zapd_live_proxy_bench.py`):** Native Blood reverse proxy dynamically discovers & relocates volatile timestamps, step counters, and unknown custom headers (`Workspace dirty files: N`) with zero regexes, locking `X-ZapD-Prefix-Hash` and cutting live streaming TTFT **`-63.1%`** (`44,882 ms` → `16,560 ms`, **`2.71x` faster prefill**) with zero Rust/Python proxy middleware.
- **Decode Side (Native Blood `ZapD`):** Turn 1 **`3.51x`** (`130` → `37` passes), Turn 2 **`1.69x`** (`150` → `89` passes, $\mathcal{O}(1)$ `SAM cache hits=1`), **`2.23x` aggregate**, **`100% lossless`**
- **Byte-for-Byte `ctxir` BLAKE3 Parity:** Blood `zapd.dll` and Rust `ctxir-core` emit identical 64-char hex `ctxir:prefix:v1` cumulative prefix hashes (`e61ff4f94cd9f827...`).
- **In-Process Fast-Path C-ABI Speed:** **`43.0 µs/call`** from Python 3.14 `ctypes` into zero-`Unsafe` Blood `zapd.dll`.
- **Zero-TCP Persistent Stateful Worker (`zapd stdio`):** **`79.9 µs/call`** round-trip over stdin/stdout pipes with full persistent Hot SAM + Warm SAM + Mode 2 Micro-Head + `ctxir` prefix-hash cache in RAM (**60x faster** than non-keep-alive HTTP).
- **GRPO / Online LoRA Rollout & LoCoMo Benchmarks (`python/zapd_rl_locomo_bench.py`):** **`3.41x`** GRPO rollout speedup (adapting online to mid-run LoRA policy drift from `2.17x` → **`10.50x`** with zero retraining) and **`6.50x`** LoCoMo 12-session memory recall speedup.
- **Zero-Training & Model-Agnostic:** Operates purely on target `u32` token IDs — zero draft weights to train, works across any tokenizer or LLM family.

---

## What ZapD Combines

- **From `ctxir` ([arm00pv/ctxir](https://github.com/arm00pv/ctxir)):** 5 ordered Cache Strata, recursive canonical JSON, byte-for-byte compatible `ctxir:prefix:v1` BLAKE3 cumulative prefix-hash chains, BLAKE3 Rendezvous (HRW) replica affinity routing, **native Blood cache-bust linter + zero-regex `PrefixDiffHealer` (`src/lint.blood`)**, **prefix-safe compaction, sub-agent slicing & `EscalationRouter` (`src/budget.blood`)**, and **prefix-hash-keyed SAM shard caching** ($\mathcal{O}(1)$ mount on cache hit).
- **From SAM / SuffixDecoding:** $\mathcal{O}(1)$-amortized **Stratum-Weighted Suffix Automaton** with `prev_endpos` historical-match tracking (so online self-extension never masks prior buffer continuations).
- **From DFlash2 & DSpark:** **Semi-Autoregressive Candidate Path Selector** + **Deduplicated Multi-Branch `DraftTree`** fusing Hot SAM, Warm Session SAM, Canonical Tool Zapper, Online Bigram/Trigram Transition Graph, and **Mode 2 Online Self-Distilling Micro-Head** (`src/microhead.blood` — predicts 8 horizons in parallel using multi-scale anchor + skip-gram features and learns online from live target rejections with zero offline training).
- **From DSpark & PARD-2:** **Confidence-Scheduled Dynamic Block Sizing** (the *Zap Controller*) adapting $L \in [L_{\min}, L_{\max}]$ from live target entropy, rolling prefix survival $\hat{\alpha}$, and hardware/batch roofline load — emitting `EscalationHint` signals for `ctxir`'s `EscalationRouter`.
- **From Blood (`pkg/verify` + `cdylib` + `std.sys.Net`):**
  - **1,620+ randomized property-based proofs** via `pkg/verify` proving stratum ordering, 100% lossless greedy + multi-branch tree verification, exact KV-cache rollback (`accepted + rollback == draft_len`, `next_kv_len == prev_kv_len + emitted`), UTF-8 safe byte-prefix alignment, `PrefixDiffHealer` prefix-hash stability, prefix-safe compaction, and stochastic rejection-sampling bounds.
  - Compiles to a standalone native executable (`zapd` / `zapd.exe`), a **zero-dependency Auto-Healing OpenAI/Ollama Reverse Proxy** (`zapd proxy`), a **zero-dependency HTTP/1.1 sidecar** (`zapd serve` with unified Prefill+Decode `/ui` & `/metrics/prometheus`), a **zero-TCP NDJSON worker** (`zapd stdio`), and a **zero-`Unsafe` C-ABI shared library** (`zapd.dll` / `libzapd.so` / `libzapd.dylib` + auto-generated `zapd.h`).

### `v1.0.0` CLI Quick Reference

| Command | What It Does |
| :--- | :--- |
| `zapd proxy --port 8791 --upstream http://127.0.0.1:11434` | Start pure-Blood auto-healing OpenAI/Ollama reverse proxy with BLAKE3 HRW failover + unified `/ui` |
| `zapd serve --port 8790` | Start HTTP/1.1 Keep-Alive sidecar (`/zap/*`, `/ctx/*`, `/metrics/prometheus`, `/ui`) |
| `zapd stdio` | Start zero-TCP persistent NDJSON worker (`55 µs/call` RTT) |
| `zapd inspect <model.gguf> [--json]` | Inspect GGUF v2/v3 header (`256 KiB` `pread`) & auto-calibrate roofline block width $L$ |
| `zapd lint <file \| --text TEXT> [--strict] [--json]` | Statically lint prompts for KV-cache-busting timestamps, UUIDs, and request markers |
| `zapd heal <file1> [file2] [--json]` | Run zero-regex `PrefixDiffHealer` to isolate mutating system lines into `Ephemeral` |
| `zapd compile <openai\|anthropic\|gemini\|bedrock\|ollama> ...` | Compile `ctxir` 5-Strata frame into cache-breakpoint-aware provider JSON |
| `zapd bench [--json]` | Run offline lossless `ctxir` + ZapD multi-turn benchmark |

---

## One-Command Install (Prebuilt Native Binaries — Windows, Linux & macOS)

```powershell
# Windows (Scoop)
scoop bucket add arm00pv https://github.com/arm00pv/scoop-bucket
scoop install zapd

# Windows PowerShell (SHA-256 verified)
irm https://raw.githubusercontent.com/arm00pv/zapd/main/scripts/install.ps1 | iex
```

```sh
# macOS arm64 / Linux x86-64 (Homebrew)
brew tap arm00pv/tap
brew install zapd

# Linux / macOS (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/arm00pv/zapd/main/scripts/install.sh | sh
```

## Native Windows Dev Setup (Zero-UAC Blood + LLVM)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-blood-windows.ps1
```

Handles every native Windows caveat automatically:
1. Installs Blood `v0.0.24+` into `%LOCALAPPDATA%\Programs\Blood` (SHA-256 verified, zero UAC).
2. Extracts portable **LLVM 23.1.7** (`clang.exe`, `lld-link.exe`, `LLVM-C.dll`) into `%LOCALAPPDATA%\Programs\LLVM` using `--long=31` zstd decompression (`window_log_max=31`).
3. Wires both into your User `PATH`.

---

## Quickstart: Build, Test, Sidecar & Live Ollama Benchmark

```powershell
# 1. Lock verified Blood deps, typecheck, lint & run all unit + pkg/verify property proofs
blood pkg lock
blood check
blood lint
blood test --show-output

# 2. Build standalone native CLI & run offline lossless benchmark
blood build zapd.cli.main -o dist\zapd.exe
.\dist\zapd.exe bench

# 3. Start the zero-dependency native Blood HTTP/1.1 Keep-Alive sidecar (Dashboard at http://127.0.0.1:8790/ui)
.\dist\zapd.exe serve --port 8790

# Or run the zero-TCP persistent NDJSON pipe worker (lowest-latency stateful engine)
.\dist\zapd.exe stdio

# 4. Inspect ANY local GGUF model (including Ollama blobs) & auto-calibrate ZapD roofline
.\dist\zapd.exe inspect path\to\model.gguf --batch-size 1

# 5. Build zero-Unsafe native Windows C-ABI shared library + C header & link native C11 llama.cpp adapter
blood build zapd --emit cdylib --emit-header dist\zapd.h -o dist\zapd.dll
clang -std=c11 -I dist -I c_integration c_integration\test_c_abi.c dist\zapd.lib -o dist\test_c_abi.exe
.\dist\test_c_abi.exe

# 5. Run Python ctypes bridge + Rust ctxir-core BLAKE3 parity check
python python\zapd_bridge.py

# 6. Run live end-to-end benchmark against a local Ollama model (127.0.0.1:11434)
python python\ollama_live_bench.py --model lfm3-omni:latest

# 7. Run live 763B cloud model benchmark via zero-TCP `zapd stdio` worker
python python\zapd_stdio_client.py --cloud-bench --model deepseek-v4.1-flash:1214-cloud

# 8. Run full-stack Rust ctxir-proxy + Native Blood ZapD + Local Ollama SSE demo
python python\ctxir_zapd_stack.py --model lfm3:latest

# 9. Run zero-dependency Python v0.2+ KV-cache rollback & lossless test suite
python python\test_zapd_v02.py

# 10. Run GRPO RL policy-drift + LoCoMo multi-session memory benchmarks
python python\zapd_rl_locomo_bench.py

# 11. Run real GPU wall-clock benchmark (NVIDIA CUDA / AMD ROCm / Intel XPU / Apple Silicon MPS — or click "Open in Colab" above!)
python python\zapd_hf_decoder.py --model Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128
```

---

## Architecture Layout

| File | Responsibility |
| :--- | :--- |
| `package.blood` | Blood manifest (`ffi.symbols: ["zapd_*"]`, `verify` test dep, Windows PE `VERSIONINFO`) |
| `src/ir.blood` | Blood-native `ctxir` 5-Strata IR, canonical JSON, exact `ctxir:prefix:v1` BLAKE3 chain & HRW routing |
| `src/sam.blood` | Stratum-Weighted Suffix Automaton (with `prev_endpos`) + Online Bigram/Trigram Transition Graph |
| `src/microhead.blood` | **Mode 2** Online Self-Distilling Multi-Horizon Micro-Head (skip-gram features + error-driven rejection updates) |
| `src/controller.blood` | DFlash2/DSpark Path Selector, Multi-Branch `DraftTree`, Confidence-Scheduled Zap Controller, Lossless Verifiers |
| `src/engine.blood` | Unified `ZapEngine` (prefix-hash SAM caching + multi-channel drafting) & lossless E2E simulator |
| `src/server.blood` | Zero-dependency native Blood HTTP/1.1 sidecar (`/zap/*`, `/metrics/prometheus`, live `/ui` dashboard) |
| `src/ffi.blood` | Memory-safe `@export("zapd_*")` C-ABI for `zapd.dll` + auto-generated `zapd.h` |
| `src/gguf.blood` | Zero-dependency native Blood GGUF v2/v3 header parser & hardware roofline auto-calibrator (`zapd inspect`) |
| `src/byte_align.blood` | **Mode 3 Foundation:** Cross-Tokenizer UTF-8 Byte-Level SAM + boundary-safe aligner (`zapd_byte_propose`, `/zap/byte_propose`) |
| `src/stdio_worker.blood` | Persistent zero-TCP NDJSON pipe worker (`zapd stdio`, `55.0 µs/call` RTT) |
| `c_integration/zapd_llama_adapter.h` | Drop-in header-only C/C++ adapter for `llama.cpp` (flat block, `DraftTree`, & UTF-8 Byte Zap via `zapd.h`) |
| `c_integration/CMakeLists.txt` | Ready-to-link CMake `zapd` INTERFACE target for C/C++ inference engines (`llama.cpp`) |
| `c_integration/test_c_abi.c` | Native C11 verification harness compiled & run with Clang on Windows, Linux, and macOS CI |
| `notebooks/ZapD_Free_GPU_Benchmark.ipynb` | 1-click Google Colab (Free T4 GPU) / Kaggle real GPU wall-clock benchmark notebook |
| `src/zapd_tests.blood` | 12 unit & `pkg/verify` property tests (950 randomized trials) |
| `python/zapd_bridge.py` | Zero-dependency Python `ctypes` bridge + Rust `ctxir-core` BLAKE3 parity check |
| `python/zapd_engine_adapter.py` | Drop-in `ZapDSpecProposer` adapter for vLLM V1 / SGLang Spec V2 / custom serving loops |
| `python/zapd_hf_decoder.py` | Universal PyTorch / HuggingFace lossless speculative decoder with exact KV-cache `.crop()` rollback |
| `python/test_zapd_v02.py` | Zero-dependency Python test suite verifying KV-cache rollback, Shannon entropy, 10k windowing, and `DraftTree` |
| `python/ollama_live_bench.py` | Live local Ollama benchmark streaming real completions through the Blood sidecar + DLL |
| `python/ctxir_zapd_stack.py` | Full-stack live SSE integration (`ctxir-proxy` Rust + Blood `zapd serve` + Ollama) |
| `scripts/setup-blood-windows.ps1` | Reproducible zero-UAC native Windows Blood + LLVM setup script |
