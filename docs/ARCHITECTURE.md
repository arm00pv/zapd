# ZapD Architecture — Prefill (`ctxir`) + Block-Parallel Decode (`ZapD`)

ZapD is a **zero-training, tokenizer-agnostic, 100% lossless block-parallel speculative decoder** built natively in **Blood**, designed to pair seamlessly with **`ctxir`** so both halves of LLM inference — **Prefill (TTFT)** and **Decode (TPOT)** — accelerate each other.

```mermaid
flowchart TD
    REQ["Agent / App Request"] --> HEAL["Cache-Bust Linter & PrefixDiffHealer (lint.blood)<br/>Zero-regex volatile line relocation -> Ephemeral"]
    HEAL --> IR["ctxir 5-Strata Context IR (ir.blood)<br/>PinnedPrefix -> ToolSet -> MemorySlice -> Turn -> Ephemeral"]
    IR --> BUD["Budget, Prefix-Safe Compaction & Sub-Agent Slicing (budget.blood)"]
    BUD -->|"BLAKE3 ctxir:prefix:v1"| CACHE["Prefix-Hash SAM Shard Cache (O(1) mount)"]
    IR -->|"ToolSet Schemas"| STRUCT["Canonical Tool / JSON Structural Zapper"]

    CACHE --> HOT["Hot Request SAM (sam.blood)<br/>Stratum-weighted + prev_endpos"]
    WARM["Warm Session SAM (sam.blood)"] --> FUSE
    HOT --> FUSE
    STRUCT --> FUSE
    TRANS["Online Bigram/Trigram Graph (sam.blood)"] --> FUSE
    MH["Mode 2 Online Self-Distilling Micro-Head (microhead.blood)<br/>8-horizon parallel skip-gram + rejection penalties"] --> FUSE
    BYTE["Mode 3 Foundation: UTF-8 Byte SAM (byte_align.blood)<br/>Cross-tokenizer spillover transfer"] --> FUSE

    FUSE["DFlash2/DSpark Candidate Path Selector & DraftTree (controller.blood)"] --> CTRL["Zap Controller (DSpark + PARD-2)<br/>Entropy H(p) + EMA alpha + Batch Roofline -> dynamic L"]
    CTRL -->|"Flat block or DraftTree"| LLM["Any Target LLM on Any Hardware<br/>NVIDIA CUDA | AMD ROCm | Intel XPU | Apple ARM Metal | CPU"]
    LLM -->|"Single parallel forward pass + logits"| VER["100% Lossless Verifier & Exact KV-Cache Rollback"]
    VER -->|"Verified tokens + rejections"| WARM
    VER -->|"Error-driven perceptron update"| MH
    VER -->|"EscalationHint"| ESC["Native EscalationRouter (budget.blood)<br/>Warm-cache hysteresis + micro-USD budgets -> Spillover"]
```

---

## Core Design Principles

1. **Exact `ctxir` Wire Parity (`src/ir.blood`):**
   - Computes identical `ctxir:prefix:v1` cumulative BLAKE3 prefix-hash chains to Rust `ctxir-core` (verified byte-for-byte in CI).
   - Uses `ctxir` strata to weight draft matches (`MemorySlice: 1.5x`, `Turn: 1.4x`, `ToolSet: 1.35x`, `PinnedPrefix: 0.9x`, `Ephemeral: 0.7x`) and cache compiled SAM shards by stable prefix hash.
2. **Five Complementary Zero-Training Draft Channels:**
   - **Hot SAM (`sam.blood`):** Linear-time $\mathcal{O}(1)$-amortized Suffix Automaton with `prev_endpos` historical-match preservation so online extension never masks prior prompt spans.
   - **Canonical Structural Zapper:** Indexes `ToolSet` schemas for high-acceptance MCP/JSON drafting.
   - **Warm Session SAM:** Persists across turns and sibling GRPO/RL rollouts.
   - **Online Bigram/Trigram Transition Graph:** Semi-autoregressive transition scorer and fallback drafter.
   - **Mode 2 Online Self-Distilling Micro-Head (`microhead.blood`):** Multi-horizon ($H=8$) parallel predictor using anchor bigram + skip-1 + skip-2 + unigram features with live error-driven rejection updates.
   - **Mode 3 Foundation (`byte_align.blood`):** UTF-8 Byte-Level SAM with formally proven scalar-boundary alignment for cross-tokenizer escalation/spillover (e.g., LFM3 → DeepSeek-763B).
3. **Zero-`Unsafe` Native Execution Surfaces:**
   - **C-ABI Shared Library (`zapd.dll` / `libzapd.so` / `libzapd.dylib` + `zapd.h`):** `37.8 µs/call` fast-path from Python `ctypes` or native C11/C++ (`c_integration/zapd_llama_adapter.h` for `llama.cpp`).
   - **Zero-TCP Persistent Worker (`zapd stdio`):** `55.0 µs/call` stateful NDJSON pipe worker with full warm memory.
   - **Zero-Dependency Native Blood Auto-Healing Reverse Proxy (`zapd proxy`, `src/proxy.blood` + `src/compile.blood`):** OpenAI-compatible `/v1/chat/completions` live SSE proxy with automatic zero-regex `PrefixDiffHealer`, BLAKE3 HRW multi-replica failover, `X-ZapD-*` headers, and provider compilers for OpenAI, Anthropic, Gemini, Bedrock, and Ollama.
   - **Zero-Dependency HTTP/1.1 Keep-Alive Sidecar (`zapd serve`):** `/zap/*`, `/ctx/lint`, `/ctx/heal`, `/ctx/compact`, `/ctx/slice`, `/ctx/route`, `/ctx/compile`, `/metrics`, `/metrics/prometheus`, and live `/ui` dashboard.
   - **Native Blood Prefill Tooling (`lint.blood` + `budget.blood`):** Static cache-bust linter (`zapd lint`), zero-regex `PrefixDiffHealer` (`zapd heal`), prefix-safe compaction, sub-agent slicing, and `EscalationRouter` fused directly with ZapD's `EscalationHint`.
   - **GGUF Header Inspector (`zapd inspect`):** Reads only 256 KiB via `pread` to auto-calibrate ZapD's roofline parameters for any local GGUF model.
