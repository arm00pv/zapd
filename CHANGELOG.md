# Changelog

All notable changes to **ZapD** are documented here.

## [v1.5.0] — 2026-12-26
- **Transparent Native Blood VaultIR Auto-RAG Injection inside `zapd proxy` (`src/vaultir_client.blood`):**
  - Run `zapd proxy --upstream http://127.0.0.1:11434 --vaultir http://127.0.0.1:8792 --rag-top-k 3` and ANY OpenAI-compatible client (Cursor, Continue, Cline, OpenWebUI, `curl`, `openai` SDK) automatically retrieves deterministic `SortById`-ordered `ctxir` `MemorySlice` blocks from **VaultIR** over `std.sys.Net` — injected strictly between `PinnedPrefix` and `Turn` with **zero Python/LangChain middleware**!
  - Added `X-ZapD-RAG-Hits` diagnostic response header, `zapd_proxy_rag_injections_total` & `zapd_proxy_rag_slices_total` Prometheus metrics, and a live **VaultIR Auto-RAG Hits** card in `http://127.0.0.1:8791/ui`.
- **Verification:** **36/36 native Blood tests** (`1,920` `pkg/verify` trials), **`ok: 0 lint findings`**, C11 + C++17 (`6.83x`) + Python SDK + multi-replica HRW failover + live 1-line zero-context Auto-RAG chat through `ZapD v1.5.0` → `VaultIR v0.2.0` (693 repo chunks) → Ollama `lfm3:latest`!

## [v1.4.0] — 2026-12-26
- **Mode 2.5 Optional Neural Draft Fusion (`src/neural_fusion.blood`):**
  - Fuses optional external neural draft candidates (tiny draft LM / EAGLE / Medusa logit heads) with ZapD's zero-training Hot SAM + Structural Zap + Warm SAM + Mode 2 Micro-Head under the same DFlash2/DSpark expected-yield survival objective: zero-training SAM wins verbatim code/MCP/RAG spans (`3x–7x`), while neural draft seamlessly takes over on novel creative prose (`2.5x–3.5x`).
  - **Hybrid Deduplicated `DraftTree` (`propose_hybrid_tree` / `@export("zapd_fuse_neural_tree")`):** Merges BOTH SAM copy branches AND neural draft branches into ONE prefix-shared verification tree verified in a single parallel target forward pass (formally proven acyclic and 100% lossless across **100 `pkg/verify` trials**).
  - Wired across **zero-`Unsafe` C-ABI** (`zapd_fuse_neural_tree`), **C++17 `llama.cpp` plugin** (`LlamaSpeculativeEngine::propose_hybrid_tree`), **Python SDK** (`ZapDNative.fuse_neural_tree`), **HTTP/1.1** (`POST /zap/fuse`), **`zapd stdio`** (`"op":"fuse"`), **Prometheus** (`zapd_channel_wins_total{source="neural_draft"}`), and **`/ui`**.
- **Verification:** **35/35 native Blood tests** (`1,920` randomized `pkg/verify` trials), **`ok: 0 lint findings`**, C11 + C++17 (`6.83x` + hybrid tree) + Python SDK + multi-replica HRW failover E2E passing.

## [v1.3.0] — 2026-12-26
- **Persistent BLAKE3-Verified Warm-SAM Binary Snapshots (`src/snapshot.blood`, `*.zsam`):**
  - Save and reload workspace Warm Session SAM + Online Transition Graph + Mode 2 Micro-Head across restarts so Turn 1 immediately drafts learned repo patterns.
  - Binary format (`ZSAM v1`) authenticated with a trailing 32-byte BLAKE3-256 digest — formally verified across **100 randomized `pkg/verify` trials** for 100% lossless round-trip AND single-bit tamper rejection (`SnapshotError.ChecksumMismatch`).
  - Exposed via `POST /zap/save`, `POST /zap/load`, `zapd stdio` (`"save"`, `"load"`), and `--snapshot <file>` auto-load on `zapd serve` & `zapd proxy`.
- **Installable Python SDK (`pyproject.toml` + `python/__init__.py`):**
  - `pip install -e .` (or `pip install git+https://github.com/arm00pv/zapd.git`) exposes `from zapd import ZapDNative, ZapDSpecProposer, ZapDStdioClient, generate_lossless_hf` directly.
- **Verification:** **33/33 native Blood tests** (`1,820` `pkg/verify` trials), **`ok: 0 lint findings`**, C11 + C++17 (`6.83x`) + Python SDK import + multi-replica HRW failover E2E passing.

## [v1.2.0] — 2026-12-26
- **Automatic MCP `tools` Array Sorting & Schema Key Canonicalization in `zapd proxy` (`src/compile.blood`):**
  - `heal_openai_chat_request` now automatically sorts incoming OpenAI/MCP `tools` definitions by function name and recursively sorts all nested JSON schema keys so shuffled MCP tool registrations emit byte-identical wire payloads and never bust KV caches.
- **Interactive Prefill Healer & Micro-USD Cost-Savings Simulator (`POST /ctx/simulate` + `/ui` Playground):**
  - Added `simulate_session_healing` in `src/compile.blood`, exposed via `POST /ctx/simulate`, `zapd stdio` (`"op":"simulate"`), and an interactive browser playground right inside `http://127.0.0.1:8791/ui` showing live before/after prefix hit rates, relocated lines, lint counts, and exact Anthropic/OpenAI USD savings.
- **Verification:** **31/31 native Blood tests** (`1,720` `pkg/verify` trials), **`ok: 0 lint findings`**, C11 + C++17 (`6.83x`) + Python lossless + multi-replica HRW failover & `/ctx/simulate` E2E tests passing.

## [v1.1.0] — 2026-12-26
- **Drop-In C++17 `llama.cpp` Speculative Plugin (`c_integration/zapd_llama_spec_plugin.hpp`):**
  - Ergonomic RAII `zapd::LlamaSpeculativeEngine` class wrapping Blood `libzapd` for flat-block drafting, multi-branch `DraftTree` verification, exact KV-cache rollback, cross-tokenizer UTF-8 byte spillover, and `ctxir:prefix:v1` BLAKE3 hashing.
  - Verified with `clang++ -std=c++17` (`c_integration/test_cpp_plugin.cpp`: **`6.83x`** pass reduction, `82` → `13` passes, `100% lossless`) across Windows, Linux, and macOS CI and CMake (`c_integration/CMakeLists.txt`).
- **100% Pure-Blood Full-Stack Prefill + Decode Benchmark (`python/zapd_pure_blood_fullstack.py`):**
  - Verified live against Ollama `lfm3:latest` using ONLY the native Blood `zapd` binary (`zapd proxy` + `zapd stdio`, zero Rust proxy, zero external deps): dynamically healed unknown custom headers (`Workspace dirty files: N`), locked `X-ZapD-Prefix-Hash`, and achieved **`4.20x`** Turn-3 / **`2.30x`** aggregate lossless decode (`562` tokens in `244` passes).
- **Updated Free Colab T4 GPU Notebook (`notebooks/ZapD_Free_GPU_Benchmark.ipynb`):** Added Cell 4 verifying `zapd lint`, `zapd compile anthropic`, and cross-tokenizer `byte_propose` alongside real GPU wall-clock benchmarks.

## [v1.0.0] — 2026-12-26
- **Unified Prefill + Decode Live Console (`/ui`) & Prometheus Telemetry:**
  - Upgraded `/ui`, `/metrics`, and `/metrics/prometheus` to surface both **Prefill Auto-Healing** (`zapd_proxy_requests_total`, `zapd_proxy_chat_healed_total`, `zapd_proxy_lines_healed_total`, `zapd_proxy_prefix_hits_total`, `zapd_proxy_failovers_total`) and **Decode Speculation** (`zapd_mean_tau_milli`, channel wins, `ctxir` SAM hits) in one unified zero-dependency dashboard.
- **Automated Multi-Replica HRW Failover & SSE Integration Suite (`python/test_proxy_failover.py`):**
  - Verifies zero-regex auto-healing, sticky BLAKE3 HRW primary affinity, mid-flight primary crash -> instant failover to survivor replica (HTTP 200), live SSE chunk pass-through, and Prometheus/UI counters across Windows, Linux, and macOS CI!
- **Complete CLI Polish (`zapd help`):** Added full command usage screen covering `bench`, `proxy`, `serve`, `stdio`, `inspect`, `lint`, `heal`, `compile`, `hash`, and `version`.
- **1.0 Production Readiness:** Zero external runtime dependencies, zero `std.Unsafe`, `ok: 0 lint findings`, **30/30 native Blood tests** (`1,720` `pkg/verify` trials), Clang C11 `llama.cpp` adapter, Python lossless KV-rollback tests, and native prebuilt binaries across Windows x86-64, Linux x86-64, and macOS arm64.

## [v0.9.0] — 2026-12-26
- **Native Blood Provider Compilers (`src/compile.blood`):**
  - Compiles `ctxir` 5-Strata `ContextFrame`s into cache-breakpoint-aware wire JSON for **OpenAI** (`prompt_cache_key`), **Anthropic** (`cache_control: {"type":"ephemeral"}`), **Gemini** (`systemInstruction` + `functionDeclarations`), **Bedrock** (`cachePoint: {"type":"default"}`), and **Ollama** (`/v1/chat/completions`).
  - Added `heal_openai_chat_request` zero-regex live auto-healer preserving every top-level client field verbatim while relocating volatile system lines to the tail.
- **Zero-Dependency Native Blood Auto-Healing Reverse Proxy (`src/proxy.blood` — `zapd proxy`):**
  - Sits directly in front of local/LAN OpenAI-compatible engines (Ollama, llama-server, vLLM, SGLang) over `std.sys.Net` with live SSE streaming pass-through, automatic `PrefixDiffHealer` cache healing, BLAKE3 Rendezvous (HRW) replica affinity + failover, `X-ZapD-Prefix-Hash` / `X-ZapD-Healed-Lines` / `X-ZapD-Replica` headers, `/proxy/stats`, and co-hosted `/zap/*`, `/ctx/*`, `/metrics`, and `/ui`.
  - **Live Ollama Benchmark (`python/zapd_live_proxy_bench.py`, `lfm3:latest`):** Pure-Blood `zapd.exe proxy` dynamically discovered & relocated a custom unknown header (`Workspace dirty files: N`) alongside timestamps & step counters, locking `prefix_hash` across turns and cutting live TTFT **`-63.1%`** (`44,881 ms` → `16,560 ms`, `2.71x` faster prefill) with zero external proxy!
- **New CLI, HTTP & `stdio` Surfaces:** `zapd proxy`, `zapd compile <provider>`, `POST /ctx/compile`, and `stdio` op `"compile"`.
- **Verification:** **30/30 native Blood tests** (`1,720` `pkg/verify` trials), **`ok: 0 lint findings`**, Clang C11 + 6/6 Python tests passing.

## [v0.8.0] — 2026-12-26
- **Native Blood Cache-Bust Linter & Zero-Regex `PrefixDiffHealer` (`src/lint.blood`):**
  - Statically detects ISO-8601 timestamps, UUIDs, volatile request/session markers, step counters, unordered multi-slice RAG blocks, and missing memory cache breakpoints inside stable `ctxir` strata (zero regexes, $\mathcal{O}(N)$ byte scanner).
  - Stateful zero-regex `PrefixDiffHealer` diffs consecutive system prompts line-by-line and automatically relocates mutating header lines into `Stratum.Ephemeral` so `stable_prefix_hash` stays 100% locked across turns (proven across 100 randomized `pkg/verify` trials).
- **Prefix-Safe Token/Cost Budget, Compaction, Sub-Agent Slicing & `EscalationRouter` (`src/budget.blood`):**
  - Exact integer micro-USD pricing (`PricingMicroUsd`) and `check_budget` with KV-cache prefix crediting.
  - Prefix-safe `compact_frame` (`DropOldestTurns`, `TruncateToolOutputs`, `SummarizeOldestTurns`, `PruneMemoryThenTurns`) proven via 100 `pkg/verify` trials to preserve `PinnedPrefix` hashes and monotonic stratum ordering.
  - `slice_for_subagent` for lightweight sub-agent forks sharing the parent's KV prefix verbatim.
  - `EscalationRouter` closing the loop directly between ZapD's live `EscalationHint` (`StayFast`/`ContractBlock`/`EscalateModel`), warm-cache hysteresis, and USD run budgets.
- **New CLI, HTTP & `stdio` Endpoints:**
  - CLI: `zapd lint <file|--text "..."> [--strict] [--json]` and `zapd heal <file1> [file2] [--json]`.
  - HTTP/1.1 & `zapd stdio`: `POST /ctx/lint`, `POST /ctx/heal`, `POST /ctx/compact`, `POST /ctx/slice`, `POST /ctx/route` (`op`: `"lint"`, `"heal"`, `"compact"`, `"slice"`, `"route"`).
- **Verification:** **27/27 native Blood tests** (`1,620` randomized `pkg/verify` trials), **`ok: 0 lint findings`**, Clang C11 + 6/6 Python lossless tests passing.

## [v0.7.0] — 2026-12-26
- **Machine-Readable CLI (`--json`):** Added `--json` output to `zapd bench` and `zapd inspect <model.gguf>` for CI gates (`ctxir-gate`) and automated telemetry pipelines.
- **Cross-Tokenizer Spillover Demo:** Added `python/zapd_cross_tokenizer.py` proving warm-session draft transfer across completely different LLM families & tokenizers (`lfm3:latest` → `deepseek-v4.1-flash:1214-cloud`) via `zapd_byte_propose`.
- **Deterministic Rate-Limit-Proof CI:** Pinned Blood `0.0.24` across Windows, Linux, and macOS CI/Release workflows to eliminate anonymous GitHub API `/releases/latest` rate-limit flakes.
- **Documentation:** Added `docs/ARCHITECTURE.md` (with Mermaid system diagram) and `CHANGELOG.md`.

## [v0.6.0] — 2026-12-26
- **Cross-Tokenizer UTF-8 Byte-Level Zapper (`src/byte_align.blood`):** Added `ByteSuffixAutomaton` + `utf8_safe_prefix_len` (proven never to split multi-byte UTF-8 scalars via 150 `pkg/verify` trials), exported via `@export("zapd_byte_propose")`, `POST /zap/byte_propose`, and `zapd stdio`.
- **Expanded C/C++ `llama.cpp` Adapter:** Added `zapd_llama_propose_tree`, `zapd_llama_commit_tree`, `zapd_llama_byte_propose`, and `c_integration/CMakeLists.txt` (`INTERFACE` target).
- **Latency & Tests:** 20/20 Blood tests (1,420 `pkg/verify` trials), `37.8 µs/call` DLL, `55.0 µs/call` persistent `zapd stdio`.

## [v0.5.0] — 2026-12-26
- **Native C/C++ `llama.cpp` Integration:** Added header-only `c_integration/zapd_llama_adapter.h` and Clang C11 link test (`c_integration/test_c_abi.c`) verified on Windows & Linux CI.
- **Zero-Dep Native Blood GGUF v2/v3 Inspector (`src/gguf.blood`):** Added `zapd inspect <model.gguf>` reading only the 256 KiB header via `std.sys.Fs.read_at` and auto-calibrating ZapD's roofline config (live-verified on 905 MiB local Ollama GGUF blobs).

## [v0.4.0] — 2026-12-26
- **Fast-Path C-ABI DLL:** Lazy Mode 2 fallback cut stateless DLL latency 4.8x (`207 µs` → `43 µs/call`).
- **Zero-TCP Persistent Worker (`zapd stdio`):** Added `src/stdio_worker.blood` + `python/zapd_stdio_client.py` (`79.9 µs/call`, 60x faster than non-keep-alive HTTP).
- **HTTP/1.1 Keep-Alive:** Upgraded `src/server.blood` to serve persistent keep-alive connections.
- **Live 763B Cloud Verification & Free GPU Notebook:** Measured `6.22x` aggregate lossless pass reduction on `deepseek-v4.1-flash:1214-cloud`, added 1-click Google Colab Free T4 GPU notebook (`notebooks/ZapD_Free_GPU_Benchmark.ipynb`), multi-vendor GPU auto-detection (`cuda`/`xpu`/`mps`/`cpu`), and GRPO RL + LoCoMo benchmarks (`python/zapd_rl_locomo_bench.py`).

## [v0.3.0] — 2026-12-26
- **Mode 2 Online Self-Distilling Micro-Head (`src/microhead.blood`):** 8-horizon parallel skip-gram predictor with live error-driven rejection penalties (zero offline training).
- **macOS arm64 CI & Release Target + Package Managers:** Added Apple Silicon arm64 native builds (`libzapd.dylib`), `scripts/install.sh` / `scripts/install.ps1`, and live manifests in `arm00pv/scoop-bucket` and `arm00pv/homebrew-tap`.

## [v0.2.0] — 2026-12-26
- **Fixed-Point Shannon Entropy (`zapd_entropy_milli`):** Exact artanh approximation (`<= 1 milli-nat` error across `[1..1000]`), 4,096-token sliding prompt window, `python/zapd_hf_decoder.py`, `python/zapd_engine_adapter.py`, `python/test_zapd_v02.py`, and automated GitHub Releases.

## [v0.1.0] — 2026-12-26
- Initial native Blood release: `ctxir` 5-Strata Context IR with byte-for-byte BLAKE3 parity against Rust `ctxir-core`, Stratum-Weighted SAM (`prev_endpos`), DFlash2/DSpark Candidate Path Selector & `DraftTree`, Confidence-Scheduled Zap Controller, zero-dep HTTP/1.1 sidecar with `/ui` & Prometheus, and zero-`Unsafe` C-ABI DLL + `zapd.h`.
