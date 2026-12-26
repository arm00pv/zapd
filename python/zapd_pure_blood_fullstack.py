"""
100% Pure-Blood Full-Stack Prefill + Decode Benchmark (ZERO Rust, ZERO External Deps!).

Combines TWO surfaces of the exact same native Blood `zapd` binary live against Ollama:
  - Prefill Half : `zapd proxy` (auto-healing zero-regex PrefixDiffHealer + BLAKE3 HRW)
  - Decode Half  : `zapd stdio` (zero-TCP persistent Hot SAM + Warm SAM + Mode 2 MicroHead)

Sends a 3-turn agentic coding workflow with volatile headers (`Current time`, `Step N of 3`,
and custom unknown `Workspace dirty files: N`) through `zapd proxy -> Ollama` and feeds every
live streamed chunk through `zapd stdio` lossless greedy verification!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from zapd_stdio_client import ZapDStdioClient  # noqa: E402

ZAPD_BIN = ROOT / "dist" / ("zapd.exe" if sys.platform == "win32" else "zapd")
PROXY_PORT = 8794
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}"
MODEL = "lfm3:latest"

CODE_SPEC = """You are an expert systems engineer working on ZapD and ctxir.
Always preserve prefix caches and emit clean code or JSON.
Reference implementation in src/controller.blood:
```blood
pub fn verify_greedy_lossless(draft: [u32], target_next: [u32], prev_kv_len: u64) -> VerificationOutcome {
    let accepted: u64 = 0
    while accepted < draft.len() && draft[accepted] == target_next[accepted] {
        accepted += 1
    }
    let rollback_len = draft.len() - accepted
    let next_kv_len = prev_kv_len + accepted + 1
    VerificationOutcome { accepted, rollback_len, next_kv_len }
}
```
MCP tool schema for edit_file:
{"name":"edit_file","arguments":{"path":"src/controller.blood","target":"let next_kv_len = prev_kv_len + accepted + 1","replacement":"let emitted = accepted + 1; let next_kv_len = prev_kv_len + emitted"}}
""" + "\n".join(
    f"Invariant {i:02d}: PinnedPrefix and ToolSet must remain byte-for-byte identical across turns for maximum KV prefix reuse."
    for i in range(1, 25)
)


def tokenize_words(text: str, vocab: dict[str, int]) -> list[int]:
    toks: list[int] = []
    cur = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                w = "".join(cur)
                toks.append(vocab.setdefault(w, len(vocab) + 100))
                cur.clear()
            toks.append(vocab.setdefault(ch, len(vocab) + 100))
    if cur:
        w = "".join(cur)
        toks.append(vocab.setdefault(w, len(vocab) + 100))
    return toks


def run_turn(
    turn: int,
    dirty: int,
    ts: str,
    user_prompt: str,
    stdio: ZapDStdioClient,
    vocab: dict[str, int],
) -> dict[str, object]:
    sys_prompt = (
        f"Current time: {ts}\n"
        f"Step {turn} of 3\n"
        f"Workspace dirty files: {dirty}\n"
        f"{CODE_SPEC}"
    )
    payload = json.dumps(
        {
            "model": MODEL,
            "temperature": 0,
            "max_tokens": 128,
            "stream": True,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{PROXY_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = 0.0
    out_chunks: list[str] = []

    with urllib.request.urlopen(req, timeout=180) as resp:
        prefix_hash = resp.headers.get("X-ZapD-Prefix-Hash", "")
        healed_lines = int(resp.headers.get("X-ZapD-Healed-Lines", "0"))
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                ev = json.loads(d)
            except json.JSONDecodeError:
                continue
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok = delta.get("content") or delta.get("reasoning") or ""
                if tok:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    out_chunks.append(tok)

    full_output = "".join(out_chunks)
    if ttft_ms == 0.0:
        ttft_ms = (time.perf_counter() - t0) * 1000.0

    # Feed prompt + live output through persistent Blood `zapd stdio` lossless verifier
    prompt_toks = tokenize_words(CODE_SPEC + "\n" + user_prompt, vocab)
    out_toks = tokenize_words(full_output, vocab)
    stdio.ingest_tokens(prompt_toks, [2] * len(prompt_toks), reset=True)

    verified: list[int] = []
    zap_passes = 0
    pos = 0
    kv_len = len(prompt_toks)
    if out_toks:
        verified.append(out_toks[0])
        pos = 1
        zap_passes = 1
        while pos < len(out_toks):
            prop = stdio.propose(verified[-32:])
            draft = prop.get("draft") or []
            target_next = out_toks[pos : pos + len(draft) + 1]
            if not target_next:
                break
            com = stdio.commit(draft[: max(0, len(target_next) - 1)], target_next, prev_kv_len=kv_len, entropy_milli=350)
            emitted = com.get("verified_tokens") or []
            verified.extend(emitted)
            pos += len(emitted)
            kv_len = int(com.get("next_kv_len", kv_len + len(emitted)))
            zap_passes += 1

    assert verified[: len(out_toks)] == out_toks, "Lossless decode mismatch!"
    tau = len(out_toks) / max(1, zap_passes)
    return {
        "turn": turn,
        "ttft_ms": ttft_ms,
        "prefix_hash": prefix_hash,
        "healed_lines": healed_lines,
        "tokens": len(out_toks),
        "zap_passes": zap_passes,
        "tau": tau,
    }


def main() -> int:
    if not ZAPD_BIN.exists():
        print(f"ERROR: {ZAPD_BIN} not found", file=sys.stderr)
        return 1

    proxy_proc = subprocess.Popen(
        [str(ZAPD_BIN), "proxy", "--port", str(PROXY_PORT), "--upstream", "http://127.0.0.1:11434"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdio = ZapDStdioClient(ZAPD_BIN)
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{PROXY_URL}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

        print(f"=== 100% Pure-Blood Full-Stack Prefill + Decode Benchmark ({MODEL}) ===")
        vocab: dict[str, int] = {}
        specs = [
            (
                1, 3, "2026-12-26T22:30:01Z",
                "Rewrite verify_greedy_lossless using `let emitted = accepted + 1` and `let next_kv_len = prev_kv_len + emitted`. Output only the code.",
            ),
            (
                2, 8, "2026-12-26T22:30:19Z",
                "Emit the exact JSON MCP tool call for edit_file targeting src/controller.blood shown in the spec. Output only JSON.",
            ),
            (
                3, 15, "2026-12-26T22:30:41Z",
                "Repeat the exact verify_greedy_lossless function signature and rollback_len line concisely.",
            ),
        ]
        results = []
        for idx, dirty, ts, q in specs:
            r = run_turn(idx, dirty, ts, q, stdio, vocab)
            results.append(r)
            print(
                f"Turn {idx}: TTFT={r['ttft_ms']:7.1f} ms | healed={r['healed_lines']} | "
                f"hash={str(r['prefix_hash'])[:14]}... | Decode={r['tokens']} tok in {r['zap_passes']} passes "
                f"(tau={r['tau']:.2f}x, 100% LOSSLESS)"
            )

        tot_tok = sum(int(r["tokens"]) for r in results)
        tot_pass = sum(int(r["zap_passes"]) for r in results)
        agg_tau = tot_tok / max(1, tot_pass)
        ttft_drop = (1.0 - (float(results[2]["ttft_ms"]) / max(1.0, float(results[0]["ttft_ms"])))) * 100.0
        assert results[1]["prefix_hash"] == results[2]["prefix_hash"]
        print(
            f"\n>>> PURE-BLOOD FULL-STACK RESULT: Prefill TTFT {-ttft_drop:+.1f}% "
            f"(Turn 1 {results[0]['ttft_ms']:.0f}ms -> Turn 3 {results[2]['ttft_ms']:.0f}ms) + "
            f"Decode {agg_tau:.2f}x aggregate ({tot_tok} tok in {tot_pass} passes, 100% LOSSLESS)!"
        )
        return 0
    finally:
        stdio.close()
        proxy_proc.terminate()
        try:
            proxy_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proxy_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
