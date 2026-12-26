"""
Live End-to-End Pure-Blood Proxy Benchmark (`zapd.exe proxy` -> Local Ollama).

Demonstrates a 100% pure-Blood single-binary reverse proxy sitting directly in front of
local Ollama (`http://127.0.0.1:11434`) with ZERO Rust proxy and ZERO Python middleware:
  1. Sends multi-turn OpenAI `/v1/chat/completions` streaming requests containing a large
     system prompt polluted with volatile headers (ISO timestamps, `Step N of M`, AND a
     custom unknown line `Workspace dirty files: N` with no hardcoded regex!).
  2. Native Blood `PrefixDiffHealer` auto-heals the prompt on the fly, relocating volatile
     lines to the tail and injecting `X-ZapD-Prefix-Hash`, `X-ZapD-Healed-Lines`, and
     `X-ZapD-Replica` headers.
  3. Measures real live TTFT across Turn 1 -> Turn 2 -> Turn 3 and verifies `/proxy/stats`!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZAPD_EXE = ROOT / "dist" / ("zapd.exe" if sys.platform == "win32" else "zapd")
PROXY_PORT = 8793
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}"
MODEL = "lfm3:latest"

LARGE_STATIC_SPEC = "\n".join(
    [
        "You are an expert systems architect working on ZapD and ctxir.",
        "Always answer concisely in 1 sentence.",
    ]
    + [
        f"Rule {i:02d}: Keep PinnedPrefix, ToolSet, and MemorySlice strictly immutable across turns so KV caches achieve 95%+ prefix hit rates on every inference pass."
        for i in range(1, 36)
    ]
)


def send_chat_turn(turn_idx: int, dirty_files: int, ts: str, question: str) -> tuple[float, str, str, int]:
    sys_prompt = (
        f"Current time: {ts}\n"
        f"Step {turn_idx} of 3\n"
        f"Workspace dirty files: {dirty_files}\n"
        f"{LARGE_STATIC_SPEC}"
    )
    payload = json.dumps(
        {
            "model": MODEL,
            "temperature": 0,
            "max_tokens": 24,
            "stream": True,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": question},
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
    text_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=120) as resp:
        prefix_hash = resp.headers.get("X-ZapD-Prefix-Hash", "")
        healed_lines = int(resp.headers.get("X-ZapD-Healed-Lines", "0"))
        replica = resp.headers.get("X-ZapD-Replica", "")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok = delta.get("content") or ""
                if tok:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(tok)
    if ttft_ms == 0.0:
        ttft_ms = (time.perf_counter() - t0) * 1000.0
    return ttft_ms, prefix_hash, replica, healed_lines


def main() -> int:
    if not ZAPD_EXE.exists():
        print(f"ERROR: {ZAPD_EXE} not found", file=sys.stderr)
        return 1

    proc = subprocess.Popen(
        [str(ZAPD_EXE), "proxy", "--port", str(PROXY_PORT), "--upstream", "http://127.0.0.1:11434"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for proxy /health
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{PROXY_URL}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        print(f"=== Pure-Blood ZapD v0.9.0 Auto-Healing Proxy -> Ollama ({MODEL}) ===")
        turns = [
            (1, 3, "2026-12-26T22:17:01Z", "In 6 words, what does ZapD do?"),
            (2, 7, "2026-12-26T22:17:19Z", "In 6 words, why pin PinnedPrefix?"),
            (3, 14, "2026-12-26T22:17:45Z", "In 6 words, what is Stratum 5?"),
        ]
        results = []
        for idx, dirty, ts, q in turns:
            ttft, ph, rep, healed = send_chat_turn(idx, dirty, ts, q)
            results.append((ttft, ph, rep, healed))
            print(
                f"Turn {idx}: TTFT={ttft:7.1f} ms | healed_lines={healed} | "
                f"replica={rep} | prefix_hash={ph[:16]}..."
            )

        with urllib.request.urlopen(f"{PROXY_URL}/proxy/stats", timeout=5) as r:
            stats = json.loads(r.read().decode("utf-8"))
        print(f"Proxy stats: {json.dumps(stats)}")

        # Verify zero-regex dynamic diff locked prefix hash between Turn 2 and Turn 3!
        assert results[1][1] == results[2][1], f"Prefix hash mismatch: {results[1][1]} != {results[2][1]}"
        assert results[2][3] == 3, f"Expected all 3 volatile lines healed on Turn 3, got {results[2][3]}"
        assert stats["prefix_cache_hits"] >= 1
        ttft_drop_pct = (1.0 - (results[2][0] / max(1.0, results[0][0]))) * 100.0
        print(f"VERIFIED: Turn 2 & Turn 3 prefix_hash 100% LOCKED | Turn 1 -> Turn 3 TTFT change: {-ttft_drop_pct:+.1f}%")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
