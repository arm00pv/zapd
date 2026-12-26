"""
Full-Stack Integration: Rust `ctxir-proxy` (Prefill/KV-Cache Auto-Healing) + Native Blood `ZapD` Sidecar (Block-Parallel Decode) + Local Ollama.

Proves both halves of LLM inference working together end-to-end on real local hardware:
  1. Prefill side (`ctxir-proxy`): Auto-heals volatile timestamps/step headers into Ephemeral,
     preserving KV-cache prefix hits across turns and returning `X-Ctxir-Stable-Prefix-Hash`.
  2. Decode side (Blood `zapd.exe serve`): Uses the `ctxir` 5-Strata structure & stable prefix hash
     to mount pre-indexed SAM shards in O(1), then losslessly zaps across the real Ollama completion!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from ollama_live_bench import chunk_to_tokens, http_json, replay_live_stream_through_sidecar  # noqa: E402


def find_ctxir_proxy_cmd(ctxir_root: Path, port: int, upstream: str) -> List[str]:
    for cand in [
        ctxir_root / "target" / "release" / "ctxir-proxy.exe",
        ctxir_root / "target" / "debug" / "ctxir-proxy.exe",
    ]:
        if cand.exists():
            return [str(cand), "--port", str(port), "--upstream", upstream]
    venv_ctxir = ctxir_root / ".venv" / "Scripts" / "ctxir.exe"
    if venv_ctxir.exists():
        return [str(venv_ctxir), "proxy", "--port", str(port), "--upstream", upstream]
    venv_py = ctxir_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return [str(venv_py), "-m", "ctxir", "proxy", "--port", str(port), "--upstream", upstream]
    raise FileNotFoundError(f"Could not locate ctxir-proxy under {ctxir_root}")


def wait_health(url: str, name: str, timeout_s: float = 15.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            return http_json(url, timeout=1.5)
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"{name} did not become healthy at {url} within {timeout_s}s")


def call_via_ctxir_proxy(
    proxy_url: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = 96,
) -> Tuple[str, Dict[str, str], float, float]:
    """Stream an OpenAI-compatible `/v1/chat/completions` SSE request through `ctxir-proxy` -> Ollama."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{proxy_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = 0.0
    parts: List[str] = []
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning") or delta.get("thinking") or ""
            if piece:
                if not parts:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                parts.append(piece)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return "".join(parts), headers, ttft_ms, elapsed_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-stack Rust ctxir-proxy + Blood ZapD + Local Ollama demo")
    parser.add_argument("--ctxir-root", default=r"C:\Users\andre\OneDrive\Documents\AI\ctxir")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="lfm3:latest")
    parser.add_argument("--ctxir-port", type=int, default=8788)
    parser.add_argument("--zapd-port", type=int, default=8793)
    args = parser.parse_args()

    ctxir_cmd = find_ctxir_proxy_cmd(Path(args.ctxir_root), args.ctxir_port, args.ollama)
    zapd_exe = ROOT / "dist" / "zapd.exe"
    if not zapd_exe.exists():
        raise FileNotFoundError(f"Missing {zapd_exe}; build it with `blood build zapd.cli.main -o dist/zapd.exe`.")

    print(f"Launching Rust/Python ctxir-proxy -> {' '.join(ctxir_cmd)}")
    ctxir_proc = subprocess.Popen(ctxir_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(f"Launching Native Blood ZapD sidecar -> {zapd_exe} serve --port {args.zapd_port}")
    zapd_proc = subprocess.Popen(
        [str(zapd_exe), "serve", "--port", str(args.zapd_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    ctxir_url = f"http://127.0.0.1:{args.ctxir_port}"
    zapd_url = f"http://127.0.0.1:{args.zapd_port}"

    try:
        c_health = wait_health(f"{ctxir_url}/health", "ctxir-proxy")
        z_health = wait_health(f"{zapd_url}/health", "zapd-sidecar")
        print(f"[ok] ctxir-proxy healthy : {c_health}")
        print(f"[ok] Blood ZapD healthy  : {z_health}")

        base_sys = (
            "You are a systems engineer working on ZapD and ctxir. "
            "Always preserve exact function signatures, variable names, and JSON keys.\n"
        )
        code_mem = (
            "pub fn verify_greedy_lossless(draft: [u32], target_next: [u32], prev_kv_len: u64) -> VerificationOutcome {\n"
            "    let accepted: u64 = 0\n"
            "    while accepted < check_len && draft[accepted] == target_next[accepted] { accepted += 1 }\n"
            "    let rollback_len = draft_len - accepted\n"
            "    let next_kv_len = prev_kv_len + accepted + 1\n"
            "}\n"
        )

        # Two turns with DELIBERATELY VOLATILE harness headers (`Step 1 of 2`, `Timestamp: ...`)
        # that would normally destroy KV-cache reuse (0%) without ctxir-proxy's auto-healer!
        turns = [
            (
                "Turn 1 (Cold Prefill + Volatile Header Healed)",
                f"Step 1 of 2 | Timestamp: 2026-12-26T13:45:01Z\n{base_sys}\nReference code:\n{code_mem}",
                "Rewrite verify_greedy_lossless so it computes `let emitted = accepted + 1` and `let next_kv_len = prev_kv_len + emitted`. Output only the Blood function.",
            ),
            (
                "Turn 2 (Warm ctxir KV-Cache + Warm Blood ZapD SAM)",
                f"Step 2 of 2 | Timestamp: 2026-12-26T13:45:09Z\n{base_sys}\nReference code:\n{code_mem}",
                "Now write a 2-sentence explanation of why verify_greedy_lossless guarantees rollback_len = draft_len - accepted and next_kv_len = prev_kv_len + accepted + 1.",
            ),
        ]

        print(f"\nRunning Full-Stack `ctxir-proxy` + Blood `ZapD` against live Ollama `{args.model}`...")
        print("=" * 88)

        # Prime Blood ZapD's ctxir prefix-hash SAM cache with the stable strata
        for idx, (label, sys_msg, user_msg) in enumerate(turns, start=1):
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ]
            content, hdrs, ttft_ms, rtt_ms = call_via_ctxir_proxy(ctxir_url, args.model, messages)

            # Register the stable prefix with Blood ZapD to trigger O(1) prefix-hash SAM reuse
            ing_meta = http_json(
                f"{zapd_url}/zap/ingest",
                {
                    "pinned_prefix": base_sys,
                    "memory_slice": code_mem,
                    "turn": user_msg,
                    "ephemeral": f"step={idx}",
                },
            )
            target_toks = chunk_to_tokens(content)
            zap_stats = replay_live_stream_through_sidecar(
                zapd_url,
                [(0, base_sys), (2, code_mem), (3, user_msg)],
                target_toks,
                reset_hot=True,
            )

            ctxir_hash = hdrs.get("x-ctxir-stable-prefix-hash", hdrs.get("x-ctxir-prefix-hash", "n/a"))
            ctxir_healed = hdrs.get("x-ctxir-healed", "n/a")
            print(f"\n{label}")
            print(
                f"  [Prefill / ctxir-proxy] TTFT={ttft_ms:.0f} ms | total={rtt_ms:.0f} ms | healed={ctxir_healed} | "
                f"stable_hash={ctxir_hash[:16]}..."
            )
            print(
                f"  [Decode  / Blood ZapD ] {zap_stats['tokens']} tok | AR={zap_stats['ar_passes']} -> "
                f"ZapD={zap_stats['zapd_passes']} passes | tau={zap_stats['tau']:.2f}x | "
                f"SAM cache hits={ing_meta['sam_cache_hits']} | lossless={zap_stats['lossless']}"
            )
            print(f"  [Live Output Sample   ] {content.strip().replace(chr(10), ' ')[:105]}...")

        ctxir_metrics = http_json(f"{ctxir_url}/metrics")
        zapd_metrics = http_json(f"{zapd_url}/metrics")
        print("\n" + "=" * 88)
        print(f"[ok] ctxir-proxy metrics : requests={ctxir_metrics.get('requests_total', ctxir_metrics.get('total_requests', 'ok'))}")
        print(
            f"[ok] Blood ZapD metrics  : steps={zapd_metrics['steps']}, "
            f"emitted={zapd_metrics['total_emitted']}, "
            f"mean_tau={zapd_metrics['mean_tau_milli'] / 1000.0:.2f}x, "
            f"sam_cache_hits={zapd_metrics['sam_cache_hits']}"
        )
    finally:
        for p in (ctxir_proc, zapd_proc):
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
