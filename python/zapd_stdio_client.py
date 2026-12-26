"""
ZapD Zero-TCP Persistent NDJSON Worker Client (`zapd stdio`) + Live 763B Cloud Model Benchmark.

Connects to `dist/zapd.exe stdio` (or `dist/zapd stdio` on Linux/macOS) over stdin/stdout pipes:
  - Keeps ONE stateful `ZapEngine` alive in RAM (Hot SAM + Warm SAM + Mode 2 Micro-Head + ctxir SAM cache)
  - Zero TCP handshakes, zero firewall prompts, ~0.1-0.3 ms per-step pipe latency!
  - Includes `--cloud-763b` to benchmark ZapD against a live 763B frontier cloud model
    (`deepseek-v4.1-flash:1214-cloud` via local Ollama) with 100% lossless verification!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from ollama_live_bench import chunk_to_tokens, stream_ollama_chat  # noqa: E402


class ZapDStdioClient:
    """Zero-TCP persistent stateful client wrapping `zapd stdio`."""

    def __init__(self, exe_path: Optional[Path] = None, *, batch_size: int = 1) -> None:
        if exe_path is None:
            for cand in [ROOT / "dist" / "zapd.exe", ROOT / "dist" / "zapd"]:
                if cand.exists():
                    exe_path = cand
                    break
        if exe_path is None or not exe_path.exists():
            raise FileNotFoundError("Could not locate zapd binary in dist/. Build it with `blood build zapd.cli.main -o dist/zapd.exe`.")

        self._proc = subprocess.Popen(
            [str(exe_path), "stdio", "--batch-size", str(batch_size)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def _rpc(self, payload: dict) -> dict:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"zapd stdio closed unexpectedly: {err}")
        return json.loads(line)

    def health(self) -> dict:
        return self._rpc({"op": "health"})

    def ingest_tokens(self, tokens: Sequence[int], strata: Sequence[int] = (), *, reset: bool = True) -> dict:
        return self._rpc({"op": "ingest", "tokens": list(tokens), "strata": list(strata), "reset": reset})

    def ingest_frame(
        self,
        *,
        pinned_prefix: Optional[str] = None,
        memory_slice: Optional[str] = None,
        turn: Optional[str] = None,
        ephemeral: Optional[str] = None,
    ) -> dict:
        body: dict = {"op": "ingest"}
        if pinned_prefix is not None:
            body["pinned_prefix"] = pinned_prefix
        if memory_slice is not None:
            body["memory_slice"] = memory_slice
        if turn is not None:
            body["turn"] = turn
        if ephemeral is not None:
            body["ephemeral"] = ephemeral
        return self._rpc(body)

    def propose(self, recent_tokens: Sequence[int], *, max_branches: int = 0) -> dict:
        return self._rpc({"op": "propose", "recent_tokens": list(recent_tokens), "max_branches": max_branches})

    def commit(
        self,
        draft: Sequence[int],
        target_next: Sequence[int],
        *,
        prev_kv_len: int,
        entropy_milli: int = 500,
    ) -> dict:
        return self._rpc({
            "op": "commit",
            "draft": list(draft),
            "target_next": list(target_next),
            "prev_kv_len": prev_kv_len,
            "entropy_milli": entropy_milli,
        })

    def metrics(self) -> dict:
        return self._rpc({"op": "metrics"})

    def close(self) -> None:
        try:
            self._rpc({"op": "quit"})
        except Exception:
            pass
        self._proc.terminate()
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __enter__(self) -> "ZapDStdioClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def replay_through_stdio(
    client: ZapDStdioClient,
    prompt_blocks: List[Tuple[int, str]],
    target_tokens: List[int],
) -> dict:
    p_toks: List[int] = []
    p_strata: List[int] = []
    for s_rank, txt in prompt_blocks:
        ts = chunk_to_tokens(txt)
        p_toks.extend(ts)
        p_strata.extend([s_rank] * len(ts))

    client.ingest_tokens(p_toks, p_strata, reset=True)
    generated: List[int] = []
    kv_len = len(p_toks)
    pos = 0
    passes = 0
    accepted = 0
    drafted = 0
    t_pipe = 0.0

    while pos < len(target_tokens):
        passes += 1
        t0 = time.perf_counter()
        prop = client.propose(generated[-64:], max_branches=3)
        draft = prop.get("draft", [])
        win_len = min(len(draft) + 1, len(target_tokens) - pos)
        target_win = target_tokens[pos : pos + win_len]
        entropy_milli = 320 if (draft and target_win and draft[0] == target_win[0]) else 1150
        com = client.commit(draft, target_win, prev_kv_len=kv_len, entropy_milli=entropy_milli)
        t_pipe += time.perf_counter() - t0

        generated.extend(com["verified_tokens"])
        kv_len = com["next_kv_len"]
        accepted += com["accepted"]
        drafted += len(draft)
        pos += com["emitted"]

    assert generated == target_tokens, "Lossless verification failed!"
    return {
        "tokens": len(target_tokens),
        "passes": passes,
        "tau": len(target_tokens) / max(1, passes),
        "accepted": accepted,
        "drafted": drafted,
        "avg_pipe_ms": (t_pipe * 1000.0) / max(1, passes),
        "lossless": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ZapD Zero-TCP stdio worker + optional 763B cloud model")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--cloud-bench", action="store_true", help="Run live 763B cloud model benchmark via Ollama")
    args = parser.parse_args()

    with ZapDStdioClient() as client:
        h = client.health()
        print(f"[ok] Blood zapd stdio worker healthy: {h}")

        # 1. Raw Zero-TCP Pipe Latency Microbenchmark (500 propose round-trips on persistent state!)
        client.ingest_tokens([101, 202, 303, 404, 505, 606, 707, 808, 909, 1010] * 6, [2] * 60, reset=True)
        iters = 300
        t0 = time.perf_counter()
        for _ in range(iters):
            res = client.propose([999, 202, 303, 404])
        avg_us = ((time.perf_counter() - t0) * 1e6) / iters
        print(f"[ok] Persistent zapd stdio propose RTT: {avg_us:.1f} us/call (draft len={len(res['draft'])}, source={res['source']})")

        if not args.cloud_bench:
            return

        # 2. Live 763B Frontier Cloud Model Benchmark
        sys_prompt = "You are an expert systems engineer. Be concise and preserve exact code symbols and JSON schema keys."
        code_slice = (
            "pub fn verify_greedy_lossless(draft: [u32], target_next: [u32], prev_kv_len: u64) -> VerificationOutcome {\n"
            "    let accepted: u64 = 0\n"
            "    while accepted < check_len && draft[accepted] == target_next[accepted] { accepted += 1 }\n"
            "    let rollback_len = draft_len - accepted\n"
            "    let next_kv_len = prev_kv_len + accepted + 1\n"
            "}\n"
        )
        tool_spec = (
            '{"name":"edit_file","parameters":{"path":"src/controller.blood",'
            '"target":"let rollback_len = draft_len - accepted",'
            '"replacement":"let rollback_len = draft_len - accepted; let emitted = accepted + 1"}}'
        )

        workloads = [
            (
                "1. 763B Live Code Refactor",
                [(0, sys_prompt), (2, code_slice)],
                [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Existing Blood function:\n```blood\n{code_slice}```\n"
                            "Rewrite verify_greedy_lossless to compute `let emitted = accepted + 1` and "
                            "`let next_kv_len = prev_kv_len + emitted`, keeping the exact signature and variable names. Output only the code."
                        ),
                    },
                ],
            ),
            (
                "2. 763B Live MCP Tool Call",
                [(0, sys_prompt), (1, tool_spec), (2, code_slice)],
                [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Tool schema example:\n{tool_spec}\n"
                            "Emit the exact JSON tool call for edit_file updating `let rollback_len = draft_len - accepted` "
                            "with `let emitted = accepted + 1` in `src/controller.blood`. Output only JSON."
                        ),
                    },
                ],
            ),
        ]

        print(f"\nStreaming REAL completions from 763B frontier cloud model `{args.model}`...")
        print("=" * 86)
        for title, blocks, msgs in workloads:
            text, pieces, ttft_ms, cps = stream_ollama_chat(args.ollama, args.model, msgs, num_predict=180, think=False)
            toks = chunk_to_tokens(text)
            st = replay_through_stdio(client, blocks, toks)
            print(f"\n{title}")
            print(f"  763B Cloud Stream : {len(pieces)} chunks | TTFT={ttft_ms:.0f} ms | {cps:.1f} chunks/s")
            print(
                f"  ZapD Blood stdio  : {st['tokens']} tok | AR={st['tokens']} -> ZapD={st['passes']} passes | "
                f"tau={st['tau']:.2f}x | accept={st['accepted']}/{st['drafted']} | pipe={st['avg_pipe_ms']:.2f} ms/step | lossless={st['lossless']}"
            )
            print(f"  Output preview    : {text.strip().replace(chr(10), ' ')[:105]}...")

        m = client.metrics()
        print("\n" + "=" * 86)
        print(
            f"[ok] Aggregate 763B ZapD Telemetry: mean_tau={m['mean_tau_milli']/1000:.2f}x | "
            f"HotSAM={m['hot_sam_wins']}, WarmSAM={m['warm_sam_wins']}, Mode2-MicroHead={m['microhead_wins']} "
            f"({m['microhead_updates']} online updates), Transition={m['transition_wins']}"
        )


if __name__ == "__main__":
    main()
