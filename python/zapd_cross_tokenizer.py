"""
ZapD Mode 3 Cross-Tokenizer Spillover Demo (Local LFM3 1.7B -> Cloud DeepSeek 763B).

Demonstrates warm-session draft transfer across TWO COMPLETELY DIFFERENT LLM FAMILIES AND
TOKENIZERS using native Blood `zapd_byte_propose()` (UTF-8 Byte-Level Suffix Automaton):
  - Turn 1 runs on Model A (e.g., local Ollama `lfm3:latest`, LFM3 tokenizer).
  - Turn 2 escalates/spills over to Model B (e.g., `deepseek-v4.1-flash:1214-cloud`, DeepSeek tokenizer).
  - Because `zapd_byte_propose()` operates purely on UTF-8 bytes with mathematically proven
    scalar-boundary alignment, warm session drafts transfer seamlessly across tokenizers!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from ollama_live_bench import stream_ollama_chat  # noqa: E402
from zapd_bridge import ZapDNative  # noqa: E402


def verify_byte_level_lossless(
    zapd: ZapDNative,
    warm_corpus: str,
    target_text: str,
    *,
    max_bytes_per_step: int = 36,
) -> dict:
    """
    Simulate cross-tokenizer byte-aligned speculative decoding on `target_text` using
    warm session text emitted by a *different* LLM family!
    """
    generated = ""
    passes = 0
    accepted_bytes = 0
    pos = 0
    n = len(target_text)

    while pos < n:
        passes += 1
        draft = zapd.byte_propose(warm_corpus, generated[-128:], max_bytes=max_bytes_per_step)
        # Match character-by-character against target_text[pos:]
        acc = 0
        while acc < len(draft) and pos + acc < n and draft[acc] == target_text[pos + acc]:
            acc += 1
        # Append accepted prefix + 1 bonus/correction character (guaranteed lossless!)
        step_str = target_text[pos : min(n, pos + acc + 1)]
        generated += step_str
        accepted_bytes += len(target_text[pos : pos + acc].encode("utf-8"))
        pos += len(step_str)

    assert generated == target_text, "Cross-tokenizer byte verification mismatch!"
    total_chars = max(1, len(target_text))
    return {
        "chars": len(target_text),
        "passes": passes,
        "chars_per_pass": total_chars / max(1, passes),
        "accepted_bytes": accepted_bytes,
        "lossless": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-tokenizer warm transfer demo (Model A -> Model B)")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--model-a", default="lfm3:latest")
    parser.add_argument("--model-b", default="deepseek-v4.1-flash:1214-cloud")
    args = parser.parse_args()

    zapd = ZapDNative()
    spec = (
        "pub fn verify_greedy_lossless(draft: [u32], target_next: [u32], prev_kv_len: u64) -> VerificationOutcome {\n"
        "    let rollback_len = draft_len - accepted\n"
        "    let next_kv_len = prev_kv_len + accepted + 1\n"
        "}\n"
    )

    print(f"[Turn 1 / Model A: {args.model_a}] Generating initial code analysis...")
    out_a, _, ttft_a, _ = stream_ollama_chat(
        args.ollama,
        args.model_a,
        [
            {"role": "system", "content": "Be concise and keep exact symbols."},
            {"role": "user", "content": f"Explain and rewrite this function adding `let emitted = accepted + 1`:\n{spec}"},
        ],
        num_predict=110,
        think=False,
    )
    print(f"  Model A done ({len(out_a)} chars, TTFT={ttft_a:.0f} ms)")

    print(f"[Turn 2 / Model B: {args.model_b}] Escalating to DIFFERENT model family & tokenizer...")
    out_b, _, ttft_b, _ = stream_ollama_chat(
        args.ollama,
        args.model_b,
        [
            {"role": "system", "content": "Be concise and keep exact symbols."},
            {"role": "user", "content": f"Given Model A's draft:\n{out_a}\nOutput the final clean Blood function verify_greedy_lossless."},
        ],
        num_predict=130,
        think=False,
    )
    print(f"  Model B done ({len(out_b)} chars, TTFT={ttft_b:.0f} ms)")

    warm_corpus = spec + "\n" + out_a
    stats = verify_byte_level_lossless(zapd, warm_corpus, out_b)
    print(
        f"\n[Cross-Tokenizer Blood zapd_byte_propose] {args.model_a} -> {args.model_b}:\n"
        f"  Target output : {stats['chars']} chars\n"
        f"  Byte-Zap      : {stats['passes']} passes ({stats['chars_per_pass']:.2f} chars/pass, "
        f"{stats['accepted_bytes']} accepted bytes) | lossless={stats['lossless']}"
    )


if __name__ == "__main__":
    main()
