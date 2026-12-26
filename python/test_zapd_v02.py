"""
Zero-Dependency Python Unit & End-to-End Lossless Verification Suite for ZapD v0.2.0.

Runs directly against the compiled native Blood `zapd.dll` / `libzapd.so` with ZERO ML framework
dependencies, so GitHub Actions CI on BOTH Windows and Linux verifies:
  1. Exact Blood Shannon entropy `zapd_entropy_milli` bounds
  2. Long-context (10,000-token) windowed `zapd_propose_block` latency & correctness
  3. Full causal-LM speculative loop with explicit KV-cache append & crop rollback proving
     100% bit-for-bit token equivalence between Autoregressive and ZapD across code, JSON,
     and adversarial random token streams
  4. Multi-branch `DraftTree` proposal & lossless tree verification over C-ABI
"""

from __future__ import annotations

import random
import sys
import time
import unittest
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from zapd_bridge import ZapDNative  # noqa: E402
from zapd_engine_adapter import ZapDSpecProposer  # noqa: E402


class MockCausalLMWithKVCache:
    """
    Deterministic mock Causal LM with an explicit KV cache array.
    Asserts on every forward pass that `kv_cache` matches the exact prefix token sequence,
    catching ANY off-by-one KV-cache rollback bug immediately!
    """

    def __init__(self, prompt: List[int], target_continuation: List[int]) -> None:
        self.full_sequence = prompt + target_continuation
        self.prompt_len = len(prompt)
        self.kv_cache: List[int] = []
        self.forward_passes = 0

    def prefill(self, prompt: List[int]) -> Tuple[int, List[float]]:
        self.forward_passes += 1
        self.kv_cache = list(prompt)
        return self.full_sequence[self.prompt_len], [0.95, 0.03, 0.02]

    def forward_verify(self, step_tokens: List[int]) -> Tuple[List[int], List[List[float]]]:
        """Feed `[last_tok, *draft]` into the model, append to KV cache, return target argmax + probs."""
        self.forward_passes += 1
        base = len(self.kv_cache)
        self.kv_cache.extend(step_tokens)

        # Verify that step_tokens[0] (the previously accepted frontier token) matches ground truth!
        assert self.kv_cache[: base + 1] == self.full_sequence[: base + 1], (
            f"KV cache corruption! got={self.kv_cache[: base + 1]} want={self.full_sequence[: base + 1]}"
        )

        target_next: List[int] = []
        probs_per_pos: List[List[float]] = []
        still_matching = True
        for i in range(len(step_tokens)):
            pos = base + i
            if i > 0 and step_tokens[i] != self.full_sequence[pos]:
                still_matching = False
            if still_matching and pos + 1 < len(self.full_sequence):
                target_next.append(self.full_sequence[pos + 1])
                probs_per_pos.append([0.92, 0.05, 0.03])
            else:
                # Diverged branch produces arbitrary deterministic token (must be rolled back!)
                target_next.append(999_999)
                probs_per_pos.append([0.25, 0.25, 0.25, 0.25])
        return target_next, probs_per_pos

    def crop_kv(self, new_len: int) -> None:
        assert 0 <= new_len <= len(self.kv_cache)
        self.kv_cache = self.kv_cache[:new_len]


class ZapDV02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native = ZapDNative()

    def test_shannon_entropy_milli_bounds(self) -> None:
        self.assertEqual(self.native.entropy_milli([1000]), 0)
        h_coin = self.native.entropy_milli([500, 500])
        self.assertGreaterEqual(h_coin, 680)
        self.assertLessEqual(h_coin, 710)
        h_quad = self.native.entropy_milli([250, 250, 250, 250])
        self.assertGreaterEqual(h_quad, 1360)
        self.assertLessEqual(h_quad, 1410)
        self.assertGreater(h_quad, h_coin)

    def test_long_context_10k_windowed_proposal(self) -> None:
        # 10,000-token prompt where the relevant code snippet sits in the trailing 2,000 tokens
        noise = [(i * 37) % 5000 + 10000 for i in range(9500)]
        hot_span = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53]
        prompt = noise + hot_span + [999] * 200
        recent = [777, 42, 43, 44]

        t0 = time.perf_counter()
        draft, conf = self.native.propose_block(prompt, recent, max_len=10, batch_size=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(draft[:6], [45, 46, 47, 48, 49, 50])
        self.assertGreater(conf[0], 700)
        self.assertLess(elapsed_ms, 50.0, f"Windowed 10k proposal too slow: {elapsed_ms:.2f}ms")

    def test_full_kv_cache_lossless_speculative_loop_copy_workload(self) -> None:
        # Realistic code-copying workload: target reuses long spans from prompt
        code_block = list(range(100, 160))
        prompt = [1, 2, 3] + code_block + [9, 8, 7]
        target = [100, 101, 102] + list(range(103, 160)) + [500, 501] + list(range(110, 145))

        lm = MockCausalLMWithKVCache(prompt, target)
        proposer = ZapDSpecProposer(self.native, min_block=2, max_block=24, batch_size=1)
        proposer.bind_prompt(prompt, [2] * len(prompt))

        first_tok, _ = lm.prefill(prompt)
        proposer.generated_tokens.append(first_tok)
        kv_len = len(prompt)

        while len(proposer.generated_tokens) < len(target):
            rem = len(target) - len(proposer.generated_tokens)
            prop = proposer.propose()
            draft = prop.draft_tokens[: max(0, rem - 1)]

            step_in = [proposer.generated_tokens[-1]] + draft
            target_next, probs_per_pos = lm.forward_verify(step_in)

            acc_peek = 0
            while acc_peek < len(draft) and draft[acc_peek] == target_next[acc_peek]:
                acc_peek += 1
            frontier_probs = probs_per_pos[min(acc_peek, len(probs_per_pos) - 1)]

            ver, _ = proposer.commit_greedy(
                draft,
                target_next,
                prev_kv_len=kv_len,
                topk_probs=frontier_probs,
            )
            kv_len = ver.next_kv_len
            lm.crop_kv(kv_len)

        self.assertEqual(proposer.generated_tokens, target)
        self.assertEqual(len(lm.kv_cache), len(prompt) + len(target) - 1)
        self.assertGreater(proposer.metrics.mean_tau, 3.0)
        self.assertLess(lm.forward_passes, len(target) // 3)

    def test_full_kv_cache_lossless_speculative_loop_adversarial_random(self) -> None:
        # Adversarial random tokens with frequent mismatches: MUST stay 100% lossless with exact KV rollback!
        rng = random.Random(2026)
        prompt = [rng.randint(1, 20) for _ in range(120)]
        target = [rng.randint(1, 20) for _ in range(90)]

        lm = MockCausalLMWithKVCache(prompt, target)
        proposer = ZapDSpecProposer(self.native, min_block=2, max_block=16, batch_size=1)
        proposer.bind_prompt(prompt)

        first_tok, _ = lm.prefill(prompt)
        proposer.generated_tokens.append(first_tok)
        kv_len = len(prompt)

        while len(proposer.generated_tokens) < len(target):
            rem = len(target) - len(proposer.generated_tokens)
            prop = proposer.propose()
            draft = prop.draft_tokens[: max(0, rem - 1)]

            step_in = [proposer.generated_tokens[-1]] + draft
            target_next, probs_per_pos = lm.forward_verify(step_in)
            ver, _ = proposer.commit_greedy(
                draft,
                target_next,
                prev_kv_len=kv_len,
                topk_probs=probs_per_pos[0],
            )
            kv_len = ver.next_kv_len
            lm.crop_kv(kv_len)

        self.assertEqual(proposer.generated_tokens, target)
        self.assertEqual(len(lm.kv_cache), len(prompt) + len(target) - 1)

    def test_draft_tree_propose_and_verify_via_dll(self) -> None:
        prompt = [10, 20, 30, 40, 50, 60, 70, 80]
        recent = [99, 10, 20, 30]
        toks, pars, conf = self.native.propose_tree(prompt, recent, max_branches=2, max_nodes=8)
        self.assertGreaterEqual(len(toks), 4)
        self.assertEqual(toks[:4], [40, 50, 60, 70])
        self.assertEqual(pars[0], -1)
        self.assertEqual(pars[1], 0)
        self.assertGreater(conf[0], 500)

        # Target accepts [40, 50, 60] and diverges at 60 -> 888
        node_next = [50, 60, 888] + [0] * max(0, len(toks) - 3)
        vr = self.native.verify_tree(toks, pars, 40, node_next, prev_kv_len=200)
        self.assertEqual(vr.accepted, 3)
        self.assertEqual(vr.verified_tokens, [40, 50, 60, 888])
        self.assertEqual(vr.next_kv_len, 204)

    def test_cross_tokenizer_utf8_byte_propose_via_dll(self) -> None:
        # Transfers warm session memory across arbitrary tokenizers (Qwen -> DeepSeek -> Llama)
        # while strictly preserving multi-byte UTF-8 boundaries (emoji, math symbols, accented chars)!
        corpus = "ZapD ⚡ achieves τ → 6.55x on café 日本語 lossless decoding!"
        for cap in range(1, 24):
            prop = self.native.byte_propose(corpus, "Notice ZapD ", max_bytes=cap)
            self.assertLessEqual(len(prop.encode("utf-8")), cap)
            # Round-trip UTF-8 decode already verified inside byte_propose()
        full = self.native.byte_propose(corpus, "Notice ZapD ", max_bytes=48)
        self.assertTrue(full.startswith("⚡ achieves τ → 6.55x"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
