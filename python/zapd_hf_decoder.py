"""
Universal PyTorch / HuggingFace Lossless Speculative Decoder Powered by Native Blood `ZapD`.

Drop-in, zero-training block-parallel speculative decoding for ANY HuggingFace `AutoModelForCausalLM`
(Qwen, Llama, Gemma, DeepSeek, Phi, GPT-2, etc.) with exact KV-cache rollback:
  - Runs 1 parallel target forward pass per speculative block `[last_token, *draft_tokens]`
  - Extracts real top-k target softmax probabilities -> Blood `zapd_entropy_milli()`
  - Verifies losslessly via Blood `zapd_verify_greedy()` -> crops KV cache to `next_kv_len`
  - Adapts dynamic block length L via Blood `zapd_controller_step()` (DSpark + PARD-2)
  - Guarantees bit-for-bit identical greedy token outputs to standard autoregressive decoding!

Usage (requires `torch` and `transformers`):
    python python/zapd_hf_decoder.py --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 128
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

try:
    from .zapd_bridge import ZapDNative  # noqa: E402
    from .zapd_engine_adapter import ProposerMetrics, ZapDSpecProposer  # noqa: E402
except ImportError:
    from zapd_bridge import ZapDNative  # noqa: E402
    from zapd_engine_adapter import ProposerMetrics, ZapDSpecProposer  # noqa: E402


@dataclass
class GenerationResult:
    token_ids: List[int]
    text: str
    wall_time_s: float
    tokens_per_sec: float
    target_passes: int
    metrics: ProposerMetrics


def crop_kv_cache(past_key_values: Any, target_len: int) -> Any:
    """
    Exact KV-cache rollback supporting both modern HuggingFace `Cache` / `DynamicCache`
    (`.crop(target_len)`) and legacy tuple-of-tensors `(k, v)` caches.
    """
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(target_len)
        return past_key_values
    # Legacy tuple[(key, value), ...] with shape [batch, heads, seq_len, head_dim]
    cropped = []
    for layer_kv in past_key_values:
        k, v = layer_kv[0], layer_kv[1]
        cropped.append((k[:, :, :target_len, :], v[:, :, :target_len, :]))
    return tuple(cropped)


def generate_lossless_hf(
    model: Any,
    input_ids: Any,
    *,
    max_new_tokens: int = 128,
    eos_token_id: Optional[int] = None,
    prompt_strata: Sequence[int] = (),
    min_block: int = 2,
    max_block: int = 24,
    native: Optional[ZapDNative] = None,
) -> GenerationResult:
    """
    Run 100% lossless greedy block-parallel speculative decoding on any HuggingFace causal LM
    using Blood `zapd.dll` / `libzapd.so` for drafting, entropy estimation, verification, and rollback.
    """
    import torch

    device = input_ids.device
    prompt_list = [int(t) for t in input_ids[0].tolist()]
    proposer = ZapDSpecProposer(
        native=native,
        min_block=min_block,
        max_block=max_block,
        batch_size=1,
        enable_tree_on_fork=False,
    )
    proposer.bind_prompt(prompt_list, prompt_strata)

    t0 = time.perf_counter()
    passes = 0

    with torch.no_grad():
        # Prefill pass over the full prompt -> yields first generated token + initial KV cache.
        passes += 1
        out = model(input_ids=input_ids, use_cache=True)
        past_kv = out.past_key_values
        first_logits = out.logits[:, -1, :]
        first_probs = torch.softmax(first_logits, dim=-1)
        first_tok = int(torch.argmax(first_logits, dim=-1).item())
        kv_len = len(prompt_list)

        proposer.generated_tokens.append(first_tok)
        if eos_token_id is not None and first_tok == eos_token_id:
            elapsed = max(1e-6, time.perf_counter() - t0)
            return GenerationResult([first_tok], "", elapsed, 1.0 / elapsed, passes, proposer.metrics)

        # Iterative lossless speculative verify-and-zap loop:
        # Invariant at loop entry:
        #   - `past_kv` covers `prompt + generated[:-1]` (length == `kv_len`)
        #   - `last_tok = generated[-1]` has NOT yet been fed into `past_kv`.
        while len(proposer.generated_tokens) < max_new_tokens:
            remaining = max_new_tokens - len(proposer.generated_tokens)
            proposal = proposer.propose(batch_size=1)
            draft = proposal.draft_tokens[: max(0, remaining - 1)]

            last_tok = proposer.generated_tokens[-1]
            verify_inputs = [last_tok] + draft
            step_tensor = torch.tensor([verify_inputs], dtype=torch.long, device=device)

            passes += 1
            step_out = model(input_ids=step_tensor, past_key_values=past_kv, use_cache=True)
            past_kv = step_out.past_key_values

            # Logits shape: [1, 1 + len(draft), vocab]
            # position i predicts the token following verify_inputs[i].
            step_logits = step_out.logits[0]
            target_next = [int(x) for x in torch.argmax(step_logits, dim=-1).tolist()]

            # Compute top-8 probabilities at the bonus/correction position for real Shannon entropy.
            # First peek accepted count quickly to pick the exact frontier logit row.
            acc_peek = 0
            while acc_peek < len(draft) and draft[acc_peek] == target_next[acc_peek]:
                acc_peek += 1
            frontier_probs = torch.softmax(step_logits[min(acc_peek, step_logits.shape[0] - 1)], dim=-1)
            topk_vals = torch.topk(frontier_probs, k=min(8, frontier_probs.shape[-1])).values.tolist()

            # Blood DLL verifies losslessly and calculates exact KV rollback!
            # Note: `verify_inputs` inserted `1 + len(draft)` entries into `past_kv` (total `kv_len + 1 + len(draft)`).
            # We keep `kv_len + 1 + accepted` entries (corresponding to `last_tok` + `accepted` draft tokens),
            # leaving the newly emitted final token ready as `last_tok` for the next round!
            ver, _ = proposer.commit_greedy(
                draft,
                target_next,
                prev_kv_len=kv_len,
                topk_probs=topk_vals,
                batch_size=1,
            )
            kv_len = ver.next_kv_len
            past_kv = crop_kv_cache(past_kv, kv_len)

            if eos_token_id is not None and eos_token_id in ver.verified_tokens:
                eos_idx = proposer.generated_tokens.index(eos_token_id)
                proposer.generated_tokens = proposer.generated_tokens[: eos_idx + 1]
                break

    gen = proposer.generated_tokens[:max_new_tokens]
    elapsed = max(1e-6, time.perf_counter() - t0)
    return GenerationResult(
        token_ids=gen,
        text="",
        wall_time_s=elapsed,
        tokens_per_sec=len(gen) / elapsed,
        target_passes=passes,
        metrics=proposer.metrics,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ZapD Lossless Speculative Decoding on any HuggingFace Causal LM")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="auto", help="auto | cuda (NVIDIA/AMD ROCm) | xpu (Intel) | mps (Apple ARM) | cpu")
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "PyTorch and HuggingFace Transformers are required for zapd_hf_decoder.py.\n"
            "Install with: pip install torch transformers"
        ) from exc

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"  # Supports both NVIDIA CUDA and AMD ROCm (HIP)
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"   # Intel Arc / Data Center GPU Max
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"   # Apple Silicon ARM GPU (Metal)
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"Loading {args.model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()

    prompt = (
        "Refactor the following function to return rollback_len and next_kv_len:\n"
        "pub fn verify_greedy_lossless(draft: [u32], target_next: [u32], prev_kv_len: u64) {\n"
        "    let rollback_len = draft_len - accepted\n"
        "    let next_kv_len = prev_kv_len + accepted + 1\n"
        "}\n"
        "Rewritten function:\n"
    )
    input_ids = tok(prompt, return_tensors="pt").input_ids.to(device)

    # 1. Standard Autoregressive baseline
    t0 = time.perf_counter()
    with torch.no_grad():
        ar_out = model.generate(input_ids, max_new_tokens=args.max_new_tokens, do_sample=False)
    ar_time = time.perf_counter() - t0
    ar_tokens = [int(t) for t in ar_out[0, input_ids.shape[1] :].tolist()]

    # 2. ZapD Native Blood Lossless Speculative Decoding
    zap_res = generate_lossless_hf(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tok.eos_token_id,
    )

    assert zap_res.token_ids == ar_tokens, "Lossless parity check failed!"
    ar_tps = len(ar_tokens) / max(1e-6, ar_time)
    print(f"[AR Baseline] {len(ar_tokens)} tok in {ar_time:.3f}s ({ar_tps:.1f} tok/s)")
    print(
        f"[ZapD Blood ] {len(zap_res.token_ids)} tok in {zap_res.wall_time_s:.3f}s "
        f"({zap_res.tokens_per_sec:.1f} tok/s | {zap_res.target_passes} passes | "
        f"tau={zap_res.metrics.mean_tau:.2f}x | wall speedup={zap_res.tokens_per_sec / ar_tps:.2f}x | LOSSLESS=TRUE)"
    )


if __name__ == "__main__":
    main()
