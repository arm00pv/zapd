"""
ZapD Engine Adapter for vLLM V1 / SGLang Spec V2 / Custom Serving Loops.

Provides a clean, zero-dependency, per-request speculative proposer backed by the
native Blood `zapd.dll` / `libzapd.so` C-ABI library:
  - Stratum-aware prompt ingestion (compatible with ctxir 5 Cache Strata)
  - Dynamic DSpark + PARD-2 block sizing driven by real target Shannon entropy
  - Optional DFlash2 multi-branch DraftTree proposals at high-entropy forks
  - Exact lossless verification + KV-cache rollback length computation
  - Live EscalationHint signals compatible with ctxir's EscalationRouter
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

try:
    from .zapd_bridge import ControllerState, VerifyResult, ZapDNative
except ImportError:
    from zapd_bridge import ControllerState, VerifyResult, ZapDNative


@dataclass
class ProposerMetrics:
    steps: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    total_emitted: int = 0
    tree_proposals: int = 0
    escalation_events: int = 0

    @property
    def mean_tau(self) -> float:
        return self.total_emitted / max(1, self.steps)

    @property
    def accept_rate(self) -> float:
        return self.total_accepted / max(1, self.total_drafted)


@dataclass
class Proposal:
    draft_tokens: List[int]
    confidence_milli: List[int]
    scheduled_len: int
    tree_tokens: List[int] = field(default_factory=list)
    tree_parents: List[int] = field(default_factory=list)


class ZapDSpecProposer:
    """
    Drop-in universal speculative proposer for vLLM / SGLang / PyTorch serving loops.
    Zero draft weights required — operates purely in the target model's token ID space.
    """

    def __init__(
        self,
        native: Optional[ZapDNative] = None,
        *,
        min_block: int = 2,
        max_block: int = 32,
        batch_size: int = 1,
        enable_tree_on_fork: bool = True,
        tree_branches: int = 3,
    ) -> None:
        self.native = native if native is not None else ZapDNative()
        self.min_block = min_block
        self.max_block = max_block
        self.batch_size = batch_size
        self.enable_tree_on_fork = enable_tree_on_fork
        self.tree_branches = tree_branches

        self.prompt_tokens: List[int] = []
        self.prompt_strata: List[int] = []
        self.generated_tokens: List[int] = []
        self.controller = ControllerState(block_len=min(max(8, min_block), max_block))
        self.metrics = ProposerMetrics()

    def bind_prompt(
        self,
        prompt_tokens: Sequence[int],
        prompt_strata: Sequence[int] = (),
    ) -> None:
        """Bind a new request's tokenized prompt and optional ctxir stratum ranks (0..4)."""
        self.prompt_tokens = [int(t) for t in prompt_tokens]
        self.prompt_strata = [int(s) for s in prompt_strata] if prompt_strata else [3] * len(self.prompt_tokens)
        self.generated_tokens = []

    def propose(self, *, batch_size: Optional[int] = None) -> Proposal:
        """Propose the next dynamic draft block (and optional DraftTree on high-entropy forks)."""
        bs = batch_size if batch_size is not None else self.batch_size
        sched = self.controller.block_len
        draft, conf = self.native.propose_block(
            self.prompt_tokens,
            self.generated_tokens,
            prompt_strata=self.prompt_strata,
            max_len=sched,
            batch_size=bs,
        )

        tree_toks: List[int] = []
        tree_pars: List[int] = []
        if self.enable_tree_on_fork and (self.controller.escalation_code >= 1 or not draft):
            tree_toks, tree_pars, _ = self.native.propose_tree(
                self.prompt_tokens,
                self.generated_tokens,
                prompt_strata=self.prompt_strata,
                max_branches=self.tree_branches,
                max_nodes=max(sched, 12),
            )
            if tree_toks:
                self.metrics.tree_proposals += 1

        return Proposal(
            draft_tokens=draft,
            confidence_milli=conf,
            scheduled_len=sched,
            tree_tokens=tree_toks,
            tree_parents=tree_pars,
        )

    def commit_greedy(
        self,
        draft_tokens: Sequence[int],
        target_next: Sequence[int],
        *,
        prev_kv_len: int,
        topk_probs: Optional[Sequence[float]] = None,
        entropy_milli: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[VerifyResult, ControllerState]:
        """
        Verify a draft block losslessly against target argmax outputs, compute exact KV rollback,
        compute real Shannon entropy from top-k probabilities, and adapt the Zap Controller.
        """
        ver = self.native.verify_greedy(draft_tokens, target_next, prev_kv_len)

        if entropy_milli is None:
            if topk_probs is not None:
                scaled = [max(0, min(1000, int(round(p * 1000.0)))) for p in topk_probs]
                entropy_milli = self.native.entropy_milli(scaled)
            else:
                entropy_milli = 350 if ver.accepted > 0 else 1200

        bs = batch_size if batch_size is not None else self.batch_size
        self.controller = self.native.controller_step(
            self.controller,
            accepted=ver.accepted,
            draft_len=len(draft_tokens),
            entropy_milli=entropy_milli,
            batch_size=bs,
            min_block=self.min_block,
            max_block=self.max_block,
        )

        self.generated_tokens.extend(ver.verified_tokens)
        self.metrics.steps += 1
        self.metrics.total_drafted += len(draft_tokens)
        self.metrics.total_accepted += ver.accepted
        self.metrics.total_emitted += ver.emitted
        if self.controller.escalation_code == 2:
            self.metrics.escalation_events += 1

        return ver, self.controller
