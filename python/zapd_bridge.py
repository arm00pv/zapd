"""
ZapD Python Bridge — Zero-Dependency `ctypes` Wrapper for Native Blood `zapd.dll`.

Demonstrates:
1. Direct in-process calls into the Blood-compiled `zapd.dll` (zero `std.Unsafe`, native C-ABI).
2. Exact cross-language BLAKE3 prefix-hash parity verification against Rust `ctxir-core`.
3. A universal, drop-in `ZapDSpeculativeDecoder` helper for PyTorch / HuggingFace / local LLM loops.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Tuple


@dataclass
class VerifyResult:
    accepted: int
    rollback_len: int
    emitted: int
    next_kv_len: int
    verified_tokens: List[int]


@dataclass
class ControllerState:
    block_len: int = 8
    ema_alpha_milli: int = 650
    ema_tau_milli: int = 3000
    stall_streak: int = 0
    escalation_code: int = 0  # 0=StayFast, 1=ContractBlock, 2=EscalateModel


class ZapDNative:
    """In-process wrapper around Blood-compiled `zapd.dll` (Windows) or `libzapd.so` (Linux/macOS)."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        if lib_path is None:
            root = Path(__file__).resolve().parent.parent
            candidates = [
                root / "dist" / "zapd.dll",
                root / "zapd.dll",
                root / "dist" / "libzapd.so",
                root / "libzapd.so",
                root / "dist" / "libzapd.dylib",
                root / "libzapd.dylib",
            ]
            for c in candidates:
                if c.exists():
                    lib_path = c
                    break
        if lib_path is None or not Path(lib_path).exists():
            raise FileNotFoundError(
                "Could not locate zapd.dll. Build it with: "
                "blood build zapd --emit cdylib --emit-header dist/zapd.h -o dist/zapd.dll"
            )

        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_size = ctypes.c_size_t
        c_u64 = ctypes.c_uint64

        self._lib.zapd_propose_block.argtypes = [
            c_u32_p, c_size,  # prompt_tokens
            c_u8_p, c_size,   # prompt_strata
            c_u32_p, c_size,  # recent_tokens
            c_u64,            # max_len
            c_u64,            # batch_size
            c_u32_p, c_size,  # out_draft
            c_u32_p, c_size,  # out_conf_milli
        ]
        self._lib.zapd_propose_block.restype = c_u64

        self._lib.zapd_verify_greedy.argtypes = [
            c_u32_p, c_size,  # draft
            c_u32_p, c_size,  # target_next
            c_u64,            # prev_kv_len
            c_u32_p, c_size,  # out_verified
            c_u64_p, c_size,  # out_stats
        ]
        self._lib.zapd_verify_greedy.restype = c_u64

        self._lib.zapd_controller_step.argtypes = [
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
            c_u64, c_u64, c_u64, c_u64,
            c_u64_p, c_size,
        ]
        self._lib.zapd_controller_step.restype = c_u64

        self._lib.zapd_ctxir_prefix_hash.argtypes = [
            c_u8_p, c_size,   # concat_canonical_blocks
            c_u64_p, c_size,  # block_lens
            c_u8_p, c_size,   # out_hex
        ]
        self._lib.zapd_ctxir_prefix_hash.restype = c_u64

        self._lib.zapd_propose_tree.argtypes = [
            c_u32_p, c_size,  # prompt_tokens
            c_u8_p, c_size,   # prompt_strata
            c_u32_p, c_size,  # recent_tokens
            c_u64,            # max_branches
            c_u64,            # max_nodes
            c_u32_p, c_size,  # out_tokens
            c_u64_p, c_size,  # out_parents
            c_u32_p, c_size,  # out_conf_milli
        ]
        self._lib.zapd_propose_tree.restype = c_u64

        self._lib.zapd_verify_tree.argtypes = [
            c_u32_p, c_size,  # tree_tokens
            c_u64_p, c_size,  # tree_parents
            ctypes.c_uint32,  # root_target_tok
            c_u32_p, c_size,  # node_target_next
            c_u64,            # prev_kv_len
            c_u32_p, c_size,  # out_verified
            c_u64_p, c_size,  # out_stats
        ]
        self._lib.zapd_verify_tree.restype = c_u64

        self._lib.zapd_entropy_milli.argtypes = [c_u32_p, c_size]
        self._lib.zapd_entropy_milli.restype = c_u64

        self._lib.zapd_byte_propose.argtypes = [
            c_u8_p, c_size,   # corpus_utf8
            c_u8_p, c_size,   # recent_utf8
            c_u64,            # max_bytes
            c_u8_p, c_size,   # out_utf8
        ]
        self._lib.zapd_byte_propose.restype = c_u64

        self._lib.zapd_fuse_neural_tree.argtypes = [
            c_u32_p, c_size,  # prompt_tokens
            c_u8_p, c_size,   # prompt_strata
            c_u32_p, c_size,  # recent_tokens
            c_u32_p, c_size,  # neural_tokens
            c_u32_p, c_size,  # neural_conf_milli
            c_u64,            # max_branches
            c_u64,            # max_nodes
            c_u32_p, c_size,  # out_tokens
            c_u64_p, c_size,  # out_parents
            c_u32_p, c_size,  # out_conf_milli
        ]
        self._lib.zapd_fuse_neural_tree.restype = c_u64

        self._lib.blood_last_trap_code.argtypes = []
        self._lib.blood_last_trap_code.restype = ctypes.c_int32

    def _check_trap(self) -> None:
        code = int(self._lib.blood_last_trap_code())
        if code != 0:
            raise RuntimeError(f"Blood cdylib trap code {code}")

    def propose_block(
        self,
        prompt_tokens: Sequence[int],
        recent_tokens: Sequence[int],
        *,
        prompt_strata: Sequence[int] = (),
        max_len: int = 16,
        batch_size: int = 1,
    ) -> Tuple[List[int], List[int]]:
        p_arr = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens) if prompt_tokens else None
        s_arr = (ctypes.c_uint8 * len(prompt_strata))(*prompt_strata) if prompt_strata else None
        r_arr = (ctypes.c_uint32 * len(recent_tokens))(*recent_tokens) if recent_tokens else None

        out_draft = (ctypes.c_uint32 * max_len)()
        out_conf = (ctypes.c_uint32 * max_len)()

        n = int(
            self._lib.zapd_propose_block(
                p_arr, len(prompt_tokens),
                s_arr, len(prompt_strata),
                r_arr, len(recent_tokens),
                max_len, batch_size,
                out_draft, max_len,
                out_conf, max_len,
            )
        )
        self._check_trap()
        return [int(out_draft[i]) for i in range(n)], [int(out_conf[i]) for i in range(n)]

    def verify_greedy(
        self,
        draft: Sequence[int],
        target_next: Sequence[int],
        prev_kv_len: int,
    ) -> VerifyResult:
        d_arr = (ctypes.c_uint32 * len(draft))(*draft) if draft else None
        t_arr = (ctypes.c_uint32 * len(target_next))(*target_next) if target_next else None
        out_cap = max(1, len(target_next))
        out_ver = (ctypes.c_uint32 * out_cap)()
        out_stats = (ctypes.c_uint64 * 4)()

        emitted = int(
            self._lib.zapd_verify_greedy(
                d_arr, len(draft),
                t_arr, len(target_next),
                prev_kv_len,
                out_ver, out_cap,
                out_stats, 4,
            )
        )
        self._check_trap()
        return VerifyResult(
            accepted=int(out_stats[0]),
            rollback_len=int(out_stats[1]),
            emitted=emitted,
            next_kv_len=int(out_stats[3]),
            verified_tokens=[int(out_ver[i]) for i in range(emitted)],
        )

    def entropy_milli(self, probs_milli: Sequence[int]) -> int:
        if not probs_milli:
            return 0
        arr = (ctypes.c_uint32 * len(probs_milli))(*probs_milli)
        val = int(self._lib.zapd_entropy_milli(arr, len(probs_milli)))
        self._check_trap()
        return val

    def byte_propose(self, corpus: str, recent: str, *, max_bytes: int = 64) -> str:
        cb = corpus.encode("utf-8")
        rb = recent.encode("utf-8")
        c_arr = (ctypes.c_uint8 * len(cb)).from_buffer_copy(cb) if cb else None
        r_arr = (ctypes.c_uint8 * len(rb)).from_buffer_copy(rb) if rb else None
        out = (ctypes.c_uint8 * max_bytes)()
        n = int(self._lib.zapd_byte_propose(c_arr, len(cb), r_arr, len(rb), max_bytes, out, max_bytes))
        self._check_trap()
        return bytes(out[:n]).decode("utf-8")

    def fuse_neural_tree(
        self,
        prompt_tokens: Sequence[int],
        recent_tokens: Sequence[int],
        neural_tokens: Sequence[int],
        *,
        neural_conf_milli: Sequence[int] = (),
        prompt_strata: Sequence[int] = (),
        max_branches: int = 3,
        max_nodes: int = 24,
    ) -> Tuple[List[int], List[int], List[int]]:
        p_arr = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens) if prompt_tokens else None
        s_arr = (ctypes.c_uint8 * len(prompt_strata))(*prompt_strata) if prompt_strata else None
        r_arr = (ctypes.c_uint32 * len(recent_tokens))(*recent_tokens) if recent_tokens else None
        n_arr = (ctypes.c_uint32 * len(neural_tokens))(*neural_tokens) if neural_tokens else None
        c_arr = (ctypes.c_uint32 * len(neural_conf_milli))(*neural_conf_milli) if neural_conf_milli else None
        out_toks = (ctypes.c_uint32 * max_nodes)()
        out_pars = (ctypes.c_uint64 * max_nodes)()
        out_conf = (ctypes.c_uint32 * max_nodes)()

        n = int(
            self._lib.zapd_fuse_neural_tree(
                p_arr, len(prompt_tokens),
                s_arr, len(prompt_strata),
                r_arr, len(recent_tokens),
                n_arr, len(neural_tokens),
                c_arr, len(neural_conf_milli),
                max_branches, max_nodes,
                out_toks, max_nodes,
                out_pars, max_nodes,
                out_conf, max_nodes,
            )
        )
        self._check_trap()
        u64_max = (1 << 64) - 1
        return (
            [int(out_toks[i]) for i in range(n)],
            [-1 if int(out_pars[i]) == u64_max else int(out_pars[i]) for i in range(n)],
            [int(out_conf[i]) for i in range(n)],
        )

    def controller_step(
        self,
        state: ControllerState,
        *,
        accepted: int,
        draft_len: int,
        entropy_milli: int,
        batch_size: int = 1,
        min_block: int = 2,
        max_block: int = 32,
    ) -> ControllerState:
        out_state = (ctypes.c_uint64 * 5)()
        self._lib.zapd_controller_step(
            accepted, draft_len, entropy_milli, batch_size,
            min_block, max_block,
            state.ema_alpha_milli, state.ema_tau_milli,
            state.block_len, state.stall_streak,
            out_state, 5,
        )
        self._check_trap()
        return ControllerState(
            block_len=int(out_state[0]),
            ema_alpha_milli=int(out_state[1]),
            ema_tau_milli=int(out_state[2]),
            stall_streak=int(out_state[3]),
            escalation_code=int(out_state[4]),
        )

    def ctxir_prefix_hash(self, canonical_blocks: Sequence[bytes]) -> str:
        concat = b"".join(canonical_blocks)
        c_arr = (ctypes.c_uint8 * len(concat)).from_buffer_copy(concat) if concat else None
        l_arr = (ctypes.c_uint64 * len(canonical_blocks))(*(len(b) for b in canonical_blocks)) if canonical_blocks else None
        out_hex = (ctypes.c_uint8 * 64)()

        written = int(
            self._lib.zapd_ctxir_prefix_hash(
                c_arr, len(concat),
                l_arr, len(canonical_blocks),
                out_hex, 64,
            )
        )
        self._check_trap()
        if written != 64:
            raise RuntimeError("zapd_ctxir_prefix_hash failed")
        return bytes(out_hex).decode("ascii")

    def propose_tree(
        self,
        prompt_tokens: Sequence[int],
        recent_tokens: Sequence[int],
        *,
        prompt_strata: Sequence[int] = (),
        max_branches: int = 3,
        max_nodes: int = 24,
    ) -> Tuple[List[int], List[int], List[int]]:
        p_arr = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens) if prompt_tokens else None
        s_arr = (ctypes.c_uint8 * len(prompt_strata))(*prompt_strata) if prompt_strata else None
        r_arr = (ctypes.c_uint32 * len(recent_tokens))(*recent_tokens) if recent_tokens else None
        out_toks = (ctypes.c_uint32 * max_nodes)()
        out_pars = (ctypes.c_uint64 * max_nodes)()
        out_conf = (ctypes.c_uint32 * max_nodes)()

        n = int(
            self._lib.zapd_propose_tree(
                p_arr, len(prompt_tokens),
                s_arr, len(prompt_strata),
                r_arr, len(recent_tokens),
                max_branches, max_nodes,
                out_toks, max_nodes,
                out_pars, max_nodes,
                out_conf, max_nodes,
            )
        )
        self._check_trap()
        u64_max = (1 << 64) - 1
        return (
            [int(out_toks[i]) for i in range(n)],
            [-1 if int(out_pars[i]) == u64_max else int(out_pars[i]) for i in range(n)],
            [int(out_conf[i]) for i in range(n)],
        )

    def verify_tree(
        self,
        tree_tokens: Sequence[int],
        tree_parents: Sequence[int],
        root_target_tok: int,
        node_target_next: Sequence[int],
        prev_kv_len: int,
    ) -> VerifyResult:
        u64_max = (1 << 64) - 1
        t_arr = (ctypes.c_uint32 * len(tree_tokens))(*tree_tokens) if tree_tokens else None
        p_arr = (ctypes.c_uint64 * len(tree_parents))(*(u64_max if p < 0 else p for p in tree_parents)) if tree_parents else None
        n_arr = (ctypes.c_uint32 * len(node_target_next))(*node_target_next) if node_target_next else None
        out_cap = max(1, len(tree_tokens) + 1)
        out_ver = (ctypes.c_uint32 * out_cap)()
        out_stats = (ctypes.c_uint64 * 4)()

        emitted = int(
            self._lib.zapd_verify_tree(
                t_arr, len(tree_tokens),
                p_arr, len(tree_parents),
                root_target_tok,
                n_arr, len(node_target_next),
                prev_kv_len,
                out_ver, out_cap,
                out_stats, 4,
            )
        )
        self._check_trap()
        return VerifyResult(
            accepted=int(out_stats[0]),
            rollback_len=int(out_stats[1]),
            emitted=emitted,
            next_kv_len=int(out_stats[3]),
            verified_tokens=[int(out_ver[i]) for i in range(emitted)],
        )

    def entropy_milli(self, probs_milli: Sequence[int]) -> int:
        if not probs_milli:
            return 0
        arr = (ctypes.c_uint32 * len(probs_milli))(*probs_milli)
        val = int(self._lib.zapd_entropy_milli(arr, len(probs_milli)))
        self._check_trap()
        return val

    def byte_propose(self, corpus: str, recent: str, *, max_bytes: int = 64) -> str:
        cb = corpus.encode("utf-8")
        rb = recent.encode("utf-8")
        c_arr = (ctypes.c_uint8 * len(cb)).from_buffer_copy(cb) if cb else None
        r_arr = (ctypes.c_uint8 * len(rb)).from_buffer_copy(rb) if rb else None
        out = (ctypes.c_uint8 * max_bytes)()
        n = int(self._lib.zapd_byte_propose(c_arr, len(cb), r_arr, len(rb), max_bytes, out, max_bytes))
        self._check_trap()
        return bytes(out[:n]).decode("utf-8")

    def fuse_neural_tree(
        self,
        prompt_tokens: Sequence[int],
        recent_tokens: Sequence[int],
        neural_tokens: Sequence[int],
        *,
        neural_conf_milli: Sequence[int] = (),
        prompt_strata: Sequence[int] = (),
        max_branches: int = 3,
        max_nodes: int = 24,
    ) -> Tuple[List[int], List[int], List[int]]:
        p_arr = (ctypes.c_uint32 * len(prompt_tokens))(*prompt_tokens) if prompt_tokens else None
        s_arr = (ctypes.c_uint8 * len(prompt_strata))(*prompt_strata) if prompt_strata else None
        r_arr = (ctypes.c_uint32 * len(recent_tokens))(*recent_tokens) if recent_tokens else None
        n_arr = (ctypes.c_uint32 * len(neural_tokens))(*neural_tokens) if neural_tokens else None
        c_arr = (ctypes.c_uint32 * len(neural_conf_milli))(*neural_conf_milli) if neural_conf_milli else None
        out_toks = (ctypes.c_uint32 * max_nodes)()
        out_pars = (ctypes.c_uint64 * max_nodes)()
        out_conf = (ctypes.c_uint32 * max_nodes)()

        n = int(
            self._lib.zapd_fuse_neural_tree(
                p_arr, len(prompt_tokens),
                s_arr, len(prompt_strata),
                r_arr, len(recent_tokens),
                n_arr, len(neural_tokens),
                c_arr, len(neural_conf_milli),
                max_branches, max_nodes,
                out_toks, max_nodes,
                out_pars, max_nodes,
                out_conf, max_nodes,
            )
        )
        self._check_trap()
        u64_max = (1 << 64) - 1
        return (
            [int(out_toks[i]) for i in range(n)],
            [-1 if int(out_pars[i]) == u64_max else int(out_pars[i]) for i in range(n)],
            [int(out_conf[i]) for i in range(n)],
        )


def run_demo_and_cross_check() -> None:
    zapd = ZapDNative()

    # 1. Exact BLAKE3 prefix-hash parity check against ctxir-core's canonical envelope format
    block0 = json.dumps(
        {"id": "sys", "payload": {"kind": "text", "text": "You are a systems architect."}, "stratum": "pinned_prefix"},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    blood_hash = zapd.ctxir_prefix_hash([block0])
    print(f"[Blood DLL] ctxir:prefix:v1 BLAKE3 hash : {blood_hash}")

    # Cross-check against installed ctxir Python wheel (if available in ctxir/.venv)
    ctxir_venv_py = Path(r"C:\Users\andre\OneDrive\Documents\AI\ctxir\.venv\Scripts\python.exe")
    if ctxir_venv_py.exists():
        check_code = (
            "import ctxir; "
            "f = ctxir.ContextFrame().with_pinned_prefix('sys', 'You are a systems architect.'); "
            "print(f.root_prefix_hash())"
        )
        proc = subprocess.run([str(ctxir_venv_py), "-c", check_code], capture_output=True, text=True)
        if proc.returncode == 0:
            rust_hash = proc.stdout.strip()
            print(f"[Rust ctxir] ctxir:prefix:v1 BLAKE3 hash: {rust_hash}")
            assert blood_hash == rust_hash, f"Hash mismatch! Blood={blood_hash} != Rust={rust_hash}"
            print("[OK] BYTE-FOR-BYTE BLAKE3 PREFIX HASH PARITY VERIFIED (Blood ZapD == Rust ctxir-core)!")

    # 2. Micro-benchmark calling Blood DLL directly from Python for block-parallel drafting + verification
    prompt = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212] * 4
    strata = [2] * len(prompt)
    recent = [9999, 202, 303, 404]

    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        draft, conf = zapd.propose_block(prompt, recent, prompt_strata=strata, max_len=16, batch_size=1)
    elapsed_us = ((time.perf_counter() - t0) * 1e6) / iters
    print(f"[Blood DLL] propose_block draft={draft[:8]} (len={len(draft)}) conf={conf[:8]} | avg={elapsed_us:.1f} us/call")

    # 3. Verify lossless rollback math + Zap Controller adaptation
    target_next = draft[:5] + [4242]
    ver = zapd.verify_greedy(draft, target_next, prev_kv_len=128)
    print(f"[Blood DLL] verify_greedy -> accepted={ver.accepted}, rollback={ver.rollback_len}, next_kv_len={ver.next_kv_len}")
    assert ver.accepted == 5
    assert ver.accepted + ver.rollback_len == len(draft)
    assert ver.verified_tokens == target_next

    st = ControllerState()
    st = zapd.controller_step(st, accepted=8, draft_len=8, entropy_milli=250)
    print(f"[Blood DLL] Zap Controller after 8/8 low-entropy zap -> next L={st.block_len}, ema_alpha={st.ema_alpha_milli/10:.1f}%")
    assert st.block_len == 16


if __name__ == "__main__":
    run_demo_and_cross_check()
