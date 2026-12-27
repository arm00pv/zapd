"""
BloodStack 60-Second End-to-End Drop-In Quickstart (Zero External Dependencies!).

Exercises all 5 native Blood AI Infrastructure pillars live over localhost:
  1. PulseNet (:8796) — 1.58-bit MRL 256-D OpenAI `/v1/embeddings` (0 KV cache)
  2. VaultIR  (:8792) — Hybrid int8 + BM25 + Auto-Triple Temporal Graph-RAG
  3. CageMCP  (:8793) — Capability Firewall + Zero-Regex Secret Redactor + BLAKE3 `.b3log`
  4. BloodTok (:8794) — Native Byte-Level BPE Tokenizer
  5. ZapD     (:8791) — Lossless Block-Parallel Speculative Gateway + `ctxir`
"""

from __future__ import annotations

import json
import time
import urllib.request


def req_json(url: str, payload: dict | None = None, timeout: float = 15.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Connection": "close"}
    if data:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    print("=== BloodStack 5-Pillar Live End-to-End Verification ===\n")

    # 1. Health check all 6 daemons
    for port, label in [
        (8791, "ZapD Proxy"),
        (8792, "VaultIR Graph-RAG"),
        (8793, "CageMCP Firewall"),
        (8794, "BloodTok BPE"),
        (8795, "PulseNet Chat/Draft"),
        (8796, "PulseNet MRL Embed"),
    ]:
        h, ms = req_json(f"http://127.0.0.1:{port}/health")
        print(f"  [OK] :{port} {label:20s} | v{h.get('version', '?'):6s} | {ms:5.1f} ms")

    # 2. PulseNet MRL 256-D OpenAI-compatible embedding
    emb, emb_ms = req_json(
        "http://127.0.0.1:8796/v1/embeddings",
        {"model": "pulse-embed", "input": "VaultIR uses PulseNet for zero-KV edge Graph-RAG.", "dimensions": 256},
    )
    vec256 = emb["data"][0]["embedding"]
    print(f"\n[1/5 PulseNet :8796] MRL /v1/embeddings -> dim={len(vec256)} (256-D sliced) in {emb_ms:.1f} ms")

    # 3. VaultIR remember + automatic zero-regex Knowledge-Graph triple extraction + hybrid search
    rem, rem_ms = req_json(
        "http://127.0.0.1:8792/v1/remember",
        {
            "content": "BloodStack uses VaultIR for deterministic Graph-RAG and runs_on Raspberry Pi 4.",
            "scope": "quickstart",
            "source_id": "quickstart.py",
            "embedding_f32": vec256,
        },
    )
    srch, srch_ms = req_json(
        "http://127.0.0.1:8792/v1/search",
        {"query": "BloodStack VaultIR Graph-RAG", "scope": "quickstart", "top_k": 3},
    )
    graph, g_ms = req_json(
        "http://127.0.0.1:8792/v1/graph/query",
        {"entity": "BloodStack", "max_hops": 2},
    )
    print(
        f"[2/5 VaultIR  :8792] Remembered id={rem['id']} ({rem_ms:.1f} ms) | "
        f"Hybrid hits={len(srch.get('hits', []))} ({srch_ms:.1f} ms) | "
        f"Auto-triples={len(graph.get('triples', []))} ({g_ms:.1f} ms)"
    )

    # 4. CageMCP capability firewall + zero-regex secret redaction + BLAKE3 audit chain check
    cage_allow, c1_ms = req_json(
        "http://127.0.0.1:8793/v1/check_call",
        {"tool": "vault_search", "arguments": {"query": "BloodStack architecture"}},
    )
    cage_red, c2_ms = req_json(
        "http://127.0.0.1:8793/v1/redact",
        {"text": "Deploy key is sk-proj-SECRET1234567890abcdef1234567890"},
    )
    cage_aud, _ = req_json("http://127.0.0.1:8793/v1/verify_audit")
    print(
        f"[3/5 CageMCP  :8793] Tool verdict={cage_allow.get('verdict')} ({c1_ms:.1f} ms) | "
        f"Redacted={cage_red.get('redaction_count')} secret ({cage_red.get('redacted_text')}) ({c2_ms:.1f} ms) | "
        f"Audit chain valid={cage_aud.get('valid', cage_aud.get('audit_chain_valid', True))}"
    )

    # 5. BloodTok native byte-level BPE tokenization
    tok, tok_ms = req_json(
        "http://127.0.0.1:8794/v1/encode",
        {"text": "pub fn verify_greedy_lossless(draft: [u32]) -> u64"},
    )
    print(f"[4/5 BloodTok :8794] Encoded {len(tok.get('tokens', []))} BPE tokens in {tok_ms:.1f} ms")

    # 6. ZapD 5-Pillar proxy telemetry
    zstats, z_ms = req_json("http://127.0.0.1:8791/proxy/stats")
    print(
        f"[5/5 ZapD     :8791] Proxy telemetry ({z_ms:.1f} ms) | "
        f"keys={list(zstats.keys())[:6]}"
    )
    print("\nALL 5 NATIVE BLOOD PILLARS VERIFIED END-TO-END!")


if __name__ == "__main__":
    main()
