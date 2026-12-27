/*
 * Native C++17 End-to-End Lossless Speculative Decode & KV-Rollback Verification Test
 * for `zapd::LlamaSpeculativeEngine` (linked directly against Blood-compiled `libzapd`).
 */

#include "zapd_llama_spec_plugin.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    // 1. Verify exact ctxir:prefix:v1 BLAKE3 parity from C++17
    const std::string canon_block =
        "{\"id\":\"sys\",\"payload\":{\"kind\":\"text\",\"text\":\"You are a systems architect.\"},\"stratum\":\"pinned_prefix\"}";
    const std::string hash = zapd::LlamaSpeculativeEngine::prefix_hash({canon_block});
    assert(hash == "e61ff4f94cd9f8270f31c1c498137c63be56e344dc5c3af0bd34a038e14c8f1e");

    // 2. Full causal-LM KV-cache lossless decode simulation in C++17
    std::vector<uint32_t> prompt = {1, 2, 3};
    for (uint32_t t = 100; t < 150; ++t) prompt.push_back(t);
    prompt.push_back(9);
    prompt.push_back(8);

    std::vector<uint32_t> target_continuation;
    for (uint32_t t = 100; t < 150; ++t) target_continuation.push_back(t);
    target_continuation.push_back(501);
    target_continuation.push_back(502);
    for (uint32_t t = 110; t < 140; ++t) target_continuation.push_back(t);

    std::vector<uint32_t> full_seq = prompt;
    full_seq.insert(full_seq.end(), target_continuation.begin(), target_continuation.end());

    zapd::LlamaSpeculativeEngine engine(2, 24, 1);
    engine.bind_prompt(prompt);

    // Prefill produces first continuation token
    std::vector<uint32_t> kv_cache = prompt;
    engine.observe_prefill_token(target_continuation[0]);

    uint64_t forward_passes = 1; // prefill
    while (engine.generated_tokens().size() < target_continuation.size()) {
        const uint32_t frontier = engine.generated_tokens().back();
        const std::vector<uint32_t> draft = engine.propose();

        // Single parallel target forward pass on [frontier, draft...]
        const size_t base = kv_cache.size();
        kv_cache.push_back(frontier);
        for (uint32_t d : draft) kv_cache.push_back(d);
        forward_passes += 1;

        // Assert KV prefix invariant before verification
        for (size_t i = 0; i <= base; ++i) {
            assert(kv_cache[i] == full_seq[i]);
        }

        std::vector<uint32_t> target_next;
        target_next.reserve(draft.size() + 1);
        bool matching = true;
        for (size_t i = 0; i <= draft.size(); ++i) {
            const size_t pos = base + i;
            if (i > 0 && kv_cache[pos] != full_seq[pos]) {
                matching = false;
            }
            if (matching && pos + 1 < full_seq.size()) {
                target_next.push_back(full_seq[pos + 1]);
            } else {
                target_next.push_back(999999u);
            }
        }

        const auto step = engine.commit(draft, target_next, static_cast<uint64_t>(base), {920, 50, 30});
        // Exact KV rollback (mirrors llama_memory_seq_rm(mem, 0, step.next_kv_len, -1))
        assert(step.next_kv_len <= kv_cache.size());
        kv_cache.resize(static_cast<size_t>(step.next_kv_len));
    }

    // Assert 100% bit-for-bit lossless output!
    const auto& gen = engine.generated_tokens();
    assert(gen.size() >= target_continuation.size());
    for (size_t i = 0; i < target_continuation.size(); ++i) {
        assert(gen[i] == target_continuation[i]);
    }
    assert(engine.mean_tau() > 4.0);

    // 3. Verify Cross-Tokenizer UTF-8 Byte Spillover from C++17
    const std::string byte_draft = zapd::LlamaSpeculativeEngine::propose_bytes(
        "pub fn verify_greedy_lossless(draft: [u32]) -> VerificationOutcome",
        "update verify_greedy",
        24
    );
    assert(byte_draft.rfind("_lossless(draft:", 0) == 0);

    // 4. Verify Mode 2.5 Hybrid SAM + Neural DraftTree fusion from C++17
    const auto hybrid_tree = engine.propose_hybrid_tree({140, 141, 888, 889}, {850, 820, 800, 780}, 3, 16);
    assert(hybrid_tree.tokens.size() >= 4);

    std::printf(
        "[C++17 -> Blood] LlamaSpeculativeEngine OK: tokens=%zu | AR passes=%zu -> ZapD passes=%llu | mean_tau=%.2fx | LOSSLESS=TRUE\n",
        target_continuation.size(),
        target_continuation.size(),
        static_cast<unsigned long long>(forward_passes),
        engine.mean_tau()
    );
    return 0;
}
