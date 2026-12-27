/*
 * ZapD C++17 Drop-In Speculative Plugin for llama.cpp (`common/speculative.cpp` / `llama-server`).
 *
 * Wraps the Blood-compiled `libzapd` C-ABI (`zapd.h` + `zapd_llama_adapter.h`) in an ergonomic,
 * zero-allocation-friendly RAII C++17 class matching llama.cpp's decode & KV-cache rollback lifecycle.
 *
 * Drop-in usage inside llama.cpp:
 *   zapd::LlamaSpeculativeEngine spec(2, 24, 1);
 *   spec.bind_prompt(prompt_tokens, prompt_strata);
 *   while (!done) {
 *       auto draft = spec.propose();
 *       // Evaluate [last_tok, draft...] in ONE llama_decode(ctx, batch) call!
 *       auto step = spec.commit(draft, target_next, kv_len, topk_probs_milli);
 *       llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos)step.next_kv_len, -1);
 *       kv_len = step.next_kv_len;
 *   }
 */

#ifndef ZAPD_LLAMA_SPEC_PLUGIN_HPP
#define ZAPD_LLAMA_SPEC_PLUGIN_HPP

#include "zapd_llama_adapter.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace zapd {

enum class EscalationHint : uint64_t {
    StayFast = 0,
    ContractBlock = 1,
    EscalateModel = 2,
};

struct DraftTreeResult {
    std::vector<uint32_t> tokens;
    std::vector<uint64_t> parents;
};

struct StepResult {
    std::vector<uint32_t> verified_tokens;
    uint64_t accepted = 0;
    uint64_t rollback_len = 0;
    uint64_t emitted = 0;
    uint64_t next_kv_len = 0;
    uint64_t next_block_len = 0;
    uint64_t entropy_milli = 0;
    EscalationHint escalation_hint = EscalationHint::StayFast;
};

class LlamaSpeculativeEngine {
public:
    explicit LlamaSpeculativeEngine(uint64_t min_block = 2, uint64_t max_block = 24, uint64_t batch_size = 1)
        : state_(zapd_llama_init(min_block, max_block, batch_size)) {}

    /// Bind a prompt token stream and optional ctxir stratum ranks (0=PinnedPrefix..4=Ephemeral).
    void bind_prompt(const std::vector<uint32_t>& prompt_tokens, const std::vector<uint8_t>& prompt_strata = {}) {
        prompt_tokens_ = prompt_tokens;
        if (prompt_strata.size() == prompt_tokens.size()) {
            prompt_strata_ = prompt_strata;
        } else {
            prompt_strata_.assign(prompt_tokens.size(), 2); // Default MemorySlice weight
        }
        generated_tokens_.clear();
        steps_ = 0;
        total_drafted_ = 0;
        total_accepted_ = 0;
        total_emitted_ = 0;
    }

    /// Seed the frontier token returned right after prompt prefill.
    void observe_prefill_token(uint32_t first_token) {
        generated_tokens_.push_back(first_token);
    }

    /// Propose a dynamically sized flat draft block via Blood's zero-Unsafe `zapd_propose_block`.
    std::vector<uint32_t> propose(size_t recent_window = 256) const {
        const size_t cap = static_cast<size_t>(state_.block_len);
        if (cap == 0 || generated_tokens_.empty()) {
            return {};
        }
        std::vector<uint32_t> draft(cap);
        const size_t recent_len = std::min(recent_window, generated_tokens_.size());
        const uint32_t* recent_ptr = generated_tokens_.data() + (generated_tokens_.size() - recent_len);

        const size_t n = zapd_llama_propose(
            &state_,
            prompt_tokens_.data(), prompt_tokens_.size(),
            prompt_strata_.data(), prompt_strata_.size(),
            recent_ptr, recent_len,
            draft.data(), draft.size()
        );
        draft.resize(n);
        return draft;
    }

    /// Propose a deduplicated multi-branch DraftTree for tree-attention verification.
    DraftTreeResult propose_tree(uint64_t max_branches = 3, size_t max_nodes = 24, size_t recent_window = 64) const {
        DraftTreeResult out;
        if (generated_tokens_.empty() || max_nodes == 0) {
            return out;
        }
        out.tokens.resize(max_nodes);
        out.parents.resize(max_nodes);
        const size_t recent_len = std::min(recent_window, generated_tokens_.size());
        const uint32_t* recent_ptr = generated_tokens_.data() + (generated_tokens_.size() - recent_len);

        const size_t n = zapd_llama_propose_tree(
            &state_,
            prompt_tokens_.data(), prompt_tokens_.size(),
            prompt_strata_.data(), prompt_strata_.size(),
            recent_ptr, recent_len,
            max_branches,
            out.tokens.data(), out.parents.data(), max_nodes
        );
        out.tokens.resize(n);
        out.parents.resize(n);
        return out;
    }

    /// Mode 2.5 Hybrid Neural + Zero-Training SAM Multi-Branch DraftTree.
    DraftTreeResult propose_hybrid_tree(
        const std::vector<uint32_t>& neural_tokens,
        const std::vector<uint32_t>& neural_conf_milli = {},
        uint64_t max_branches = 3,
        size_t max_nodes = 24,
        size_t recent_window = 64
    ) const {
        DraftTreeResult out;
        if (generated_tokens_.empty() || max_nodes == 0) {
            return out;
        }
        out.tokens.resize(max_nodes);
        out.parents.resize(max_nodes);
        const size_t recent_len = std::min(recent_window, generated_tokens_.size());
        const uint32_t* recent_ptr = generated_tokens_.data() + (generated_tokens_.size() - recent_len);
        const size_t n = zapd_llama_fuse_neural_tree(
            prompt_tokens_.data(), prompt_tokens_.size(),
            prompt_strata_.data(), prompt_strata_.size(),
            recent_ptr, recent_len,
            neural_tokens.data(), neural_tokens.size(),
            neural_conf_milli.empty() ? nullptr : neural_conf_milli.data(),
            neural_conf_milli.size(),
            max_branches,
            out.tokens.data(), out.parents.data(), max_nodes
        );
        out.tokens.resize(n);
        out.parents.resize(n);
        return out;
    }

    /// Verify a flat draft block losslessly, update ZapController, and return exact KV rollback length.
    StepResult commit(
        const std::vector<uint32_t>& draft,
        const std::vector<uint32_t>& target_next,
        uint64_t prev_kv_len,
        const std::vector<uint32_t>& topk_probs_milli = {}
    ) {
        StepResult res;
        res.verified_tokens.resize(draft.size() + 1);
        zapd_llama_step_out info{};
        const size_t emitted = zapd_llama_commit(
            &state_,
            draft.data(), draft.size(),
            target_next.data(), target_next.size(),
            prev_kv_len,
            topk_probs_milli.empty() ? nullptr : topk_probs_milli.data(),
            topk_probs_milli.size(),
            res.verified_tokens.data(), res.verified_tokens.size(),
            &info
        );
        res.verified_tokens.resize(emitted);
        res.accepted = info.accepted;
        res.rollback_len = info.rollback_len;
        res.emitted = info.emitted;
        res.next_kv_len = info.next_kv_len;
        res.next_block_len = info.next_block_len;
        res.entropy_milli = info.entropy_milli;
        res.escalation_hint = static_cast<EscalationHint>(state_.escalation_code);

        generated_tokens_.insert(generated_tokens_.end(), res.verified_tokens.begin(), res.verified_tokens.end());
        steps_ += 1;
        total_drafted_ += draft.size();
        total_accepted_ += info.accepted;
        total_emitted_ += info.emitted;
        return res;
    }

    /// Verify a DraftTree losslessly and update ZapController.
    StepResult commit_tree(
        const DraftTreeResult& tree,
        uint32_t root_target_tok,
        const std::vector<uint32_t>& node_target_next,
        uint64_t prev_kv_len
    ) {
        StepResult res;
        res.verified_tokens.resize(tree.tokens.size() + 1);
        zapd_llama_step_out info{};
        const size_t emitted = zapd_llama_commit_tree(
            &state_,
            tree.tokens.data(), tree.parents.data(), tree.tokens.size(),
            root_target_tok,
            node_target_next.data(),
            prev_kv_len,
            res.verified_tokens.data(), res.verified_tokens.size(),
            &info
        );
        res.verified_tokens.resize(emitted);
        res.accepted = info.accepted;
        res.rollback_len = info.rollback_len;
        res.emitted = info.emitted;
        res.next_kv_len = info.next_kv_len;
        res.next_block_len = info.next_block_len;
        res.entropy_milli = info.entropy_milli;
        res.escalation_hint = static_cast<EscalationHint>(state_.escalation_code);

        generated_tokens_.insert(generated_tokens_.end(), res.verified_tokens.begin(), res.verified_tokens.end());
        steps_ += 1;
        total_drafted_ += tree.tokens.size();
        total_accepted_ += info.accepted;
        total_emitted_ += info.emitted;
        return res;
    }

    /// Cross-tokenizer UTF-8 byte-level draft proposal (Mode 3 spillover transfer).
    static std::string propose_bytes(const std::string& corpus_utf8, const std::string& recent_utf8, size_t max_bytes = 64) {
        std::string out(max_bytes, '\0');
        const size_t n = zapd_llama_byte_propose(
            corpus_utf8.data(), corpus_utf8.size(),
            recent_utf8.data(), recent_utf8.size(),
            out.data(), max_bytes
        );
        out.resize(n);
        return out;
    }

    /// Compute canonical ctxir:prefix:v1 BLAKE3 64-char hex cumulative prefix hash over canonical JSON blocks.
    static std::string prefix_hash(const std::vector<std::string>& canonical_blocks) {
        std::string concat;
        std::vector<uint64_t> lens;
        lens.reserve(canonical_blocks.size());
        for (const auto& blk : canonical_blocks) {
            concat.append(blk);
            lens.push_back(static_cast<uint64_t>(blk.size()));
        }
        std::string hex(64, '\0');
        const uint64_t n = zapd_ctxir_prefix_hash(
            reinterpret_cast<const uint8_t*>(concat.data()), concat.size(),
            lens.data(), lens.size(),
            reinterpret_cast<uint8_t*>(hex.data()), hex.size()
        );
        hex.resize(static_cast<size_t>(n));
        return hex;
    }

    double mean_tau() const { return steps_ == 0 ? 1.0 : static_cast<double>(total_emitted_) / static_cast<double>(steps_); }
    double acceptance_rate() const { return total_drafted_ == 0 ? 0.0 : static_cast<double>(total_accepted_) / static_cast<double>(total_drafted_); }
    uint64_t current_block_len() const { return state_.block_len; }
    uint64_t steps() const { return steps_; }
    const std::vector<uint32_t>& generated_tokens() const { return generated_tokens_; }

private:
    zapd_llama_state state_;
    std::vector<uint32_t> prompt_tokens_;
    std::vector<uint8_t> prompt_strata_;
    std::vector<uint32_t> generated_tokens_;
    uint64_t steps_ = 0;
    uint64_t total_drafted_ = 0;
    uint64_t total_accepted_ = 0;
    uint64_t total_emitted_ = 0;
};

} // namespace zapd

#endif // ZAPD_LLAMA_SPEC_PLUGIN_HPP
