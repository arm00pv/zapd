/*
 * ZapD Drop-In C/C++ Adapter for llama.cpp (`common/speculative.cpp` / custom decode loops).
 *
 * Links directly against Blood-compiled `libzapd` (`zapd.dll` / `libzapd.so` / `libzapd.dylib`)
 * using the auto-generated `zapd.h` header. Zero training required — pairs llama.cpp's
 * CUDA / ROCm / Metal / Vulkan / AVX2 target kernels with Blood's 43us universal drafter!
 *
 * Integration pattern in llama.cpp:
 *   1. Initialize `zapd_llama_state st = zapd_llama_init(2, 24, 1);`
 *   2. Each decode step:
 *        size_t n_draft = zapd_llama_propose(&st, prompt_toks, n_prompt, gen_toks, n_gen, draft_buf, 32);
 *   3. Evaluate `[last_tok, draft_buf[0..n_draft-1]]` in ONE `llama_decode(ctx, batch)` call!
 *   4. Extract target greedy tokens `target_next[0..n_draft]` and top-k probs `topk_milli[0..7]`.
 *   5. Call `zapd_llama_commit(&st, draft_buf, n_draft, target_next, n_draft + 1, kv_len, topk_milli, 8, verified, &out);`
 *   6. Roll back rejected KV entries in llama.cpp:
 *        `llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos)out.next_kv_len, -1);`
 */

#ifndef ZAPD_LLAMA_ADAPTER_H
#define ZAPD_LLAMA_ADAPTER_H

#include "zapd.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t min_block;
    uint64_t max_block;
    uint64_t batch_size;
    uint64_t block_len;
    uint64_t ema_alpha_milli;
    uint64_t ema_tau_milli;
    uint64_t stall_streak;
    uint64_t escalation_code;
} zapd_llama_state;

typedef struct {
    uint64_t accepted;
    uint64_t rollback_len;
    uint64_t emitted;
    uint64_t next_kv_len;
    uint64_t next_block_len;
    uint64_t entropy_milli;
} zapd_llama_step_out;

static inline zapd_llama_state zapd_llama_init(uint64_t min_block, uint64_t max_block, uint64_t batch_size) {
    zapd_llama_state st;
    st.min_block = min_block ? min_block : 2;
    st.max_block = max_block >= st.min_block ? max_block : st.min_block;
    st.batch_size = batch_size ? batch_size : 1;
    st.block_len = (8 < st.max_block) ? 8 : st.max_block;
    if (st.block_len < st.min_block) st.block_len = st.min_block;
    st.ema_alpha_milli = 650;
    st.ema_tau_milli = 3000;
    st.stall_streak = 0;
    st.escalation_code = 0;
    return st;
}

static inline size_t zapd_llama_propose(
    const zapd_llama_state *st,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    const uint8_t *prompt_strata,
    size_t strata_len,
    const uint32_t *recent_tokens,
    size_t recent_len,
    uint32_t *out_draft,
    size_t out_cap
) {
    uint32_t conf_scratch[64];
    size_t max_len = (size_t)st->block_len;
    if (max_len > out_cap) max_len = out_cap;
    size_t conf_cap = max_len < 64 ? max_len : 64;
    return (size_t)zapd_propose_block(
        prompt_tokens, prompt_len,
        prompt_strata, strata_len,
        recent_tokens, recent_len,
        (uint64_t)max_len,
        st->batch_size,
        out_draft, out_cap,
        conf_scratch, conf_cap
    );
}

static inline size_t zapd_llama_commit(
    zapd_llama_state *st,
    const uint32_t *draft,
    size_t draft_len,
    const uint32_t *target_next,
    size_t target_len,
    uint64_t prev_kv_len,
    const uint32_t *topk_probs_milli,
    size_t topk_len,
    uint32_t *out_verified,
    size_t out_verified_cap,
    zapd_llama_step_out *out_info
) {
    uint64_t stats[4] = {0, 0, 0, 0};
    uint64_t emitted = zapd_verify_greedy(
        draft, draft_len,
        target_next, target_len,
        prev_kv_len,
        out_verified, out_verified_cap,
        stats, 4
    );

    uint64_t entropy = (topk_probs_milli && topk_len > 0)
        ? zapd_entropy_milli(topk_probs_milli, topk_len)
        : (stats[0] > 0 ? 350 : 1200);

    uint64_t next_ctrl[5] = {0, 0, 0, 0, 0};
    zapd_controller_step(
        stats[0], (uint64_t)draft_len, entropy, st->batch_size,
        st->min_block, st->max_block,
        st->ema_alpha_milli, st->ema_tau_milli, st->block_len, st->stall_streak,
        next_ctrl, 5
    );

    st->block_len = next_ctrl[0];
    st->ema_alpha_milli = next_ctrl[1];
    st->ema_tau_milli = next_ctrl[2];
    st->stall_streak = next_ctrl[3];
    st->escalation_code = next_ctrl[4];

    if (out_info) {
        out_info->accepted = stats[0];
        out_info->rollback_len = stats[1];
        out_info->emitted = emitted;
        out_info->next_kv_len = stats[3];
        out_info->next_block_len = st->block_len;
        out_info->entropy_milli = entropy;
    }
    return (size_t)emitted;
}

static inline size_t zapd_llama_propose_tree(
    const zapd_llama_state *st,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    const uint8_t *prompt_strata,
    size_t strata_len,
    const uint32_t *recent_tokens,
    size_t recent_len,
    uint64_t max_branches,
    uint32_t *out_tokens,
    uint64_t *out_parents,
    size_t max_nodes
) {
    uint32_t conf_scratch[64];
    size_t cap = max_nodes < 64 ? max_nodes : 64;
    (void)st;
    return (size_t)zapd_propose_tree(
        prompt_tokens, prompt_len,
        prompt_strata, strata_len,
        recent_tokens, recent_len,
        max_branches, (uint64_t)cap,
        out_tokens, cap,
        out_parents, cap,
        conf_scratch, cap
    );
}

static inline size_t zapd_llama_commit_tree(
    zapd_llama_state *st,
    const uint32_t *tree_tokens,
    const uint64_t *tree_parents,
    size_t n_nodes,
    uint32_t root_target_tok,
    const uint32_t *node_target_next,
    uint64_t prev_kv_len,
    uint32_t *out_verified,
    size_t out_verified_cap,
    zapd_llama_step_out *out_info
) {
    uint64_t stats[4] = {0, 0, 0, 0};
    uint64_t emitted = zapd_verify_tree(
        tree_tokens, n_nodes,
        tree_parents, n_nodes,
        root_target_tok,
        node_target_next, n_nodes,
        prev_kv_len,
        out_verified, out_verified_cap,
        stats, 4
    );
    uint64_t next_ctrl[5] = {0, 0, 0, 0, 0};
    uint64_t entropy = stats[0] > 0 ? 350 : 1200;
    zapd_controller_step(
        stats[0], (uint64_t)n_nodes, entropy, st->batch_size,
        st->min_block, st->max_block,
        st->ema_alpha_milli, st->ema_tau_milli, st->block_len, st->stall_streak,
        next_ctrl, 5
    );
    st->block_len = next_ctrl[0];
    st->ema_alpha_milli = next_ctrl[1];
    st->ema_tau_milli = next_ctrl[2];
    st->stall_streak = next_ctrl[3];
    st->escalation_code = next_ctrl[4];

    if (out_info) {
        out_info->accepted = stats[0];
        out_info->rollback_len = stats[1];
        out_info->emitted = emitted;
        out_info->next_kv_len = stats[3];
        out_info->next_block_len = st->block_len;
        out_info->entropy_milli = entropy;
    }
    return (size_t)emitted;
}

static inline size_t zapd_llama_byte_propose(
    const char *corpus_utf8,
    size_t corpus_len,
    const char *recent_utf8,
    size_t recent_len,
    char *out_utf8,
    size_t max_bytes
) {
    return (size_t)zapd_byte_propose(
        (const uint8_t *)corpus_utf8, corpus_len,
        (const uint8_t *)recent_utf8, recent_len,
        (uint64_t)max_bytes,
        (uint8_t *)out_utf8, max_bytes
    );
}

static inline size_t zapd_llama_fuse_neural_tree(
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    const uint8_t *prompt_strata,
    size_t strata_len,
    const uint32_t *recent_tokens,
    size_t recent_len,
    const uint32_t *neural_tokens,
    size_t neural_len,
    const uint32_t *neural_conf_milli,
    size_t neural_conf_len,
    uint64_t max_branches,
    uint32_t *out_tokens,
    uint64_t *out_parents,
    size_t max_nodes
) {
    uint32_t conf_scratch[64];
    size_t cap = max_nodes < 64 ? max_nodes : 64;
    return (size_t)zapd_fuse_neural_tree(
        prompt_tokens, prompt_len,
        prompt_strata, strata_len,
        recent_tokens, recent_len,
        neural_tokens, neural_len,
        neural_conf_milli, neural_conf_len,
        max_branches, (uint64_t)cap,
        out_tokens, cap,
        out_parents, cap,
        conf_scratch, cap
    );
}

#ifdef __cplusplus
}
#endif

#endif /* ZAPD_LLAMA_ADAPTER_H */
