/*
 * Native C11 Verification Harness for `zapd_llama_adapter.h` + Blood `zapd.h` / `libzapd`.
 * Compiled directly with Clang on Windows, Linux, and macOS to prove zero-overhead C/C++
 * (`llama.cpp`) interoperability with our Blood cdylib!
 */

#include "zapd_llama_adapter.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    /* 1. Verify ctxir BLAKE3 prefix hash parity from C11 */
    const char *blk = "{\"id\":\"sys\",\"payload\":{\"kind\":\"text\",\"text\":\"You are a systems architect.\"},\"stratum\":\"pinned_prefix\"}";
    uint64_t blens[1] = { (uint64_t)strlen(blk) };
    uint8_t hex_out[65];
    memset(hex_out, 0, sizeof(hex_out));
    uint64_t n_hex = zapd_ctxir_prefix_hash((const uint8_t *)blk, strlen(blk), blens, 1, hex_out, 64);
    assert(n_hex == 64);
    assert(blood_last_trap_code() == 0);
    assert(strcmp((const char *)hex_out, "e61ff4f94cd9f8270f31c1c498137c63be56e344dc5c3af0bd34a038e14c8f1e") == 0);
    printf("[C11 -> Blood] ctxir:prefix:v1 BLAKE3 hash verified: %s\n", (const char *)hex_out);

    /* 2. Exercise llama.cpp adapter propose + lossless greedy verify + entropy controller */
    zapd_llama_state st = zapd_llama_init(2, 24, 1);
    const uint32_t prompt[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const uint8_t strata[]  = { 2,  2,  2,  2,  2,  2,  2,  2,  2,   2};
    const uint32_t recent[] = {99, 20, 30, 40};

    uint32_t draft[32];
    size_t n_draft = zapd_llama_propose(&st, prompt, 10, strata, 10, recent, 4, draft, 32);
    assert(blood_last_trap_code() == 0);
    assert(n_draft == 6);
    assert(draft[0] == 50 && draft[1] == 60 && draft[5] == 100);

    const uint32_t target_next[] = {50, 60, 70, 777};
    const uint32_t topk_probs[]  = {920, 50, 30};
    uint32_t verified[32];
    zapd_llama_step_out info;
    size_t emitted = zapd_llama_commit(
        &st, draft, n_draft, target_next, 4, 128, topk_probs, 3, verified, 32, &info
    );
    assert(blood_last_trap_code() == 0);
    assert(info.accepted == 3);
    assert(info.rollback_len == 3);
    assert(emitted == 4);
    assert(info.next_kv_len == 132);
    assert(verified[0] == 50 && verified[1] == 60 && verified[2] == 70 && verified[3] == 777);

    printf(
        "[C11 -> Blood] llama.cpp adapter OK: draft=%zu accepted=%llu rollback=%llu next_kv=%llu entropy=%llu next_L=%llu\n",
        n_draft,
        (unsigned long long)info.accepted,
        (unsigned long long)info.rollback_len,
        (unsigned long long)info.next_kv_len,
        (unsigned long long)info.entropy_milli,
        (unsigned long long)info.next_block_len
    );

    /* 3. Exercise DraftTree multi-branch proposal + lossless tree verification from C11 */
    uint32_t tree_toks[16];
    uint64_t tree_pars[16];
    size_t n_nodes = zapd_llama_propose_tree(&st, prompt, 10, strata, 10, recent, 4, 2, tree_toks, tree_pars, 16);
    assert(blood_last_trap_code() == 0);
    assert(n_nodes >= 4);
    uint32_t node_next[16];
    memset(node_next, 0, sizeof(node_next));
    node_next[0] = 60;
    node_next[1] = 70;
    node_next[2] = 888;
    zapd_llama_step_out tree_info;
    size_t t_emit = zapd_llama_commit_tree(&st, tree_toks, tree_pars, n_nodes, 50, node_next, 200, verified, 32, &tree_info);
    assert(blood_last_trap_code() == 0);
    assert(tree_info.accepted == 3 && t_emit == 4 && verified[3] == 888);
    printf("[C11 -> Blood] DraftTree verify OK: nodes=%zu accepted=%llu next_kv=%llu\n",
           n_nodes, (unsigned long long)tree_info.accepted, (unsigned long long)tree_info.next_kv_len);

    /* 4. Exercise Cross-Tokenizer UTF-8 Byte-Level Zapper from C11 */
    const char *corpus = "pub fn verify_greedy_lossless(draft: [u32]) -> VerificationOutcome";
    const char *recent_txt = "We refactor verify_greedy";
    char byte_out[65];
    memset(byte_out, 0, sizeof(byte_out));
    size_t nb = zapd_llama_byte_propose(corpus, strlen(corpus), recent_txt, strlen(recent_txt), byte_out, 32);
    assert(blood_last_trap_code() == 0);
    assert(nb > 0);
    assert(strncmp(byte_out, "_lossless(draft: [u32])", 23) == 0);
    printf("[C11 -> Blood] Cross-Tokenizer UTF-8 Byte Zap OK (%zu bytes): \"%s\"\n", nb, byte_out);
    return 0;
}
