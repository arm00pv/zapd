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
    return 0;
}
