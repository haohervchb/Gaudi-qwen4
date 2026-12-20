// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   ICACHE-Fit Branchless Hardware-LOOP 2-Ahead 100% On-Device G=1 Direct FP8 Gather
//   (`opt_pf_v5_qsa_g1_gather.o`).
//
// Combines BOTH wins:
//   1. 100% branchless 2-block-ahead hardware-`LOOP` fast path (`pos[tok0] >= 2047`) -> ~11.3 us/wave!
//   2. Compact ~8 KiB `.text` so `g1_gather + g1_sm + g1_pv <= 27.5 KiB << 32 KiB` TPC ICACHE (0 thrash!).
//
// Tensors (8, dim 0 fastest):
//   0 blk_ids  I32 [512, T]
//   1 q_grp    F8  [256, 8*T, 2]
//   2 k_cache  F8  [256, kv_cap, 2]
//   3 v_cache  F8  [256, kv_cap, 2]
//   4 s_Q      F8  [256, 8, 16]
//   5 s_K      F8  [256, 2048, 16]
//   6 s_V      F8  [256, 2048, 16]
//   7 pos      I32 [T]
// Scalar SRFs (2):
//   S0 int tok0  (first token of this 8-token wave, multiple of 8)
//   S1 int flags (bit 0: do_inv_d)
// Index space: dim 1 = core_id in [0 .. 24) -> add_tpc(..., 24, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int g1g_blk_fast(tensor blk_ids, int j, int tok) {
    return s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, blk_ids)) << 2;
}

void main(tensor blk_ids, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V, tensor pos,
          int tok0, int flags) {
    if (flags & 1) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int kv_cap    = get_dim_size(k_cache, 1);
    const int blk_cap   = kv_cap >> 2;
    const int pos_min   = s_i32_ld_g((__global__ int*)gen_addr((int5){tok0, 0, 0, 0, 0}, pos));
    const int all_valid = (pos_min >= 2047);
    const minifloat256 zf8 = (minifloat256)0;

    #pragma clang loop unroll(disable)
    for (int cid = start[1]; cid < end[1]; ++cid) {
        // Phase 1: Cores 0..15 copy Q[8, 256] (2 KiB)
        if (cid < 16) {
            const int t_in  = cid >> 1;
            const int kh    = cid & 1;
            const int q_row = (tok0 + t_in) << 3;
            const minifloat256 q0 = v_f8_ld_tnsr_b((int5){0, q_row + 0, kh, 0, 0}, q_grp);
            const minifloat256 q1 = v_f8_ld_tnsr_b((int5){0, q_row + 1, kh, 0, 0}, q_grp);
            const minifloat256 q2 = v_f8_ld_tnsr_b((int5){0, q_row + 2, kh, 0, 0}, q_grp);
            const minifloat256 q3 = v_f8_ld_tnsr_b((int5){0, q_row + 3, kh, 0, 0}, q_grp);
            const minifloat256 q4 = v_f8_ld_tnsr_b((int5){0, q_row + 4, kh, 0, 0}, q_grp);
            const minifloat256 q5 = v_f8_ld_tnsr_b((int5){0, q_row + 5, kh, 0, 0}, q_grp);
            const minifloat256 q6 = v_f8_ld_tnsr_b((int5){0, q_row + 6, kh, 0, 0}, q_grp);
            const minifloat256 q7 = v_f8_ld_tnsr_b((int5){0, q_row + 7, kh, 0, 0}, q_grp);
            v_f8_st_tnsr((int5){0, 0, cid, 0, 0}, s_Q, q0);
            v_f8_st_tnsr((int5){0, 1, cid, 0, 0}, s_Q, q1);
            v_f8_st_tnsr((int5){0, 2, cid, 0, 0}, s_Q, q2);
            v_f8_st_tnsr((int5){0, 3, cid, 0, 0}, s_Q, q3);
            v_f8_st_tnsr((int5){0, 4, cid, 0, 0}, s_Q, q4);
            v_f8_st_tnsr((int5){0, 5, cid, 0, 0}, s_Q, q5);
            v_f8_st_tnsr((int5){0, 6, cid, 0, 0}, s_Q, q6);
            v_f8_st_tnsr((int5){0, 7, cid, 0, 0}, s_Q, q7);
        }

        // Phase 2: Split 170-171 blocks into <= 2 contiguous single-token runs `[j_lo .. j_hi)`
        int cur = (cid < 16) ? (cid * 171) : (16 * 171 + (cid - 16) * 170);
        const int idx_hi = cur + ((cid < 16) ? 171 : 170);

        #pragma clang loop unroll(disable)
        while (cur < idx_hi) {
            const int t_in = cur >> 9;
            const int tok  = tok0 + t_in;
            const int j_lo = cur & 511;
            const int rem_tok = 512 - j_lo;
            const int rem_tot = idx_hi - cur;
            const int take    = (rem_tot < rem_tok) ? rem_tot : rem_tok;
            const int j_hi    = j_lo + take;
            const int bi0     = t_in << 1;
            const int bi1     = bi0 | 1;
            cur += take;

            // Prefetch EVERY 64-byte L1D cacheline of blk_ids (16 int32s/line)
            #pragma clang loop unroll(disable)
            for (int jp = j_lo; jp < j_hi; jp += 16) {
                prefetch((__global__ void*)gen_addr((int5){jp, tok, 0, 0, 0}, blk_ids));
            }

            if (all_valid) {
                // 100% BRANCHLESS 2-BLOCK-AHEAD HARDWARE-LOOP FAST PATH!
                int s_cur = g1g_blk_fast(blk_ids, j_lo, tok);
                int s_nxt = (take >= 2) ? g1g_blk_fast(blk_ids, j_lo + 1, tok) : s_cur;
                minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 0, 0, 0}, k_cache);
                minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 0, 0, 0}, k_cache);
                minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 0, 0, 0}, k_cache);
                minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 0, 0, 0}, k_cache);
                minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 0, 0, 0}, v_cache);
                minifloat256 v1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 0, 0, 0}, v_cache);
                minifloat256 v2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 0, 0, 0}, v_cache);
                minifloat256 v3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 0, 0, 0}, v_cache);

                const int j_pipe = j_hi - 1;
                #pragma clang loop unroll(disable)
                for (int j = j_lo; j < j_pipe; ++j) {
                    const int dj = j << 2;
                    const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 1, 0, 0}, k_cache);
                    const minifloat256 b1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 1, 0, 0}, k_cache);
                    const minifloat256 b2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 1, 0, 0}, k_cache);
                    const minifloat256 b3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 1, 0, 0}, k_cache);
                    const minifloat256 w0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 1, 0, 0}, v_cache);
                    const minifloat256 w1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 1, 0, 0}, v_cache);
                    const minifloat256 w2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 1, 0, 0}, v_cache);
                    const minifloat256 w3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 1, 0, 0}, v_cache);

                    const int s_next2 = (j + 2 < j_hi) ? g1g_blk_fast(blk_ids, j + 2, tok) : s_nxt;

                    v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_K, a0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_K, a1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_K, a2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_K, a3);
                    v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_V, v0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_V, v1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_V, v2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_V, v3);

                    a0 = v_f8_ld_tnsr_b((int5){0, s_nxt + 0, 0, 0, 0}, k_cache);
                    a1 = v_f8_ld_tnsr_b((int5){0, s_nxt + 1, 0, 0, 0}, k_cache);
                    a2 = v_f8_ld_tnsr_b((int5){0, s_nxt + 2, 0, 0, 0}, k_cache);
                    a3 = v_f8_ld_tnsr_b((int5){0, s_nxt + 3, 0, 0, 0}, k_cache);
                    v0 = v_f8_ld_tnsr_b((int5){0, s_nxt + 0, 0, 0, 0}, v_cache);
                    v1 = v_f8_ld_tnsr_b((int5){0, s_nxt + 1, 0, 0, 0}, v_cache);
                    v2 = v_f8_ld_tnsr_b((int5){0, s_nxt + 2, 0, 0, 0}, v_cache);
                    v3 = v_f8_ld_tnsr_b((int5){0, s_nxt + 3, 0, 0, 0}, v_cache);

                    v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_K, b0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_K, b1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_K, b2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_K, b3);
                    v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_V, w0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_V, w1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_V, w2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_V, w3);

                    s_cur = s_nxt;
                    s_nxt = s_next2;
                }
                const int dj = j_pipe << 2;
                const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 1, 0, 0}, k_cache);
                const minifloat256 b1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 1, 0, 0}, k_cache);
                const minifloat256 b2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 1, 0, 0}, k_cache);
                const minifloat256 b3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 1, 0, 0}, k_cache);
                const minifloat256 w0 = v_f8_ld_tnsr_b((int5){0, s_cur + 0, 1, 0, 0}, v_cache);
                const minifloat256 w1 = v_f8_ld_tnsr_b((int5){0, s_cur + 1, 1, 0, 0}, v_cache);
                const minifloat256 w2 = v_f8_ld_tnsr_b((int5){0, s_cur + 2, 1, 0, 0}, v_cache);
                const minifloat256 w3 = v_f8_ld_tnsr_b((int5){0, s_cur + 3, 1, 0, 0}, v_cache);
                v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_K, a0);
                v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_K, a1);
                v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_K, a2);
                v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_K, a3);
                v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_V, v0);
                v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_V, v1);
                v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_V, v2);
                v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_V, v3);
                v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_K, b0);
                v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_K, b1);
                v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_K, b2);
                v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_K, b3);
                v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_V, w0);
                v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_V, w1);
                v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_V, w2);
                v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_V, w3);
            } else {
                // Ultra-compact slow path for pos < 2047 (keeps .text tiny -> fits ICACHE!)
                #pragma clang loop unroll(disable)
                for (int j = j_lo; j < j_hi; ++j) {
                    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, blk_ids));
                    const int ok = ((unsigned int)b < (unsigned int)blk_cap);
                    const int s_cur = ok ? (b << 2) : 0;
                    const int dj = j << 2;
                    #pragma clang loop unroll(disable)
                    for (int kh = 0; kh < 2; ++kh) {
                        const int bi = bi0 | kh;
                        #pragma clang loop unroll(disable)
                        for (int q = 0; q < 4; ++q) {
                            v_f8_st_tnsr((int5){0, dj + q, bi, 0, 0}, s_K,
                                         ok ? v_f8_ld_tnsr_b((int5){0, s_cur + q, kh, 0, 0}, k_cache) : zf8);
                            v_f8_st_tnsr((int5){0, dj + q, bi, 0, 0}, s_V,
                                         ok ? v_f8_ld_tnsr_b((int5){0, s_cur + q, kh, 0, 0}, v_cache) : zf8);
                        }
                    }
                }
            }
        }
    }
}
