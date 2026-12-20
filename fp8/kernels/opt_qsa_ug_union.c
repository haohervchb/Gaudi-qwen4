// SPDX-License-Identifier: Apache-2.0
// Phase 6B Union-Gather Direct-SCAL Gaudi2 TPC-C Kernel 1B:
//   Coarse-Skipped Exact Q-Group Block Union + Open Causal Tail Limit (`opt_qsa_ug_union.o`).
//
// Consumes `nz_bits I32 [64, n_groups]` from `opt_qsa_ug_or.o`, skipping 100% of empty 32-word chunks (4K tokens)
// and empty 2-word pairs (256 tokens) in O(1) cycles, then runs 4-way unrolled scalar extraction ONLY on active
// word pairs + dual hardware `v_i32_st_tnsr_sqz` compaction!
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0 blk_mask   I32 [mask_words, T_chunk]   input 1-bit/block mask (SRAM or HBM)
//   1 positions  I32 [T_chunk]               logical query positions
//   2 nz_bits    I32 [64, n_groups]          coarse non-zero word bitmap from `opt_qsa_ug_or.o`
//   3 union_blks I32 [U_max, n_groups]       output ascending union block IDs
//   4 local_mask I32 [U_max, n_groups]       output G-bit per-token membership mask per union block
//   5 union_cnt  I32 [n_groups]              output union block count U_g
//   6 valid_lim  I32 [G, n_groups]           output exact valid local KV token limit per token
// Scalar SRFs (1):
//   S0 int G  (8, 16, or 32)
// Index space: dim 1 = g in [0 .. n_groups) -> add_tpc(..., n_groups, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ unsigned int u_w0[32];
__local__ unsigned int u_w1[32];
__local__ int u_tail_blk[32];
__local__ int u_tail_cnt[32];
__local__ int u_pos_ok[32];
__local__ int u_valid_lim[32];

static inline int ug_popcnt32(unsigned int x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    return (int)((x * 0x01010101u) >> 24);
}

#define UG_SQZ_ST(PAIR, COORD, T_BLK, T_MSK, VAL_B, VAL_M, PRED) do {                                   \
    if ((PAIR) == 0) {                                                                                  \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, (VAL_B), 0, (PRED), 0);                                  \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, (VAL_M), 0, (PRED), 0);                                  \
    } else {                                                                                            \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, (VAL_B), 0, (PRED), 0);                                  \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, (VAL_M), 0, (PRED), 0);                                  \
    }                                                                                                   \
} while (0)

void main(tensor blk_mask, tensor positions, tensor nz_bits, tensor union_blks, tensor local_mask,
          tensor union_cnt, tensor valid_lim, int G) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mask_words = get_dim_size(blk_mask, 0);
    const int T_chunk    = get_dim_size(blk_mask, 1);
    const int nz_words   = (mask_words + 31) >> 5;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
    const bool64 is_hi   = v_u32_cmp_geq_b(lanes_u, 32u);

    int sqz_pair = 0;

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int tok_base = g * G;
        int n_tok = T_chunk - tok_base;
        if (n_tok > G) n_tok = G;
        if (n_tok < 0) n_tok = 0;

        int any_tail = 0;
        int min_tail_blk = 0x7fffffff;
        int max_tail_blk = -1;
        int all_ok = (n_tok == G);

#pragma nounroll
        for (int t = 0; t < G; ++t) {
            int pos = -1;
            if (t < n_tok) {
                pos = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_base + t, 0, 0, 0, 0}, positions));
            }
            if (pos >= 0) {
                const int tot = pos + 1;
                const int n_vis = tot >> 2;
                const int tc = tot & 3;
                u_pos_ok[t]    = 1;
                u_tail_blk[t]  = n_vis;
                u_tail_cnt[t]  = tc;
                u_valid_lim[t] = -1;
                if (tc > 0) {
                    any_tail = 1;
                    if (n_vis < min_tail_blk) min_tail_blk = n_vis;
                    if (n_vis > max_tail_blk) max_tail_blk = n_vis;
                }
            } else {
                all_ok         = 0;
                u_pos_ok[t]    = 0;
                u_tail_blk[t]  = -1;
                u_tail_cnt[t]  = 0;
                u_valid_lim[t] = 0;
            }
        }

        const int pair_id = sqz_pair++ & 1;
        const int5 dst = (int5){0, g, 0, 0, 0};
        if (pair_id == 0) {
            reset_sqz_cntr(0, 0);
            reset_sqz_cntr(1, 0);
        } else {
            reset_sqz_cntr(2, 0);
            reset_sqz_cntr(3, 0);
        }

        int u_cnt = 0;

#pragma nounroll
        for (int nzw = 0; nzw < nz_words; ++nzw) {
            const unsigned int nz32 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){nzw, g, 0, 0, 0}, nz_bits));
            if (nz32 == 0u) continue;
            const int w_base = nzw << 5;

#pragma nounroll
            for (int p = 0; p < 32; p += 2) {
                if (((nz32 >> p) & 3u) == 0u) continue;
                const int w = w_base + p;
                if (w >= mask_words) break;
                const int has_w1 = (w + 1 < mask_words);
                unsigned int or0 = 0u;
                unsigned int or1 = 0u;

                if (all_ok && has_w1) {
#pragma nounroll
                    for (int t = 0; t < G; t += 4) {
                        const int r0 = tok_base + t;
                        const unsigned int a0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w,     r0 + 0, 0, 0, 0}, blk_mask));
                        const unsigned int b0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w + 1, r0 + 0, 0, 0, 0}, blk_mask));
                        const unsigned int a1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w,     r0 + 1, 0, 0, 0}, blk_mask));
                        const unsigned int b1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w + 1, r0 + 1, 0, 0, 0}, blk_mask));
                        const unsigned int a2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w,     r0 + 2, 0, 0, 0}, blk_mask));
                        const unsigned int b2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w + 1, r0 + 2, 0, 0, 0}, blk_mask));
                        const unsigned int a3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w,     r0 + 3, 0, 0, 0}, blk_mask));
                        const unsigned int b3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w + 1, r0 + 3, 0, 0, 0}, blk_mask));
                        u_w0[t + 0] = a0; u_w1[t + 0] = b0;
                        u_w0[t + 1] = a1; u_w1[t + 1] = b1;
                        u_w0[t + 2] = a2; u_w1[t + 2] = b2;
                        u_w0[t + 3] = a3; u_w1[t + 3] = b3;
                        or0 |= a0 | a1 | a2 | a3;
                        or1 |= b0 | b1 | b2 | b3;
                    }
                } else {
#pragma nounroll
                    for (int t = 0; t < G; ++t) {
                        if (u_pos_ok[t]) {
                            const int r = tok_base + t;
                            const unsigned int v0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w, r, 0, 0, 0}, blk_mask));
                            const unsigned int v1 = has_w1
                                ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w + 1, r, 0, 0, 0}, blk_mask))
                                : 0u;
                            u_w0[t] = v0;
                            u_w1[t] = v1;
                            or0 |= v0;
                            or1 |= v1;
                        } else {
                            u_w0[t] = 0u;
                            u_w1[t] = 0u;
                        }
                    }
                }

                uint64 lmask = (uint64)0u;
#pragma nounroll
                for (int t = 0; t < G; ++t) {
                    const unsigned int v0 = u_w0[t];
                    const unsigned int v1 = u_w1[t];
                    if ((v0 | v1) == 0u) continue;
                    const uint64 wt = v_u32_mov_vb((uint64)v1, 0, (uint64)v0, is_hi, 0);
                    const bool64 has = v_u32_cmp_neq_b(wt & bit_sel, 0u);
                    lmask = v_u32_or_vb(lmask, (uint64)(1u << t), 0, lmask, has, 0);
                }

                const int b_base = w << 5;
                const bool64 b64 = v_u32_cmp_neq_b(lmask, 0u);
                const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, b64, 0);
                const bool256 pred256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                UG_SQZ_ST(pair_id, dst, union_blks, local_mask, lane_i + b_base, as_int64(lmask), pred256);

                if (any_tail && max_tail_blk >= b_base && min_tail_blk < b_base + 64) {
                    const int pc0 = ug_popcnt32(or0);
#pragma nounroll
                    for (int t = 0; t < G; ++t) {
                        const int tc = u_tail_cnt[t];
                        if (tc == 0) continue;
                        const int tb = u_tail_blk[t];
                        if (tb >= b_base && tb < b_base + 64) {
                            const int rel = tb - b_base;
                            int below;
                            if (rel < 32) {
                                const unsigned int lo_m = (rel == 0) ? 0u : ((1u << rel) - 1u);
                                below = ug_popcnt32(or0 & lo_m);
                            } else {
                                const int r2 = rel - 32;
                                const unsigned int hi_m = (r2 == 0) ? 0u : ((1u << r2) - 1u);
                                below = pc0 + ug_popcnt32(or1 & hi_m);
                            }
                            u_valid_lim[t] = ((u_cnt + below) << 2) + tc;
                        }
                    }
                }

                u_cnt += ug_popcnt32(or0) + ug_popcnt32(or1);
            }
        }

        if (pair_id == 0) {
            v_i32_st_tnsr_sqz(dst, union_blks, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        } else {
            v_i32_st_tnsr_sqz(dst, union_blks, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
        }

        s_i32_st_g((__global__ int*)gen_addr((int5){g, 0, 0, 0, 0}, union_cnt), u_cnt);

        const int full_toks = u_cnt << 2;
#pragma nounroll
        for (int t = 0; t < G; ++t) {
            int lim = 0;
            if (u_pos_ok[t]) {
                lim = (u_valid_lim[t] >= 0) ? u_valid_lim[t] : full_toks;
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){t, g, 0, 0, 0}, valid_lim), lim);
        }
    }
}
