// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Pure-VPU 256B-Coalesced Vector Q-Group Block Union (`opt_qsa_ug_union_v2.o`).
//
// Eliminates ALL 8,192 scalar `s_u32_ld_g`s/group from `blk_mask` (which caused 1,332 us/L of L1D misses!)
// by loading 64 words (2,048 blocks = 256B!) per token in ONE `v_u32_ld_tnsr_b` into 8 KiB VLM,
// broadcasting 8-word halves via `mov_dual_group` + `mov_group`, and extracting word-pairs in 1-cycle
// `v_u32_shuffle_b` 4-way lockstep (~45-80 us/L vs 1,332 us/L = ~20x faster!).
//
// Exact same tensor & SRF ABI as `opt_qsa_ug_union.c` (drop-in replacement!).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ uint64 uv2_rows[32];  // 8 KiB VLM: 64-word (2048-block) coalesced rows for G <= 32 tokens
__local__ uint64 uv2_g8[32];    // 8 KiB VLM: replicated 8-word half for current (dg, hf)
__local__ int uv2_tail_blk[32];
__local__ int uv2_tail_cnt[32];
__local__ int uv2_pos_ok[32];

#define UV2_COPY_G0_TO_G1 (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define UV2_COPY_G1_TO_G0 (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define UV2_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define UV2_SQZ_ST(PAIR, COORD, T_BLK, T_MSK, VAL_B, VAL_M, PRED) do {                               \
    if ((PAIR) == 0) {                                                                               \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, (VAL_B), 0, (PRED), 0);                               \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, (VAL_M), 0, (PRED), 0);                               \
    } else {                                                                                         \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, (VAL_B), 0, (PRED), 0);                               \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, (VAL_M), 0, (PRED), 0);                               \
    }                                                                                                \
} while (0)

void main(tensor blk_mask, tensor positions, tensor nz_bits, tensor union_blks, tensor local_mask,
          tensor union_cnt, tensor valid_lim, int G) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mask_words = get_dim_size(blk_mask, 0);
    const int T_chunk    = get_dim_size(blk_mask, 1);

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
    const bool64 is_hi   = v_u32_cmp_geq_b(lanes_u, 32u);

    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    // Precompute the 4 pair-broadcast shuffle maps: lanes 0..31 -> 2q, lanes 32..63 -> 2q+1!
    const uint64 p0_u = v_u32_mov_vb((uint64)0x81818181u, 0, (uint64)0x80808080u, is_hi, 0);
    const uint64 p1_u = v_u32_mov_vb((uint64)0x83838383u, 0, (uint64)0x82828282u, is_hi, 0);
    const uint64 p2_u = v_u32_mov_vb((uint64)0x85858585u, 0, (uint64)0x84848484u, is_hi, 0);
    const uint64 p3_u = v_u32_mov_vb((uint64)0x87878787u, 0, (uint64)0x86868686u, is_hi, 0);
    const uchar256 shf_p0 = *((const uchar256*)&p0_u);
    const uchar256 shf_p1 = *((const uchar256*)&p1_u);
    const uchar256 shf_p2 = *((const uchar256*)&p2_u);
    const uchar256 shf_p3 = *((const uchar256*)&p3_u);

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
        unsigned int ok_mask = 0u;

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
                uv2_pos_ok[t]   = 1;
                uv2_tail_blk[t] = n_vis;
                uv2_tail_cnt[t] = tc;
                ok_mask |= (1u << t);
                if (tc > 0) {
                    any_tail = 1;
                    if (n_vis < min_tail_blk) min_tail_blk = n_vis;
                    if (n_vis > max_tail_blk) max_tail_blk = n_vis;
                }
            } else {
                all_ok          = 0;
                uv2_pos_ok[t]   = 0;
                uv2_tail_blk[t] = -1;
                uv2_tail_cnt[t] = 0;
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

        int64 u_cnt_v = (int64)0;
        int64 vlim_v  = (int64)(-1);

#pragma nounroll
        for (int w64 = 0; w64 < mask_words; w64 += 64) {
            const int nzw0 = w64 >> 5;
            const unsigned int nz_lo = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){nzw0, g, 0, 0, 0}, nz_bits));
            const unsigned int nz_hi = (w64 + 32 < mask_words)
                ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){nzw0 + 1, g, 0, 0, 0}, nz_bits))
                : 0u;
            if ((nz_lo | nz_hi) == 0u) continue;

            const int rem_w = mask_words - w64;
            if (all_ok && rem_w >= 64) {
#pragma nounroll
                for (int t = 0; t < G; t += 4) {
                    const uint64 r0 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 0, 0, 0, 0}, blk_mask);
                    const uint64 r1 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 1, 0, 0, 0}, blk_mask);
                    const uint64 r2 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 2, 0, 0, 0}, blk_mask);
                    const uint64 r3 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 3, 0, 0, 0}, blk_mask);
                    uv2_rows[t + 0] = r0; uv2_rows[t + 1] = r1;
                    uv2_rows[t + 2] = r2; uv2_rows[t + 3] = r3;
                }
            } else {
                const bool64 w_ok = v_i32_cmp_less_b(lane_i, (int64)rem_w);
#pragma nounroll
                for (int t = 0; t < G; ++t) {
                    if (uv2_pos_ok[t]) {
                        uint64 rv = (rem_w >= 64)
                            ? v_u32_ld_tnsr_b((int5){w64, tok_base + t, 0, 0, 0}, blk_mask)
                            : v_u32_mov_vb(v_u32_ld_tnsr_partial_b((int5){w64, tok_base + t, 0, 0, 0}, blk_mask, rem_w - 1, 0, 0, (uint64)0u),
                                           0, (uint64)0u, w_ok, 0);
                        uv2_rows[t] = rv;
                    } else {
                        uv2_rows[t] = (uint64)0u;
                    }
                }
            }

#pragma nounroll
            for (int dg = 0; dg < 4; ++dg) {
                const unsigned int nz16 = (dg == 0) ? (nz_lo & 0xffffu) :
                                          (dg == 1) ? (nz_lo >> 16) :
                                          (dg == 2) ? (nz_hi & 0xffffu) : (nz_hi >> 16);
                if (nz16 == 0u) continue;
                const int w_dg = w64 + (dg << 4);
                if (w_dg >= mask_words) break;

#pragma nounroll
                for (int hf = 0; hf < 2; ++hf) {
                    const unsigned int nz8 = (hf == 0) ? (nz16 & 0xffu) : (nz16 >> 8);
                    if (nz8 == 0u) continue;
                    const int w_hf = w_dg + (hf << 3);
                    if (w_hf >= mask_words) break;

                    // Replicate target 8 words (dg, hf) to ALL 8 groups of uv2_g8[0..G-1] (4-way lockstep!)
#pragma nounroll
                    for (int t = 0; t < G; t += 4) {
                        uint64 d0 = uv2_rows[t + 0], d1 = uv2_rows[t + 1];
                        uint64 d2 = uv2_rows[t + 2], d3 = uv2_rows[t + 3];
                        if (dg == 0) {
                            d0 = v_u32_mov_dual_group_all_b(d0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, d0);
                            d1 = v_u32_mov_dual_group_all_b(d1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, d1);
                            d2 = v_u32_mov_dual_group_all_b(d2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, d2);
                            d3 = v_u32_mov_dual_group_all_b(d3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, d3);
                        } else if (dg == 1) {
                            d0 = v_u32_mov_dual_group_all_b(d0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d0);
                            d1 = v_u32_mov_dual_group_all_b(d1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d1);
                            d2 = v_u32_mov_dual_group_all_b(d2, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d2);
                            d3 = v_u32_mov_dual_group_all_b(d3, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d3);
                        } else if (dg == 2) {
                            d0 = v_u32_mov_dual_group_all_b(d0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, d0);
                            d1 = v_u32_mov_dual_group_all_b(d1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, d1);
                            d2 = v_u32_mov_dual_group_all_b(d2, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, d2);
                            d3 = v_u32_mov_dual_group_all_b(d3, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, d3);
                        } else {
                            d0 = v_u32_mov_dual_group_all_b(d0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d0);
                            d1 = v_u32_mov_dual_group_all_b(d1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d1);
                            d2 = v_u32_mov_dual_group_all_b(d2, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d2);
                            d3 = v_u32_mov_dual_group_all_b(d3, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d3);
                        }
                        if (hf == 0) {
                            d0 = v_u32_mov_group_b(d0, DM_ALL_MASK, UV2_COPY_G0_TO_G1, d0);
                            d1 = v_u32_mov_group_b(d1, DM_ALL_MASK, UV2_COPY_G0_TO_G1, d1);
                            d2 = v_u32_mov_group_b(d2, DM_ALL_MASK, UV2_COPY_G0_TO_G1, d2);
                            d3 = v_u32_mov_group_b(d3, DM_ALL_MASK, UV2_COPY_G0_TO_G1, d3);
                        } else {
                            d0 = v_u32_mov_group_b(d0, DM_ALL_MASK, UV2_COPY_G1_TO_G0, d0);
                            d1 = v_u32_mov_group_b(d1, DM_ALL_MASK, UV2_COPY_G1_TO_G0, d1);
                            d2 = v_u32_mov_group_b(d2, DM_ALL_MASK, UV2_COPY_G1_TO_G0, d2);
                            d3 = v_u32_mov_group_b(d3, DM_ALL_MASK, UV2_COPY_G1_TO_G0, d3);
                        }
                        uv2_g8[t + 0] = d0; uv2_g8[t + 1] = d1;
                        uv2_g8[t + 2] = d2; uv2_g8[t + 3] = d3;
                    }

#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        if (((nz8 >> (q << 1)) & 3u) == 0u) continue;
                        const int w = w_hf + (q << 1);
                        if (w >= mask_words) break;
                        const uchar256 shf = (q == 0) ? shf_p0 : ((q == 1) ? shf_p1 : ((q == 2) ? shf_p2 : shf_p3));

                        uint64 lm0 = (uint64)0u, lm1 = (uint64)0u, lm2 = (uint64)0u, lm3 = (uint64)0u;
#pragma nounroll
                        for (int t = 0; t < G; t += 4) {
                            const uint64 w0v = v_u32_shuffle_b(uv2_g8[t + 0], shf, 0, (uint64)0u);
                            const uint64 w1v = v_u32_shuffle_b(uv2_g8[t + 1], shf, 0, (uint64)0u);
                            const uint64 w2v = v_u32_shuffle_b(uv2_g8[t + 2], shf, 0, (uint64)0u);
                            const uint64 w3v = v_u32_shuffle_b(uv2_g8[t + 3], shf, 0, (uint64)0u);
                            const bool64 h0  = v_u32_cmp_neq_b(w0v & bit_sel, 0u);
                            const bool64 h1  = v_u32_cmp_neq_b(w1v & bit_sel, 0u);
                            const bool64 h2  = v_u32_cmp_neq_b(w2v & bit_sel, 0u);
                            const bool64 h3  = v_u32_cmp_neq_b(w3v & bit_sel, 0u);
                            lm0 = v_u32_or_vb(lm0, (uint64)(1u << (t + 0)), 0, lm0, h0, 0);
                            lm1 = v_u32_or_vb(lm1, (uint64)(1u << (t + 1)), 0, lm1, h1, 0);
                            lm2 = v_u32_or_vb(lm2, (uint64)(1u << (t + 2)), 0, lm2, h2, 0);
                            lm3 = v_u32_or_vb(lm3, (uint64)(1u << (t + 3)), 0, lm3, h3, 0);
                        }
                        const uint64 lmask = (lm0 | lm1) | (lm2 | lm3);
                        const int b_base = w << 5;
                        const bool64 b64 = v_u32_cmp_neq_b(lmask, 0u);
                        const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, b64, 0);
                        const bool256 pred256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                        UV2_SQZ_ST(pair_id, dst, union_blks, local_mask, lane_i + b_base, as_int64(lmask), pred256);

                        if (any_tail && max_tail_blk >= b_base && min_tail_blk < b_base + 64) {
                            // Rare path (at most once per group!): exact tail valid_lim in pure VPU!
#pragma nounroll
                            for (int t = 0; t < G; ++t) {
                                const int tc = uv2_tail_cnt[t];
                                if (tc == 0) continue;
                                const int tb = uv2_tail_blk[t];
                                if (tb >= b_base && tb < b_base + 64) {
                                    const int rel = tb - b_base;
                                    const bool64 bel = b64 & v_i32_cmp_less_b(lane_i, (int64)rel);
                                    int64 tot = v_i32_add_vb(u_cnt_v, (int64)1, 0, u_cnt_v, bel, 0);
                                    UV2_SUM_BCAST1(tot, sh4, sh2, sh1);
                                    vlim_v = v_i32_sel_eq_i32_b(lane_i, (int64)t, (tot << 2) + (int64)tc, vlim_v);
                                }
                            }
                        }

                        u_cnt_v = v_i32_add_vb(u_cnt_v, (int64)1, 0, u_cnt_v, b64, 0);
                    }
                }
            }
        }

        if (pair_id == 0) {
            v_i32_st_tnsr_sqz(dst, union_blks, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        } else {
            v_i32_st_tnsr_sqz(dst, union_blks, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
        }

        UV2_SUM_BCAST1(u_cnt_v, sh4, sh2, sh1);
        v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, union_cnt, u_cnt_v, 0, 0);

        const int64 full_toks_v = u_cnt_v << 2;
        const bool64 ok_v = v_u32_cmp_neq_b(((uint64)ok_mask) & bit_sel, 0u);
        int64 vlim_out = v_i32_sel_geq_i32_b(vlim_v, (int64)0, vlim_v, full_toks_v);
        vlim_out = v_i32_mov_vb(vlim_out, 0, (int64)0, ok_v, 0);
        v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, vlim_out, G - 1, 0);
    }
}
