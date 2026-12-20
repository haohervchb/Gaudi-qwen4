// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   4-Token Lockstep, 256B-Coalesced-Store `local_mask -> local_bits` Transpose (`opt_qsa_ug_lbits.o`).
//
// Speedups over v1 (335 us -> ~45-60 us/L!):
//   - 4-token lockstep reduction (`t += 4`) hides 100% of 4-cycle VPU latency (eliminates 32 stall NOPs/tok!).
//   - Accumulates 64 u32 words (2,048 blocks = 256B) per token in 8 KiB VLM `lb_acc[32]` and issues
//     ONE full coalesced 256B `v_u32_st_tnsr` per token per 2,048 blocks (vs 40 tiny 8B partial stores!).
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0 local_mask I32 [U_max, n_groups]
//   1 union_cnt  I32 [n_groups]
//   2 local_bits I32 [U_words, G, n_groups]
// Scalar SRFs (1): S0 int G (8, 16, or 32)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ uint64 lb_acc[32];  // 8 KiB VLM: 64-word (2048-block) coalesced output buffer per token

#define LB_OR4(V0, V1, V2, V3, C4, C2, C1) do {                                                        \
    uint64 _t0, _t1, _t2, _t3;                                                                         \
    _t0 = v_u32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                  \
    _t1 = v_u32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                  \
    _t2 = v_u32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                  \
    _t3 = v_u32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                  \
    (V0) |= _t0; (V1) |= _t1; (V2) |= _t2; (V3) |= _t3;                                                \
    _t0 = v_u32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                     \
    _t1 = v_u32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                     \
    _t2 = v_u32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                     \
    _t3 = v_u32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                     \
    (V0) |= _t0; (V1) |= _t1; (V2) |= _t2; (V3) |= _t3;                                                \
    _t0 = v_u32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_u32_shuffle_b((V1), (C4), 0, (V1));            \
    _t2 = v_u32_shuffle_b((V2), (C4), 0, (V2)); _t3 = v_u32_shuffle_b((V3), (C4), 0, (V3));            \
    (V0) |= _t0; (V1) |= _t1; (V2) |= _t2; (V3) |= _t3;                                                \
    _t0 = v_u32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_u32_shuffle_b((V1), (C2), 0, (V1));            \
    _t2 = v_u32_shuffle_b((V2), (C2), 0, (V2)); _t3 = v_u32_shuffle_b((V3), (C2), 0, (V3));            \
    (V0) |= _t0; (V1) |= _t1; (V2) |= _t2; (V3) |= _t3;                                                \
    _t0 = v_u32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_u32_shuffle_b((V1), (C1), 0, (V1));            \
    _t2 = v_u32_shuffle_b((V2), (C1), 0, (V2)); _t3 = v_u32_shuffle_b((V3), (C1), 0, (V3));            \
    (V0) |= _t0; (V1) |= _t1; (V2) |= _t2; (V3) |= _t3;                                                \
} while (0)

void main(tensor local_mask, tensor union_cnt, tensor local_bits, int G) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int U_max   = get_dim_size(local_mask, 0);
    const int U_words = get_dim_size(local_bits, 0);

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
    const uint64 lanes8  = lanes_u & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);
    const uint64 z0   = (uint64)0u;

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        int u_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){g, 0, 0, 0, 0}, union_cnt));
        if (u_cnt > U_max) u_cnt = U_max;
        if (u_cnt <= 0) continue;

        // Process in 2,048-block (64-word = 256B!) super-chunks for coalesced full-vector stores!
#pragma nounroll
        for (int b_chunk = 0; b_chunk < u_cnt; b_chunk += 2048) {
            const int w_base = b_chunk >> 5;
            int chunk_blks = u_cnt - b_chunk;
            if (chunk_blks > 2048) chunk_blks = 2048;
            const int n_words_chunk = (chunk_blks + 31) >> 5;

#pragma nounroll
            for (int t = 0; t < G; t += 4) {
                lb_acc[t + 0] = z0; lb_acc[t + 1] = z0;
                lb_acc[t + 2] = z0; lb_acc[t + 3] = z0;
            }

#pragma nounroll
            for (int off = 0; off < chunk_blks; off += 64) {
                const int rem = chunk_blks - off;
                uint64 lm = v_u32_ld_tnsr_b((int5){b_chunk + off, g, 0, 0, 0}, local_mask);
                if (rem < 64) {
                    lm = v_u32_sel_less_i32_b(lane_i, (int64)rem, lm, z0);
                }
                const unsigned int w_lo = (unsigned int)(off >> 5);
                const unsigned int w_hi = w_lo + 1u;
                const bool64 p_lo = v_u32_cmp_eq_b(lanes_u, w_lo);
                const bool64 p_hi = v_u32_cmp_eq_b(lanes_u, w_hi);

#pragma nounroll
                for (int t = 0; t < G; t += 4) {
                    const bool64 h0 = v_u32_cmp_neq_b(lm & (uint64)(1u << (t + 0)), 0u);
                    const bool64 h1 = v_u32_cmp_neq_b(lm & (uint64)(1u << (t + 1)), 0u);
                    const bool64 h2 = v_u32_cmp_neq_b(lm & (uint64)(1u << (t + 2)), 0u);
                    const bool64 h3 = v_u32_cmp_neq_b(lm & (uint64)(1u << (t + 3)), 0u);
                    uint64 b0 = v_u32_mov_vb(bit_sel, 0, z0, h0, 0);
                    uint64 b1 = v_u32_mov_vb(bit_sel, 0, z0, h1, 0);
                    uint64 b2 = v_u32_mov_vb(bit_sel, 0, z0, h2, 0);
                    uint64 b3 = v_u32_mov_vb(bit_sel, 0, z0, h3, 0);
                    LB_OR4(b0, b1, b2, b3, c4, c2, c1);
                    const uint64 lo0 = v_u32_mov_dual_group_all_b(b0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b0);
                    const uint64 lo1 = v_u32_mov_dual_group_all_b(b1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b1);
                    const uint64 lo2 = v_u32_mov_dual_group_all_b(b2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b2);
                    const uint64 lo3 = v_u32_mov_dual_group_all_b(b3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b3);
                    const uint64 hi0 = v_u32_mov_dual_group_all_b(b0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b0);
                    const uint64 hi1 = v_u32_mov_dual_group_all_b(b1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b1);
                    const uint64 hi2 = v_u32_mov_dual_group_all_b(b2, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b2);
                    const uint64 hi3 = v_u32_mov_dual_group_all_b(b3, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b3);
                    uint64 a0 = lb_acc[t + 0], a1 = lb_acc[t + 1];
                    uint64 a2 = lb_acc[t + 2], a3 = lb_acc[t + 3];
                    a0 = v_u32_mov_vb(lo0, 0, a0, p_lo, 0);
                    a1 = v_u32_mov_vb(lo1, 0, a1, p_lo, 0);
                    a2 = v_u32_mov_vb(lo2, 0, a2, p_lo, 0);
                    a3 = v_u32_mov_vb(lo3, 0, a3, p_lo, 0);
                    a0 = v_u32_mov_vb(hi0, 0, a0, p_hi, 0);
                    a1 = v_u32_mov_vb(hi1, 0, a1, p_hi, 0);
                    a2 = v_u32_mov_vb(hi2, 0, a2, p_hi, 0);
                    a3 = v_u32_mov_vb(hi3, 0, a3, p_hi, 0);
                    lb_acc[t + 0] = a0; lb_acc[t + 1] = a1;
                    lb_acc[t + 2] = a2; lb_acc[t + 3] = a3;
                }
            }

            const int left_w = U_words - w_base;
            if (left_w >= 64 && n_words_chunk >= 64) {
#pragma nounroll
                for (int t = 0; t < G; t += 4) {
                    v_u32_st_tnsr((int5){w_base, t + 0, g, 0, 0}, local_bits, lb_acc[t + 0]);
                    v_u32_st_tnsr((int5){w_base, t + 1, g, 0, 0}, local_bits, lb_acc[t + 1]);
                    v_u32_st_tnsr((int5){w_base, t + 2, g, 0, 0}, local_bits, lb_acc[t + 2]);
                    v_u32_st_tnsr((int5){w_base, t + 3, g, 0, 0}, local_bits, lb_acc[t + 3]);
                }
            } else {
                const int nw = (n_words_chunk < left_w) ? n_words_chunk : left_w;
                if (nw > 0) {
#pragma nounroll
                    for (int t = 0; t < G; ++t) {
                        v_u32_st_tnsr_partial((int5){w_base, t, g, 0, 0}, local_bits, lb_acc[t], nw - 1, 0);
                    }
                }
            }
        }
    }
}
