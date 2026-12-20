// SPDX-License-Identifier: Apache-2.0
// Unlimited-Context (up to 1M+ tokens!) Union-Gather Direct-SCAL Gaudi2 TPC-C Kernel 1A:
//   Coalesced 256B-Vectorized Coarse Non-Zero Word Bitmap (`opt_qsa_ug_or.o`).
//
// Scans `blk_mask I32 [mask_words, T_chunk]` in 64-word (2048-block = 8192-token) coalesced 256B vector loads,
// bitwise-ORs all G tokens in VPU, packs the 64-bit non-zero word bitmap via 5-op pure-VPU reduction, and writes
// 256B-aligned 64-word chunks into `nz_bits I32 [nz_words, n_groups]` where
//   nz_words = align_up((mask_words + 31) / 32, 64)
//   (64 up to 256K, 128 up to 512K, 256 up to 1M tokens — 100% bit-identical when mask_words <= 2048!).
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0 blk_mask  I32 [mask_words, T_chunk]
//   1 positions I32 [T_chunk]
//   2 nz_bits   I32 [nz_words, n_groups]  bit (w & 31) of word (w >> 5) is 1 iff any valid token in group g has blk_mask[w] != 0
// Scalar SRFs (1):
//   S0 int G  (8, 16, or 32)
// Index space: dim 1 = g in [0 .. n_groups) -> add_tpc(..., n_groups, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int uor_pos_ok[32];

void main(tensor blk_mask, tensor positions, tensor nz_bits, int G) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mask_words = get_dim_size(blk_mask, 0);
    const int T_chunk    = get_dim_size(blk_mask, 1);
    const int nz_words   = get_dim_size(nz_bits, 0);

    const uint64 lanes_u = read_lane_id_4b_b();
    const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
    const uint64 lanes8  = lanes_u & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int tok_base = g * G;
        int n_tok = T_chunk - tok_base;
        if (n_tok > G) n_tok = G;
        if (n_tok < 0) n_tok = 0;

        int all_ok = (n_tok == G);
#pragma nounroll
        for (int t = 0; t < G; ++t) {
            int pos = -1;
            if (t < n_tok) {
                pos = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_base + t, 0, 0, 0, 0}, positions));
            }
            const int ok = (pos >= 0);
            uor_pos_ok[t] = ok;
            if (!ok) all_ok = 0;
        }

        int out_col = 0;
#pragma nounroll
        for (int w2048 = 0; w2048 < mask_words; w2048 += 2048, out_col += 64) {
            const int w_end = (w2048 + 2048 < mask_words) ? (w2048 + 2048) : mask_words;
            uint64 nz_out = (uint64)0u;

#pragma nounroll
            for (int w64 = w2048; w64 < w_end; w64 += 64) {
                const int rem_w = w_end - w64;
                uint64 or_vec = (uint64)0u;

                if (rem_w >= 64) {
                    if (all_ok) {
                        int t = 0;
#pragma nounroll
                        for (; t + 3 < G; t += 4) {
                            const uint64 v0 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 0, 0, 0, 0}, blk_mask);
                            const uint64 v1 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 1, 0, 0, 0}, blk_mask);
                            const uint64 v2 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 2, 0, 0, 0}, blk_mask);
                            const uint64 v3 = v_u32_ld_tnsr_b((int5){w64, tok_base + t + 3, 0, 0, 0}, blk_mask);
                            or_vec |= (v0 | v1) | (v2 | v3);
                        }
#pragma nounroll
                        for (; t < G; ++t) {
                            or_vec |= v_u32_ld_tnsr_b((int5){w64, tok_base + t, 0, 0, 0}, blk_mask);
                        }
                    } else {
#pragma nounroll
                        for (int t = 0; t < G; ++t) {
                            if (uor_pos_ok[t]) {
                                or_vec |= v_u32_ld_tnsr_b((int5){w64, tok_base + t, 0, 0, 0}, blk_mask);
                            }
                        }
                    }
                } else {
#pragma nounroll
                    for (int t = 0; t < G; ++t) {
                        if (uor_pos_ok[t]) {
                            or_vec |= v_u32_ld_tnsr_partial_b((int5){w64, tok_base + t, 0, 0, 0}, blk_mask, rem_w - 1, 0, 0, (uint64)0u);
                        }
                    }
                }

                // 5-op pure-VPU pack: lanes 0..31 = nz_lo, lanes 32..63 = nz_hi!
                const bool64 nz = v_u32_cmp_neq_b(or_vec, 0u);
                uint64 nm = v_u32_mov_vb(bit_sel, 0, (uint64)0u, nz, 0);
                nm |= v_u32_mov_dual_group_all_b(nm, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, nm);
                nm |= v_u32_mov_group_b(nm, DM_ALL_MASK, DM_SWAP_GRP, nm);
                nm |= v_u32_shuffle_b(nm, c4, 0, nm);
                nm |= v_u32_shuffle_b(nm, c2, 0, nm);
                nm |= v_u32_shuffle_b(nm, c1, 0, nm);

                const uint64 nm_lo = v_u32_mov_dual_group_all_b(nm, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, nm);
                const uint64 nm_hi = v_u32_mov_dual_group_all_b(nm, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, nm);
                const unsigned int idx0 = (unsigned int)((w64 - w2048) >> 5);
                nz_out = v_u32_sel_eq_u32_b(lanes_u, idx0,      nm_lo, nz_out);
                nz_out = v_u32_sel_eq_u32_b(lanes_u, idx0 + 1u, nm_hi, nz_out);
            }

            if (out_col + 64 <= nz_words) {
                v_u32_st_tnsr((int5){out_col, g, 0, 0, 0}, nz_bits, nz_out);
            } else if (out_col < nz_words) {
                v_u32_st_tnsr_partial((int5){out_col, g, 0, 0, 0}, nz_bits, nz_out, nz_words - out_col - 1, 0);
            }
        }

#pragma nounroll
        for (; out_col < nz_words; out_col += 64) {
            if (out_col + 64 <= nz_words) {
                v_u32_st_tnsr((int5){out_col, g, 0, 0, 0}, nz_bits, (uint64)0u);
            } else {
                v_u32_st_tnsr_partial((int5){out_col, g, 0, 0, 0}, nz_bits, (uint64)0u, nz_words - out_col - 1, 0);
            }
        }
    }
}
