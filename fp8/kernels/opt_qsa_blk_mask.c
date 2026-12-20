// SPDX-License-Identifier: Apache-2.0
// Phase 6B Optimized Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B Sparse Compressed-4 Block Bitmask Builder (`opt_qsa_blk_mask.o`).
//
// Builds exact 1-bit-per-4-token-block bitmask `blk_mask I32 [mask_words, T]` (up to L_kv = 65,536!)
// from indexer `blk_ids I32 [512, T]` + `positions I32 [T]`, matching `qwen4_qsa_attn_dec_direct.c` bit-for-bit:
//   - Uses 8-way pipelined scalar pointer loads (eliminates 512x gen_addr + overlaps 8 loads in flight)
//     + 2 KiB SLM (`om_words[512]`) + coalesced 256B vector stores!
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0 blk_ids   I32 [512, T]        top-512 selected 4-token block IDs per query token
//   1 positions I32 [T]             logical query token positions
//   2 blk_mask  I32 [mask_words, T] output bitmask (<= 512 words = 65,536 tokens; lives in SRAM or HBM!)
// Scalar SRFs (1):
//   S0 int mask_words  (ceil(L_kv / 128), <= 512)
// Index space: dim 1 = r in [0 .. T) -> add_tpc(..., T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ unsigned int om_words[512];  // 2 KiB SLM -> covers up to 512 * 32 * 4 = 65,536 KV tokens!

#define OM_SET(B, NV, MB) do {                                            \
    if ((unsigned int)(B) < (unsigned int)(NV) && (B) < (MB)) {           \
        om_words[(B) >> 5] |= (1u << ((B) & 31));                         \
    }                                                                     \
} while (0)

void main(tensor blk_ids, tensor positions, tensor blk_mask, int mask_words) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    int mw = mask_words;
    if (mw <= 0) return;
    if (mw > 512) mw = 512;

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const int n_vec64 = (mw + 63) >> 6;
    const int rem64   = mw & 63;

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));

#pragma nounroll
        for (int w = 0; w < mw; ++w) {
            om_words[w] = 0u;
        }

        if (pos >= 0) {
            const int n_vis = (pos + 1) >> 2;
            const int max_blk = mw << 5;
            if (n_vis <= 512) {
                int last_blk = pos >> 2;
                if (last_blk >= max_blk) last_blk = max_blk - 1;
                const int full_w = (last_blk + 1) >> 5;
                const int rem_b  = (last_blk + 1) & 31;
#pragma nounroll
                for (int w = 0; w < full_w; ++w) {
                    om_words[w] = 0xffffffffu;
                }
                if (rem_b > 0 && full_w < mw) {
                    om_words[full_w] = (1u << rem_b) - 1u;
                }
            } else {
#pragma nounroll
                for (int i = 0; i < 512; i += 8) {
                    const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 0, r, 0, 0, 0}, blk_ids));
                    const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 1, r, 0, 0, 0}, blk_ids));
                    const int b2 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 2, r, 0, 0, 0}, blk_ids));
                    const int b3 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 3, r, 0, 0, 0}, blk_ids));
                    const int b4 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 4, r, 0, 0, 0}, blk_ids));
                    const int b5 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 5, r, 0, 0, 0}, blk_ids));
                    const int b6 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 6, r, 0, 0, 0}, blk_ids));
                    const int b7 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 7, r, 0, 0, 0}, blk_ids));
                    OM_SET(b0, n_vis, max_blk);
                    OM_SET(b1, n_vis, max_blk);
                    OM_SET(b2, n_vis, max_blk);
                    OM_SET(b3, n_vis, max_blk);
                    OM_SET(b4, n_vis, max_blk);
                    OM_SET(b5, n_vis, max_blk);
                    OM_SET(b6, n_vis, max_blk);
                    OM_SET(b7, n_vis, max_blk);
                }
                if (((pos + 1) & 3) != 0 && n_vis < max_blk) {
                    om_words[n_vis >> 5] |= (1u << (n_vis & 31));
                }
            }
        }

        for (int v = 0; v < n_vec64; ++v) {
            const int w0 = v << 6;
            const int cnt = (v + 1 == n_vec64 && rem64 > 0) ? rem64 : 64;
            int64 vec = (int64)0;
#pragma nounroll
            for (int k = 0; k < cnt; ++k) {
                const int val = (int)om_words[w0 + k];
                vec = v_i32_sel_eq_i32_b(lane_i, (int64)k, (int64)val, vec);
            }
            if (cnt == 64) {
                v_i32_st_tnsr((int5){w0, r, 0, 0, 0}, blk_mask, vec);
            } else {
                v_i32_st_tnsr_partial((int5){w0, r, 0, 0, 0}, blk_mask, vec, cnt - 1, 0);
            }
        }
    }
}
