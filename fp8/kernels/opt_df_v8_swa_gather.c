// SPDX-License-Identifier: Apache-2.0
// DFlash2 V8 Single-Launch 24-TPC Batched SWA K/V Gather (`opt_df_v8_swa_gather.o`).
//   Unwraps per-lane SWA-2048 ring K/V from 5D cache `[128, 2048, 2, 5, max_slots]` into contiguous 3D BGEMM
//   buffers `k_out, v_out BF16 [128, W, 2, B]` (`grp = bi*2 + kh`).
//   Skips HBM reads and writes exact zeros for `s >= n_copy` (prevents 0*NaN in MME bgemm_pv!).
//   Designed to overlap behind `qkv_proj` (L0) and `mlp_w13` (L1..L4) for ~0 us exposed time!
//   LUT-free, small_vlm = 1, < 32 KiB .text.
//
// Tensors (5 <= 16 TPC limit, dim 0 fastest):
//   0  k_cache BF16 [128, 2048, 2, 5, max_slots]
//   1  v_cache BF16 [128, 2048, 2, 5, max_slots]
//   2  meta    I32  [64, B]    (meta[0, bi] = ctx_len, meta[4, bi] = slot_id)
//   3  k_out   BF16 [128, W, 2, B]
//   4  v_out   BF16 [128, W, 2, B]
//
// Scalar SRFs (1):
//   S0 int layer_id (0..4)
//
// Grid: B * (W >> 5) items on 24 TPCs (32 tokens x 2 heads x K/V per item).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor k_cache, tensor v_cache, tensor meta, tensor k_out, tensor v_out, int layer_id) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W        = get_dim_size(k_out, 1);
    const int n_chunks = W >> 5;  // W in {256, 512, 1024, 2048} -> n_chunks in {8, 16, 32, 64}
    const bfloat128 zbf = (bfloat128)0;

    int cached_bi = -1;
    int base_pos  = 0;
    int n_copy    = 0;
    int sid       = 0;

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int bi = item / n_chunks;
        const int ch = item - bi * n_chunks;

        if (bi != cached_bi) {
            cached_bi = bi;
            int ctx_len = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, meta));
            sid         = s_i32_ld_g((__global__ int*)gen_addr((int5){4, bi, 0, 0, 0}, meta));
            if (ctx_len < 0) ctx_len = 0;
            if (W == 2048) {
                // Full-ring preservation: keep exact ring slot order [0..2047] (zero unwrap & bit-exact to serial!)
                base_pos = 0;
                n_copy   = (ctx_len < 2048) ? ctx_len : 2048;
            } else {
                base_pos = (ctx_len > W) ? (ctx_len - W) : 0;
                n_copy   = ctx_len - base_pos;
                if (n_copy > W) n_copy = W;
            }
        }

        const int s_beg = ch << 5;
        const int s_end = s_beg + 32;

        if (s_beg >= n_copy) {
            // Completely past valid context: zero both heads K & V without touching HBM!
#pragma nounroll
            for (int s = s_beg; s < s_end; s += 4) {
                v_bf16_st_tnsr((int5){0, s + 0, 0, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 1, 0, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 2, 0, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 3, 0, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 0, 1, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 1, 1, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 2, 1, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 3, 1, bi, 0}, k_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 0, 0, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 1, 0, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 2, 0, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 3, 0, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 0, 1, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 1, 1, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 2, 1, bi, 0}, v_out, zbf);
                v_bf16_st_tnsr((int5){0, s + 3, 1, bi, 0}, v_out, zbf);
            }
            continue;
        }

        const int r_beg = (base_pos + s_beg) & 2047;
        if (s_end <= n_copy && (r_beg + 32) <= 2048) {
            // Fast 4x-unrolled contiguous copy (no wrap, all 32 tokens valid)
#pragma nounroll
            for (int off = 0; off < 32; off += 4) {
                const int s  = s_beg + off;
                const int rs = r_beg + off;
                const bfloat128 k0a = v_bf16_ld_tnsr_b((int5){0, rs + 0, 0, layer_id, sid}, k_cache);
                const bfloat128 k0b = v_bf16_ld_tnsr_b((int5){0, rs + 1, 0, layer_id, sid}, k_cache);
                const bfloat128 k0c = v_bf16_ld_tnsr_b((int5){0, rs + 2, 0, layer_id, sid}, k_cache);
                const bfloat128 k0d = v_bf16_ld_tnsr_b((int5){0, rs + 3, 0, layer_id, sid}, k_cache);
                const bfloat128 k1a = v_bf16_ld_tnsr_b((int5){0, rs + 0, 1, layer_id, sid}, k_cache);
                const bfloat128 k1b = v_bf16_ld_tnsr_b((int5){0, rs + 1, 1, layer_id, sid}, k_cache);
                const bfloat128 k1c = v_bf16_ld_tnsr_b((int5){0, rs + 2, 1, layer_id, sid}, k_cache);
                const bfloat128 k1d = v_bf16_ld_tnsr_b((int5){0, rs + 3, 1, layer_id, sid}, k_cache);
                v_bf16_st_tnsr((int5){0, s + 0, 0, bi, 0}, k_out, k0a);
                v_bf16_st_tnsr((int5){0, s + 1, 0, bi, 0}, k_out, k0b);
                v_bf16_st_tnsr((int5){0, s + 2, 0, bi, 0}, k_out, k0c);
                v_bf16_st_tnsr((int5){0, s + 3, 0, bi, 0}, k_out, k0d);
                v_bf16_st_tnsr((int5){0, s + 0, 1, bi, 0}, k_out, k1a);
                v_bf16_st_tnsr((int5){0, s + 1, 1, bi, 0}, k_out, k1b);
                v_bf16_st_tnsr((int5){0, s + 2, 1, bi, 0}, k_out, k1c);
                v_bf16_st_tnsr((int5){0, s + 3, 1, bi, 0}, k_out, k1d);

                const bfloat128 v0a = v_bf16_ld_tnsr_b((int5){0, rs + 0, 0, layer_id, sid}, v_cache);
                const bfloat128 v0b = v_bf16_ld_tnsr_b((int5){0, rs + 1, 0, layer_id, sid}, v_cache);
                const bfloat128 v0c = v_bf16_ld_tnsr_b((int5){0, rs + 2, 0, layer_id, sid}, v_cache);
                const bfloat128 v0d = v_bf16_ld_tnsr_b((int5){0, rs + 3, 0, layer_id, sid}, v_cache);
                const bfloat128 v1a = v_bf16_ld_tnsr_b((int5){0, rs + 0, 1, layer_id, sid}, v_cache);
                const bfloat128 v1b = v_bf16_ld_tnsr_b((int5){0, rs + 1, 1, layer_id, sid}, v_cache);
                const bfloat128 v1c = v_bf16_ld_tnsr_b((int5){0, rs + 2, 1, layer_id, sid}, v_cache);
                const bfloat128 v1d = v_bf16_ld_tnsr_b((int5){0, rs + 3, 1, layer_id, sid}, v_cache);
                v_bf16_st_tnsr((int5){0, s + 0, 0, bi, 0}, v_out, v0a);
                v_bf16_st_tnsr((int5){0, s + 1, 0, bi, 0}, v_out, v0b);
                v_bf16_st_tnsr((int5){0, s + 2, 0, bi, 0}, v_out, v0c);
                v_bf16_st_tnsr((int5){0, s + 3, 0, bi, 0}, v_out, v0d);
                v_bf16_st_tnsr((int5){0, s + 0, 1, bi, 0}, v_out, v1a);
                v_bf16_st_tnsr((int5){0, s + 1, 1, bi, 0}, v_out, v1b);
                v_bf16_st_tnsr((int5){0, s + 2, 1, bi, 0}, v_out, v1c);
                v_bf16_st_tnsr((int5){0, s + 3, 1, bi, 0}, v_out, v1d);
            }
        } else {
            // Tail or ring-wrap chunk
            int rs = r_beg;
#pragma nounroll
            for (int s = s_beg; s < s_end; ++s) {
                if (s < n_copy) {
                    const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, rs, 0, layer_id, sid}, k_cache);
                    const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){0, rs, 1, layer_id, sid}, k_cache);
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, rs, 0, layer_id, sid}, v_cache);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, rs, 1, layer_id, sid}, v_cache);
                    v_bf16_st_tnsr((int5){0, s, 0, bi, 0}, k_out, k0);
                    v_bf16_st_tnsr((int5){0, s, 1, bi, 0}, k_out, k1);
                    v_bf16_st_tnsr((int5){0, s, 0, bi, 0}, v_out, v0);
                    v_bf16_st_tnsr((int5){0, s, 1, bi, 0}, v_out, v1);
                    rs = (rs + 1) & 2047;
                } else {
                    v_bf16_st_tnsr((int5){0, s, 0, bi, 0}, k_out, zbf);
                    v_bf16_st_tnsr((int5){0, s, 1, bi, 0}, k_out, zbf);
                    v_bf16_st_tnsr((int5){0, s, 0, bi, 0}, v_out, zbf);
                    v_bf16_st_tnsr((int5){0, s, 1, bi, 0}, v_out, zbf);
                }
            }
        }
    }
}
