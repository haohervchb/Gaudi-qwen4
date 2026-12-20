// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P5 helper):
//   Ultra-Fast 1-Pass 8x-Parallel BF16 -> Dynamic Gaudi2-Safe FP8 Quantizer using precomputed `tile_amax[16, T]`!
//   Grid: 8 * T items (item = r * 8 + blk; blk in 0..7 owns 256 elems = 1x 256B-aligned FP8 store!).
//   ~1.0 us total (and 0.0 us on MoE critical path when overlapped with router_bf16 + sh_w13_bf16!).
//
// Tensors (4, dim 0 fastest):
//   0 u_bf16      BF16 [2048, T]
//   1 tile_amax   F32  [64, T]    (lanes 0..15 hold per-128-tile amax from opt_dec_v2_hc_silu_up_mix)
//   2 u_f8        F8   [2048, T]
//   3 u_s         F32  [64, T]
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor u_bf16, tensor tile_amax, tensor u_f8, tensor u_s) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    int prev_r = -1;
    float64 inv = 1.0f;
    float64 sc  = 1.0f;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r   = item >> 3;
        const int blk = item & 7;
        const int c   = blk << 8;

        if (r != prev_r) {
            float64 m0 = v_f32_ld_tnsr_b((int5){0,  0, r, 0, 0}, tile_amax);
            float64 m1 = v_f32_ld_tnsr_b((int5){0,  1, r, 0, 0}, tile_amax);
            float64 m2 = v_f32_ld_tnsr_b((int5){0,  2, r, 0, 0}, tile_amax);
            float64 m3 = v_f32_ld_tnsr_b((int5){0,  3, r, 0, 0}, tile_amax);
#pragma clang loop unroll(disable)
            for (int t = 4; t < 16; t += 4) {
                m0 = v_f32_max_b(m0, v_f32_ld_tnsr_b((int5){0, t + 0, r, 0, 0}, tile_amax));
                m1 = v_f32_max_b(m1, v_f32_ld_tnsr_b((int5){0, t + 1, r, 0, 0}, tile_amax));
                m2 = v_f32_max_b(m2, v_f32_ld_tnsr_b((int5){0, t + 2, r, 0, 0}, tile_amax));
                m3 = v_f32_max_b(m3, v_f32_ld_tnsr_b((int5){0, t + 3, r, 0, 0}, tile_amax));
            }
            const float64 amax = v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            sc  = sc_p.v1;
            inv = sc_p.v2;
            prev_r = r;
        }
        if (blk == 0) {
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc, 0, 0);
        }

        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, u_bf16));
        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, u_bf16));
        const minifloat256 q = dm_f32_interleaved_to_f8_256(fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv);
        const uchar256 qu = *((const uchar256*)&q);
        const uchar256 qc = v_u8_sel_eq_u8_b(qu, (unsigned char)0x80u, (unsigned char)0x00u, qu);
        v_f8_st_tnsr((int5){c, r, 0, 0, 0}, u_f8, *((const minifloat256*)&qc));
    }
}
