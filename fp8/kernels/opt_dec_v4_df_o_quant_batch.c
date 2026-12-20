// SPDX-License-Identifier: Apache-2.0
// Decode-V4 24-TPC Batched MME SWA-2048 Finalize `(O_ctx + O_blk) * inv_l` -> BF16/FP8 (`opt_dec_v4_df_o_quant_batch.o`).
//   Replaces B separate 8-TPC launches (101.6 us/L @ B=8) with ONE 24-TPC launch (~9 us/L -> -460 us/5L!).
//   LUT-free (uses_hw_lut = 0), small_vlm = 1, < 32 KiB .text.
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 o_ctx   F32  [128, 128, B]  MME PV output [D=128, r=kh*64+q_idx*8+g, bi=0..B-1]
//   1 o_blk   F32  [128, 128, B]  Draft-block V output [D=128, r, bi]
//   2 invl_in F32  [128, B]       1/l_total per row [r, bi]
//   3 o_bf16  BF16 [2048, B*8]    output BF16 [H=2048, row = bi*8 + q_idx]
//   4 o_f8    F8   [2048, B*8]    output Gaudi2-safe FP8 (written if flags & 2)
//   5 o_sx    F32  [1, B*8]       contiguous per-row FP8 scale (written if flags & 2)
// Scalar SRFs (1):
//   S0 int flags (bit 0: write_bf16; bit 1: do_fp8)
// Index space: dim 1 = row in [0 .. B*8) -> add_tpc(..., B*8, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfob_buf[16];  // 4 KiB per token

static inline minifloat256 dfob_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}

void main(tensor o_ctx, tensor o_blk, tensor invl_in, tensor o_bf16, tensor o_f8, tensor o_sx, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_bf16 = flags & 1;
    const int do_fp8     = (flags >> 1) & 1;
    const int is_blk4    = (flags >> 2) & 1;
    const int use_bgemm  = (flags >> 3) & 1;

    for (int row = start[1]; row < end[1]; ++row) {
        const int bi    = is_blk4 ? (row >> 2) : (row >> 3);
        const int q_idx = is_blk4 ? (row & 3)  : (row & 7);
        float64 amax0 = 0.0f;
        float64 amax1 = 0.0f;
#pragma nounroll
        for (int kh = 0; kh < 2; ++kh) {
            const int grp    = use_bgemm ? ((bi << 1) | kh) : bi;
            const int r_base = use_bgemm ? (q_idx << 3) : ((kh << 6) + (q_idx << 3));
            const int h_base = kh << 3;
#pragma nounroll
            for (int g = 0; g < 8; g += 2) {
                const int ra = r_base + g;
                const int rb = ra + 1;
                const float64 ia = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){ra, grp, 0, 0, 0}, invl_in));
                const float64 ib = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){rb, grp, 0, 0, 0}, invl_in));

                const float64 a_lo = (v_f32_ld_tnsr_b((int5){ 0, ra, grp, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){ 0, ra, grp, 0, 0}, o_blk)) * ia;
                const float64 a_hi = (v_f32_ld_tnsr_b((int5){64, ra, grp, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){64, ra, grp, 0, 0}, o_blk)) * ia;
                const float64 b_lo = (v_f32_ld_tnsr_b((int5){ 0, rb, grp, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){ 0, rb, grp, 0, 0}, o_blk)) * ib;
                const float64 b_hi = (v_f32_ld_tnsr_b((int5){64, rb, grp, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){64, rb, grp, 0, 0}, o_blk)) * ib;

                const bfloat128 ba = dm_f32_pair_to_bf16_linear(a_lo, a_hi);
                const bfloat128 bb = dm_f32_pair_to_bf16_linear(b_lo, b_hi);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){(h_base + g)     << 7, row, 0, 0, 0}, o_bf16, ba);
                    v_bf16_st_tnsr((int5){(h_base + g + 1) << 7, row, 0, 0, 0}, o_bf16, bb);
                }
                if (do_fp8) {
                    dfob_buf[h_base + g]     = ba;
                    dfob_buf[h_base + g + 1] = bb;
                    const float64_pair_t qa = v_convert_bf16_to_f32_all_b(ba);
                    const float64_pair_t qb = v_convert_bf16_to_f32_all_b(bb);
                    amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(qa.v1), v_f32_abs_b(qa.v2)));
                    amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(qb.v1), v_f32_abs_b(qb.v2)));
                }
            }
        }
        if (do_fp8) {
            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, row, 0, 0, 0}, o_sx, sc_p.v1, 0, 0);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfob_buf[t]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfob_buf[t + 1]);
                v_f8_st_tnsr((int5){t << 7, row, 0, 0, 0}, o_f8, dfob_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
}
