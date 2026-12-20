// SPDX-License-Identifier: Apache-2.0
// Phase 6B Optimized Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-Dflash2 MME SWA-2048 Finalize `(O_ctx + O_blk) * inv_l` -> BF16 [2048, 8] + Fused Gaudi2-Safe FP8!
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 o_ctx   F32  [128, 128]   MME PV output [D=128, r = kh*64 + q_idx*8 + g]
//   1 o_blk   F32  [128, 128]   Draft-block V output from opt_df_mme_sm_blk [D=128, r]
//   2 invl_in F32  [128]        1/l_total per row r=0..127 (from opt_df_mme_sm_blk)
//   3 o_bf16  BF16 [2048, 8]    output BF16 [H=2048, q_idx=0..7]
//   4 o_f8    F8   [2048, 8]    output Gaudi2-safe FP8 (written if flags & 2)
//   5 o_sx    F32  [1, 8]       output per-token FP8 scale (written if flags & 2)
// Scalar SRFs (1):
//   S0 int flags (bit 0: write_bf16; bit 1: do_fp8)
// Index space: dim 1 = q_idx in [0 .. 8) -> add_tpc(..., 8, 8).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfo_buf[16];  // 4 KiB per token

static inline minifloat256 dfo_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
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

    for (int q_idx = start[1]; q_idx < end[1]; ++q_idx) {
        float64 amax0 = 0.0f;
        float64 amax1 = 0.0f;
#pragma nounroll
        for (int kh = 0; kh < 2; ++kh) {
            const int r_base = (kh << 6) + (q_idx << 3);
            const int h_base = kh << 3;
#pragma nounroll
            for (int g = 0; g < 8; g += 2) {
                const int ra = r_base + g;
                const int rb = ra + 1;
                const float64 ia = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){ra, 0, 0, 0, 0}, invl_in));
                const float64 ib = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){rb, 0, 0, 0, 0}, invl_in));

                const float64 a_lo = (v_f32_ld_tnsr_b((int5){ 0, ra, 0, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){ 0, ra, 0, 0, 0}, o_blk)) * ia;
                const float64 a_hi = (v_f32_ld_tnsr_b((int5){64, ra, 0, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){64, ra, 0, 0, 0}, o_blk)) * ia;
                const float64 b_lo = (v_f32_ld_tnsr_b((int5){ 0, rb, 0, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){ 0, rb, 0, 0, 0}, o_blk)) * ib;
                const float64 b_hi = (v_f32_ld_tnsr_b((int5){64, rb, 0, 0, 0}, o_ctx) + v_f32_ld_tnsr_b((int5){64, rb, 0, 0, 0}, o_blk)) * ib;

                const bfloat128 ba = dm_f32_pair_to_bf16_linear(a_lo, a_hi);
                const bfloat128 bb = dm_f32_pair_to_bf16_linear(b_lo, b_hi);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){(h_base + g)     << 7, q_idx, 0, 0, 0}, o_bf16, ba);
                    v_bf16_st_tnsr((int5){(h_base + g + 1) << 7, q_idx, 0, 0, 0}, o_bf16, bb);
                }
                if (do_fp8) {
                    dfo_buf[h_base + g]     = ba;
                    dfo_buf[h_base + g + 1] = bb;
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
            v_f32_st_tnsr_partial((int5){0, q_idx, 0, 0, 0}, o_sx, sc_p.v1, 0, 0);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfo_buf[t]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfo_buf[t + 1]);
                v_f8_st_tnsr((int5){t << 7, q_idx, 0, 0, 0}, o_f8, dfo_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
}
