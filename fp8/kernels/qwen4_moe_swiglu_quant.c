// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 24-TPC SRAM SwiGLU + Gaudi2-Safe FP8 Quant (for 2-pass GEMV Stage 1 A/B benchmark).
//
// Reads SRAM gu_f32 F32 [1024, S] (gate[0..511], up[512..1023]), computes SiLU(gate)*up,
// and quantizes per-slot to Gaudi2-safe FP8 (max=240.0) into SRAM h_f8 F8 [512, S], h_s F32 [1, S].
//
// Tensors (TPC dims, fastest first):
//   0  gu_f32  F32  [1024, S]
//   1  h_f8    F8   [512, S]
//   2  h_s     F32  [1, S]
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor gu_f32, tensor h_f8, tensor h_s, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int S = get_dim_size(h_f8, 1);
#pragma nounroll
    for (int sl = tid; sl < S; sl += n_tpcs) {
        const float64 g0 = v_f32_ld_tnsr_b((int5){0,   sl, 0, 0, 0}, gu_f32);
        const float64 g1 = v_f32_ld_tnsr_b((int5){64,  sl, 0, 0, 0}, gu_f32);
        const float64 g2 = v_f32_ld_tnsr_b((int5){128, sl, 0, 0, 0}, gu_f32);
        const float64 g3 = v_f32_ld_tnsr_b((int5){192, sl, 0, 0, 0}, gu_f32);
        const float64 u0 = v_f32_ld_tnsr_b((int5){512, sl, 0, 0, 0}, gu_f32);
        const float64 u1 = v_f32_ld_tnsr_b((int5){576, sl, 0, 0, 0}, gu_f32);
        const float64 u2 = v_f32_ld_tnsr_b((int5){640, sl, 0, 0, 0}, gu_f32);
        const float64 u3 = v_f32_ld_tnsr_b((int5){704, sl, 0, 0, 0}, gu_f32);
        float64 s0, s1, s2, s3;
        DM_SILU4_F32(g0, g1, g2, g3, s0, s1, s2, s3);
        const float64 h0 = s0 * u0;
        const float64 h1 = s1 * u1;
        const float64 h2 = s2 * u2;
        const float64 h3 = s3 * u3;

        const float64 g4 = v_f32_ld_tnsr_b((int5){256, sl, 0, 0, 0}, gu_f32);
        const float64 g5 = v_f32_ld_tnsr_b((int5){320, sl, 0, 0, 0}, gu_f32);
        const float64 g6 = v_f32_ld_tnsr_b((int5){384, sl, 0, 0, 0}, gu_f32);
        const float64 g7 = v_f32_ld_tnsr_b((int5){448, sl, 0, 0, 0}, gu_f32);
        const float64 u4 = v_f32_ld_tnsr_b((int5){768, sl, 0, 0, 0}, gu_f32);
        const float64 u5 = v_f32_ld_tnsr_b((int5){832, sl, 0, 0, 0}, gu_f32);
        const float64 u6 = v_f32_ld_tnsr_b((int5){896, sl, 0, 0, 0}, gu_f32);
        const float64 u7 = v_f32_ld_tnsr_b((int5){960, sl, 0, 0, 0}, gu_f32);
        float64 s4, s5, s6, s7;
        DM_SILU4_F32(g4, g5, g6, g7, s4, s5, s6, s7);
        const float64 h4 = s4 * u4;
        const float64 h5 = s5 * u5;
        const float64 h6 = s6 * u6;
        const float64 h7 = s7 * u7;

        const float64 m0 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)),
                                       v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3)));
        const float64 m1 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h4), v_f32_abs_b(h5)),
                                       v_f32_max_b(v_f32_abs_b(h6), v_f32_abs_b(h7)));
        const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
        const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
        const float64 inv_sc = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, sl, 0, 0, 0}, h_s, sc_p.v1, 0, 0);

        const float64 z0 = h0 * inv_sc, z1 = h1 * inv_sc, z2 = h2 * inv_sc, z3 = h3 * inv_sc;
        const float64 z4 = h4 * inv_sc, z5 = h5 * inv_sc, z6 = h6 * inv_sc, z7 = h7 * inv_sc;
        bfloat128 b0, b1, b2, b3;
        DM_F32_QUAD_TO_BF16_LINEAR(z0, z1, z2, z3, z4, z5, z6, z7, b0, b1, b2, b3);
        minifloat256 q0, q1;
        DM_BF16_QUAD_TO_F8_256(b0, b1, b2, b3, q0, q1);
        v_f8_st_tnsr((int5){0,   sl, 0, 0, 0}, h_f8, q0);
        v_f8_st_tnsr((int5){256, sl, 0, 0, 0}, h_f8, q1);
    }
}
