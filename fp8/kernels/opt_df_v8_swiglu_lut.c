// SPDX-License-Identifier: Apache-2.0
// DFlash2 V8 Fast 4x-Unrolled BF16 VRF-Shuffle LUT MLP SwiGLU (`opt_df_v8_swiglu_lut.o`).
//   Uses 6-op `Q4_BF16_SIG6_4` (from `qwen4_bf16_lut_w2.h`, MLP SwiGLU ONLY!) processing 512 elements per iteration
//   (4x-unrolled, 0 RAW stalls) + optional FP8 dequant + BF16 / Gaudi2-safe FP8 quant.
//   Drop-in ABI match for `qwen4_df_swiglu.o` (6 tensors, 3 SRFs) -> usable by BOTH C=1 and Batched DFlash2!
//   LUT-free (uses_hw_lut = 0, VRF shuffle), small_vlm = 1 (12 KiB VLM), < 32 KiB .text.
//
// Tensors (6, dim 0 fastest):
//   0 in_gu    BF16 [2*I, R]    (I = 6144 -> 12288)
//   1 dq_sx    F32  [1, R]
//   2 dq_sw    F32  [2*I]       (pre-interleaved s_int)
//   3 out_bf16 BF16 [I, R]
//   4 out_f8   F8   [I, R]
//   5 out_sx   F32  [1, R]
//
// SRFs (3):
//   S0 p0 (unused), S1 p1 (unused), S2 flags (bit 0: fold_dq, bit 1: write_bf16, bit 2: do_fp8)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

__local__ bfloat128 dfsl_buf[48];  // 48 * 128 BF16 = 6144 elems = 12 KiB VLM (small_vlm = 1!)

static inline minifloat256 dfsl_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}

static inline bfloat128 dfsl_ld_dq_bf16(int c, int r, float64 xs, tensor in_gu, tensor dq_sw) {
    float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in_gu));
    p.v1 *= xs * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, dq_sw);
    p.v2 *= xs * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, dq_sw);
    return v_convert_f32_to_bf16_all_b(p);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
          int p0, int p1, int flags) {
    (void)p0; (void)p1;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int fold_dq    = flags & 1;
    const int write_bf16 = (flags >> 1) & 1;
    const int do_fp8     = (flags >> 2) & 1;
    const int I          = get_dim_size(t0, 0) >> 1;  // 6144
    const int N512       = I >> 9;                    // 12

    bfloat128 tc0, tc1;
    Q4_BF16_SIG6_INIT(tc0, tc1);
    const bfloat128 k272 = (bf16)272.0f;

    for (int r = start[1]; r < end[1]; ++r) {
        bfloat128 mx0 = (bf16)0.0f, mx1 = (bf16)0.0f;
        float64 xs = 1.0f;
        if (fold_dq) {
            xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, t1));
        }

#pragma nounroll
        for (int q = 0; q < N512; ++q) {
            const int c0 = q << 9;
            const int idx = q << 2;
            bfloat128 g0, g1, g2, g3, u0, u1, u2, u3;
            if (fold_dq) {
                g0 = dfsl_ld_dq_bf16(c0 +   0, r, xs, t0, t2);
                g1 = dfsl_ld_dq_bf16(c0 + 128, r, xs, t0, t2);
                g2 = dfsl_ld_dq_bf16(c0 + 256, r, xs, t0, t2);
                g3 = dfsl_ld_dq_bf16(c0 + 384, r, xs, t0, t2);
                u0 = dfsl_ld_dq_bf16(I + c0 +   0, r, xs, t0, t2);
                u1 = dfsl_ld_dq_bf16(I + c0 + 128, r, xs, t0, t2);
                u2 = dfsl_ld_dq_bf16(I + c0 + 256, r, xs, t0, t2);
                u3 = dfsl_ld_dq_bf16(I + c0 + 384, r, xs, t0, t2);
            } else {
                g0 = v_bf16_ld_tnsr_b((int5){c0 +   0, r, 0, 0, 0}, t0);
                g1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, t0);
                g2 = v_bf16_ld_tnsr_b((int5){c0 + 256, r, 0, 0, 0}, t0);
                g3 = v_bf16_ld_tnsr_b((int5){c0 + 384, r, 0, 0, 0}, t0);
                u0 = v_bf16_ld_tnsr_b((int5){I + c0 +   0, r, 0, 0, 0}, t0);
                u1 = v_bf16_ld_tnsr_b((int5){I + c0 + 128, r, 0, 0, 0}, t0);
                u2 = v_bf16_ld_tnsr_b((int5){I + c0 + 256, r, 0, 0, 0}, t0);
                u3 = v_bf16_ld_tnsr_b((int5){I + c0 + 384, r, 0, 0, 0}, t0);
            }

            bfloat128 s0, s1, s2, s3;
            Q4_BF16_SIG6_4(g0, g1, g2, g3, tc0, tc1, k272, s0, s1, s2, s3);

            const bfloat128 b0 = v_bf16_mul_b(v_bf16_mul_b(g0, s0), u0);
            const bfloat128 b1 = v_bf16_mul_b(v_bf16_mul_b(g1, s1), u1);
            const bfloat128 b2 = v_bf16_mul_b(v_bf16_mul_b(g2, s2), u2);
            const bfloat128 b3 = v_bf16_mul_b(v_bf16_mul_b(g3, s3), u3);

            if (write_bf16) {
                v_bf16_st_tnsr((int5){c0 +   0, r, 0, 0, 0}, t3, b0);
                v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, t3, b1);
                v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, t3, b2);
                v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, t3, b3);
            }
            if (do_fp8) {
                dfsl_buf[idx + 0] = b0;
                dfsl_buf[idx + 1] = b1;
                dfsl_buf[idx + 2] = b2;
                dfsl_buf[idx + 3] = b3;
                mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1)));
                mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(b2), v_bf16_abs_b(b3)));
            }
        }

        if (do_fp8) {
            const float64_pair_t mxp = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 amax = dm_row_max(v_f32_max_b(mxp.v1, mxp.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t5, sc_p.v1, 0, 0);
#pragma nounroll
            for (int q = 0; q < (N512 << 1); ++q) {
                const int idx = q << 1;
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfsl_buf[idx]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfsl_buf[idx + 1]);
                v_f8_st_tnsr((int5){q << 8, r, 0, 0, 0}, t4, dfsl_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
}
