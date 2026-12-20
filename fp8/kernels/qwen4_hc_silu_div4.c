// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 HC Low-Rank Activation z_low = SiLU(down_out * 0.25f)
// with Optional Scaleless FP8 De-Scale (row_s * col_s_int) AND Optional Gaudi2-Safe FP8 Re-Quant.
//
// Exact Qwen4-35B-A3B math (HC_LOWRANK = 256, or any D % 256 == 0 <= 8192):
//   x[r, c]      = do_descale ? (fp32(down_out[r, c]) * (row_s[r] * scale_mult) * col_s_int[c])
//                             : (fp32(down_out[r, c]) * scale_mult)
//   y_bf16[r, c] = bf16(SiLU(x[r, c]))
//   If do_quant:
//     out_s[r]       = max(amax(|y_bf16[r, :]|), 1e-12f) / 240.0f
//     out_f8[r, c]   = fp8_e4m3_143_safe(clamp(fp32(y_bf16[r, c]) / out_s[r], -240, 240)) (no 0x80, < 0x78)
//
// Tensors (dim 0 fastest):
//   0 down_out   BF16 [D, T]    HC down-projection output (D = 256, or multiple of 256 <= 8192)
//   1 row_s      F32  [1, T]    optional activation row scale (unread if !(flags & 1))
//   2 col_s_int  F32  [D]       optional pre-interleaved [even64, odd64] weight scales (unread if !(flags & 1))
//   3 out_bf16   BF16 [D, T]    SiLU BF16 output (unwritten if flags & 4)
//   4 out_f8     F8   [D, T]    optional Gaudi2-safe FP8 output (unwritten if !(flags & 2))
//   5 out_s      F32  [1, T]    optional per-row FP8 scale (unwritten if !(flags & 2))
// Scalar SRFs:
//   S0 float scale_mult  (0.25f for Qwen4 HC_COUNT=4)
//   S1 int   flags       (bit 0: do_descale; bit 1: do_quant; bit 2: skip_bf16)
// Index space: dim 1 = row [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define HC_SILU_MAX_TILES 64  // D <= 8192 (16 KiB VLM, unused in D == 256 fast path!)

__local__ bfloat128 hc_silu_buf[HC_SILU_MAX_TILES];

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor down_out, tensor row_s, tensor col_s_int,
          tensor out_bf16, tensor out_f8, tensor out_s,
          float scale_mult, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(down_out, 0);
    const int do_descale = flags & 1;
    const int do_quant   = (flags >> 1) & 1;
    const int write_bf16 = ((flags >> 2) & 1) == 0;

    // Ultra-fast zero-VLM register-only path for D == 256 (exact Qwen4 HC_LOWRANK!).
    if (D == 256) {
        float64 cs0 = 1.0f, cs1 = 1.0f, cs2 = 1.0f, cs3 = 1.0f;
        if (do_descale) {
            cs0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, col_s_int);
            cs1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, col_s_int);
            cs2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, col_s_int);
            cs3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, col_s_int);
        }

        for (int r = start[1]; r < end[1]; ++r) {
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, down_out));
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out));

            float64 z0, z1, z2, z3;
            if (do_descale) {
                const float64 sa = v_broadcast_element_f32(
                    v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0) * scale_mult;
                z0 = p0.v1 * (cs0 * sa);
                z1 = p0.v2 * (cs1 * sa);
                z2 = p1.v1 * (cs2 * sa);
                z3 = p1.v2 * (cs3 * sa);
            } else {
                z0 = p0.v1 * scale_mult;
                z1 = p0.v2 * scale_mult;
                z2 = p1.v1 * scale_mult;
                z3 = p1.v2 * scale_mult;
            }

            float64 o0, o1, o2, o3;
            DM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3);

            float64_pair_t op0 = {o0, o1};
            float64_pair_t op1 = {o2, o3};
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(op0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(op1);

            if (write_bf16) {
                v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, out_bf16, b0);
                v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, b1);
            }
            if (do_quant) {
                const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                const float64 mx = v_f32_max_b(
                    v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)),
                    v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                const float64 amax = dm_row_max(mx);
                const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);
                const float64 inv = sc_p.v2;
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                    q0.v1 * inv, q0.v2 * inv, q1.v1 * inv, q1.v2 * inv));
                v_f8_st_tnsr((int5){0, r, 0, 0, 0}, out_f8, q);
            }
        }
        return;
    }

    // General path for D % 256 == 0 (D <= 8192).
    const int iv = D >> 8;
    for (int r = start[1]; r < end[1]; ++r) {
        float64 sa = scale_mult;
        if (do_descale) {
            sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0) * scale_mult;
        }
        bfloat128 m0 = (bfloat128)0, m1 = (bfloat128)0;

#pragma nounroll
        for (int k = 0; k < iv; ++k) {
            const int c0 = k << 8;
            const int c1 = c0 + 128;
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, down_out));
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, down_out));

            float64 z0, z1, z2, z3;
            if (do_descale) {
                z0 = p0.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, col_s_int) * sa);
                z1 = p0.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, col_s_int) * sa);
                z2 = p1.v1 * (v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, col_s_int) * sa);
                z3 = p1.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, col_s_int) * sa);
            } else {
                z0 = p0.v1 * sa;
                z1 = p0.v2 * sa;
                z2 = p1.v1 * sa;
                z3 = p1.v2 * sa;
            }

            float64 o0, o1, o2, o3;
            DM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3);
            float64_pair_t op0 = {o0, o1};
            float64_pair_t op1 = {o2, o3};
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(op0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(op1);

            if (write_bf16) {
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, b0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out_bf16, b1);
            }
            if (do_quant) {
                hc_silu_buf[k << 1]       = b0;
                hc_silu_buf[(k << 1) + 1] = b1;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(b1));
            }
        }

        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);
            const float64 inv = sc_p.v2;
#pragma nounroll
            for (int k = 0; k < iv; ++k) {
                const int c0 = k << 8;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(hc_silu_buf[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(hc_silu_buf[(k << 1) + 1]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out_f8, q);
            }
        }
    }
}
