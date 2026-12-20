// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Fast Per-Row BF16 -> Gaudi2-Safe FP8 Quantization
// with Optional Scaleless FP8 De-Scale (row_s * col_s_int) and Optional BF16 Output.
//
// Exact math (D % 128 == 0; fast single-load VLM path for D <= 12288, 2-pass fallback for D > 12288):
//   1. x[r, c] = do_descale ? bf16(fp32(x_in[r, c]) * in_row_s[r] * in_col_s[c]) : x_in[r, c]
//      (written to out_bf16 iff flags & 2)
//   2. amax[r] = max_c |x[r, c]|
//      out_s[r] = use_pow2 ? pow2_scale(amax[r]) : max(amax[r], 1e-12f) / 240.0f
//   3. out_f8[r, c] = fp8_e4m3_143_safe(clamp(fp32(x[r, c]) / out_s[r], -240, 240))
//      Guaranteed Gaudi2-safe: (u8 & 0x7F) < 0x78 and ZERO 0x80 (-0.0) bytes!
//
// Tensors (dim 0 fastest):
//   0 x_in       BF16 [D, T]   input rows (D % 128 == 0; covers 128..12288 in VLM & any larger D)
//   1 in_row_s   F32  [1, T]   optional input row scale (unread if !(flags & 1))
//   2 in_col_s   F32  [D]      optional pre-interleaved [even64, odd64] col scales (unread if !(flags & 1))
//   3 out_bf16   BF16 [D, T]   optional BF16 output (written iff flags & 2)
//   4 out_f8     F8   [D, T]   Gaudi2-safe FP8 quantized output
//   5 out_s      F32  [1, T]   per-row F32 quantization scale
// Scalar SRFs:
//   S0 int flags  (bit 0: do_descale; bit 1: write_bf16; bit 2: use_pow2 [0=linear max=240, 1=pow2])
// Index space: dim 1 = row [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define QF8_MAX_VLM_TILES 96  // 96 * 128 = 12288 BF16 = 24 KiB VLM (covers GDN QKVZ=12288!)

__local__ bfloat128 qf8_buf[QF8_MAX_VLM_TILES];

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor x_in, tensor in_row_s, tensor in_col_s,
          tensor out_bf16, tensor out_f8, tensor out_s,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(x_in, 0);
    const int nt128 = D >> 7;
    const int iv = nt128 >> 1;
    const int odd_tail = nt128 & 1;

    const int do_descale = flags & 1;
    const int write_bf16 = (flags >> 1) & 1;
    const int use_pow2   = (flags >> 2) & 1;
    const int use_vlm    = (nt128 <= QF8_MAX_VLM_TILES);

    for (int r = start[1]; r < end[1]; ++r) {
        float64 sa = 1.0f;
        if (do_descale) {
            sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in_row_s), 0);
        }

        bfloat128 m0 = (bfloat128)0, m1 = (bfloat128)0;
        bfloat128 m2 = (bfloat128)0, m3 = (bfloat128)0;

        // Pass 1: Load (+ optional descale), compute row absmax, and cache in VLM if D <= 12288.
        if (!do_descale) {
            int t = 0;
#pragma nounroll
            for (; t + 3 < nt128; t += 4) {
                const int c0 = t << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, x_in);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, x_in);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c0 + 256, r, 0, 0, 0}, x_in);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c0 + 384, r, 0, 0, 0}, x_in);
                if (use_vlm) {
                    qf8_buf[t]     = b0;
                    qf8_buf[t + 1] = b1;
                    qf8_buf[t + 2] = b2;
                    qf8_buf[t + 3] = b3;
                }
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, out_bf16, b0);
                    v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, out_bf16, b1);
                    v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, out_bf16, b2);
                    v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, out_bf16, b3);
                }
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(b1));
                m2 = v_bf16_max_b(m2, v_bf16_abs_b(b2));
                m3 = v_bf16_max_b(m3, v_bf16_abs_b(b3));
            }
#pragma nounroll
            for (; t < nt128; ++t) {
                const int c0 = t << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_in);
                if (use_vlm) qf8_buf[t] = b0;
                if (write_bf16) v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, b0);
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
            }
        } else {
            int t = 0;
#pragma nounroll
            for (; t + 1 < nt128; t += 2) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_in));
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_in));
                f0.v1 = f0.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in_col_s) * sa);
                f0.v2 = f0.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in_col_s) * sa);
                f1.v1 = f1.v1 * (v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, in_col_s) * sa);
                f1.v2 = f1.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, in_col_s) * sa);
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
                if (use_vlm) {
                    qf8_buf[t]     = b0;
                    qf8_buf[t + 1] = b1;
                }
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, b0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out_bf16, b1);
                }
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(b1));
            }
            if (odd_tail) {
                const int c0 = t << 7;
                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_in));
                f0.v1 = f0.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in_col_s) * sa);
                f0.v2 = f0.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in_col_s) * sa);
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                if (use_vlm) qf8_buf[t] = b0;
                if (write_bf16) v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, b0);
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
            }
        }

        const bfloat128 mb = v_bf16_max_b(v_bf16_max_b(m0, m1), v_bf16_max_b(m2, m3));
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
        const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
        const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 inv = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);

        // Pass 2: Quantize to Gaudi2-safe FP8 (max=240.0, no 0x80).
        if (use_vlm) {
#pragma nounroll
            for (int k = 0; k < iv; ++k) {
                const int c0 = k << 8;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(qf8_buf[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(qf8_buf[(k << 1) + 1]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out_f8, q);
            }
            if (odd_tail) {
                const int t = iv << 1;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(qf8_buf[t]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_lo128(
                    fa.v1 * inv, fa.v2 * inv));
                v_f8_st_tnsr_partial((int5){t << 7, r, 0, 0, 0}, out_f8, q, 127, 0);
            }
        } else {
            const float64 sa_inv = do_descale ? (sa * inv) : inv;
#pragma nounroll
            for (int k = 0; k < iv; ++k) {
                const int c0 = k << 8;
                const int c1 = c0 + 128;
                float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_in));
                float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_in));
                if (do_descale) {
                    fa.v1 = fa.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in_col_s) * sa_inv);
                    fa.v2 = fa.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in_col_s) * sa_inv);
                    fb.v1 = fb.v1 * (v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, in_col_s) * sa_inv);
                    fb.v2 = fb.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, in_col_s) * sa_inv);
                } else {
                    fa.v1 = fa.v1 * sa_inv; fa.v2 = fa.v2 * sa_inv;
                    fb.v1 = fb.v1 * sa_inv; fb.v2 = fb.v2 * sa_inv;
                }
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(fa.v1, fa.v2, fb.v1, fb.v2));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out_f8, q);
            }
            if (odd_tail) {
                const int c0 = (iv << 1) << 7;
                float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_in));
                if (do_descale) {
                    fa.v1 = fa.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, in_col_s) * sa_inv);
                    fa.v2 = fa.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, in_col_s) * sa_inv);
                } else {
                    fa.v1 = fa.v1 * sa_inv; fa.v2 = fa.v2 * sa_inv;
                }
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_lo128(fa.v1, fa.v2));
                v_f8_st_tnsr_partial((int5){c0, r, 0, 0, 0}, out_f8, q, 127, 0);
            }
        }
    }
}
