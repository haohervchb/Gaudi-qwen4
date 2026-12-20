// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Fused HC Branch Mix + Dynamic Gaudi2-Safe FP8 Quant.
//
// Exact Qwen4-35B-A3B math (C = 4, H = 2048):
//   g[r, c, j] = do_descale ? (fp32(up_out[r, c*H + j]) * row_s[r] * col_s_int[c*H + j])
//                           : fp32(up_out[r, c*H + j])
//   u[r, j]    = bf16(0.25f * sum_{c=0..3} (sigmoid(g[r, c, j]) * fp32(x_norm[r, c*H + j])))
//   Writes u_bf16 [H, T] (unless flags & 4), AND if do_quant (flags & 2):
//     u_s[r]     = max(amax(|u[r, :]|), 1e-12f) / 240.0f
//     u_f8[r, j] = fp8_e4m3_143_safe(clamp(fp32(u[r, j]) / u_s[r], -240, 240))  (no 0x80, < 0x78)
//
// Optimized zero-branch hot loops (all flag checks hoisted outside the tile loop -> full VLIW pipelining!).
//
// Tensors (dim 0 fastest):
//   0 up_out     BF16 [4*H, T]   HC up-projection output (8192, T)
//   1 x_norm     BF16 [4*H, T]   grouped GemmaRMSNorm output (8192, T)
//   2 row_s      F32  [1, T]     optional scaleless FP8 row scale for up_out (unread if !(flags & 1))
//   3 col_s_int  F32  [4*H]      optional pre-interleaved weight scales for up_out (unread if !(flags & 1))
//   4 u_bf16     BF16 [H, T]     mixed block input BF16 (2048, T; unwritten if flags & 4)
//   5 u_f8       F8   [H, T]     optional Gaudi2-safe FP8 u (unwritten if !(flags & 2))
//   6 u_s        F32  [1, T]     optional per-row FP8 scale (unwritten if !(flags & 2))
// Scalar SRFs:
//   S0 int flags  (bit 0: do_descale; bit 1: do_quant; bit 2: skip_bf16)
// Index space: dim 1 = row [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define HC_MIX_MAX_TILES 32  // H <= 4096 (8 KiB VLM)

__local__ bfloat128 hc_mix_buf[HC_MIX_MAX_TILES];

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

// 4-way VPU-interleaved LUT-free FP32 sigmoid(z) = 1 / (1 + exp(-z)) (clamped [-80, 80], zero denormals).
#define Q4_SIGMOID4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                        \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -80.0f), 80.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -80.0f), 80.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -80.0f), 80.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -80.0f), 80.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_));                                     \
    const float64 d1_ = 1.0f + p1_ * (*((const float64*)&b1_));                                     \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_));                                     \
    const float64 d3_ = 1.0f + p3_ * (*((const float64*)&b3_));                                     \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    e0_ = e0_ + e0_ * (1.0f - d0_ * e0_); e1_ = e1_ + e1_ * (1.0f - d1_ * e1_);                     \
    e2_ = e2_ + e2_ * (1.0f - d2_ * e2_); e3_ = e3_ + e3_ * (1.0f - d3_ * e3_);                     \
    (o0) = e0_; (o1) = e1_; (o2) = e2_; (o3) = e3_;                                                 \
} while (0)

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor u_f8, tensor u_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int H = get_dim_size(up_out, 0) >> 2;  // 2048
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int tiles = H >> 7;                    // 16
    const int iv = tiles >> 1;                   // 8
    const int odd_tail = tiles & 1;

    const int do_descale = flags & 1;
    const int do_quant   = (flags >> 1) & 1;
    const int write_bf16 = ((flags >> 2) & 1) == 0;

    for (int r = start[1]; r < end[1]; ++r) {
        bfloat128 m0 = (bfloat128)0;

        // Hoist do_descale OUTSIDE inner tile loop -> ZERO jmpr inside the hot loop!
        if (do_descale) {
            const float64 sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
#pragma nounroll
            for (int t = 0; t < tiles; ++t) {
                const int c  = t << 7;
                const int c1 = H  + c;
                const int c2 = H2 + c;
                const int c3 = H3 + c;

                float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, up_out));
                float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, up_out));
                float64_pair_t u2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, up_out));
                float64_pair_t u3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, up_out));

                u0.v1 = u0.v1 * (v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, col_s_int) * sa);
                u0.v2 = u0.v2 * (v_f32_ld_tnsr_b((int5){c  + 64, 0, 0, 0, 0}, col_s_int) * sa);
                u1.v1 = u1.v1 * (v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, col_s_int) * sa);
                u1.v2 = u1.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, col_s_int) * sa);
                u2.v1 = u2.v1 * (v_f32_ld_tnsr_b((int5){c2,      0, 0, 0, 0}, col_s_int) * sa);
                u2.v2 = u2.v2 * (v_f32_ld_tnsr_b((int5){c2 + 64, 0, 0, 0, 0}, col_s_int) * sa);
                u3.v1 = u3.v1 * (v_f32_ld_tnsr_b((int5){c3,      0, 0, 0, 0}, col_s_int) * sa);
                u3.v2 = u3.v2 * (v_f32_ld_tnsr_b((int5){c3 + 64, 0, 0, 0, 0}, col_s_int) * sa);

                float64 se0, se1, se2, se3;
                float64 so0, so1, so2, so3;
                Q4_SIGMOID4_F32(u0.v1, u1.v1, u2.v1, u3.v1, se0, se1, se2, se3);
                Q4_SIGMOID4_F32(u0.v2, u1.v2, u2.v2, u3.v2, so0, so1, so2, so3);

                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, x_norm));
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_norm));
                const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, x_norm));
                const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, x_norm));

                float64_pair_t mp;
                mp.v1 = ((se0 * h0.v1 + se1 * h1.v1) + (se2 * h2.v1 + se3 * h3.v1)) * 0.25f;
                mp.v2 = ((so0 * h0.v2 + so1 * h1.v2) + (so2 * h2.v2 + so3 * h3.v2)) * 0.25f;

                const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
                hc_mix_buf[t] = mb;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb));
            }
        } else {
#pragma nounroll
            for (int t = 0; t < tiles; ++t) {
                const int c  = t << 7;
                const int c1 = H  + c;
                const int c2 = H2 + c;
                const int c3 = H3 + c;

                const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, up_out));
                const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, up_out));
                const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, up_out));
                const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, up_out));

                float64 se0, se1, se2, se3;
                float64 so0, so1, so2, so3;
                Q4_SIGMOID4_F32(u0.v1, u1.v1, u2.v1, u3.v1, se0, se1, se2, se3);
                Q4_SIGMOID4_F32(u0.v2, u1.v2, u2.v2, u3.v2, so0, so1, so2, so3);

                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, x_norm));
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_norm));
                const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c2, r, 0, 0, 0}, x_norm));
                const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c3, r, 0, 0, 0}, x_norm));

                float64_pair_t mp;
                mp.v1 = ((se0 * h0.v1 + se1 * h1.v1) + (se2 * h2.v1 + se3 * h3.v1)) * 0.25f;
                mp.v2 = ((so0 * h0.v2 + so1 * h1.v2) + (so2 * h2.v2 + so3 * h3.v2)) * 0.25f;

                const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
                hc_mix_buf[t] = mb;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb));
            }
        }

        if (write_bf16) {
#pragma nounroll
            for (int t = 0; t < tiles; t += 2) {
                const int c = t << 7;
                v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, u_bf16, hc_mix_buf[t]);
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, u_bf16, hc_mix_buf[t + 1]);
            }
        }

        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m0);
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc_p.v1, 0, 0);
            const float64 inv = sc_p.v2;

#pragma nounroll
            for (int k = 0; k < iv; ++k) {
                const int c0 = k << 8;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(hc_mix_buf[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(hc_mix_buf[(k << 1) + 1]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, u_f8, q);
            }
            if (odd_tail) {
                const int t = iv << 1;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(hc_mix_buf[t]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_lo128(
                    fa.v1 * inv, fa.v2 * inv));
                v_f8_st_tnsr_partial((int5){t << 7, r, 0, 0, 0}, u_f8, q, 127, 0);
            }
        }
    }
}
