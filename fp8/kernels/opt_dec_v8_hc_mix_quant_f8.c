// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: Single-Launch Row-Parallel FP8-Descale HC Mix + Dynamic Gaudi2-Safe FP8 Quant!
//
// Replaces 2-launch `hc_mix_t8 (16*T)` + SOB + `quant_u_f8 (8*T)` across all 80 HC blocks + final_hc
// for `T_total >= 16` (B=4/8/16):
//   - Eliminates 81 TPC launches + 81 SOB barriers per decode step!
//   - Eliminates 15/16 of `dm_row_max` reductions + 100% of `tile_amax` SRAM write/read + 100% of `u_bf16` re-reads!
//   - Keeps `col_s_int` (32 KiB) L1D-resident across rows handled by each TPC core!
//   - 100.000% BIT-EXACT to `opt_dec_v2_hc_mix_t8` + `opt_dec_v2_quant_u_f8`!
//
// Tensors (7, dim 0 fastest):
//   0 up_out     BF16 [8192, R_mme]
//   1 x_norm     BF16 [8192, R_mme]
//   2 row_s      F32  [64,   R_mme]  (z_low_s per row)
//   3 col_s_int  F32  [8192]         (hc_up interleaved col scales)
//   4 u_bf16     BF16 [2048, R_mme]
//   5 u_f8       F8   [2048, R_mme]
//   6 u_s        F32  [64,   R_mme]
// SRFs (1): S0 int flags (bit 0: do_descale; bit 1: do_quant; bit 2: skip_bf16; bit 3: use_bf16_lut)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

__local__ bfloat128 v8hm_buf[16];  // 4 KiB VLM (H = 2048)

static inline minifloat256 v8hm_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define V8HM_SIG4_SC(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -80.0f), 80.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -80.0f), 80.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -80.0f), 80.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -80.0f), 80.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
    float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_)), d1_ = 1.0f + p1_ * (*((const float64*)&b1_)); \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_)), d3_ = 1.0f + p3_ * (*((const float64*)&b3_)); \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    (o0) = e0_ * (2.0f - d0_ * e0_); (o1) = e1_ * (2.0f - d1_ * e1_);                               \
    (o2) = e2_ * (2.0f - d2_ * e2_); (o3) = e3_ * (2.0f - d3_ * e3_);                               \
} while (0)

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor u_f8, tensor u_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_descale = flags & 1;
    const int do_quant   = (flags >> 1) & 1;
    const int write_bf16 = ((flags >> 2) & 1) == 0;
    const int use_lut    = (flags >> 3) & 1;

    bfloat128 sig_tc0 = (bfloat128)0, sig_tc1 = (bfloat128)0;
    if (use_lut) {
        Q4_BF16_Q25SIG_INIT(sig_tc0, sig_tc1);
    }
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;

#pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const float64 sa = do_descale
            ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0)
            : (float64)1.0f;
        bfloat128 m0 = (bfloat128)0;
        if (use_lut) {
#pragma clang loop unroll(disable)
            for (int t = 0; t < 16; ++t) {
                const int c = t << 7;
                bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, up_out);
                bfloat128 b1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, up_out);
                bfloat128 b2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, up_out);
                bfloat128 b3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, up_out);
                if (do_descale) {
                    const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(b1);
                    const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(b2);
                    const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(b3);
                    b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        u0.v1 * (v_f32_ld_tnsr_b((int5){c,        0, 0, 0, 0}, col_s_int) * sa),
                        u0.v2 * (v_f32_ld_tnsr_b((int5){c + 64,   0, 0, 0, 0}, col_s_int) * sa)});
                    b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        u1.v1 * (v_f32_ld_tnsr_b((int5){2048 + c, 0, 0, 0, 0}, col_s_int) * sa),
                        u1.v2 * (v_f32_ld_tnsr_b((int5){2112 + c, 0, 0, 0, 0}, col_s_int) * sa)});
                    b2 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        u2.v1 * (v_f32_ld_tnsr_b((int5){4096 + c, 0, 0, 0, 0}, col_s_int) * sa),
                        u2.v2 * (v_f32_ld_tnsr_b((int5){4160 + c, 0, 0, 0, 0}, col_s_int) * sa)});
                    b3 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        u3.v1 * (v_f32_ld_tnsr_b((int5){6144 + c, 0, 0, 0, 0}, col_s_int) * sa),
                        u3.v2 * (v_f32_ld_tnsr_b((int5){6208 + c, 0, 0, 0, 0}, col_s_int) * sa)});
                }
                bfloat128 q0, q1, q2, q3;
                Q4_BF16_SIG4(b0, b1, b2, b3, sig_tc0, sig_tc1, sig_k256, (bf16)0.125f, q0, q1, q2, q3);
                const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, x_norm);
                const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_norm);
                const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_norm);
                const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_norm);
                float128 acc0 = v_bf16_mul_acc32_b(q0, h0);
                float128 acc1 = v_bf16_mul_acc32_b(q2, h2);
                acc0 = v_bf16_mac_acc32_b(q1, h1, acc0);
                acc1 = v_bf16_mac_acc32_b(q3, h3, acc1);
                const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){acc0.v1 + acc1.v1, acc0.v2 + acc1.v2});
                if (write_bf16) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
                v8hm_buf[t] = mb;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb));
            }
        } else {
#pragma clang loop unroll(disable)
            for (int t = 0; t < 16; ++t) {
                const int c = t << 7;
                float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, up_out));
                float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, up_out));
                float64_pair_t u2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, up_out));
                float64_pair_t u3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, up_out));
                if (do_descale) {
                    u0.v1 *= v_f32_ld_tnsr_b((int5){c,        0, 0, 0, 0}, col_s_int) * sa;
                    u0.v2 *= v_f32_ld_tnsr_b((int5){c + 64,   0, 0, 0, 0}, col_s_int) * sa;
                    u1.v1 *= v_f32_ld_tnsr_b((int5){2048 + c, 0, 0, 0, 0}, col_s_int) * sa;
                    u1.v2 *= v_f32_ld_tnsr_b((int5){2112 + c, 0, 0, 0, 0}, col_s_int) * sa;
                    u2.v1 *= v_f32_ld_tnsr_b((int5){4096 + c, 0, 0, 0, 0}, col_s_int) * sa;
                    u2.v2 *= v_f32_ld_tnsr_b((int5){4160 + c, 0, 0, 0, 0}, col_s_int) * sa;
                    u3.v1 *= v_f32_ld_tnsr_b((int5){6144 + c, 0, 0, 0, 0}, col_s_int) * sa;
                    u3.v2 *= v_f32_ld_tnsr_b((int5){6208 + c, 0, 0, 0, 0}, col_s_int) * sa;
                }
                float64 se0, se1, se2, se3, so0, so1, so2, so3;
                V8HM_SIG4_SC(u0.v1, u1.v1, u2.v1, u3.v1, se0, se1, se2, se3);
                V8HM_SIG4_SC(u0.v2, u1.v2, u2.v2, u3.v2, so0, so1, so2, so3);
                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, x_norm));
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_norm));
                const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_norm));
                const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_norm));
                const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    ((se0 * h0.v1 + se1 * h1.v1) + (se2 * h2.v1 + se3 * h3.v1)) * 0.25f,
                    ((so0 * h0.v2 + so1 * h1.v2) + (so2 * h2.v2 + so3 * h3.v2)) * 0.25f
                });
                if (write_bf16) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
                v8hm_buf[t] = mb;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb));
            }
        }

        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m0);
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc_p.v1, 0, 0);
            const float64 inv = sc_p.v2;
#pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v8hm_buf[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v8hm_buf[(k << 1) + 1]);
                const minifloat256 q = v8hm_clear_neg0(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, u_f8, q);
            }
        }
    }
}
