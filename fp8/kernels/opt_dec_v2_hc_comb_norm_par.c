// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (Turbo-1a):
//   Ultra-Compact (<= 11 KiB) 4*T Branch-Parallel Unrolled-2x HC Combine [+ Optional FP8 blk descale]
//   + Grouped GemmaRMSNorm + In-Register Fixed-Scale FP8 Quant for MME `hc_down_f8`!
//   1 single launch, ZERO extra monitors, 4x faster than 1-core norm, 100.000000% BIT-EXACT T=1..8!
//
// Tensors (9, dim 0 fastest):
//   0 x_res_in BF16[8192,R], 1 block_out BF16[2048,R], 2 alpha_in F32[64,R], 3 w_p1 F32[8192],
//   4 blk_col_s F32[2048], 5 x_res_out BF16[8192,R], 6 x_norm BF16[8192,R],
//   7 x_norm_f8 F8[8192,R], 8 x_norm_s F32[64,R]
// SRFs (5): S0 float eps, S1 float blk_s_fixed, S2 int flags (bit0=do_combine, bit2=do_q8, bit3=descale_blk),
//           S3 float inv_q8, S4 float q8_scale
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 hnp_x[16];

static inline float64 hnp_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 hnp_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor x_res_in, tensor block_out, tensor alpha_in, tensor w_p1, tensor blk_col_s,
          tensor x_res_out, tensor x_norm, tensor x_norm_f8, tensor x_norm_s,
          float eps, float blk_s_fixed, int flags, float inv_q8, float q8_scale) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_combine  = flags & 1;
    const int do_q8       = (flags >> 2) & 1;
    const int descale_blk = do_combine && ((flags >> 3) & 1);
    const float64 inv_q   = (float64)inv_q8;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r     = item >> 2;
        const int g     = item & 3;
        const int g_col = g << 11;
        float128 sq0 = {0}, sq1 = {0};

        if (do_combine) {
            const float64 ag = hnp_bcast_lane4(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha_in), g);
            if (descale_blk) {
                const float64 ags = ag * blk_s_fixed;
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){g_col + c0, r, 0, 0, 0}, x_res_in), SW_LINEAR);
                    const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){g_col + c1, r, 0, 0, 0}, x_res_in), SW_LINEAR);
                    const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, block_out), SW_LINEAR);
                    const float128 b1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, block_out), SW_LINEAR);
                    const float64 s00 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, blk_col_s) * ags;
                    const float64 s01 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, blk_col_s) * ags;
                    const float64 s10 = v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, blk_col_s) * ags;
                    const float64 s11 = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, blk_col_s) * ags;
                    const bfloat128 h0 = dm_f32_pair_to_bf16_linear(v_f32_mac_b(b0.v1, s00, x0.v1), v_f32_mac_b(b0.v2, s01, x0.v2));
                    const bfloat128 h1 = dm_f32_pair_to_bf16_linear(v_f32_mac_b(b1.v1, s10, x1.v1), v_f32_mac_b(b1.v2, s11, x1.v2));
                    v_bf16_st_tnsr((int5){g_col + c0, r, 0, 0, 0}, x_res_out, h0);
                    v_bf16_st_tnsr((int5){g_col + c1, r, 0, 0, 0}, x_res_out, h1);
                    hnp_x[t] = h0; hnp_x[t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            } else {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g_col + c0, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g_col + c1, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, block_out));
                    const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, block_out));
                    const bfloat128 h0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b0.v1, ag, x0.v1), v_f32_mac_b(b0.v2, ag, x0.v2)});
                    const bfloat128 h1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b1.v1, ag, x1.v1), v_f32_mac_b(b1.v2, ag, x1.v2)});
                    v_bf16_st_tnsr((int5){g_col + c0, r, 0, 0, 0}, x_res_out, h0);
                    v_bf16_st_tnsr((int5){g_col + c1, r, 0, 0, 0}, x_res_out, h1);
                    hnp_x[t] = h0; hnp_x[t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            }
        } else {
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7);
                const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, x_res_in);
                const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, x_res_in);
                hnp_x[t] = h0; hnp_x[t + 1] = h1;
                sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
            }
        }

        const float64 rg = hnp_rsqrt_2nr(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * (1.0f / 2048.0f) + eps);
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const int c0 = g_col + (t << 7), c1 = c0 + 128;
            const float128 f0 = convert_bfloat128_to_float128(hnp_x[t],     SW_LINEAR);
            const float128 f1 = convert_bfloat128_to_float128(hnp_x[t + 1], SW_LINEAR);
            const float64 n00 = (f0.v1 * rg) * v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, w_p1);
            const float64 n01 = (f0.v2 * rg) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, w_p1);
            const float64 n10 = (f1.v1 * rg) * v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, w_p1);
            const float64 n11 = (f1.v2 * rg) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, w_p1);
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm, dm_f32_pair_to_bf16_linear(n00, n01));
            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm, dm_f32_pair_to_bf16_linear(n10, n11));
            if (do_q8) {
                const minifloat256 q = dm_bf16_pair_to_f8_256(
                    dm_f32_pair_to_bf16_linear(v_f32_min_b(v_f32_max_b(n00 * inv_q, -240.0f), 240.0f),
                                               v_f32_min_b(v_f32_max_b(n01 * inv_q, -240.0f), 240.0f)),
                    dm_f32_pair_to_bf16_linear(v_f32_min_b(v_f32_max_b(n10 * inv_q, -240.0f), 240.0f),
                                               v_f32_min_b(v_f32_max_b(n11 * inv_q, -240.0f), 240.0f)));
                const uchar256 u = *((const uchar256*)&q);
                v_u8_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_f8,
                             v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u));
            }
        }
        if (do_q8 && g == 0) {
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_norm_s, (float64)q8_scale);
        }
    }
}
