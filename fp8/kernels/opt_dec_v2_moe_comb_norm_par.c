// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (Turbo-1b):
//   Ultra-Compact (<= 11 KiB) 4*T Branch-Parallel `moe_combine + mlp_hc_combine + next_hc_norm +
//   In-Register Fixed-Scale FP8 Quant` for MME `hc_down_f8`!
//   Kept <= 10 KiB so all 4 C=1 HC kernels stay 100% co-resident in 32 KiB L1I!
//
// Tensors (11, dim 0 fastest):
//   0 y_f32 F32[2048,S], 1 slot_rank I32[8,T], 2 topk_wts F32[8,T], 3 sh_out BF16[2048,R],
//   4 x_after_attn BF16[8192,R], 5 alpha2 F32[64,R], 6 next_w_p1 F32[8192],
//   7 x_res_out BF16[8192,R], 8 x_norm_next BF16[8192,R], 9 x_norm_f8 F8[8192,R], 10 x_norm_s F32[64,R]
// SRFs (4): S0 float eps, S1 int flags (bit0=has_shared, bit1=do_next_norm, bit2=do_q8),
//           S2 float inv_q8, S3 float q8_scale
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 mnp_x[16];

static inline float64 mnp_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 mnp_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor y_f32, tensor slot_rank, tensor topk_wts, tensor sh_out,
          tensor x_after_attn, tensor alpha2, tensor next_w_p1,
          tensor x_res_out, tensor x_norm_next, tensor x_norm_f8, tensor x_norm_s,
          float eps, int flags, float inv_q8, float q8_scale) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int has_shared   = flags & 1;
    const int do_next_norm = (flags >> 1) & 1;
    const int do_q8        = do_next_norm && ((flags >> 2) & 1);
    const float64 inv_q    = (float64)inv_q8;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r     = item >> 2;
        const int g     = item & 3;
        const int g_col = g << 11;

        int sl[8]; float wt[8];
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            sl[k] = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank));
            wt[k] = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_wts));
        }
        const float64 ag = mnp_bcast_lane4(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha2), g);

        float128 sq0 = {0}, sq1 = {0};
#pragma nounroll
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (has_shared) {
                const float128 sh = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, sh_out), SW_LINEAR);
                a0 = sh.v1; a1 = sh.v2;
            }
#pragma unroll 4
            for (int k = 0; k < 8; k += 2) {
                a0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c,      sl[k + 0], 0, 0, 0}, y_f32), wt[k + 0], a0);
                a1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, sl[k + 0], 0, 0, 0}, y_f32), wt[k + 0], a1);
                b0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c,      sl[k + 1], 0, 0, 0}, y_f32), wt[k + 1], b0);
                b1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, sl[k + 1], 0, 0, 0}, y_f32), wt[k + 1], b1);
            }
            const bfloat128 mb = dm_f32_pair_to_bf16_linear(a0 + b0, a1 + b1);
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g_col + c, r, 0, 0, 0}, x_after_attn));
            const bfloat128 h = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_mac_b(mf.v1, ag, xf.v1), v_f32_mac_b(mf.v2, ag, xf.v2)});
            v_bf16_st_tnsr((int5){g_col + c, r, 0, 0, 0}, x_res_out, h);
            mnp_x[t] = h;
            if (t & 1) sq1 = v_bf16_mac_acc32_b(h, h, sq1, (e_no_negation) << 1);
            else       sq0 = v_bf16_mac_acc32_b(h, h, sq0, (e_no_negation) << 1);
        }
        if (!do_next_norm) continue;

        const float64 rg = mnp_rsqrt_2nr(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * (1.0f / 2048.0f) + eps);
#pragma clang loop unroll(disable)
        for (int t = 0; t < 16; t += 2) {
            const int c0 = g_col + (t << 7), c1 = c0 + 128;
            const float128 f0 = convert_bfloat128_to_float128(mnp_x[t],     SW_LINEAR);
            const float128 f1 = convert_bfloat128_to_float128(mnp_x[t + 1], SW_LINEAR);
            const float64 n00 = (f0.v1 * rg) * v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, next_w_p1);
            const float64 n01 = (f0.v2 * rg) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, next_w_p1);
            const float64 n10 = (f1.v1 * rg) * v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, next_w_p1);
            const float64 n11 = (f1.v2 * rg) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, next_w_p1);
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_next, dm_f32_pair_to_bf16_linear(n00, n01));
            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm_next, dm_f32_pair_to_bf16_linear(n10, n11));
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
