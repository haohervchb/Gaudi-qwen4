// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: Fused Zero-Scatter W2 Descale + Token-Parallel MoE Combine + MLP HC Combine + Next HC Norm + FP8!
//
// Eliminates `hot_post(1)` AND the entire `976 KiB/layer` `A.y_f32` write+read roundtrip!
// Reads raw BF16 MME W2 outputs directly from `dn_out` [2048, 1024] (in SRAM A.y_f32),
// folds `w_eff[k] = topk_wts[k, r] * hs_all[slot[k]]` once per expert, and streams `w2_s[eid[k]]` with SW_L0CS!
//
// Tensors (13 <= 16 TPC limit):
//   0  dn_out       BF16 [2048, 1024]  (SRAM A.y_f32: direct MME W2 BF16 outputs!)
//   1  tok_slots    I32  [8, T_total]  (PCIe host RAM: packed `(slot << 8) | eid`, ZERO PDMA!)
//   2  topk_wts     F32  [8, T_total]  (SRAM A.topk_wts)
//   3  hs_all       F32  [64, 1024]    (SRAM A.rec_mid)
//   4  w2_s         F32  [2048, 256]   (HBM linear per-channel W2 scales, patched per layer)
//   5  sh_out       BF16 [2048, R_mme] (SRAM A.sh_out)
//   6  x_after_attn BF16 [8192, R_mme] (SRAM x_mid)
//   7  alpha2       F32  [64,   R_mme] (SRAM A.alpha)
//   8  next_w_p1    F32  [8192]        (pinned SRAM / HBM next layer attn_hc.norm)
//   9  x_res_out    BF16 [8192, R_mme] (SRAM x_out or HBM ver_ple_xin/ver_final_mh)
//  10  x_norm_next  BF16 [8192, R_mme] (SRAM A.x_norm)
//  11  x_norm_f8    F8   [8192, R_mme] (SRAM A.x_norm_f8)
//  12  x_norm_s     F32  [64,   R_mme] (SRAM A.x_norm_s)
// SRFs (4): S0 float eps, S1 int flags (bit0=has_shared, bit1=do_next_norm, bit2=do_q8),
//           S2 float inv_q8, S3 float q8_scale
// Grid: dim 1 = r in [0 .. T_total) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 mnt8_x4[64];  // 16 KiB VLM (4 HC branches x 16 vectors)

static inline float64 mnt8_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 mnt8_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor dn_out, tensor tok_slots, tensor topk_wts, tensor hs_all, tensor w2_s,
          tensor sh_out, tensor x_after_attn, tensor alpha2, tensor next_w_p1,
          tensor x_res_out, tensor x_norm_next, tensor x_norm_f8, tensor x_norm_s,
          float eps, int flags, float inv_q8, float q8_scale) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int has_shared   = flags & 1;
    const int do_next_norm = (flags >> 1) & 1;
    const int do_q8        = do_next_norm && ((flags >> 2) & 1);
    const float64 inv_q    = (float64)inv_q8;

#pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        int sl[8];
        int eid[8];
        float weff[8];
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            const int pk = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, tok_slots));
            sl[k]        = pk >> 8;
            eid[k]       = pk & 255;
            const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_wts));
            const float hs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, sl[k], 0, 0, 0}, hs_all));
            weff[k]      = wt * hs;
        }
        const float64 av  = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha2);
        const float64 ag0 = mnt8_bcast_lane4(av, 0);
        const float64 ag1 = mnt8_bcast_lane4(av, 1);
        const float64 ag2 = mnt8_bcast_lane4(av, 2);
        const float64 ag3 = mnt8_bcast_lane4(av, 3);

        float128 sq0_0 = {0}, sq1_0 = {0};
        float128 sq0_1 = {0}, sq1_1 = {0};
        float128 sq0_2 = {0}, sq1_2 = {0};
        float128 sq0_3 = {0}, sq1_3 = {0};

#pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (has_shared) {
                const float128 sh = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, sh_out), SW_LINEAR);
                a0 = sh.v1; a1 = sh.v2;
            }
#pragma clang loop unroll(disable)
            for (int k = 0; k < 8; k += 4) {
                const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, sl[k + 0], 0, 0, 0}, dn_out), SW_LINEAR);
                const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, sl[k + 1], 0, 0, 0}, dn_out), SW_LINEAR);
                const float128 d2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, sl[k + 2], 0, 0, 0}, dn_out), SW_LINEAR);
                const float128 d3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, sl[k + 3], 0, 0, 0}, dn_out), SW_LINEAR);
                const float64 s0_lo = v_f32_ld_tnsr_b((int5){c,      eid[k + 0], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s0_hi = v_f32_ld_tnsr_b((int5){c + 64, eid[k + 0], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s1_lo = v_f32_ld_tnsr_b((int5){c,      eid[k + 1], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s1_hi = v_f32_ld_tnsr_b((int5){c + 64, eid[k + 1], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s2_lo = v_f32_ld_tnsr_b((int5){c,      eid[k + 2], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s2_hi = v_f32_ld_tnsr_b((int5){c + 64, eid[k + 2], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s3_lo = v_f32_ld_tnsr_b((int5){c,      eid[k + 3], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s3_hi = v_f32_ld_tnsr_b((int5){c + 64, eid[k + 3], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 w0 = (float64)weff[k + 0];
                const float64 w1 = (float64)weff[k + 1];
                const float64 w2 = (float64)weff[k + 2];
                const float64 w3 = (float64)weff[k + 3];
                a0 = v_f32_mac_b(d0.v1 * s0_lo, w0, a0);
                a1 = v_f32_mac_b(d0.v2 * s0_hi, w0, a1);
                b0 = v_f32_mac_b(d1.v1 * s1_lo, w1, b0);
                b1 = v_f32_mac_b(d1.v2 * s1_hi, w1, b1);
                a0 = v_f32_mac_b(d2.v1 * s2_lo, w2, a0);
                a1 = v_f32_mac_b(d2.v2 * s2_hi, w2, a1);
                b0 = v_f32_mac_b(d3.v1 * s3_lo, w3, b0);
                b1 = v_f32_mac_b(d3.v2 * s3_hi, w3, b1);
            }
            const bfloat128 mb = dm_f32_pair_to_bf16_linear(a0 + b0, a1 + b1);
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);

            const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){   0 + c, r, 0, 0, 0}, x_after_attn));
            const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_after_attn));
            const float64_pair_t xf2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_after_attn));
            const float64_pair_t xf3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_after_attn));
            const bfloat128 h0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(mf.v1, ag0, xf0.v1), v_f32_mac_b(mf.v2, ag0, xf0.v2)});
            const bfloat128 h1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(mf.v1, ag1, xf1.v1), v_f32_mac_b(mf.v2, ag1, xf1.v2)});
            const bfloat128 h2 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(mf.v1, ag2, xf2.v1), v_f32_mac_b(mf.v2, ag2, xf2.v2)});
            const bfloat128 h3 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(mf.v1, ag3, xf3.v1), v_f32_mac_b(mf.v2, ag3, xf3.v2)});
            v_bf16_st_tnsr((int5){   0 + c, r, 0, 0, 0}, x_res_out, h0);
            v_bf16_st_tnsr((int5){2048 + c, r, 0, 0, 0}, x_res_out, h1);
            v_bf16_st_tnsr((int5){4096 + c, r, 0, 0, 0}, x_res_out, h2);
            v_bf16_st_tnsr((int5){6144 + c, r, 0, 0, 0}, x_res_out, h3);
            mnt8_x4[ 0 + t] = h0;
            mnt8_x4[16 + t] = h1;
            mnt8_x4[32 + t] = h2;
            mnt8_x4[48 + t] = h3;
            if (t & 1) {
                sq1_0 = v_bf16_mac_acc32_b(h0, h0, sq1_0, (e_no_negation) << 1);
                sq1_1 = v_bf16_mac_acc32_b(h1, h1, sq1_1, (e_no_negation) << 1);
                sq1_2 = v_bf16_mac_acc32_b(h2, h2, sq1_2, (e_no_negation) << 1);
                sq1_3 = v_bf16_mac_acc32_b(h3, h3, sq1_3, (e_no_negation) << 1);
            } else {
                sq0_0 = v_bf16_mac_acc32_b(h0, h0, sq0_0, (e_no_negation) << 1);
                sq0_1 = v_bf16_mac_acc32_b(h1, h1, sq0_1, (e_no_negation) << 1);
                sq0_2 = v_bf16_mac_acc32_b(h2, h2, sq0_2, (e_no_negation) << 1);
                sq0_3 = v_bf16_mac_acc32_b(h3, h3, sq0_3, (e_no_negation) << 1);
            }
        }
        if (!do_next_norm) continue;

        float64 rgs[4];
        rgs[0] = mnt8_rsqrt_2nr(dm_row_sum((sq0_0.v1 + sq1_0.v1) + (sq0_0.v2 + sq1_0.v2)) * (1.0f / 2048.0f) + eps);
        rgs[1] = mnt8_rsqrt_2nr(dm_row_sum((sq0_1.v1 + sq1_1.v1) + (sq0_1.v2 + sq1_1.v2)) * (1.0f / 2048.0f) + eps);
        rgs[2] = mnt8_rsqrt_2nr(dm_row_sum((sq0_2.v1 + sq1_2.v1) + (sq0_2.v2 + sq1_2.v2)) * (1.0f / 2048.0f) + eps);
        rgs[3] = mnt8_rsqrt_2nr(dm_row_sum((sq0_3.v1 + sq1_3.v1) + (sq0_3.v2 + sq1_3.v2)) * (1.0f / 2048.0f) + eps);

#pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_col    = g << 11;
            const int vlm_base = g << 4;
            const float64 rg   = rgs[g];
#pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7), c1 = c0 + 128;
                const float128 f0 = convert_bfloat128_to_float128(mnt8_x4[vlm_base + t],     SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(mnt8_x4[vlm_base + t + 1], SW_LINEAR);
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
        }
        if (do_q8) {
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, x_norm_s, (float64)q8_scale);
        }
    }
}
