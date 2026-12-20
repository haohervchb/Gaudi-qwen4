// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: Fused Zero-Scatter Hybrid Hot+Cold MoE Combine + MLP HC Combine + Next HC Norm + FP8!
//
// Eliminates `hot_post(1)` + its SOB barrier + the entire 2-4 MiB/layer `A.y_f32` hot scatter roundtrip!
// For each token r's 8 experts:
//   - `slot_rank >= 0` (COLD): reads F32 directly from `cold_y_f32[c, slot_rank]` (written by `cold_w2_c8`).
//   - `slot_rank <  0` (HOT):  unpacks `pk = ~slot_rank` -> `row = pk >> 8, eid = pk & 255`,
//     reads raw BF16 MME W2 output directly from `hot_out_bf16[c, row]`, folds `wt * hot_hs[0, row]`,
//     and streams `w2_s[c, eid]` with SW_L0CS!
// Splits hot vs cold ONCE per token before the 16-tile vector loop -> ZERO branches inside inner loops!
//
// Tensors (14 <= 16 TPC limit):
//   0  cold_y_f32   F32  [2048, S]          (SRAM A.y_f32: cold W2 F32 outputs)
//   1  hot_out_bf16 BF16 [2048, total_rows] (SRAM out_buf: direct MME W2 BF16 outputs)
//   2  slot_rank    I32  [8, T_total]       (SRAM HybridMoeCtrl::slot_rank)
//   3  topk_wts     F32  [8, T_total]       (SRAM A.topk_wts)
//   4  hot_hs       F32  [64, total_rows]   (SRAM hs_buf: per-row FP8 scales from hot_post(0))
//   5  w2_s         F32  [2048, 256]        (HBM per-channel W2 scales, patched per layer, SW_L0CS)
//   6  sh_out       BF16 [2048, R_mme]      (SRAM A.sh_out)
//   7  x_after_attn BF16 [8192, R_mme]      (SRAM x_mid, patched per layer)
//   8  alpha2       F32  [64,   R_mme]      (SRAM A.alpha)
//   9  next_w_p1    F32  [8192]             (pinned SRAM / HBM next layer attn_hc.norm, patched)
//  10  x_res_out    BF16 [8192, R_mme]      (SRAM x_out or HBM ver_ple_xin/ver_final_mh, patched)
//  11  x_norm_next  BF16 [8192, R_mme]      (SRAM A.x_norm)
//  12  x_norm_f8    F8   [8192, R_mme]      (SRAM A.x_norm_f8)
//  13  x_norm_s     F32  [64,   R_mme]      (SRAM A.x_norm_s)
// SRFs (4): S0 float eps, S1 int flags (bit0=has_shared, bit1=do_next_norm, bit2=do_q8),
//           S2 float inv_q8, S3 float q8_scale
// Grid: dim 1 = r in [0 .. T_total) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 hm8_x4[64];  // 16 KiB VLM (4 HC branches x 16 vectors)

static inline float64 hm8_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 hm8_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor cold_y_f32, tensor hot_out_bf16, tensor slot_rank, tensor topk_wts,
          tensor hot_hs, tensor w2_s, tensor sh_out, tensor x_after_attn,
          tensor alpha2, tensor next_w_p1, tensor x_res_out, tensor x_norm_next,
          tensor x_norm_f8, tensor x_norm_s,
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
        int   c_idx[8];
        float c_wt[8];
        int   h_row[8];
        int   h_eid[8];
        float h_weff[8];
        int   n_cold = 0;
        int   n_hot  = 0;

#pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
            const int   sr = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank));
            const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_wts));
            if (sr >= 0) {
                c_idx[n_cold] = sr;
                c_wt[n_cold]  = wt;
                ++n_cold;
            } else {
                const int   pk  = ~sr;
                const int   row = pk >> 8;
                const int   eid = pk & 255;
                const float hs  = s_f32_ld_g((__global__ float*)gen_addr((int5){0, row, 0, 0, 0}, hot_hs));
                h_row[n_hot]    = row;
                h_eid[n_hot]    = eid;
                h_weff[n_hot]   = wt * hs;
                ++n_hot;
            }
        }

        const float64 av  = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha2);
        const float64 ag0 = hm8_bcast_lane4(av, 0);
        const float64 ag1 = hm8_bcast_lane4(av, 1);
        const float64 ag2 = hm8_bcast_lane4(av, 2);
        const float64 ag3 = hm8_bcast_lane4(av, 3);

        float128 sq0_0 = {0}, sq1_0 = {0};
        float128 sq0_1 = {0}, sq1_1 = {0};
        float128 sq0_2 = {0}, sq1_2 = {0};
        float128 sq0_3 = {0}, sq1_3 = {0};

#pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (has_shared) {
                const float128 sh = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, sh_out), SW_LINEAR);
                a0 = sh.v1; a1 = sh.v2;
            }

            // 1. Hot experts: 2-way pipelined direct BF16 MME W2 descale + weighted sum (SW_L0CS on w2_s!)
            int hi = 0;
#pragma clang loop unroll(disable)
            for (; hi + 1 < n_hot; hi += 2) {
                const float128 d0 = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){c, h_row[hi],     0, 0, 0}, hot_out_bf16), SW_LINEAR);
                const float128 d1 = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){c, h_row[hi + 1], 0, 0, 0}, hot_out_bf16), SW_LINEAR);
                const float64 s0_lo = v_f32_ld_tnsr_b((int5){c,      h_eid[hi],     0, 0, 0}, w2_s, SW_L0CS);
                const float64 s0_hi = v_f32_ld_tnsr_b((int5){c + 64, h_eid[hi],     0, 0, 0}, w2_s, SW_L0CS);
                const float64 s1_lo = v_f32_ld_tnsr_b((int5){c,      h_eid[hi + 1], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s1_hi = v_f32_ld_tnsr_b((int5){c + 64, h_eid[hi + 1], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 w0 = (float64)h_weff[hi];
                const float64 w1 = (float64)h_weff[hi + 1];
                a0 = v_f32_mac_b(d0.v1 * s0_lo, w0, a0);
                a1 = v_f32_mac_b(d0.v2 * s0_hi, w0, a1);
                b0 = v_f32_mac_b(d1.v1 * s1_lo, w1, b0);
                b1 = v_f32_mac_b(d1.v2 * s1_hi, w1, b1);
            }
            if (hi < n_hot) {
                const float128 d0 = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){c, h_row[hi], 0, 0, 0}, hot_out_bf16), SW_LINEAR);
                const float64 s0_lo = v_f32_ld_tnsr_b((int5){c,      h_eid[hi], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 s0_hi = v_f32_ld_tnsr_b((int5){c + 64, h_eid[hi], 0, 0, 0}, w2_s, SW_L0CS);
                const float64 w0 = (float64)h_weff[hi];
                a0 = v_f32_mac_b(d0.v1 * s0_lo, w0, a0);
                a1 = v_f32_mac_b(d0.v2 * s0_hi, w0, a1);
            }

            // 2. Cold experts: 2-way pipelined F32 weighted sum directly from A.y_f32
            int ci = 0;
#pragma clang loop unroll(disable)
            for (; ci + 1 < n_cold; ci += 2) {
                const float64 y0_lo = v_f32_ld_tnsr_b((int5){c,      c_idx[ci],     0, 0, 0}, cold_y_f32);
                const float64 y0_hi = v_f32_ld_tnsr_b((int5){c + 64, c_idx[ci],     0, 0, 0}, cold_y_f32);
                const float64 y1_lo = v_f32_ld_tnsr_b((int5){c,      c_idx[ci + 1], 0, 0, 0}, cold_y_f32);
                const float64 y1_hi = v_f32_ld_tnsr_b((int5){c + 64, c_idx[ci + 1], 0, 0, 0}, cold_y_f32);
                const float64 w0 = (float64)c_wt[ci];
                const float64 w1 = (float64)c_wt[ci + 1];
                a0 = v_f32_mac_b(y0_lo, w0, a0);
                a1 = v_f32_mac_b(y0_hi, w0, a1);
                b0 = v_f32_mac_b(y1_lo, w1, b0);
                b1 = v_f32_mac_b(y1_hi, w1, b1);
            }
            if (ci < n_cold) {
                const float64 y0_lo = v_f32_ld_tnsr_b((int5){c,      c_idx[ci], 0, 0, 0}, cold_y_f32);
                const float64 y0_hi = v_f32_ld_tnsr_b((int5){c + 64, c_idx[ci], 0, 0, 0}, cold_y_f32);
                const float64 w0 = (float64)c_wt[ci];
                a0 = v_f32_mac_b(y0_lo, w0, a0);
                a1 = v_f32_mac_b(y0_hi, w0, a1);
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
            hm8_x4[ 0 + t] = h0;
            hm8_x4[16 + t] = h1;
            hm8_x4[32 + t] = h2;
            hm8_x4[48 + t] = h3;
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
        rgs[0] = hm8_rsqrt_2nr(dm_row_sum((sq0_0.v1 + sq1_0.v1) + (sq0_0.v2 + sq1_0.v2)) * (1.0f / 2048.0f) + eps);
        rgs[1] = hm8_rsqrt_2nr(dm_row_sum((sq0_1.v1 + sq1_1.v1) + (sq0_1.v2 + sq1_1.v2)) * (1.0f / 2048.0f) + eps);
        rgs[2] = hm8_rsqrt_2nr(dm_row_sum((sq0_2.v1 + sq1_2.v1) + (sq0_2.v2 + sq1_2.v2)) * (1.0f / 2048.0f) + eps);
        rgs[3] = hm8_rsqrt_2nr(dm_row_sum((sq0_3.v1 + sq1_3.v1) + (sq0_3.v2 + sq1_3.v2)) * (1.0f / 2048.0f) + eps);

#pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_col    = g << 11;
            const int vlm_base = g << 4;
            const float64 rg   = rgs[g];
#pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7), c1 = c0 + 128;
                const float128 f0 = convert_bfloat128_to_float128(hm8_x4[vlm_base + t],     SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(hm8_x4[vlm_base + t + 1], SW_LINEAR);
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
