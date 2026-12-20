// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Mega-Fused Layer-Boundary Kernel:
//   `moe_combine` (top-8 weighted sum + sh_out) + `mlp_hc` Residual Combine + Next-Layer `attn_hc` Grouped GemmaRMSNorm
//   + Optional Dynamic FP8 `x_norm_f8` Quantization!
//
// Replaces 3 separate TPC launches (`moe_combine` + `hc_fin_comb` + `next hc1_comb_norm` = 20.5 us)
// with ONE single ultra-compact launch (~4-5 us -> -15 us/layer x 40 = -0.60 ms!!)!
//
// Tensors (11 <= 16 TPC limit, dim 0 fastest):
//   0  y_f32        F32  [2048, S]    (Stage 2 w2 output in SRAM)
//   1  slot_rank    I32  [8, T]       ((k, tok) -> slot)
//   2  topk_wts     F32  [8, T]       (renormalized routing weights)
//   3  sh_out       BF16 [2048, T]    (pre-gated shared expert output)
//   4  x_after_attn BF16 [8192, T]    (residual after attention)
//   5  alpha2       F32  [64, T]      (mlp_hc injection alpha in lanes 0..3)
//   6  next_w_p1    F32  [8192]       (next layer attn_hc.norm linear 1+w; unread if !(flags & 2))
//   7  x_res_out    BF16 [8192, T]    (updated layer residual output)
//   8  x_norm_next  BF16 [8192, T]    (next layer attn_hc x_norm; unwritten if !(flags & 2))
//   9  x_norm_f8    F8   [8192, T]    (optional FP8 next x_norm; unwritten if !(flags & 4))
//  10  x_norm_s     F32  [64, T]      (optional FP8 scale; unwritten if !(flags & 4))
// SRFs (2):
//   S0 float eps    (1e-6f)
//   S1 int   flags  (bit 0: has_shared; bit 1: do_next_norm; bit 2: do_quant; bit 3: branch_par [4*T items when !do_quant])
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 omh_x[64];    // 16 KiB VLM
__local__ bfloat128 omh_moe[16];  //  4 KiB VLM (moe_out 2048 BF16)

static inline minifloat256 omh_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 omh_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 omh_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor y_f32, tensor slot_rank, tensor topk_wts, tensor sh_out,
          tensor x_after_attn, tensor alpha2, tensor next_w_p1,
          tensor x_res_out, tensor x_norm_next, tensor x_norm_f8, tensor x_norm_s,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int has_shared   = flags & 1;
    const int do_next_norm = (flags >> 1) & 1;
    const int do_quant     = do_next_norm && ((flags >> 2) & 1);
    const int branch_par   = ((flags >> 3) & 1) && (!do_quant);
    const float inv_h      = 1.0f / 2048.0f;

    // ---- Mode A: 4x Branch-Parallel (`item = r*4 + g`, 4 cores @ T=1, 20 @ T=5, 24 @ T=8!) ----
    if (branch_par) {
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int g = item & 3;
            const int g_col = g << 11;

            int sl[8]; float wt[8];
#pragma unroll 8
            for (int k = 0; k < 8; ++k) {
                sl[k] = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank));
                wt[k] = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_wts));
            }
            const float64 av = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha2);
            const float64 ag = omh_bcast_lane4(av, g);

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
                // Match exact BF16 rounding of moe_out before residual combine!
                const bfloat128 mb = dm_f32_pair_to_bf16_linear(a0 + b0, a1 + b1);
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g_col + c, r, 0, 0, 0}, x_after_attn));
                const bfloat128 h = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    v_f32_mac_b(mf.v1, ag, xf.v1), v_f32_mac_b(mf.v2, ag, xf.v2)});
                v_bf16_st_tnsr((int5){g_col + c, r, 0, 0, 0}, x_res_out, h);
                omh_x[t] = h;
                if (t & 1) sq1 = v_bf16_mac_acc32_b(h, h, sq1, (e_no_negation) << 1);
                else       sq0 = v_bf16_mac_acc32_b(h, h, sq0, (e_no_negation) << 1);
            }
            if (!do_next_norm) continue;

            const float64 rg = omh_rsqrt_2nr(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * inv_h + eps);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7), c1 = c0 + 128;
                const float128 f0 = convert_bfloat128_to_float128(omh_x[t],     SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(omh_x[t + 1], SW_LINEAR);
                const bfloat128 n0 = dm_f32_pair_to_bf16_linear(
                    (f0.v1 * rg) * v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, next_w_p1),
                    (f0.v2 * rg) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, next_w_p1));
                const bfloat128 n1 = dm_f32_pair_to_bf16_linear(
                    (f1.v1 * rg) * v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, next_w_p1),
                    (f1.v2 * rg) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, next_w_p1));
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_next, n0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm_next, n1);
            }
        }
        return;
    }

    // ---- Mode B: Row-Parallel (`item = r`, computes moe_out ONCE into 4 KiB VLM + optional exact dynamic FP8!) ----
    for (int r = start[1]; r < end[1]; ++r) {
        int sl[8]; float wt[8];
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            sl[k] = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank));
            wt[k] = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_wts));
        }

        // Compute moe_out [2048] ONCE into omh_moe VLM (4 KiB)!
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
            omh_moe[t] = dm_f32_pair_to_bf16_linear(a0 + b0, a1 + b1);
        }

        const float64 av = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha2);
        float64 sq_b[4];
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g << 4, g_col = g << 11;
            const float64 ag = omh_bcast_lane4(av, g);
            float128 sq0 = {0}, sq1 = {0};
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7), c1 = c0 + 128;
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_after_attn));
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_after_attn));
                const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(omh_moe[t]);
                const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(omh_moe[t + 1]);
                const bfloat128 h0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b0.v1, ag, x0.v1), v_f32_mac_b(b0.v2, ag, x0.v2)});
                const bfloat128 h1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b1.v1, ag, x1.v1), v_f32_mac_b(b1.v2, ag, x1.v2)});
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_res_out, h0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_res_out, h1);
                omh_x[g_tile + t] = h0; omh_x[g_tile + t + 1] = h1;
                sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
            }
            sq_b[g] = (sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2);
        }
        if (!do_next_norm) continue;

        float64 rrms[4];
        const float64 v0 = dm_row_sum(sq_b[0]) * inv_h + eps;
        const float64 v1 = dm_row_sum(sq_b[1]) * inv_h + eps;
        const float64 v2 = dm_row_sum(sq_b[2]) * inv_h + eps;
        const float64 v3 = dm_row_sum(sq_b[3]) * inv_h + eps;
        DM_RSQRT2_FMA(v0, v1, rrms[0], rrms[1]);
        DM_RSQRT2_FMA(v2, v3, rrms[2], rrms[3]);

        bfloat128 m0 = (bfloat128)0, m1 = (bfloat128)0;
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g << 4;
            const float64 rg = rrms[g];
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int i0 = g_tile + t, i1 = i0 + 1;
                const int c0 = i0 << 7, c1 = c0 + 128;
                const float128 f0 = convert_bfloat128_to_float128(omh_x[i0], SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(omh_x[i1], SW_LINEAR);
                const bfloat128 n0 = dm_f32_pair_to_bf16_linear(
                    (f0.v1 * rg) * v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, next_w_p1),
                    (f0.v2 * rg) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, next_w_p1));
                const bfloat128 n1 = dm_f32_pair_to_bf16_linear(
                    (f1.v1 * rg) * v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, next_w_p1),
                    (f1.v2 * rg) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, next_w_p1));
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_next, n0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm_next, n1);
                omh_x[i0] = n0; omh_x[i1] = n1;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(n0));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(n1));
            }
        }

        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_norm_s, sc_p.v1, 0, 0);
#pragma nounroll
            for (int k = 0; k < 32; ++k) {
                const int c0 = k << 8;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(omh_x[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(omh_x[(k << 1) + 1]);
                const minifloat256 q = omh_clear_neg0(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_f8, q);
            }
        }
    }
}
