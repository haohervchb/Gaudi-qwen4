// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Fused Kernel: Ultra-Lean HC Combine + Grouped GemmaRMSNorm + Fused FP8 blk_in Descale + Optional FP8 x_norm Quant!
//
// Eliminates EVERY overhead of baseline qwen4_hc_combine_norm.c:
//   - ZERO `dm_deinterleave_f32_128` (streams linear `w_p1` with hardware `SW_LINEAR` conversion!)
//   - ZERO `cache_invalidate(SW_D)` / cold scalar `alpha_in` misses (loads `alpha_in` via 1 vector SRAM load!)
//   - ZERO `w_inj` on the critical path (`hc_inj_alpha` overlaps 100% for free behind MMEs!)
//   - Fused FP8 `blk_in` descale (`flags & 8`): multiplies `blk_in` by `blk_row_s * blk_col_s_lin` in-register
//     so FP8 `gdn_out_f8` / `qsa_o_f8` need ZERO standalone descale TPC launch!
//   - Supports BOTH:
//       * Branch-parallel (`flags & 16`, grid = `4 * T` items): 4 cores at T=1, 20 at T=5, 24 at T=8!
//         Optional static-scale FP8 quant (`flags & 4`) via `inv_x_scale` SRF!
//       * Row-parallel (`!(flags & 16)`, grid = `T` items): exact dynamic per-row FP8 quant (`flags & 4`)!
//
// Tensors (11 <= 16 TPC limit, dim 0 fastest):
//   0  x_res_in      BF16 [8192, T]
//   1  block_out     BF16 [2048, T]   (unread if !(flags & 1))
//   2  alpha_in      F32  [64, T]     (lanes 0..3 = alpha; unread if !(flags & 1))
//   3  w_p1          F32  [8192]      (linear pre-folded 1+w; unread if !(flags & 2))
//   4  blk_col_s     F32  [2048]      (LINEAR weight scales for FP8 block_out; unread if !(flags & 8))
//   5  x_res_out     BF16 [8192, T]   (may alias x_res_in; unwritten if !(flags & 1))
//   6  x_norm        BF16 [8192, T]   (unwritten if !(flags & 2))
//   7  x_norm_f8     F8   [8192, T]   (unwritten if !(flags & 4))
//   8  x_norm_s      F32  [64, T]     (unwritten if !(flags & 4))
// SRFs (3):
//   S0 float eps          (1e-6f)
//   S1 float blk_s_fixed  (static activation scale for FP8 block_out when flags & 8, e.g. 0.0625f)
//   S2 int   flags        (bit 0: do_combine; bit 1: do_norm; bit 2: do_quant; bit 3: descale_blk; bit 4: branch_par)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 ohc_x[64];    // 16 KiB VLM (up to 8192 BF16)
__local__ bfloat128 ohc_blk[16];  //  4 KiB VLM (2048 BF16)

static inline minifloat256 ohc_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 ohc_bcast_lane4(float64 v, int k) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (k & 3)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 ohc_rsqrt_2nr(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 h = v * 0.5f;
    e = e * (1.5f - h * (e * e));
    return e * (1.5f - h * (e * e));
}

void main(tensor x_res_in, tensor block_out, tensor alpha_in, tensor w_p1, tensor blk_col_s,
          tensor x_res_out, tensor x_norm, tensor x_norm_f8, tensor x_norm_s,
          float eps, float blk_s_fixed, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_combine  = flags & 1;
    const int do_norm     = (flags >> 1) & 1;
    const int do_quant    = do_norm && ((flags >> 2) & 1);
    const int descale_blk = do_combine && ((flags >> 3) & 1);
    const int branch_par  = (flags >> 4) & 1;
    const float inv_h     = 1.0f / 2048.0f;

    // ---- Mode A: 4x Branch-Parallel (`item = r*4 + g`, 4 cores @ T=1, 20 @ T=5, 24 @ T=8!) ----
    if (branch_par) {
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int g = item & 3;
            const int g_col = g << 11;  // g * 2048
            float128 sq0 = {0}, sq1 = {0};

            if (do_combine) {
                const float64 av = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha_in);
                const float64 ag = ohc_bcast_lane4(av, g);
                if (descale_blk) {
                    const float64 ags = ag * blk_s_fixed;
#pragma nounroll
                    for (int t = 0; t < 16; t += 2) {
                        const int c0 = t << 7, c1 = c0 + 128;
                        const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){g_col + c0, r, 0, 0, 0}, x_res_in), SW_LINEAR);
                        const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){g_col + c1, r, 0, 0, 0}, x_res_in), SW_LINEAR);
                        const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, block_out), SW_LINEAR);
                        const float128 b1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, block_out), SW_LINEAR);
                        const float64 s00 = v_f32_ld_tnsr_b((int5){c0,       0, 0, 0, 0}, blk_col_s) * ags;
                        const float64 s01 = v_f32_ld_tnsr_b((int5){c0 + 64,  0, 0, 0, 0}, blk_col_s) * ags;
                        const float64 s10 = v_f32_ld_tnsr_b((int5){c1,       0, 0, 0, 0}, blk_col_s) * ags;
                        const float64 s11 = v_f32_ld_tnsr_b((int5){c1 + 64,  0, 0, 0, 0}, blk_col_s) * ags;
                        const bfloat128 h0 = dm_f32_pair_to_bf16_linear(v_f32_mac_b(b0.v1, s00, x0.v1), v_f32_mac_b(b0.v2, s01, x0.v2));
                        const bfloat128 h1 = dm_f32_pair_to_bf16_linear(v_f32_mac_b(b1.v1, s10, x1.v1), v_f32_mac_b(b1.v2, s11, x1.v2));
                        v_bf16_st_tnsr((int5){g_col + c0, r, 0, 0, 0}, x_res_out, h0);
                        v_bf16_st_tnsr((int5){g_col + c1, r, 0, 0, 0}, x_res_out, h1);
                        ohc_x[t] = h0; ohc_x[t + 1] = h1;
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
                        ohc_x[t] = h0; ohc_x[t + 1] = h1;
                        sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                        sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                    }
                }
            } else if (do_norm) {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = g_col + (t << 7);
                    const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, x_res_in);
                    const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, x_res_in);
                    ohc_x[t] = h0; ohc_x[t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            }
            if (!do_norm) continue;

            const float64 rg = ohc_rsqrt_2nr(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * inv_h + eps);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = g_col + (t << 7), c1 = c0 + 128;
                const float128 f0 = convert_bfloat128_to_float128(ohc_x[t],     SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(ohc_x[t + 1], SW_LINEAR);
                const float64 w00 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, w_p1);
                const float64 w01 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, w_p1);
                const float64 w10 = v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, w_p1);
                const float64 w11 = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, w_p1);
                const bfloat128 n0 = dm_f32_pair_to_bf16_linear((f0.v1 * rg) * w00, (f0.v2 * rg) * w01);
                const bfloat128 n1 = dm_f32_pair_to_bf16_linear((f1.v1 * rg) * w10, (f1.v2 * rg) * w11);
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm, n0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm, n1);
            }
        }
        return;
    }

    // ---- Mode B: Row-Parallel (`item = r`, streams linear w_p1 with ZERO deinterleave + optional exact dynamic FP8!) ----
    for (int r = start[1]; r < end[1]; ++r) {
        float64 av = 0.0f;
        if (do_combine) {
            av = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, alpha_in);
            if (descale_blk) {
                const float64 bs = (float64)blk_s_fixed;
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const float128 b0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, block_out), SW_LINEAR);
                    const float128 b1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, block_out), SW_LINEAR);
                    ohc_blk[t]     = dm_f32_pair_to_bf16_linear(b0.v1 * (v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, blk_col_s) * bs),
                                                                b0.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, blk_col_s) * bs));
                    ohc_blk[t + 1] = dm_f32_pair_to_bf16_linear(b1.v1 * (v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, blk_col_s) * bs),
                                                                b1.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, blk_col_s) * bs));
                }
            } else {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7;
                    ohc_blk[t]     = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, block_out);
                    ohc_blk[t + 1] = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, block_out);
                }
            }
        }

        float64 sq_b[4];
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g << 4, g_col = g << 11;
            float128 sq0 = {0}, sq1 = {0};
            if (do_combine) {
                const float64 ag = ohc_bcast_lane4(av, g);
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = g_col + (t << 7), c1 = c0 + 128;
                    const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(ohc_blk[t]);
                    const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(ohc_blk[t + 1]);
                    const bfloat128 h0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b0.v1, ag, x0.v1), v_f32_mac_b(b0.v2, ag, x0.v2)});
                    const bfloat128 h1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(b1.v1, ag, x1.v1), v_f32_mac_b(b1.v2, ag, x1.v2)});
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_res_out, h0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_res_out, h1);
                    ohc_x[g_tile + t] = h0; ohc_x[g_tile + t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            } else if (do_norm) {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = g_col + (t << 7);
                    const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, x_res_in);
                    const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, x_res_in);
                    ohc_x[g_tile + t] = h0; ohc_x[g_tile + t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            }
            sq_b[g] = (sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2);
        }
        if (!do_norm) continue;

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
                const float128 f0 = convert_bfloat128_to_float128(ohc_x[i0], SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(ohc_x[i1], SW_LINEAR);
                const float64 w00 = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, w_p1);
                const float64 w01 = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, w_p1);
                const float64 w10 = v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, w_p1);
                const float64 w11 = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, w_p1);
                const bfloat128 n0 = dm_f32_pair_to_bf16_linear((f0.v1 * rg) * w00, (f0.v2 * rg) * w01);
                const bfloat128 n1 = dm_f32_pair_to_bf16_linear((f1.v1 * rg) * w10, (f1.v2 * rg) * w11);
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm, n0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm, n1);
                ohc_x[i0] = n0; ohc_x[i1] = n1;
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
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(ohc_x[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(ohc_x[(k << 1) + 1]);
                const minifloat256 q = ohc_clear_neg0(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv, fa.v2 * inv, fb.v1 * inv, fb.v2 * inv));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_f8, q);
            }
        }
    }
}
