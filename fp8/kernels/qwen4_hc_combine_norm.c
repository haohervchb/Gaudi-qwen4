// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Fused HC Residual Combine + Grouped GemmaRMSNorm
// + Optional Gaudi2-Safe FP8 Quantization + Optional Fused w_inj Alpha Projection.
//
// Zero-branch inner tile loops (all mode flags hoisted outside loops for full Gaudi2 VLIW pipelining!).
//
// Exact Qwen4-35B-A3B math (C = 4, H = 2048, D = 8192, pre-folded w_p1 = 1 + w in F32, eps = 1e-6):
//   1. If do_combine (flags & 1):
//        x_res_out[r, c*H + j] = bf16(fp32(x_res_in[r, c*H + j]) + alpha_in[r, c] * fp32(block_out[r, j]))
//        (100% race-free IN-PLACE when x_res_out == x_res_in!)
//   2. If do_norm (flags & 2):
//        Grouped (flags & 16 == 0): per-branch rrms[c] = rsqrt(mean_{j=0..H-1}(x[r, c*H+j]^2) + eps)
//        Ungrouped (flags & 16 != 0): single rrms across all 4*H elements (covers MTP pre_fc_norm_hidden!)
//        x_norm[r, c*H + j] = bf16(fp32(x[r, c*H + j]) * rrms * w_p1[c*H + j])
//   3. If do_inj (flags & 8, requires do_norm):
//        alpha_out[r, k] = 2.0f * sigmoid(dot(x_norm[r, :], w_inj[k, :]) * 0.25f)   for k = 0..3
//        (100% race-free IN-PLACE when alpha_out == alpha_in!)
//   4. If do_quant (flags & 4, requires do_norm):
//        scale[r] = max(amax(|x_norm[r, :]|), 1e-12f) / 240.0f
//        x_norm_f8[r, d] = fp8_e4m3_143_safe(clamp(x_norm[r, d] / scale[r], -240, 240))  (no 0x80, < 0x78)
//
// Tensors (dim 0 fastest):
//   0 x_res_in    BF16 [8192, T]   incoming 4-stream HC residual
//   1 block_out   BF16 [2048, T]   previous block output (unread if !(flags & 1))
//   2 alpha_in    F32  [4, T]      previous block injection alpha (unread if !(flags & 1))
//   3 w_p1        F32  [8192]      pre-folded GemmaRMSNorm (1 + w) in linear F32 (unread if !(flags & 2))
//   4 w_inj       BF16 [8192, 4]   block_inject_weight (unread if !(flags & 8))
//   5 x_res_out   BF16 [8192, T]   updated residual (unwritten if !(flags & 1); may alias x_res_in)
//   6 x_norm      BF16 [8192, T]   grouped GemmaRMSNorm output (unwritten if !(flags & 2))
//   7 x_norm_f8   F8   [8192, T]   optional Gaudi2-safe FP8 x_norm (unwritten if !(flags & 4))
//   8 x_norm_s    F32  [1, T]      optional per-row FP8 scale (unwritten if !(flags & 4))
//   9 alpha_out   F32  [4, T]      optional next-block alpha (unwritten if !(flags & 8); may alias alpha_in)
// Scalar SRFs:
//   S0 float eps    (1e-6f)
//   S1 int   flags  (bit 0: do_combine; bit 1: do_norm; bit 2: do_quant; bit 3: do_inj; bit 4: ungrouped_norm)
// Index space: dim 1 = row [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define HC_CN_MAX_TILES 64   // 64 * 128 = 8192 elements
#define HC_CN_MAX_HTILES 16  // 16 * 128 = 2048 elements

__local__ float64   hc_w_ev[HC_CN_MAX_TILES];     // 16 KiB VLM
__local__ float64   hc_w_od[HC_CN_MAX_TILES];     // 16 KiB VLM
__local__ bfloat128 hc_x_buf[HC_CN_MAX_TILES];    // 16 KiB VLM
__local__ bfloat128 hc_blk_buf[HC_CN_MAX_HTILES]; //  4 KiB VLM

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 q4_sigmoid_f32_safe(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -80.0f), 80.0f);
    return dm_rcp(1.0f + dm_exp_f32(-xc));
}

void main(tensor x_res_in, tensor block_out, tensor alpha_in, tensor w_p1, tensor w_inj,
          tensor x_res_out, tensor x_norm, tensor x_norm_f8, tensor x_norm_s, tensor alpha_out,
          float eps, int flags) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(x_res_in, 0);
    const int H = D >> 2;             // 2048
    const int tiles_h = H >> 7;       // 16
    const int total_tiles = D >> 7;   // 64
    const float inv_h = 1.0f / (float)H;
    const float inv_d = 1.0f / (float)D;

    const int do_combine = flags & 1;
    const int do_norm    = (flags >> 1) & 1;
    const int do_quant   = do_norm && ((flags >> 2) & 1);
    const int do_inj     = do_norm && ((flags >> 3) & 1);
    const int ungrouped  = (flags >> 4) & 1;

    if (do_norm) {
        const uint64 lid_u = read_lane_id_4b_b();
        const uint64 shuf_eo_u = ((((lid_u & 3u) << 1) | ((lid_u >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid_u >> 2) & 1u);
#pragma nounroll
        for (int t = 0; t < total_tiles; ++t) {
            const int col = t << 7;
            const float64 lo = v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, w_p1);
            const float64 hi = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, w_p1);
            const float64_pair_t wp = dm_deinterleave_f32_128(lo, hi, shuf_eo, pick_hi);
            hc_w_ev[t] = wp.v1;
            hc_w_od[t] = wp.v2;
        }
    }

    const int64 lid = as_int64(read_lane_id_4b_b());

    for (int r = start[1]; r < end[1]; ++r) {
        float a_in[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (do_combine) {
            a_in[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, alpha_in));
            a_in[1] = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, alpha_in));
            a_in[2] = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, alpha_in));
            a_in[3] = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, alpha_in));
#pragma nounroll
            for (int t = 0; t < tiles_h; t += 2) {
                const int c0 = t << 7;
                hc_blk_buf[t]     = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, block_out);
                hc_blk_buf[t + 1] = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, block_out);
            }
        }

        // Pass 1: Combine (optional) + cache in VLM + sum-of-squares (ZERO branches inside inner tile loops!).
        float64 sq_branch[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g * tiles_h;
            const int g_col = g * H;
            float128 sq0 = {0}, sq1 = {0};

            if (do_combine) {
                const float ag = a_in[g];
#pragma nounroll
                for (int t = 0; t < tiles_h; t += 2) {
                    const int c0 = g_col + (t << 7);
                    const int c1 = c0 + 128;
                    const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_res_in));
                    const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(hc_blk_buf[t]);
                    const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(hc_blk_buf[t + 1]);

                    float64_pair_t o0, o1;
                    o0.v1 = v_f32_mac_b(b0.v1, ag, x0.v1);
                    o0.v2 = v_f32_mac_b(b0.v2, ag, x0.v2);
                    o1.v1 = v_f32_mac_b(b1.v1, ag, x1.v1);
                    o1.v2 = v_f32_mac_b(b1.v2, ag, x1.v2);

                    const bfloat128 h0 = v_convert_f32_to_bf16_all_b(o0);
                    const bfloat128 h1 = v_convert_f32_to_bf16_all_b(o1);
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_res_out, h0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_res_out, h1);
                    hc_x_buf[g_tile + t]     = h0;
                    hc_x_buf[g_tile + t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            } else if (do_norm) {
#pragma nounroll
                for (int t = 0; t < tiles_h; t += 2) {
                    const int c0 = g_col + (t << 7);
                    const int c1 = c0 + 128;
                    const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x_res_in);
                    const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x_res_in);
                    hc_x_buf[g_tile + t]     = h0;
                    hc_x_buf[g_tile + t + 1] = h1;
                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                }
            }

            sq_branch[g] = (sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2);
        }

        if (!do_norm) continue;

        float64 rrms[4];
        if (!ungrouped) {
            const float64 v0 = dm_row_sum(sq_branch[0]) * inv_h + eps;
            const float64 v1 = dm_row_sum(sq_branch[1]) * inv_h + eps;
            const float64 v2 = dm_row_sum(sq_branch[2]) * inv_h + eps;
            const float64 v3 = dm_row_sum(sq_branch[3]) * inv_h + eps;
            DM_RSQRT2_FMA(v0, v1, rrms[0], rrms[1]);
            DM_RSQRT2_FMA(v2, v3, rrms[2], rrms[3]);
        } else {
            const float64 sq_all = (sq_branch[0] + sq_branch[1]) + (sq_branch[2] + sq_branch[3]);
            const float64 rr = dm_rsqrt(dm_row_sum(sq_all) * inv_d + eps);
            rrms[0] = rr; rrms[1] = rr; rrms[2] = rr; rrms[3] = rr;
        }

        // Pass 2A: Zero-branch normalize -> x_norm BF16 + VLM cache + BF16 absmax!
        bfloat128 m0 = (bfloat128)0, m1 = (bfloat128)0;
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g * tiles_h;
            const float64 rg = rrms[g];
#pragma nounroll
            for (int t = 0; t < tiles_h; t += 2) {
                const int idx0 = g_tile + t;
                const int idx1 = idx0 + 1;
                const int c0 = idx0 << 7;
                const int c1 = c0 + 128;

                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hc_x_buf[idx0]);
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hc_x_buf[idx1]);
                f0.v1 = (f0.v1 * rg) * hc_w_ev[idx0];
                f0.v2 = (f0.v2 * rg) * hc_w_od[idx0];
                f1.v1 = (f1.v1 * rg) * hc_w_ev[idx1];
                f1.v2 = (f1.v2 * rg) * hc_w_od[idx1];

                const bfloat128 n0 = v_convert_f32_to_bf16_all_b(f0);
                const bfloat128 n1 = v_convert_f32_to_bf16_all_b(f1);
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm, n0);
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, x_norm, n1);
                hc_x_buf[idx0] = n0;
                hc_x_buf[idx1] = n1;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(n0));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(n1));
            }
        }

        // Pass 2B (optional): Fused w_inj [4, 8192] dot products reading x_norm straight from VLM!
        if (do_inj) {
            float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
            float128 e0 = {0}, e1 = {0}, e2 = {0}, e3 = {0};
#pragma nounroll
            for (int t = 0; t < total_tiles; t += 2) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const bfloat128 n0 = hc_x_buf[t];
                const bfloat128 n1 = hc_x_buf[t + 1];
                d0 = v_bf16_mac_acc32_b(n0, v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, w_inj), d0, (e_no_negation) << 1);
                d1 = v_bf16_mac_acc32_b(n0, v_bf16_ld_tnsr_b((int5){c0, 1, 0, 0, 0}, w_inj), d1, (e_no_negation) << 1);
                d2 = v_bf16_mac_acc32_b(n0, v_bf16_ld_tnsr_b((int5){c0, 2, 0, 0, 0}, w_inj), d2, (e_no_negation) << 1);
                d3 = v_bf16_mac_acc32_b(n0, v_bf16_ld_tnsr_b((int5){c0, 3, 0, 0, 0}, w_inj), d3, (e_no_negation) << 1);
                e0 = v_bf16_mac_acc32_b(n1, v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, w_inj), e0, (e_no_negation) << 1);
                e1 = v_bf16_mac_acc32_b(n1, v_bf16_ld_tnsr_b((int5){c1, 1, 0, 0, 0}, w_inj), e1, (e_no_negation) << 1);
                e2 = v_bf16_mac_acc32_b(n1, v_bf16_ld_tnsr_b((int5){c1, 2, 0, 0, 0}, w_inj), e2, (e_no_negation) << 1);
                e3 = v_bf16_mac_acc32_b(n1, v_bf16_ld_tnsr_b((int5){c1, 3, 0, 0, 0}, w_inj), e3, (e_no_negation) << 1);
            }
            const float64 s0 = dm_row_sum((d0.v1 + e0.v1) + (d0.v2 + e0.v2));
            const float64 s1 = dm_row_sum((d1.v1 + e1.v1) + (d1.v2 + e1.v2));
            const float64 s2 = dm_row_sum((d2.v1 + e2.v1) + (d2.v2 + e2.v2));
            const float64 s3 = dm_row_sum((d3.v1 + e3.v1) + (d3.v2 + e3.v2));
            float64 dot4 = s0;
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)1, as_int64(s1), as_int64(dot4)));
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)2, as_int64(s2), as_int64(dot4)));
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)3, as_int64(s3), as_int64(dot4)));
            const float64 a4 = 2.0f * q4_sigmoid_f32_safe(dot4 * 0.25f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, alpha_out, a4, 3, 0);
        }

        // Pass 3 (optional): Per-row Gaudi2-safe FP8 quantization (max=240.0, no 0x80).
        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_norm_s, sc_p.v1, 0, 0);

            const int iv = total_tiles >> 1;
#pragma nounroll
            for (int k = 0; k < iv; ++k) {
                const int c0 = k << 8;
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(hc_x_buf[k << 1]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(hc_x_buf[(k << 1) + 1]);
                const minifloat256 q = q4_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv_scale, fa.v2 * inv_scale, fb.v1 * inv_scale, fb.v2 * inv_scale));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, x_norm_f8, q);
            }
        }
    }
}
