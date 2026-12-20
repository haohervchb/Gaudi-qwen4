// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Standalone HC Injection Alpha Projection.
//
// Exact Qwen4-35B-A3B math:
//   alpha[r, k] = out_mult * sigmoid(dot(x_norm[r, :], w_inj[k, :]) * in_scale)   for k = 0..3
//   (default: in_scale = 0.25f, out_mult = 2.0f; eliminates padded 128-col MME for w_inj [4, 8192]!)
//
// Optimization: when a TPC core owns >= 2 rows and D <= 8192, preloads all 64 KiB of w_inj [4, 8192]
// ONCE into Large-VLM (64 KiB <= 80 KiB), eliminating 85x redundant HBM reads & HBM bank contention!
//
// Tensors (dim 0 fastest):
//   0 x_norm     BF16 [D, T]    normalized 4-stream HC state (D % 256 == 0, e.g. 8192)
//   1 w_inj      BF16 [D, 4]    block_inject_weight [4, 8192]
//   2 alpha_out  F32  [4, T]    computed HC injection weights
// Scalar SRFs:
//   S0 float in_scale   (0.25f)
//   S1 float out_mult   (2.0f)
// Index space: dim 1 = row [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define INJ_MAX_TILES 64  // 64 * 128 = 8192 -> 4 * 64 * 256B = 64 KiB VLM (<= 80 KiB Large-VLM!)

__local__ bfloat128 inj_w_vlm[4 * INJ_MAX_TILES];

static inline float64 q4_sigmoid_f32_safe(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -80.0f), 80.0f);
    return dm_rcp(1.0f + dm_exp_f32(-xc));
}

void main(tensor x_norm, tensor w_inj, tensor alpha_out, float in_scale, float out_mult) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(x_norm, 0);
    const int n_tiles = D >> 7;
    const int n_rows = end[1] - start[1];
    const int use_vlm = (n_rows >= 2) && (n_tiles <= INJ_MAX_TILES);
    const int64 lid = as_int64(read_lane_id_4b_b());

    if (use_vlm) {
        // Preload w_inj [4, D] ONCE into VLM (interleaved by tile for contiguous ld_l_v streaming!).
#pragma nounroll
        for (int t = 0; t < n_tiles; ++t) {
            const int col = t << 7;
            const int base = t << 2;
            inj_w_vlm[base + 0] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_inj);
            inj_w_vlm[base + 1] = v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, w_inj);
            inj_w_vlm[base + 2] = v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, w_inj);
            inj_w_vlm[base + 3] = v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, w_inj);
        }

        for (int r = start[1]; r < end[1]; ++r) {
            float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
            float128 e0 = {0}, e1 = {0}, e2 = {0}, e3 = {0};

#pragma nounroll
            for (int t = 0; t < n_tiles; t += 2) {
                const int col = t << 7;
                const int b0 = t << 2;
                const int b1 = b0 + 4;
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, x_norm);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, x_norm);

                d0 = v_bf16_mac_acc32_b(x0, inj_w_vlm[b0 + 0], d0, (e_no_negation) << 1);
                d1 = v_bf16_mac_acc32_b(x0, inj_w_vlm[b0 + 1], d1, (e_no_negation) << 1);
                d2 = v_bf16_mac_acc32_b(x0, inj_w_vlm[b0 + 2], d2, (e_no_negation) << 1);
                d3 = v_bf16_mac_acc32_b(x0, inj_w_vlm[b0 + 3], d3, (e_no_negation) << 1);

                e0 = v_bf16_mac_acc32_b(x1, inj_w_vlm[b1 + 0], e0, (e_no_negation) << 1);
                e1 = v_bf16_mac_acc32_b(x1, inj_w_vlm[b1 + 1], e1, (e_no_negation) << 1);
                e2 = v_bf16_mac_acc32_b(x1, inj_w_vlm[b1 + 2], e2, (e_no_negation) << 1);
                e3 = v_bf16_mac_acc32_b(x1, inj_w_vlm[b1 + 3], e3, (e_no_negation) << 1);
            }

            const float64 s0 = dm_row_sum((d0.v1 + e0.v1) + (d0.v2 + e0.v2));
            const float64 s1 = dm_row_sum((d1.v1 + e1.v1) + (d1.v2 + e1.v2));
            const float64 s2 = dm_row_sum((d2.v1 + e2.v1) + (d2.v2 + e2.v2));
            const float64 s3 = dm_row_sum((d3.v1 + e3.v1) + (d3.v2 + e3.v2));

            float64 dot4 = s0;
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)1, as_int64(s1), as_int64(dot4)));
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)2, as_int64(s2), as_int64(dot4)));
            dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)3, as_int64(s3), as_int64(dot4)));

            const float64 a4 = out_mult * q4_sigmoid_f32_safe(dot4 * in_scale);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, alpha_out, a4, 3, 0);
        }
        return;
    }

    // Direct streaming path for 1 row/core (decode T <= 24) or D > 8192.
    for (int r = start[1]; r < end[1]; ++r) {
        float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
        float128 e0 = {0}, e1 = {0}, e2 = {0}, e3 = {0};

#pragma nounroll
        for (int col = 0; col < D; col += 256) {
            const int c1 = col + 128;
            const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, x_norm);
            const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c1,  r, 0, 0, 0}, x_norm);

            d0 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_inj), d0, (e_no_negation) << 1);
            d1 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, w_inj), d1, (e_no_negation) << 1);
            d2 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, w_inj), d2, (e_no_negation) << 1);
            d3 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, w_inj), d3, (e_no_negation) << 1);

            e0 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, w_inj), e0, (e_no_negation) << 1);
            e1 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b((int5){c1, 1, 0, 0, 0}, w_inj), e1, (e_no_negation) << 1);
            e2 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b((int5){c1, 2, 0, 0, 0}, w_inj), e2, (e_no_negation) << 1);
            e3 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b((int5){c1, 3, 0, 0, 0}, w_inj), e3, (e_no_negation) << 1);
        }

        const float64 s0 = dm_row_sum((d0.v1 + e0.v1) + (d0.v2 + e0.v2));
        const float64 s1 = dm_row_sum((d1.v1 + e1.v1) + (d1.v2 + e1.v2));
        const float64 s2 = dm_row_sum((d2.v1 + e2.v1) + (d2.v2 + e2.v2));
        const float64 s3 = dm_row_sum((d3.v1 + e3.v1) + (d3.v2 + e3.v2));

        float64 dot4 = s0;
        dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)1, as_int64(s1), as_int64(dot4)));
        dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)2, as_int64(s2), as_int64(dot4)));
        dot4 = as_float64(v_i32_sel_eq_i32_b(lid, (int64)3, as_int64(s3), as_int64(dot4)));

        const float64 a4 = out_mult * q4_sigmoid_f32_safe(dot4 * in_scale);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, alpha_out, a4, 3, 0);
    }
}
