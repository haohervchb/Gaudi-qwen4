// SPDX-License-Identifier: Apache-2.0
// Decode V7 Compact Fused 24-TPC FP8 HC Down-Projection + Descale + SiLU(x * 0.25) + BF16 Round (`T = 1..64`):
//   Replaces `hc_down_f8` MME + SOB barrier + `hc_silu_div4` TPC with ONE single 24-TPC launch!
//   - Native HBM weight layout `down_w F8 [8192, 256]` (ZERO transpose, SW_L0CS streaming bypass!).
//   - 100% pure vector path, ZERO inner-loop VRF spills, `.text < 16 KiB`!
//   - Identical sequential `k = 0..8191 step 256` FP8->FP32 accumulation for EVERY `T = 1..64`
//     -> 100.000000% BIT-EXACT across T=1, T=4, T=8, T=16, T=32, T=64!
//
// Tensors (5, dim 0 fastest):
//   0 x_norm_f8   F8   [8192, R]   (SRAM)
//   1 down_w      F8   [8192, 256] (HBM, native [N=256, K=8192] row-major)
//   2 x_norm_s    F32  [64, R]     (SRAM, lane 0 = per-row FP8 scale)
//   3 down_s      F32  [256]       (HBM, linear per-col scale)
//   4 z_low_f32   F32  [256, R]    (SRAM, BF16-rounded SiLU output stored as F32)
// SRFs (1):
//   S0 int T  (valid tokens, 1..64)
// Index space: dim 1 = item in [0 .. 64 * ((T + 7) >> 3)) -> add_tpc(..., 64 * n_tb, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 hcd_out_vlm[4];

static inline float64 hcd_round_bf16(float64 v) {
    const bfloat128 b = v_convert_f32_to_bf16_all_b((float64_pair_t){v, v});
    return v_convert_bf16_to_f32_all_b(b).v1;
}

static inline float64 hcd_silu_bf16(float64 z) {
    const float64   o = z * dm_sigmoid_f32(z);
    const bfloat128 b = v_convert_f32_to_bf16_all_b((float64_pair_t){o, o});
    return v_convert_bf16_to_f32_all_b(b).v1;
}

static inline float64 hcd_reduce_acc(float256 a) {
    return dm_row_sum((a.v1 + a.v2) + (a.v3 + a.v4));
}

void main(tensor x_norm_f8, tensor down_w, tensor x_norm_s, tensor down_s, tensor z_low_f32, int T) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lid = (int64)read_lane_id_4b_b();

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int tb = item >> 6;
        const int n0 = (item & 63) << 2;
        const int r0 = tb << 3;
        const int rem = T - r0;
        const int nt = (rem >= 8) ? 8 : rem;
        if (nt <= 0) continue;

        const float64 ds4 = v_f32_ld_tnsr_partial_b((int5){n0, 0, 0, 0, 0}, down_s, 3, 0, SW_L0CS, (float64)0.0f);

        if (nt == 1) {
            // T=1 fast path: 4 outputs simultaneously (4 HBM streams/TPC, 21 VRFs, 0 spills!)
            float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            minifloat256 w0 = v_f8_ld_tnsr_b((int5){0, n0 + 0, 0, 0, 0}, down_w, SW_L0CS);
            minifloat256 w1 = v_f8_ld_tnsr_b((int5){0, n0 + 1, 0, 0, 0}, down_w, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b((int5){0, n0 + 2, 0, 0, 0}, down_w, SW_L0CS);
            minifloat256 w3 = v_f8_ld_tnsr_b((int5){0, n0 + 3, 0, 0, 0}, down_w, SW_L0CS);
            minifloat256 x  = v_f8_ld_tnsr_b((int5){0, r0,     0, 0, 0}, x_norm_f8);
#pragma clang loop unroll(disable)
            for (int k = 0; k < 7936; k += 256) {
                const int kn = k + 256;
                a0 = v_f8_mac_acc32_b(w0, x, a0, SW_FP8_BIAS7); w0 = v_f8_ld_tnsr_b((int5){kn, n0 + 0, 0, 0, 0}, down_w, SW_L0CS);
                a1 = v_f8_mac_acc32_b(w1, x, a1, SW_FP8_BIAS7); w1 = v_f8_ld_tnsr_b((int5){kn, n0 + 1, 0, 0, 0}, down_w, SW_L0CS);
                a2 = v_f8_mac_acc32_b(w2, x, a2, SW_FP8_BIAS7); w2 = v_f8_ld_tnsr_b((int5){kn, n0 + 2, 0, 0, 0}, down_w, SW_L0CS);
                a3 = v_f8_mac_acc32_b(w3, x, a3, SW_FP8_BIAS7); w3 = v_f8_ld_tnsr_b((int5){kn, n0 + 3, 0, 0, 0}, down_w, SW_L0CS);
                x  = v_f8_ld_tnsr_b((int5){kn, r0, 0, 0, 0}, x_norm_f8);
            }
            a0 = v_f8_mac_acc32_b(w0, x, a0, SW_FP8_BIAS7);
            a1 = v_f8_mac_acc32_b(w1, x, a1, SW_FP8_BIAS7);
            a2 = v_f8_mac_acc32_b(w2, x, a2, SW_FP8_BIAS7);
            a3 = v_f8_mac_acc32_b(w3, x, a3, SW_FP8_BIAS7);

            float64 dots = hcd_reduce_acc(a0);
            dots = v_f32_sel_eq_i32_b(lid, 1, hcd_reduce_acc(a1), dots);
            dots = v_f32_sel_eq_i32_b(lid, 2, hcd_reduce_acc(a2), dots);
            dots = v_f32_sel_eq_i32_b(lid, 3, hcd_reduce_acc(a3), dots);
            const float64 sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r0, 0, 0, 0}, x_norm_s), 0) * 0.25f;
            v_f32_st_tnsr_partial((int5){n0, r0, 0, 0, 0}, z_low_f32,
                                  hcd_silu_bf16(hcd_round_bf16(dots) * (ds4 * sa)), 3, 0);
        } else {
            // General nt = 2..8 path: 1 output x up to 8 tokens simultaneously (8x weight reuse -> 1x HBM!)
            // Clamped token indices avoid branching inside the inner k-loop!
            const int r1 = (nt > 1) ? (r0 + 1) : r0;
            const int r2 = (nt > 2) ? (r0 + 2) : r0;
            const int r3 = (nt > 3) ? (r0 + 3) : r0;
            const int r4 = (nt > 4) ? (r0 + 4) : r0;
            const int r5 = (nt > 5) ? (r0 + 5) : r0;
            const int r6 = (nt > 6) ? (r0 + 6) : r0;
            const int r7 = (nt > 7) ? (r0 + 7) : r0;

            float64 sa_vec = 0.0f;
#pragma clang loop unroll(disable)
            for (int j = 0; j < nt; ++j) {
                const float64 sj = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r0 + j, 0, 0, 0}, x_norm_s), 0) * 0.25f;
                sa_vec = v_f32_sel_eq_i32_b(lid, j, sj, sa_vec);
            }

#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int n = n0 + p;
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                float256 a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
                minifloat256 w = v_f8_ld_tnsr_b((int5){0, n, 0, 0, 0}, down_w, SW_L0CS);
                minifloat256 x = v_f8_ld_tnsr_b((int5){0, r0, 0, 0, 0}, x_norm_f8);
#pragma clang loop unroll(disable)
                for (int k = 0; k < 7936; k += 256) {
                    const int kn = k + 256;
                    a0 = v_f8_mac_acc32_b(w, x, a0, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r1, 0, 0, 0}, x_norm_f8);
                    a1 = v_f8_mac_acc32_b(w, x, a1, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r2, 0, 0, 0}, x_norm_f8);
                    a2 = v_f8_mac_acc32_b(w, x, a2, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r3, 0, 0, 0}, x_norm_f8);
                    a3 = v_f8_mac_acc32_b(w, x, a3, SW_FP8_BIAS7);
                    if (nt > 4) {
                        x = v_f8_ld_tnsr_b((int5){k, r4, 0, 0, 0}, x_norm_f8);
                        a4 = v_f8_mac_acc32_b(w, x, a4, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r5, 0, 0, 0}, x_norm_f8);
                        a5 = v_f8_mac_acc32_b(w, x, a5, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r6, 0, 0, 0}, x_norm_f8);
                        a6 = v_f8_mac_acc32_b(w, x, a6, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){k, r7, 0, 0, 0}, x_norm_f8);
                        a7 = v_f8_mac_acc32_b(w, x, a7, SW_FP8_BIAS7);
                    }
                    w = v_f8_ld_tnsr_b((int5){kn, n,  0, 0, 0}, down_w, SW_L0CS);
                    x = v_f8_ld_tnsr_b((int5){kn, r0, 0, 0, 0}, x_norm_f8);
                }
                a0 = v_f8_mac_acc32_b(w, x, a0, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r1, 0, 0, 0}, x_norm_f8);
                a1 = v_f8_mac_acc32_b(w, x, a1, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r2, 0, 0, 0}, x_norm_f8);
                a2 = v_f8_mac_acc32_b(w, x, a2, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r3, 0, 0, 0}, x_norm_f8);
                a3 = v_f8_mac_acc32_b(w, x, a3, SW_FP8_BIAS7);
                if (nt > 4) {
                    x = v_f8_ld_tnsr_b((int5){7936, r4, 0, 0, 0}, x_norm_f8);
                    a4 = v_f8_mac_acc32_b(w, x, a4, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r5, 0, 0, 0}, x_norm_f8);
                    a5 = v_f8_mac_acc32_b(w, x, a5, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r6, 0, 0, 0}, x_norm_f8);
                    a6 = v_f8_mac_acc32_b(w, x, a6, SW_FP8_BIAS7); x = v_f8_ld_tnsr_b((int5){7936, r7, 0, 0, 0}, x_norm_f8);
                    a7 = v_f8_mac_acc32_b(w, x, a7, SW_FP8_BIAS7);
                }
                float64 d = hcd_reduce_acc(a0);
                d = v_f32_sel_eq_i32_b(lid, 1, hcd_reduce_acc(a1), d);
                d = v_f32_sel_eq_i32_b(lid, 2, hcd_reduce_acc(a2), d);
                d = v_f32_sel_eq_i32_b(lid, 3, hcd_reduce_acc(a3), d);
                if (nt > 4) {
                    d = v_f32_sel_eq_i32_b(lid, 4, hcd_reduce_acc(a4), d);
                    d = v_f32_sel_eq_i32_b(lid, 5, hcd_reduce_acc(a5), d);
                    d = v_f32_sel_eq_i32_b(lid, 6, hcd_reduce_acc(a6), d);
                    d = v_f32_sel_eq_i32_b(lid, 7, hcd_reduce_acc(a7), d);
                }
                const float64 ds_n = v_f32_shuffle_b(ds4, (uchar256)(0x80 | p), 0, ds4);
                const float64 ds_b = v_f32_mov_dual_group_all_b(ds_n, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ds_n);
                hcd_out_vlm[p] = hcd_silu_bf16(hcd_round_bf16(d) * (sa_vec * ds_b));
            }
            const float64 o0 = hcd_out_vlm[0], o1 = hcd_out_vlm[1], o2 = hcd_out_vlm[2], o3 = hcd_out_vlm[3];
#pragma clang loop unroll(disable)
            for (int j = 0; j < nt; ++j) {
                const uchar256 shj = (uchar256)(0x80 | j);
                float64 v0 = v_f32_shuffle_b(o0, shj, 0, o0);
                float64 v1 = v_f32_shuffle_b(o1, shj, 0, o1);
                float64 v2 = v_f32_shuffle_b(o2, shj, 0, o2);
                float64 v3 = v_f32_shuffle_b(o3, shj, 0, o3);
                float64 v = v_f32_sel_eq_i32_b(lid, 1, v1, v0);
                v = v_f32_sel_eq_i32_b(lid, 2, v2, v);
                v = v_f32_sel_eq_i32_b(lid, 3, v3, v);
                v_f32_st_tnsr_partial((int5){n0, r0 + j, 0, 0, 0}, z_low_f32, v, 3, 0);
            }
        }
    }
}
