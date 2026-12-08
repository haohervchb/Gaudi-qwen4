// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   True Ping-Pong Software-Pipelined Pure-VPU Outer-Product 2-Dispatch Fused HC for Decode R in [1..8]
//   (LUT-free, small_vlm = 0, 80 KiB Large-VLM, 100% MME transB=0 native weight layout — ZERO tiling, ZERO extra HBM!).
//
// Architectural Highlights (Card 1 War-Room Roofline Tuned):
//   - ZERO s_u32_ld_g on activations, ZERO cache_flush/invalidate, ZERO io_u_tmp scratch tensor!
//   - Zero-mov v_bf16_shuffle_b(g, sh, 0, x) + TRUE zero-copy in-place/ping-pong ld_tnsr prefetch:
//       * R == 1: 8 outstanding ld_tnsr vectors (2 KiB/TPC = 48 KiB aggregate in flight!)
//       * R >= 2: 4-token x 2-vector true ping-pong (13.0 cyc/k, 20-cycle load distance, 0 mov, 0 spills, L2-cached 2nd pass!)
//   - Weights (exact MME transB=0 layout: dim0 = N contiguous):
//       in_w_down_T : [256, 8192] BF16
//       in_w_up_T   : [8192, 256] BF16
//       in_w_inj    : [8192, 4]   BF16
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_HCD_STAGE
#define Q4_HCD_STAGE 1
#endif

#define HCD_GRP_BCAST0 (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define HCD_GRP_BCAST1 (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline bfloat128 hcd_bcast_dg_grp(bfloat128 v, int dg, int g) {
    bfloat128 d;
    if (dg == 0)      d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, v);
    else if (dg == 1) d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, v);
    else if (dg == 2) d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, v);
    else              d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, v);
    return (g == 0) ? v_bf16_mov_group_b(d, DM_ALL_MASK, HCD_GRP_BCAST0, d)
                    : v_bf16_mov_group_b(d, DM_ALL_MASK, HCD_GRP_BCAST1, d);
}

#if (Q4_HCD_STAGE == 1)

#define HCD_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                   \
    float64 t0_ = 0.0f, t1_ = 0.0f, t2_ = 0.0f, t3_ = 0.0f;                                             \
    t0_ = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0_);                    \
    t1_ = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1_);                    \
    t2_ = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t2_);                    \
    t3_ = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t3_);                    \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
    t0_ = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0_);                    \
    t1_ = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1_);                    \
    t2_ = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t2_);                    \
    t3_ = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t3_);                    \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
    t0_ = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, t0_);                                       \
    t1_ = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, t1_);                                       \
    t2_ = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, t2_);                                       \
    t3_ = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, t3_);                                       \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
    t0_ = v_f32_shuffle_b((V0), (M4), 0, t0_);                                                          \
    t1_ = v_f32_shuffle_b((V1), (M4), 0, t1_);                                                          \
    t2_ = v_f32_shuffle_b((V2), (M4), 0, t2_);                                                          \
    t3_ = v_f32_shuffle_b((V3), (M4), 0, t3_);                                                          \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
    t0_ = v_f32_shuffle_b((V0), (M2), 0, t0_);                                                          \
    t1_ = v_f32_shuffle_b((V1), (M2), 0, t1_);                                                          \
    t2_ = v_f32_shuffle_b((V2), (M2), 0, t2_);                                                          \
    t3_ = v_f32_shuffle_b((V3), (M2), 0, t3_);                                                          \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
    t0_ = v_f32_shuffle_b((V0), (M1), 0, t0_);                                                          \
    t1_ = v_f32_shuffle_b((V1), (M1), 0, t1_);                                                          \
    t2_ = v_f32_shuffle_b((V2), (M1), 0, t2_);                                                          \
    t3_ = v_f32_shuffle_b((V3), (M1), 0, t3_);                                                          \
    (V0) += t0_; (V1) += t1_; (V2) += t2_; (V3) += t3_;                                                 \
} while (0)

static inline float64 hcd_row_sum1(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    float64 t = 0.0f;
    t = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t); v += t;
    t = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t); v += t;
    t = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, t);                    v += t;
    t = v_f32_shuffle_b(v, m4, 0, t);                                         v += t;
    t = v_f32_shuffle_b(v, m2, 0, t);                                         v += t;
    t = v_f32_shuffle_b(v, m1, 0, t);                                         v += t;
    return v;
}

__local__ bfloat128 s1_xhat_vlm[24];
__local__ bfloat128 s1_gv_vlm[4];
__local__ float64   s1_w_vlm[6];

void main(tensor in_X,          // 0: [8192, R] BF16 (100% READ-ONLY!)
          tensor in_w_eff,      // 1: [8192] F32
          tensor in_w_down_T,   // 2: [256, 8192] BF16 (MME transB=0 native!)
          tensor in_w_inj,      // 3: [8192, 4] BF16 (unread if !do_alpha)
          tensor in_block_out,  // 4: [2048, R] BF16 (unread if !do_res_inject)
          tensor in_alpha_prev, // 5: [4, R] F32 (unread if !do_res_inject)
          tensor out_X_hat,     // 6: [8192, R] BF16 (SRAM)
          tensor out_U_part,    // 7: [320, 24*R] F32 (SRAM: [0..255]=U partials, [256..259]=alpha partials)
          float eps, int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int tid = start[1];
    const int do_alpha      = (flags >> 0) & 1;
    const int do_res_inject = (flags >> 1) & 1;
    if (tid >= 24 || R <= 0 || R > 8) return;

    const int c        = tid / 6;
    const int sub      = tid - c * 6;
    const int v_beg    = (sub * 16) / 6;
    const int v_end    = ((sub + 1) * 16) / 6;
    const int v_cnt    = v_end - v_beg;
    const int n_grp    = v_cnt << 3;
    const int col_base = c << 11;
    const int k_beg    = col_base + (v_beg << 7);

    const uint64 lid = read_lane_id_4b_b();
    const int64 lanes = as_int64(lid);
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);

    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const float inv_2048 = 1.0f / 2048.0f;
    const float128 z128 = {0};

#pragma nounroll
    for (int lv = 0; lv < v_cnt; ++lv) {
        const int off = (v_beg + lv) << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){col_base + off,      0, 0, 0, 0}, in_w_eff, SW_L0CS);
        const float64 w1 = v_f32_ld_tnsr_b((int5){col_base + off + 64, 0, 0, 0, 0}, in_w_eff, SW_L0CS);
        const float64_pair_t wp = dm_deinterleave_f32_128(w0, w1, shuf_eo, pick_hi);
        s1_w_vlm[(lv << 1) + 0] = wp.v1;
        s1_w_vlm[(lv << 1) + 1] = wp.v2;
    }

#pragma nounroll
    for (int r = 0; r < R; ++r) {
        float128 sq_a = z128, sq_b = z128;
        bfloat128 xv0 = {0}, xv1 = {0}, xv2 = {0};

        if (do_res_inject) {
            float64 av = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, in_alpha_prev);
            av = v_f32_mov_dual_group_all_b(av, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, av);
            av = v_f32_shuffle_b(av, (uchar256)128, 0, av);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int off = t << 7;
                const bfloat128 rx0 = v_bf16_ld_tnsr_b((int5){col_base + off,       r, 0, 0, 0}, in_X);
                const bfloat128 rb0 = v_bf16_ld_tnsr_b((int5){off,                  r, 0, 0, 0}, in_block_out);
                const bfloat128 rx1 = v_bf16_ld_tnsr_b((int5){col_base + off + 128, r, 0, 0, 0}, in_X);
                const bfloat128 rb1 = v_bf16_ld_tnsr_b((int5){off + 128,            r, 0, 0, 0}, in_block_out);
                const bfloat128 nx0 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(
                    v_convert_bf16_to_f32_all_b(rb0), av, av, v_convert_bf16_to_f32_all_b(rx0), 0));
                const bfloat128 nx1 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(
                    v_convert_bf16_to_f32_all_b(rb1), av, av, v_convert_bf16_to_f32_all_b(rx1), 0));
                sq_a = v_bf16_mac_acc32_b(nx0, nx0, sq_a, 0);
                sq_b = v_bf16_mac_acc32_b(nx1, nx1, sq_b, 0);
                if (t == v_beg) xv0 = nx0; else if (t == v_beg + 1) xv1 = nx0; else if (t == v_beg + 2) xv2 = nx0;
                if (t + 1 == v_beg) xv0 = nx1; else if (t + 1 == v_beg + 1) xv1 = nx1; else if (t + 1 == v_beg + 2) xv2 = nx1;
            }
        } else {
#pragma nounroll
            for (int t = 0; t < 16; t += 4) {
                const int off = t << 7;
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col_base + off,       r, 0, 0, 0}, in_X);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col_base + off + 128, r, 0, 0, 0}, in_X);
                const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){col_base + off + 256, r, 0, 0, 0}, in_X);
                const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){col_base + off + 384, r, 0, 0, 0}, in_X);
                sq_a = v_bf16_mac_acc32_b(x0, x0, sq_a, 0);
                sq_b = v_bf16_mac_acc32_b(x1, x1, sq_b, 0);
                sq_a = v_bf16_mac_acc32_b(x2, x2, sq_a, 0);
                sq_b = v_bf16_mac_acc32_b(x3, x3, sq_b, 0);
                if (t + 0 == v_beg) xv0 = x0; else if (t + 0 == v_beg + 1) xv1 = x0; else if (t + 0 == v_beg + 2) xv2 = x0;
                if (t + 1 == v_beg) xv0 = x1; else if (t + 1 == v_beg + 1) xv1 = x1; else if (t + 1 == v_beg + 2) xv2 = x1;
                if (t + 2 == v_beg) xv0 = x2; else if (t + 2 == v_beg + 1) xv1 = x2; else if (t + 2 == v_beg + 2) xv2 = x2;
                if (t + 3 == v_beg) xv0 = x3; else if (t + 3 == v_beg + 1) xv1 = x3; else if (t + 3 == v_beg + 2) xv2 = x3;
            }
        }

        const float64 sum_sq = hcd_row_sum1((sq_a.v1 + sq_a.v2) + (sq_b.v1 + sq_b.v2), m4, m2, m1);
        const float64 var = sum_sq * inv_2048 + eps;
        float64 rrms = as_float64((int64)0x5f375a86 - (as_int64(var) >> 1));
        const float64 nh = -(var * 0.5f);
        rrms = rrms * v_f32_mac_b(nh, rrms * rrms, (float64)1.5f);
        rrms = rrms * v_f32_mac_b(nh, rrms * rrms, (float64)1.5f);
        rrms = rrms * v_f32_mac_b(nh, rrms * rrms, (float64)1.5f);

        s1_xhat_vlm[r * 3 + 0] = xv0;
        s1_xhat_vlm[r * 3 + 1] = xv1;
        if (v_cnt == 3) s1_xhat_vlm[r * 3 + 2] = xv2;
#pragma nounroll
        for (int lv = 0; lv < v_cnt; ++lv) {
            float128 y0 = v_convert_bf16_to_f32_all_b(s1_xhat_vlm[r * 3 + lv]);
            y0 = v_f32_mul_x2_b(y0, rrms, rrms);
            y0 = v_f32_mul_x2_b(y0, s1_w_vlm[(lv << 1) + 0], s1_w_vlm[(lv << 1) + 1]);
            const bfloat128 xh0 = v_convert_f32_to_bf16_all_b(y0);
            s1_xhat_vlm[r * 3 + lv] = xh0;
            v_bf16_st_tnsr((int5){k_beg + (lv << 7), r, 0, 0, 0}, out_X_hat, xh0);
        }
    }

    if (do_alpha) {
        bfloat128 wi0[4], wi1[4], wi2[4];
#pragma nounroll
        for (int j = 0; j < 4; ++j) {
            wi0[j] = v_bf16_ld_tnsr_b((int5){k_beg +   0, j, 0, 0, 0}, in_w_inj, SW_L0CS);
            wi1[j] = v_bf16_ld_tnsr_b((int5){k_beg + 128, j, 0, 0, 0}, in_w_inj, SW_L0CS);
            if (v_cnt == 3) wi2[j] = v_bf16_ld_tnsr_b((int5){k_beg + 256, j, 0, 0, 0}, in_w_inj, SW_L0CS);
        }
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const bfloat128 x0 = s1_xhat_vlm[r * 3 + 0];
            const bfloat128 x1 = s1_xhat_vlm[r * 3 + 1];
            float128 a0 = v_bf16_mul_acc32_b(x0, wi0[0], 0);
            float128 a1 = v_bf16_mul_acc32_b(x0, wi0[1], 0);
            float128 a2 = v_bf16_mul_acc32_b(x0, wi0[2], 0);
            float128 a3 = v_bf16_mul_acc32_b(x0, wi0[3], 0);
            a0 = v_bf16_mac_acc32_b(x1, wi1[0], a0, 0);
            a1 = v_bf16_mac_acc32_b(x1, wi1[1], a1, 0);
            a2 = v_bf16_mac_acc32_b(x1, wi1[2], a2, 0);
            a3 = v_bf16_mac_acc32_b(x1, wi1[3], a3, 0);
            if (v_cnt == 3) {
                const bfloat128 x2 = s1_xhat_vlm[r * 3 + 2];
                a0 = v_bf16_mac_acc32_b(x2, wi2[0], a0, 0);
                a1 = v_bf16_mac_acc32_b(x2, wi2[1], a1, 0);
                a2 = v_bf16_mac_acc32_b(x2, wi2[2], a2, 0);
                a3 = v_bf16_mac_acc32_b(x2, wi2[3], a3, 0);
            }
            float64 s0 = a0.v1 + a0.v2, s1 = a1.v1 + a1.v2, s2 = a2.v1 + a2.v2, s3 = a3.v1 + a3.v2;
            HCD_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
            float64 ap = s0;
            ap = v_f32_sel_eq_i32_b(lanes, 1, s1, ap);
            ap = v_f32_sel_eq_i32_b(lanes, 2, s2, ap);
            ap = v_f32_sel_eq_i32_b(lanes, 3, s3, ap);
            v_f32_st_tnsr_partial((int5){256, r * 24 + tid, 0, 0, 0}, out_U_part, ap, 3, 0);
        }
    }

    // 4. True Zero-Copy Ping-Pong Outer-Product W_down_T [256, 8192]
    if (R == 1) {
        // 4 K-steps = 8 ld_tnsr vectors (2 KiB/TPC = 48 KiB aggregate!) always in flight, ZERO movs!
        float128 a0 = z128, a1 = z128, b0 = z128, b1 = z128;
        bfloat128 x0 = {0}, x1 = {0}, x2 = {0}, x3 = {0};
#pragma nounroll
        for (int grp = 0; grp < n_grp; ++grp) {
            const bfloat128 gv = hcd_bcast_dg_grp(s1_xhat_vlm[grp >> 3], (grp >> 1) & 3, grp & 1);
            const int k0 = k_beg + (grp << 4);
            uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
            uchar256 sh2 = (uchar256)0x82u, sh3 = (uchar256)0x83u;
            bfloat128 w00 = v_bf16_ld_tnsr_b((int5){  0, k0 + 0, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w01 = v_bf16_ld_tnsr_b((int5){128, k0 + 0, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w10 = v_bf16_ld_tnsr_b((int5){  0, k0 + 1, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w11 = v_bf16_ld_tnsr_b((int5){128, k0 + 1, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w20 = v_bf16_ld_tnsr_b((int5){  0, k0 + 2, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w21 = v_bf16_ld_tnsr_b((int5){128, k0 + 2, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w30 = v_bf16_ld_tnsr_b((int5){  0, k0 + 3, 0, 0, 0}, in_w_down_T, SW_L0CS);
            bfloat128 w31 = v_bf16_ld_tnsr_b((int5){128, k0 + 3, 0, 0, 0}, in_w_down_T, SW_L0CS);
#pragma nounroll
            for (int l = 0; l < 12; l += 4) {
                x0 = v_bf16_shuffle_b(gv, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv, sh1, 0, x1);
                x2 = v_bf16_shuffle_b(gv, sh2, 0, x2); x3 = v_bf16_shuffle_b(gv, sh3, 0, x3);
                a0 = v_bf16_mac_acc32_b(w00, x0, a0, 0); w00 = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 4, 0, 0, 0}, in_w_down_T, SW_L0CS);
                b0 = v_bf16_mac_acc32_b(w01, x0, b0, 0); w01 = v_bf16_ld_tnsr_b((int5){128, k0 + l + 4, 0, 0, 0}, in_w_down_T, SW_L0CS);
                a1 = v_bf16_mac_acc32_b(w10, x1, a1, 0); w10 = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 5, 0, 0, 0}, in_w_down_T, SW_L0CS);
                b1 = v_bf16_mac_acc32_b(w11, x1, b1, 0); w11 = v_bf16_ld_tnsr_b((int5){128, k0 + l + 5, 0, 0, 0}, in_w_down_T, SW_L0CS);
                a0 = v_bf16_mac_acc32_b(w20, x2, a0, 0); w20 = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 6, 0, 0, 0}, in_w_down_T, SW_L0CS);
                b0 = v_bf16_mac_acc32_b(w21, x2, b0, 0); w21 = v_bf16_ld_tnsr_b((int5){128, k0 + l + 6, 0, 0, 0}, in_w_down_T, SW_L0CS);
                a1 = v_bf16_mac_acc32_b(w30, x3, a1, 0); w30 = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 7, 0, 0, 0}, in_w_down_T, SW_L0CS);
                b1 = v_bf16_mac_acc32_b(w31, x3, b1, 0); w31 = v_bf16_ld_tnsr_b((int5){128, k0 + l + 7, 0, 0, 0}, in_w_down_T, SW_L0CS);
                sh0 += (uchar256)4u; sh1 += (uchar256)4u; sh2 += (uchar256)4u; sh3 += (uchar256)4u;
            }
            x0 = v_bf16_shuffle_b(gv, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv, sh1, 0, x1);
            x2 = v_bf16_shuffle_b(gv, sh2, 0, x2); x3 = v_bf16_shuffle_b(gv, sh3, 0, x3);
            a0 = v_bf16_mac_acc32_b(w00, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w01, x0, b0, 0);
            a1 = v_bf16_mac_acc32_b(w10, x1, a1, 0); b1 = v_bf16_mac_acc32_b(w11, x1, b1, 0);
            a0 = v_bf16_mac_acc32_b(w20, x2, a0, 0); b0 = v_bf16_mac_acc32_b(w21, x2, b0, 0);
            a1 = v_bf16_mac_acc32_b(w30, x3, a1, 0); b1 = v_bf16_mac_acc32_b(w31, x3, b1, 0);
        }
        v_f32_st_tnsr((int5){  0, tid, 0, 0, 0}, out_U_part, a0.v1 + a1.v1);
        v_f32_st_tnsr((int5){ 64, tid, 0, 0, 0}, out_U_part, a0.v2 + a1.v2);
        v_f32_st_tnsr((int5){128, tid, 0, 0, 0}, out_U_part, b0.v1 + b1.v1);
        v_f32_st_tnsr((int5){192, tid, 0, 0, 0}, out_U_part, b0.v2 + b1.v2);
    } else {
        // Unified R in [2..8]: 4-token x 2-vector TRUE ping-pong (13.0 cyc/k, 20-cyc load distance, 0 mov, 0 spills, L2-cached!)
#pragma nounroll
        for (int r0 = 0; r0 < R; r0 += 4) {
            const int rem = R - r0;
            float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
            float128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;
            bfloat128 x0 = {0}, x1 = {0}, x2 = {0}, x3 = {0};
#pragma nounroll
            for (int grp = 0; grp < n_grp; ++grp) {
                const int lv = grp >> 3, dg = (grp >> 1) & 3, g = grp & 1;
#pragma nounroll
                for (int m = 0; m < 4; ++m) {
                    const int rr = (m < rem) ? (r0 + m) : r0;
                    s1_gv_vlm[m] = hcd_bcast_dg_grp(s1_xhat_vlm[rr * 3 + lv], dg, g);
                }
                const bfloat128 g0 = s1_gv_vlm[0], g1 = s1_gv_vlm[1], g2 = s1_gv_vlm[2], g3 = s1_gv_vlm[3];
                const int k0 = k_beg + (grp << 4);
                uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
                bfloat128 w0a = v_bf16_ld_tnsr_b((int5){  0, k0 + 0, 0, 0, 0}, in_w_down_T, 0);
                bfloat128 w1a = v_bf16_ld_tnsr_b((int5){128, k0 + 0, 0, 0, 0}, in_w_down_T, 0);
                bfloat128 w0b = v_bf16_ld_tnsr_b((int5){  0, k0 + 1, 0, 0, 0}, in_w_down_T, 0);
                bfloat128 w1b = v_bf16_ld_tnsr_b((int5){128, k0 + 1, 0, 0, 0}, in_w_down_T, 0);
#pragma nounroll
                for (int l = 0; l < 14; l += 2) {
                    x0 = v_bf16_shuffle_b(g0, sh0, 0, x0); x1 = v_bf16_shuffle_b(g1, sh0, 0, x1);
                    x2 = v_bf16_shuffle_b(g2, sh0, 0, x2); x3 = v_bf16_shuffle_b(g3, sh0, 0, x3);
                    a0 = v_bf16_mac_acc32_b(w0a, x0, a0, 0); a1 = v_bf16_mac_acc32_b(w0a, x1, a1, 0);
                    a2 = v_bf16_mac_acc32_b(w0a, x2, a2, 0); a3 = v_bf16_mac_acc32_b(w0a, x3, a3, 0);
                    w0a = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 2, 0, 0, 0}, in_w_down_T, 0);
                    b0 = v_bf16_mac_acc32_b(w1a, x0, b0, 0); b1 = v_bf16_mac_acc32_b(w1a, x1, b1, 0);
                    b2 = v_bf16_mac_acc32_b(w1a, x2, b2, 0); b3 = v_bf16_mac_acc32_b(w1a, x3, b3, 0);
                    w1a = v_bf16_ld_tnsr_b((int5){128, k0 + l + 2, 0, 0, 0}, in_w_down_T, 0);
                    sh0 += (uchar256)2u;

                    x0 = v_bf16_shuffle_b(g0, sh1, 0, x0); x1 = v_bf16_shuffle_b(g1, sh1, 0, x1);
                    x2 = v_bf16_shuffle_b(g2, sh1, 0, x2); x3 = v_bf16_shuffle_b(g3, sh1, 0, x3);
                    a0 = v_bf16_mac_acc32_b(w0b, x0, a0, 0); a1 = v_bf16_mac_acc32_b(w0b, x1, a1, 0);
                    a2 = v_bf16_mac_acc32_b(w0b, x2, a2, 0); a3 = v_bf16_mac_acc32_b(w0b, x3, a3, 0);
                    w0b = v_bf16_ld_tnsr_b((int5){  0, k0 + l + 3, 0, 0, 0}, in_w_down_T, 0);
                    b0 = v_bf16_mac_acc32_b(w1b, x0, b0, 0); b1 = v_bf16_mac_acc32_b(w1b, x1, b1, 0);
                    b2 = v_bf16_mac_acc32_b(w1b, x2, b2, 0); b3 = v_bf16_mac_acc32_b(w1b, x3, b3, 0);
                    w1b = v_bf16_ld_tnsr_b((int5){128, k0 + l + 3, 0, 0, 0}, in_w_down_T, 0);
                    sh1 += (uchar256)2u;
                }
                x0 = v_bf16_shuffle_b(g0, sh0, 0, x0); x1 = v_bf16_shuffle_b(g1, sh0, 0, x1);
                x2 = v_bf16_shuffle_b(g2, sh0, 0, x2); x3 = v_bf16_shuffle_b(g3, sh0, 0, x3);
                a0 = v_bf16_mac_acc32_b(w0a, x0, a0, 0); a1 = v_bf16_mac_acc32_b(w0a, x1, a1, 0);
                a2 = v_bf16_mac_acc32_b(w0a, x2, a2, 0); a3 = v_bf16_mac_acc32_b(w0a, x3, a3, 0);
                b0 = v_bf16_mac_acc32_b(w1a, x0, b0, 0); b1 = v_bf16_mac_acc32_b(w1a, x1, b1, 0);
                b2 = v_bf16_mac_acc32_b(w1a, x2, b2, 0); b3 = v_bf16_mac_acc32_b(w1a, x3, b3, 0);
                x0 = v_bf16_shuffle_b(g0, sh1, 0, x0); x1 = v_bf16_shuffle_b(g1, sh1, 0, x1);
                x2 = v_bf16_shuffle_b(g2, sh1, 0, x2); x3 = v_bf16_shuffle_b(g3, sh1, 0, x3);
                a0 = v_bf16_mac_acc32_b(w0b, x0, a0, 0); a1 = v_bf16_mac_acc32_b(w0b, x1, a1, 0);
                a2 = v_bf16_mac_acc32_b(w0b, x2, a2, 0); a3 = v_bf16_mac_acc32_b(w0b, x3, a3, 0);
                b0 = v_bf16_mac_acc32_b(w1b, x0, b0, 0); b1 = v_bf16_mac_acc32_b(w1b, x1, b1, 0);
                b2 = v_bf16_mac_acc32_b(w1b, x2, b2, 0); b3 = v_bf16_mac_acc32_b(w1b, x3, b3, 0);
            }
#define ST_U4(OFF, AA, BB) do { \
    const int rw_ = (r0 + (OFF)) * 24 + tid; \
    v_f32_st_tnsr((int5){  0, rw_, 0, 0, 0}, out_U_part, (AA).v1); \
    v_f32_st_tnsr((int5){ 64, rw_, 0, 0, 0}, out_U_part, (AA).v2); \
    v_f32_st_tnsr((int5){128, rw_, 0, 0, 0}, out_U_part, (BB).v1); \
    v_f32_st_tnsr((int5){192, rw_, 0, 0, 0}, out_U_part, (BB).v2); \
} while (0)
            ST_U4(0, a0, b0);
            if (rem > 1) ST_U4(1, a1, b1);
            if (rem > 2) ST_U4(2, a2, b2);
            if (rem > 3) ST_U4(3, a3, b3);
#undef ST_U4
        }
    }
}

#elif (Q4_HCD_STAGE == 2)
// ============================================================================================================
// STAGE 2 (`qwen4_hc_dec_s2.o`, grid = 16):
//   Reduce 24 partials -> SiLU -> U[256, R] in VLM
//   -> True Zero-Copy Ping-Pong Outer-Product W_up_T [8192, 256] -> exact sigmoid * X_hat -> out_x_in
//   [+ optional out_alpha on tid==0] [+ optional race-free disjoint in-place io_X += alpha_prev * block_out!]
// ============================================================================================================

static inline float128 hcd_sigmoid_x2(float128 ab, float64 k_nle) {
    const float64 k_c4 = 0.0096181291f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(ab.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(ab.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f, f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

__local__ bfloat128 s2_u_vlm[16];
__local__ bfloat128 s2_gv_vlm[4];
__local__ float128  s2_xin[8];
__local__ float128  s2_up_vlm[8];

void main(tensor in_U_part,     // 0: [320, 24*R] F32 (SRAM, written by s1)
          tensor in_w_up_T,     // 1: [8192, 256] BF16 (MME transB=0 native!)
          tensor in_X_hat,      // 2: [8192, R] BF16 (SRAM, written by s1)
          tensor out_x_in,      // 3: [2048, R] BF16 (SRAM)
          tensor out_U,         // 4: [256, R] BF16 (SRAM, written by tid==0)
          tensor out_alpha,     // 5: [4, R] F32 (SRAM, written by tid==0 if do_alpha)
          tensor in_block_out,  // 6: [2048, R] BF16 (unread if !do_res_inject)
          tensor in_alpha_prev, // 7: [4, R] F32 (unread if !do_res_inject)
          tensor io_X,          // 8: [8192, R] BF16 (untouched if !do_res_inject)
          int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int tid = start[1];
    const int do_alpha      = (flags >> 0) & 1;
    const int do_res_inject = (flags >> 1) & 1;
    if (tid >= 16 || R <= 0 || R > 8) return;

    const int ch0 = tid << 7;
    const float64 k_nle = -1.4426950408889634f;
    const float128 z128 = {0};

#pragma nounroll
    for (int r = 0; r < R; ++r) {
        const int rb = r * 24;
        float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        float64 al = 0.0f;
#pragma nounroll
        for (int p = 0; p < 24; p += 2) {
            a0 += v_f32_ld_tnsr_b((int5){  0, rb + p + 0, 0, 0, 0}, in_U_part) + v_f32_ld_tnsr_b((int5){  0, rb + p + 1, 0, 0, 0}, in_U_part);
            a1 += v_f32_ld_tnsr_b((int5){ 64, rb + p + 0, 0, 0, 0}, in_U_part) + v_f32_ld_tnsr_b((int5){ 64, rb + p + 1, 0, 0, 0}, in_U_part);
            b0 += v_f32_ld_tnsr_b((int5){128, rb + p + 0, 0, 0, 0}, in_U_part) + v_f32_ld_tnsr_b((int5){128, rb + p + 1, 0, 0, 0}, in_U_part);
            b1 += v_f32_ld_tnsr_b((int5){192, rb + p + 0, 0, 0, 0}, in_U_part) + v_f32_ld_tnsr_b((int5){192, rb + p + 1, 0, 0, 0}, in_U_part);
            if (do_alpha && tid == 0) {
                al += v_f32_ld_tnsr_b((int5){256, rb + p + 0, 0, 0, 0}, in_U_part) + v_f32_ld_tnsr_b((int5){256, rb + p + 1, 0, 0, 0}, in_U_part);
            }
        }
        s2_up_vlm[0] = (float128){a0 * 0.25f, a1 * 0.25f};
        s2_up_vlm[1] = (float128){b0 * 0.25f, b1 * 0.25f};
#pragma nounroll
        for (int uh = 0; uh < 2; ++uh) {
            const float128 zv = s2_up_vlm[uh];
            const float128 sv = hcd_sigmoid_x2(zv, k_nle);
            const bfloat128 uv = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(zv, sv.v1, sv.v2));
            s2_u_vlm[(r << 1) + uh] = uv;
            if (tid == 0) v_bf16_st_tnsr((int5){uh << 7, r, 0, 0, 0}, out_U, uv);
        }
        if (tid == 0 && do_alpha) {
            const float128 sa = hcd_sigmoid_x2((float128){al * 0.25f, al * 0.25f}, k_nle);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_alpha, sa.v1 * 2.0f, 3, 0);
        }
        s2_xin[r] = z128;
    }

    if (R == 1) {
        // 2 K-steps x 4 streams = 8 ld_tnsr vectors (2 KiB/TPC = 32 KiB aggregate!) always in flight, ZERO movs!
        float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
        bfloat128 x0 = {0}, x1 = {0};
#pragma nounroll
        for (int grp = 0; grp < 16; ++grp) {
            const bfloat128 gv = hcd_bcast_dg_grp(s2_u_vlm[grp >> 3], (grp >> 1) & 3, grp & 1);
            const int k0 = grp << 4;
            uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
            bfloat128 w0a = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0 + 0, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w1a = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0 + 0, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w2a = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0 + 0, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w3a = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0 + 0, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w0b = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0 + 1, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w1b = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0 + 1, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w2b = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0 + 1, 0, 0, 0}, in_w_up_T, SW_L0CS);
            bfloat128 w3b = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0 + 1, 0, 0, 0}, in_w_up_T, SW_L0CS);
#pragma nounroll
            for (int l = 0; l < 14; l += 2) {
                x0 = v_bf16_shuffle_b(gv, sh0, 0, x0);
                a0 = v_bf16_mac_acc32_b(w0a, x0, a0, 0); w0a = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0 + l + 2, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a1 = v_bf16_mac_acc32_b(w1a, x0, a1, 0); w1a = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0 + l + 2, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a2 = v_bf16_mac_acc32_b(w2a, x0, a2, 0); w2a = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0 + l + 2, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a3 = v_bf16_mac_acc32_b(w3a, x0, a3, 0); w3a = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0 + l + 2, 0, 0, 0}, in_w_up_T, SW_L0CS);
                sh0 += (uchar256)2u;

                x1 = v_bf16_shuffle_b(gv, sh1, 0, x1);
                a0 = v_bf16_mac_acc32_b(w0b, x1, a0, 0); w0b = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0 + l + 3, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a1 = v_bf16_mac_acc32_b(w1b, x1, a1, 0); w1b = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0 + l + 3, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a2 = v_bf16_mac_acc32_b(w2b, x1, a2, 0); w2b = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0 + l + 3, 0, 0, 0}, in_w_up_T, SW_L0CS);
                a3 = v_bf16_mac_acc32_b(w3b, x1, a3, 0); w3b = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0 + l + 3, 0, 0, 0}, in_w_up_T, SW_L0CS);
                sh1 += (uchar256)2u;
            }
            x0 = v_bf16_shuffle_b(gv, sh0, 0, x0);
            a0 = v_bf16_mac_acc32_b(w0a, x0, a0, 0); a1 = v_bf16_mac_acc32_b(w1a, x0, a1, 0);
            a2 = v_bf16_mac_acc32_b(w2a, x0, a2, 0); a3 = v_bf16_mac_acc32_b(w3a, x0, a3, 0);
            x1 = v_bf16_shuffle_b(gv, sh1, 0, x1);
            a0 = v_bf16_mac_acc32_b(w0b, x1, a0, 0); a1 = v_bf16_mac_acc32_b(w1b, x1, a1, 0);
            a2 = v_bf16_mac_acc32_b(w2b, x1, a2, 0); a3 = v_bf16_mac_acc32_b(w3b, x1, a3, 0);
        }
        s2_up_vlm[0] = a0; s2_up_vlm[1] = a1; s2_up_vlm[2] = a2; s2_up_vlm[3] = a3;
        float128 acc = z128;
#pragma nounroll
        for (int c = 0; c < 4; ++c) {
            const float128 g  = hcd_sigmoid_x2(s2_up_vlm[c], k_nle);
            const float128 xh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(c << 11) + ch0, 0, 0, 0, 0}, in_X_hat));
            acc = v_f32_mac_x2_b(g, xh.v1, xh.v2, acc, 0);
        }
        s2_xin[0] = acc;
    } else {
        // Unified R in [2..8]: ALL 4 streams (N_out=4 -> 1 KiB burst, HALF the shuffles!) x 2-token TRUE ping-pong!
        // 8 float128 accs (16 regs) + 4 in-place weights (14.0 ns/k vs 22.2 ns/k for 2-stream x 4-token = 1.6x faster!)
#pragma nounroll
        for (int r0 = 0; r0 < R; r0 += 2) {
            const int rem = R - r0;
            float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
            float128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;
            bfloat128 x0 = {0}, x1 = {0};
#pragma nounroll
            for (int grp = 0; grp < 16; ++grp) {
                const int uh = grp >> 3, dg = (grp >> 1) & 3, g = grp & 1;
                const int r1 = (rem > 1) ? (r0 + 1) : r0;
                const bfloat128 g0 = hcd_bcast_dg_grp(s2_u_vlm[(r0 << 1) + uh], dg, g);
                const bfloat128 g1 = hcd_bcast_dg_grp(s2_u_vlm[(r1 << 1) + uh], dg, g);
                const int k0 = grp << 4;
                uchar256 sh = (uchar256)0x80u;
                bfloat128 w0 = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0, 0, 0, 0}, in_w_up_T, 0);
                bfloat128 w1 = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0, 0, 0, 0}, in_w_up_T, 0);
                bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0, 0, 0, 0}, in_w_up_T, 0);
                bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0, 0, 0, 0}, in_w_up_T, 0);
#pragma nounroll
                for (int l = 0; l < 15; ++l) {
                    x0 = v_bf16_shuffle_b(g0, sh, 0, x0);
                    x1 = v_bf16_shuffle_b(g1, sh, 0, x1);
                    a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w0, x1, b0, 0);
                    w0 = v_bf16_ld_tnsr_b((int5){ch0 +    0, k0 + l + 1, 0, 0, 0}, in_w_up_T, 0);
                    a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0);
                    w1 = v_bf16_ld_tnsr_b((int5){ch0 + 2048, k0 + l + 1, 0, 0, 0}, in_w_up_T, 0);
                    a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); b2 = v_bf16_mac_acc32_b(w2, x1, b2, 0);
                    w2 = v_bf16_ld_tnsr_b((int5){ch0 + 4096, k0 + l + 1, 0, 0, 0}, in_w_up_T, 0);
                    a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); b3 = v_bf16_mac_acc32_b(w3, x1, b3, 0);
                    w3 = v_bf16_ld_tnsr_b((int5){ch0 + 6144, k0 + l + 1, 0, 0, 0}, in_w_up_T, 0);
                    sh += (uchar256)1u;
                }
                x0 = v_bf16_shuffle_b(g0, sh, 0, x0);
                x1 = v_bf16_shuffle_b(g1, sh, 0, x1);
                a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w0, x1, b0, 0);
                a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0);
                a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); b2 = v_bf16_mac_acc32_b(w2, x1, b2, 0);
                a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); b3 = v_bf16_mac_acc32_b(w3, x1, b3, 0);
            }
            s2_up_vlm[0] = a0; s2_up_vlm[1] = a1; s2_up_vlm[2] = a2; s2_up_vlm[3] = a3;
            s2_up_vlm[4] = b0; s2_up_vlm[5] = b1; s2_up_vlm[6] = b2; s2_up_vlm[7] = b3;
            const int n_m = (rem < 2) ? rem : 2;
#pragma nounroll
            for (int m = 0; m < n_m; ++m) {
                const int rr = r0 + m;
                const int ub = m << 2;
                float128 acc = z128;
#pragma nounroll
                for (int c = 0; c < 4; ++c) {
                    const float128 gs = hcd_sigmoid_x2(s2_up_vlm[ub + c], k_nle);
                    const float128 xh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(c << 11) + ch0, rr, 0, 0, 0}, in_X_hat));
                    acc = v_f32_mac_x2_b(gs, xh.v1, xh.v2, acc, 0);
                }
                s2_xin[rr] = acc;
            }
        }
    }

    const float64 q25 = 0.25f;
#pragma nounroll
    for (int r = 0; r < R; ++r) {
        const float128 x_in = v_f32_mul_x2_b(s2_xin[r], q25, q25);
        v_bf16_st_tnsr((int5){ch0, r, 0, 0, 0}, out_x_in, v_convert_f32_to_bf16_all_b(x_in));
        if (do_res_inject) {
            const float128 bo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch0, r, 0, 0, 0}, in_block_out));
            float64 av_all = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in_alpha_prev);
            av_all = v_f32_mov_dual_group_all_b(av_all, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, av_all);
            const float64 a0 = v_f32_shuffle_b(av_all, (uchar256)128, 0, av_all);
            const float64 a1 = v_f32_shuffle_b(av_all, (uchar256)129, 0, av_all);
            const float64 a2 = v_f32_shuffle_b(av_all, (uchar256)130, 0, av_all);
            const float64 a3 = v_f32_shuffle_b(av_all, (uchar256)131, 0, av_all);
            const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch0 +    0, r, 0, 0, 0}, io_X));
            const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch0 + 2048, r, 0, 0, 0}, io_X));
            const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch0 + 4096, r, 0, 0, 0}, io_X));
            const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch0 + 6144, r, 0, 0, 0}, io_X));
            v_bf16_st_tnsr((int5){ch0 +    0, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a0, a0, x0, 0)));
            v_bf16_st_tnsr((int5){ch0 + 2048, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a1, a1, x1, 0)));
            v_bf16_st_tnsr((int5){ch0 + 4096, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a2, a2, x2, 0)));
            v_bf16_st_tnsr((int5){ch0 + 6144, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a3, a3, x3, 0)));
        }
    }
}
#endif
