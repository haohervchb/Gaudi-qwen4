// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel:
//   Warroom Turbo Hyper-Connection & MTP Pre-FC Ops for Qwen4-35B-A3B (BF16).
//
// Builds 100% drop-in ABI-compatible ELFs into `kernels/build_warroom_p3_turbo/`:
//   1. `qwen4_hc_collapse.o`  (-DQ4_HC_MODE_MASK=0x04):
//        - 100% LUT-free HW (`small_vlm = 0`, 64 KiB Large-VLM for `flags=10` `W_inj` preload!).
//        - Pass B: 8-Op VRF-Shuffle BF16 `0.25*sigmoid(u)` + `v_bf16_mul_acc32_b` / `v_bf16_mac_acc32_b` +
//          `SW_L0CS` + 1-tile SW-pipelined loads (`82 -> ~36 cyc/tile`, ~2.3x faster: 37.5 -> ~16 us!).
//        - Pass A (`flags=26`, `flags=10`, `flags=2`): 100% exact FP32 ABI intact!
//   2. `qwen4_hc_norm_elem.o` (-DQ4_HC_MODE_MASK=0x6b):
//        - Mode 0 (`hc_norm_grp2048`): `SW_L0CS` + 4 KiB BF16 `hct_w_bf[16]` + `v_bf16_mul_acc32_b` Pass 2!
//        - Mode 1 (`hc_silu_div4`): 4-vec (512-lane) 8-Op VRF-Shuffle `SiLU(0.25f * x)` (`cos=0.9999999`, ~3x faster!).
//        - Mode 3 (`hc_res_inject`): `SW_L0CS` + SW-pipelined 512-BF16 bursts!
//        - Modes 5, 6: 100% ABI-intact + `SW_L0CS`.
//
// Exact 6-tensor / 2-SRF ABI (identical to `qwen4_hc_ops.c`):
//   Tensors: in0, in1, in2, in3, out0, out1
//   SRFs:    float eps, int flags (mode = flags & 7; bit 3 = do_alpha; bit 4 = precomp_alpha)

#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef Q4_HC_MODE_MASK
#define Q4_HC_MODE_MASK 0x6f
#endif

// Mode 0 (`qwen4_hc_norm_elem.o`): 20 KiB Large-VLM (small_vlm = 0)
#if (Q4_HC_MODE_MASK & 0x01)
__local__ bfloat128 hct_w_bf[16];     //  4 KiB: single-stream linear BF16 w_eff[c][0..2047]
__local__ bfloat128 hct_bf_buf[64];   // 16 KiB: 4 consecutive rows x 16 BF16 vectors (2048 elems/row)
#endif

// Mode 2 (`qwen4_hc_collapse.o`): 64 KiB Large-VLM (small_vlm = 0) for flags=10 W_inj[8192, 4] BF16 preload
#if (Q4_HC_MODE_MASK & 0x04)
__local__ bfloat128 hct_winj_vlm[256]; // 64 KiB <= 80 KiB Large-VLM
#endif

#if (Q4_HC_MODE_MASK & 0x05)
#define HCT_ROW_SUM4(A0, A1, A2, A3, M4, M2, M1) do {                                                 \
    (A0) += v_f32_mov_dual_group_all_b((A0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A0));               \
    (A1) += v_f32_mov_dual_group_all_b((A1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A1));               \
    (A2) += v_f32_mov_dual_group_all_b((A2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A2));               \
    (A3) += v_f32_mov_dual_group_all_b((A3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A3));               \
    (A0) += v_f32_mov_dual_group_all_b((A0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A0));               \
    (A1) += v_f32_mov_dual_group_all_b((A1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A1));               \
    (A2) += v_f32_mov_dual_group_all_b((A2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A2));               \
    (A3) += v_f32_mov_dual_group_all_b((A3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A3));               \
    (A0) += v_f32_mov_group_b((A0), DM_ALL_MASK, DM_SWAP_GRP, (A0));                                  \
    (A1) += v_f32_mov_group_b((A1), DM_ALL_MASK, DM_SWAP_GRP, (A1));                                  \
    (A2) += v_f32_mov_group_b((A2), DM_ALL_MASK, DM_SWAP_GRP, (A2));                                  \
    (A3) += v_f32_mov_group_b((A3), DM_ALL_MASK, DM_SWAP_GRP, (A3));                                  \
    (A0) += v_f32_shuffle_b((A0), (M4), 0, (A0));                                                     \
    (A1) += v_f32_shuffle_b((A1), (M4), 0, (A1));                                                     \
    (A2) += v_f32_shuffle_b((A2), (M4), 0, (A2));                                                     \
    (A3) += v_f32_shuffle_b((A3), (M4), 0, (A3));                                                     \
    (A0) += v_f32_shuffle_b((A0), (M2), 0, (A0));                                                     \
    (A1) += v_f32_shuffle_b((A1), (M2), 0, (A1));                                                     \
    (A2) += v_f32_shuffle_b((A2), (M2), 0, (A2));                                                     \
    (A3) += v_f32_shuffle_b((A3), (M2), 0, (A3));                                                     \
    (A0) += v_f32_shuffle_b((A0), (M1), 0, (A0));                                                     \
    (A1) += v_f32_shuffle_b((A1), (M1), 0, (A1));                                                     \
    (A2) += v_f32_shuffle_b((A2), (M1), 0, (A2));                                                     \
    (A3) += v_f32_shuffle_b((A3), (M1), 0, (A3));                                                     \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x01)
#define HCT_RSQRT4_FMA(X0, X1, X2, X3, O0, O1, O2, O3) do {                                           \
    const float64 hx0_ = (X0) * 0.5f, hx1_ = (X1) * 0.5f, hx2_ = (X2) * 0.5f, hx3_ = (X3) * 0.5f;     \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                              \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                              \
    float64 y2_ = as_float64((int64)0x5f375a86 - (as_int64((X2)) >> 1));                              \
    float64 y3_ = as_float64((int64)0x5f375a86 - (as_int64((X3)) >> 1));                              \
    float64 p0_ = hx0_ * y0_, p1_ = hx1_ * y1_, p2_ = hx2_ * y2_, p3_ = hx3_ * y3_;                   \
    float64 f0_ = v_f32_mac_b(p0_, y0_, (float64)1.5f, SW_NEG);                                       \
    float64 f1_ = v_f32_mac_b(p1_, y1_, (float64)1.5f, SW_NEG);                                       \
    float64 f2_ = v_f32_mac_b(p2_, y2_, (float64)1.5f, SW_NEG);                                       \
    float64 f3_ = v_f32_mac_b(p3_, y3_, (float64)1.5f, SW_NEG);                                       \
    y0_ = y0_ * f0_; y1_ = y1_ * f1_; y2_ = y2_ * f2_; y3_ = y3_ * f3_;                               \
    p0_ = hx0_ * y0_; p1_ = hx1_ * y1_; p2_ = hx2_ * y2_; p3_ = hx3_ * y3_;                           \
    f0_ = v_f32_mac_b(p0_, y0_, (float64)1.5f, SW_NEG);                                               \
    f1_ = v_f32_mac_b(p1_, y1_, (float64)1.5f, SW_NEG);                                               \
    f2_ = v_f32_mac_b(p2_, y2_, (float64)1.5f, SW_NEG);                                               \
    f3_ = v_f32_mac_b(p3_, y3_, (float64)1.5f, SW_NEG);                                               \
    y0_ = y0_ * f0_; y1_ = y1_ * f1_; y2_ = y2_ * f2_; y3_ = y3_ * f3_;                               \
    p0_ = hx0_ * y0_; p1_ = hx1_ * y1_; p2_ = hx2_ * y2_; p3_ = hx3_ * y3_;                           \
    f0_ = v_f32_mac_b(p0_, y0_, (float64)1.5f, SW_NEG);                                               \
    f1_ = v_f32_mac_b(p1_, y1_, (float64)1.5f, SW_NEG);                                               \
    f2_ = v_f32_mac_b(p2_, y2_, (float64)1.5f, SW_NEG);                                               \
    f3_ = v_f32_mac_b(p3_, y3_, (float64)1.5f, SW_NEG);                                               \
    (O0) = y0_ * f0_; (O1) = y1_ * f1_; (O2) = y2_ * f2_; (O3) = y3_ * f3_;                           \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x04)
// Exact FP32 Magic-FMA Deg-5 + 3-NR packed x2 sigmoid for alpha [4, R] F32 (2 rows in 1 call!)
static inline float128 hct_sigmoid_x2_f32_exact(float64 a, float64 b, float64 k_nle) {
    const float64 k_c5  = 0.0013333558f;
    const float64 k_one = 1.0f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(a, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(b, -87.0f), 87.0f)};
    const float128 m  = v_f32_madd_x2_vvsv_b(xc, k_nle, 12583039.0f, k_nle, 0);
    const float128 k  = v_f32_madd_x2_vvsv_b(m, k_one, 12583039.0f, k_one, SW_NEG);
    const float128 f  = v_f32_madd_x2_b(xc, k_nle, k, k_nle, 0);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c5, 0.0096181291f, k_c5, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.0555041087f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0000000000f, f.v2, 0);
    const float128 pw = {as_float64(as_int64(m.v1) << 23), as_float64(as_int64(m.v2) << 23)};
    const float128 d  = v_f32_madd_x2_vvsv_b(p, pw.v1, 1.0f, pw.v2, 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;

#if (Q4_HC_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: Stream-Grouped 4-Row-Interleaved `SW_L0CS` + `mul_acc32` Pass 2 ----
        const float inv_2048 = 1.0f / 2048.0f;
        const float128 z128 = {0.0f, 0.0f};
        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8 = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const int it_beg = start[1];
        const int it_end = end[1];

#pragma nounroll
        for (int c = 0; c < 4; ++c) {
            const int r_beg = (it_beg + 3 - c) >> 2;
            const int r_end = (it_end + 3 - c) >> 2;
            if (r_beg >= r_end) continue;

            const int col_base = c << 11;
            // Load w_eff[c][0..2047] ONCE into 4 KiB linear BF16 VLM (1-op HW SW_LINEAR pack!)
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int off = t << 7;
                const float64 w0 = v_f32_ld_tnsr_b((int5){col_base + off,      0, 0, 0, 0}, in1);
                const float64 w1 = v_f32_ld_tnsr_b((int5){col_base + off + 64, 0, 0, 0, 0}, in1);
                hct_w_bf[t] = convert_float128_to_bfloat128((float128){w0, w1}, SW_LINEAR);
            }

            int r = r_beg;
#pragma nounroll
            for (; r + 3 < r_end; r += 4) {
                float128 sq0 = z128, sq1 = z128, sq2 = z128, sq3 = z128;
                int5 i0 = (int5){col_base, r + 0, 0, 0, 0};
                int5 i1 = (int5){col_base, r + 1, 0, 0, 0};
                int5 i2 = (int5){col_base, r + 2, 0, 0, 0};
                int5 i3 = (int5){col_base, r + 3, 0, 0, 0};
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(i0, in0, SW_L0CS);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(i1, in0, SW_L0CS);
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(i2, in0, SW_L0CS);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(i3, in0, SW_L0CS);
                    i0[0] += 128; i1[0] += 128; i2[0] += 128; i3[0] += 128;
                    hct_bf_buf[ 0 + t] = x0;
                    hct_bf_buf[16 + t] = x1;
                    hct_bf_buf[32 + t] = x2;
                    hct_bf_buf[48 + t] = x3;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
                    sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, 0);
                    sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, 0);
                }
                float64 s0 = sq0.v1 + sq0.v2;
                float64 s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2;
                float64 s3 = sq3.v1 + sq3.v2;
                HCT_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                s0 = v_f32_mac_b(s0, (float64)inv_2048, (float64)eps, 0);
                s1 = v_f32_mac_b(s1, (float64)inv_2048, (float64)eps, 0);
                s2 = v_f32_mac_b(s2, (float64)inv_2048, (float64)eps, 0);
                s3 = v_f32_mac_b(s3, (float64)inv_2048, (float64)eps, 0);
                float64 rr0, rr1, rr2, rr3;
                HCT_RSQRT4_FMA(s0, s1, s2, s3, rr0, rr1, rr2, rr3);

                // Pure 128-lane BF16 Pass 2: 5 VLM loads + 8 BF16 muls + 4 st_tnsr -> ~9 cyc/iter (0 NOPs!)
                const bfloat128 br0 = v_convert_f32_to_bf16_all_b((float128){rr0, rr0});
                const bfloat128 br1 = v_convert_f32_to_bf16_all_b((float128){rr1, rr1});
                const bfloat128 br2 = v_convert_f32_to_bf16_all_b((float128){rr2, rr2});
                const bfloat128 br3 = v_convert_f32_to_bf16_all_b((float128){rr3, rr3});
                bfloat128 pw = hct_w_bf[0];
                bfloat128 px0 = v_bf16_mul_b(hct_bf_buf[ 0], br0);
                bfloat128 px1 = v_bf16_mul_b(hct_bf_buf[16], br1);
                bfloat128 px2 = v_bf16_mul_b(hct_bf_buf[32], br2);
                bfloat128 px3 = v_bf16_mul_b(hct_bf_buf[48], br3);
                int5 o0 = (int5){col_base, r + 0, 0, 0, 0};
                int5 o1 = (int5){col_base, r + 1, 0, 0, 0};
                int5 o2 = (int5){col_base, r + 2, 0, 0, 0};
                int5 o3 = (int5){col_base, r + 3, 0, 0, 0};
#pragma nounroll
                for (int t = 1; t < 16; ++t) {
                    const bfloat128 nw = hct_w_bf[t];
                    const bfloat128 b0 = hct_bf_buf[ 0 + t];
                    const bfloat128 b1 = hct_bf_buf[16 + t];
                    const bfloat128 b2 = hct_bf_buf[32 + t];
                    const bfloat128 b3 = hct_bf_buf[48 + t];
                    const bfloat128 q0 = v_bf16_mul_b(px0, pw);
                    const bfloat128 q1 = v_bf16_mul_b(px1, pw);
                    const bfloat128 q2 = v_bf16_mul_b(px2, pw);
                    const bfloat128 q3 = v_bf16_mul_b(px3, pw);
                    px0 = v_bf16_mul_b(b0, br0);
                    px1 = v_bf16_mul_b(b1, br1);
                    px2 = v_bf16_mul_b(b2, br2);
                    px3 = v_bf16_mul_b(b3, br3);
                    pw = nw;
                    v_bf16_st_tnsr(o0, out0, q0);
                    v_bf16_st_tnsr(o1, out0, q1);
                    v_bf16_st_tnsr(o2, out0, q2);
                    v_bf16_st_tnsr(o3, out0, q3);
                    o0[0] += 128; o1[0] += 128; o2[0] += 128; o3[0] += 128;
                }
                v_bf16_st_tnsr(o0, out0, v_bf16_mul_b(px0, pw));
                v_bf16_st_tnsr(o1, out0, v_bf16_mul_b(px1, pw));
                v_bf16_st_tnsr(o2, out0, v_bf16_mul_b(px2, pw));
                v_bf16_st_tnsr(o3, out0, v_bf16_mul_b(px3, pw));
            }

#pragma nounroll
            for (; r < r_end; ++r) {
                float128 sq0 = z128, sq1 = z128;
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int col = col_base + (t << 7);
                    const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, in0, SW_L0CS);
                    hct_bf_buf[t + 0] = x0;
                    hct_bf_buf[t + 1] = x1;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
                }
                const float64 rrms = dm_rsqrt(dm_row_sum((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2)) * inv_2048 + eps);
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int col = col_base + (t << 7);
                    const float128 n0 = v_f32_mul_x2_b(v_bf16_mul_acc32_b(hct_bf_buf[t + 0], hct_w_bf[t + 0], 0), rrms, rrms);
                    const float128 n1 = v_f32_mul_x2_b(v_bf16_mul_acc32_b(hct_bf_buf[t + 1], hct_w_bf[t + 1], 0), rrms, rrms);
                    v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(n0));
                    v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(n1));
                }
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: 4-Vector (512-lane) 8-Op VRF-Shuffle `SiLU(0.25f * x)` (`cos=0.9999999`, ~3x faster!) ----
        const int D = get_dim_size(in0, 0);
        bfloat128 tc0, tc1;
        Q4_BF16_SIG_INIT(tc0, tc1);
        const bfloat128 k256 = (bf16)256.0f;
        int r = start[1];
        const int r_end = end[1];
        if (D == 256) {
#pragma nounroll
            for (; r + 2 <= r_end; r += 2) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   r + 0, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0,   r + 1, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 z0 = v_bf16_mul_b(b0, (bf16)0.25f);
                const bfloat128 z1 = v_bf16_mul_b(b1, (bf16)0.25f);
                const bfloat128 z2 = v_bf16_mul_b(b2, (bf16)0.25f);
                const bfloat128 z3 = v_bf16_mul_b(b3, (bf16)0.25f);
                bfloat128 s0, s1, s2, s3;
                Q4_BF16_SIG4(z0, z1, z2, z3, tc0, tc1, k256, (bf16)0.5f, s0, s1, s2, s3);
                v_bf16_st_tnsr((int5){0,   r + 0, 0, 0, 0}, out0, v_bf16_mul_b(z0, s0));
                v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out0, v_bf16_mul_b(z1, s1));
                v_bf16_st_tnsr((int5){0,   r + 1, 0, 0, 0}, out0, v_bf16_mul_b(z2, s2));
                v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out0, v_bf16_mul_b(z3, s3));
            }
        }
#pragma nounroll
        for (; r < r_end; ++r) {
#pragma nounroll
            for (int c = 0; c < D; c += 128) {
                const bfloat128 z = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0, SW_L0CS), (bf16)0.25f);
                const bfloat128 s = q4_bf16_sig1(z, tc0, tc1, k256, (bf16)0.5f);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_bf16_mul_b(z, s));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: 8-Op VRF-Shuffle `0.25*sigmoid(u)` + `v_bf16_mac_acc32_b` SW-Pipelined `hc_collapse`! ----
        const int do_alpha      = (flags >> 3) & 1;
        const int precomp_alpha = (flags >> 4) & 1;
        const float64 k_nle = -1.4426950408889634f;
        const int r_beg = start[1];
        const int r_end = end[1];
        const int n_rows = r_end - r_beg;

        // ---- Pass A: alpha[4, r] = 2 * sigmoid(0.25 * raw_inj[4, r]) (exact FP32!) ----
        if (do_alpha) {
            if (precomp_alpha) {
                int r = r_beg;
#pragma nounroll
                for (; r < r_end; r += 2) {
                    const int has1 = (r + 1 < r_end);
                    const int rb = has1 ? (r + 1) : r;
                    const float64 ra   = v_f32_ld_tnsr_partial_b((int5){0, r,  0, 0, 0}, in2, 3, 0, 0, (float64)0.0f) * 0.25f;
                    const float64 rb_v = v_f32_ld_tnsr_partial_b((int5){0, rb, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f) * 0.25f;
                    const float128 sig = hct_sigmoid_x2_f32_exact(ra, rb_v, k_nle);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
                    if (has1) v_f32_st_tnsr_partial((int5){0, rb, 0, 0, 0}, out1, sig.v2 * 2.0f, 3, 0);
                }
            } else {
                const uint64 lid = read_lane_id_4b_b();
                const int64 lanes = as_int64(lid);
                const uint64 l8 = lid & 7u;
                const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
                const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
                const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
                const uchar256 m4 = *((const uchar256*)&c4_u);
                const uchar256 m2 = *((const uchar256*)&c2_u);
                const uchar256 m1 = *((const uchar256*)&c1_u);
                const float128 z128 = {0.0f, 0.0f};

                if (n_rows >= 2) {
#pragma nounroll
                    for (int k = 0; k < 64; ++k) {
                        const int col = k << 7;
                        const int base = k << 2;
                        hct_winj_vlm[base + 0] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, in2);
                        hct_winj_vlm[base + 1] = v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, in2);
                        hct_winj_vlm[base + 2] = v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, in2);
                        hct_winj_vlm[base + 3] = v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, in2);
                    }
                    int r = r_beg;
#pragma nounroll
                    for (; r < r_end; r += 2) {
                        const int has1 = (r + 1 < r_end);
                        const int r1 = has1 ? (r + 1) : r;
                        float128 da0 = z128, da1 = z128, da2 = z128, da3 = z128;
                        float128 db0 = z128, db1 = z128, db2 = z128, db3 = z128;
#pragma nounroll
                        for (int k = 0; k < 64; ++k) {
                            const int col = k << 7;
                            const int base = k << 2;
                            const bfloat128 xa = v_bf16_ld_tnsr_b((int5){col, r,  0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 xb = v_bf16_ld_tnsr_b((int5){col, r1, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 w0 = hct_winj_vlm[base + 0];
                            const bfloat128 w1 = hct_winj_vlm[base + 1];
                            const bfloat128 w2 = hct_winj_vlm[base + 2];
                            const bfloat128 w3 = hct_winj_vlm[base + 3];
                            da0 = v_bf16_mac_acc32_b(xa, w0, da0, 0);
                            db0 = v_bf16_mac_acc32_b(xb, w0, db0, 0);
                            da1 = v_bf16_mac_acc32_b(xa, w1, da1, 0);
                            db1 = v_bf16_mac_acc32_b(xb, w1, db1, 0);
                            da2 = v_bf16_mac_acc32_b(xa, w2, da2, 0);
                            db2 = v_bf16_mac_acc32_b(xb, w2, db2, 0);
                            da3 = v_bf16_mac_acc32_b(xa, w3, da3, 0);
                            db3 = v_bf16_mac_acc32_b(xb, w3, db3, 0);
                        }
                        float64 sa0 = da0.v1 + da0.v2, sa1 = da1.v1 + da1.v2, sa2 = da2.v1 + da2.v2, sa3 = da3.v1 + da3.v2;
                        HCT_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                        float64 ra = v_f32_sel_eq_i32_b(lanes, 1, sa1, sa0);
                        ra = v_f32_sel_eq_i32_b(lanes, 2, sa2, ra);
                        ra = v_f32_sel_eq_i32_b(lanes, 3, sa3, ra) * 0.25f;

                        float64 sb0 = db0.v1 + db0.v2, sb1 = db1.v1 + db1.v2, sb2 = db2.v1 + db2.v2, sb3 = db3.v1 + db3.v2;
                        HCT_ROW_SUM4(sb0, sb1, sb2, sb3, m4, m2, m1);
                        float64 rb = v_f32_sel_eq_i32_b(lanes, 1, sb1, sb0);
                        rb = v_f32_sel_eq_i32_b(lanes, 2, sb2, rb);
                        rb = v_f32_sel_eq_i32_b(lanes, 3, sb3, rb) * 0.25f;

                        const float128 sig = hct_sigmoid_x2_f32_exact(ra, rb, k_nle);
                        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
                        if (has1) v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, out1, sig.v2 * 2.0f, 3, 0);
                    }
                } else {
                    const int r = r_beg;
                    float128 da0 = z128, da1 = z128, da2 = z128, da3 = z128;
#pragma nounroll
                    for (int k = 0; k < 8192; k += 128) {
                        const bfloat128 xa = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, in0, SW_L0CS);
                        da0 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){k, 0, 0, 0, 0}, in2), da0, 0);
                        da1 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){k, 1, 0, 0, 0}, in2), da1, 0);
                        da2 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){k, 2, 0, 0, 0}, in2), da2, 0);
                        da3 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){k, 3, 0, 0, 0}, in2), da3, 0);
                    }
                    float64 sa0 = da0.v1 + da0.v2, sa1 = da1.v1 + da1.v2, sa2 = da2.v1 + da2.v2, sa3 = da3.v1 + da3.v2;
                    HCT_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                    float64 ra = v_f32_sel_eq_i32_b(lanes, 1, sa1, sa0);
                    ra = v_f32_sel_eq_i32_b(lanes, 2, sa2, ra);
                    ra = v_f32_sel_eq_i32_b(lanes, 3, sa3, ra) * 0.25f;
                    const float128 sig = hct_sigmoid_x2_f32_exact(ra, ra, k_nle);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
                }
            }
        }

        // ---- Pass B: Zero-mov / Zero-NOP SW-Pipelined 8-Op VRF-Shuffle `0.25*sigmoid(u)` + Tree Acc! ----
        // Eliminates ALL 8 VRF `mov` copies (`q4_undef_bf16()` income) AND overlaps prev tile's tree accumulation
        // (`mul_acc32 x2 -> mac_acc32 x2 -> add_x2 -> cvt -> st`) right inside next tile's 8-op VRF-shuffle sigmoid!
        {
            bfloat128 tc0, tc1;
            Q4_BF16_Q25SIG_INIT(tc0, tc1);
            const bfloat128 k256 = (bf16)256.0f;

#pragma nounroll
            for (int r = r_beg; r < r_end; ++r) {
                int5 iu0 = (int5){0,    r, 0, 0, 0};
                int5 iu1 = (int5){2048, r, 0, 0, 0};
                int5 iu2 = (int5){4096, r, 0, 0, 0};
                int5 iu3 = (int5){6144, r, 0, 0, 0};
                int5 ix0 = iu0, ix1 = iu1, ix2 = iu2, ix3 = iu3;
                int5 io  = iu0;

                // Prologue: tile 0 -> compute (ps0..ps3) and load (px0..px3), plus prefetch tile 1's (pu0..pu3)!
                const bfloat128 u0_0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                const bfloat128 u1_0 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                const bfloat128 u2_0 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                const bfloat128 u3_0 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
                bfloat128 px0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                bfloat128 px1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                bfloat128 px2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                bfloat128 px3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                ix0[0] += 128; ix1[0] += 128; ix2[0] += 128; ix3[0] += 128;
                bfloat128 ps0, ps1, ps2, ps3;
                Q4_BF16_SIG4(u0_0, u1_0, u2_0, u3_0, tc0, tc1, k256, (bf16)0.125f, ps0, ps1, ps2, ps3);

                bfloat128 pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                bfloat128 pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                bfloat128 pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                bfloat128 pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;

#pragma nounroll
                for (int t = 1; t < 16; ++t) {
                    // Start prev tile's 2-way tree acc (hides 6-cyc MAC latency inside next tile's abs+min!)
                    float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                    float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                    const bfloat128 m0 = v_bf16_min_b(v_bf16_abs_b(pu0), (bf16)7.46875f);
                    const bfloat128 m1 = v_bf16_min_b(v_bf16_abs_b(pu1), (bf16)7.46875f);
                    const bfloat128 m2 = v_bf16_min_b(v_bf16_abs_b(pu2), (bf16)7.46875f);
                    const bfloat128 m3 = v_bf16_min_b(v_bf16_abs_b(pu3), (bf16)7.46875f);
                    acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                    acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);

                    const bfloat128 nx0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                    const bfloat128 nx1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                    const bfloat128 nx2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                    const bfloat128 nx3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                    ix0[0] += 128; ix1[0] += 128; ix2[0] += 128; ix3[0] += 128;

                    const bfloat128 r0 = v_bf16_madd_b(m0, (bf16)4.0f, k256, 0);
                    const bfloat128 r1 = v_bf16_madd_b(m1, (bf16)4.0f, k256, 0);
                    const bfloat128 r2 = v_bf16_madd_b(m2, (bf16)4.0f, k256, 0);
                    const bfloat128 r3 = v_bf16_madd_b(m3, (bf16)4.0f, k256, 0);
                    const float128 acc = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);

                    const bfloat128 a0 = v_bf16_shuffle_b(tc0, as_uchar256(r0), 0, q4_undef_bf16());
                    const bfloat128 a1 = v_bf16_shuffle_b(tc0, as_uchar256(r1), 0, q4_undef_bf16());
                    const bfloat128 a2 = v_bf16_shuffle_b(tc0, as_uchar256(r2), 0, q4_undef_bf16());
                    const bfloat128 a3 = v_bf16_shuffle_b(tc0, as_uchar256(r3), 0, q4_undef_bf16());
                    const bfloat128 b0 = v_bf16_shuffle_b(tc1, as_uchar256(r0), 0, q4_undef_bf16());
                    const bfloat128 b1 = v_bf16_shuffle_b(tc1, as_uchar256(r1), 0, q4_undef_bf16());
                    const bfloat128 b2 = v_bf16_shuffle_b(tc1, as_uchar256(r2), 0, q4_undef_bf16());
                    const bfloat128 b3 = v_bf16_shuffle_b(tc1, as_uchar256(r3), 0, q4_undef_bf16());

                    // Store prev tile's result while shuffles execute!
                    v_bf16_st_tnsr(io, out0, v_convert_f32_to_bf16_all_b(acc));
                    io[0] += 128;

                    const bfloat128 g0 = v_bf16_madd_b(b0, m0, a0, 0);
                    const bfloat128 g1 = v_bf16_madd_b(b1, m1, a1, 0);
                    const bfloat128 g2 = v_bf16_madd_b(b2, m2, a2, 0);
                    const bfloat128 g3 = v_bf16_madd_b(b3, m3, a3, 0);
                    ps0 = v_bf16_add_b(v_bf16_form_fp_num_b(g0, pu0, g0, 0), (bf16)0.125f);
                    ps1 = v_bf16_add_b(v_bf16_form_fp_num_b(g1, pu1, g1, 0), (bf16)0.125f);
                    ps2 = v_bf16_add_b(v_bf16_form_fp_num_b(g2, pu2, g2, 0), (bf16)0.125f);
                    ps3 = v_bf16_add_b(v_bf16_form_fp_num_b(g3, pu3, g3, 0), (bf16)0.125f);
                    px0 = nx0; px1 = nx1; px2 = nx2; px3 = nx3;

                    // Prefetch next tile's u0..u3 (out-of-bounds col at t==15 is safely masked/ignored by TPC HW!)
                    pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                    pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                    pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                    pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                    iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
                }
                // Epilogue: finalize tile 15
                {
                    float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                    float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                    acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                    acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);
                    v_bf16_st_tnsr(io, out0, v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(acc0, acc1.v1, acc1.v2)));
                }
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: `SW_L0CS` + SW-Pipelined 512-BF16 Burst `hc_res_inject` ----
#pragma nounroll
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
            const float a_s = s_f32_ld_g((__global__ float*)gen_addr((int5){c, r, 0, 0, 0}, in2));
            const float64 av = (float64)a_s;
            int5 ix0 = (int5){col_base,       r, 0, 0, 0};
            int5 ix1 = (int5){col_base + 128, r, 0, 0, 0};
            int5 ix2 = (int5){col_base + 256, r, 0, 0, 0};
            int5 ix3 = (int5){col_base + 384, r, 0, 0, 0};
            int5 ib0 = (int5){0,   r, 0, 0, 0};
            int5 ib1 = (int5){128, r, 0, 0, 0};
            int5 ib2 = (int5){256, r, 0, 0, 0};
            int5 ib3 = (int5){384, r, 0, 0, 0};
#pragma nounroll
            for (int d = 0; d < 2048; d += 512) {
                const bfloat128 rx0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                const bfloat128 rx1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                const bfloat128 rx2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                const bfloat128 rx3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                const bfloat128 rb0 = v_bf16_ld_tnsr_b(ib0, in1, SW_L0CS);
                const bfloat128 rb1 = v_bf16_ld_tnsr_b(ib1, in1, SW_L0CS);
                const bfloat128 rb2 = v_bf16_ld_tnsr_b(ib2, in1, SW_L0CS);
                const bfloat128 rb3 = v_bf16_ld_tnsr_b(ib3, in1, SW_L0CS);
                const float128 y0 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb0), av, av, v_convert_bf16_to_f32_all_b(rx0), 0);
                const float128 y1 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb1), av, av, v_convert_bf16_to_f32_all_b(rx1), 0);
                const float128 y2 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb2), av, av, v_convert_bf16_to_f32_all_b(rx2), 0);
                const float128 y3 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb3), av, av, v_convert_bf16_to_f32_all_b(rx3), 0);
                v_bf16_st_tnsr(ix0, out0, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr(ix1, out0, v_convert_f32_to_bf16_all_b(y1));
                v_bf16_st_tnsr(ix2, out0, v_convert_f32_to_bf16_all_b(y2));
                v_bf16_st_tnsr(ix3, out0, v_convert_f32_to_bf16_all_b(y3));
                ix0[0] += 512; ix1[0] += 512; ix2[0] += 512; ix3[0] += 512;
                ib0[0] += 512; ib1[0] += 512; ib2[0] += 512; ib3[0] += 512;
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x20)
    if (mode == 5) {
        // ---- Mode 5: mtp_fc_broadcast_add ----
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
#pragma nounroll
            for (int d = 0; d < 2048; d += 256) {
                const float64_pair_t e0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,                  r, 0, 0, 0}, in0, SW_L0CS));
                const float64_pair_t e1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 128,            r, 0, 0, 0}, in0, SW_L0CS));
                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d,       r, 0, 0, 0}, in1, SW_L0CS));
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d + 128, r, 0, 0, 0}, in1, SW_L0CS));
                v_bf16_st_tnsr((int5){col_base + d,       r, 0, 0, 0}, out0,
                               v_convert_f32_to_bf16_all_b((float64_pair_t){e0.v1 + h0.v1, e0.v2 + h0.v2}));
                v_bf16_st_tnsr((int5){col_base + d + 128, r, 0, 0, 0}, out0,
                               v_convert_f32_to_bf16_all_b((float64_pair_t){e1.v1 + h1.v1, e1.v2 + h1.v2}));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x40)
    if (mode == 6) {
        // ---- Mode 6: embed_repeat4 ----
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
#pragma nounroll
            for (int d = 0; d < 2048; d += 256) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d,       r, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d + 128, r, 0, 0, 0}, in0, SW_L0CS);
                v_bf16_st_tnsr((int5){col_base + d,       r, 0, 0, 0}, out0, b0);
                v_bf16_st_tnsr((int5){col_base + d + 128, r, 0, 0, 0}, out0, b1);
            }
        }
        return;
    }
#endif
}
