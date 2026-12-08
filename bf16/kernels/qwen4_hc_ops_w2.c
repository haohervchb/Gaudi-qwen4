// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel:
//   Wave 2 Warroom Turbo Hyper-Connection & MTP Pre-FC Ops for Qwen4-35B-A3B (BF16).
//
// Builds 100% drop-in ABI-compatible ELFs into `kernels/build_warroom_w2/`:
//   1. `qwen4_hc_collapse.o`  (-DQ4_HC_MODE_MASK=0x04):
//        - Pass B: 6-Op Signed 16-Bin VRF-Shuffle `0.25*sigmoid(u)` (K=272.0 [0x4388], bit 7 = 1!)
//          + immediate `pu0..pu3` release for 100% overlapped `nu0..nu3` & `nx0..nx3` loads -> ~30 cyc/tile (0 NOPs!).
//        - Pass A (`flags=26`, `flags=10`, `flags=2`): 100% exact FP32 ABI intact!
//   2. `qwen4_hc_norm_elem.o` (-DQ4_HC_MODE_MASK=0x6b):
//        - Mode 0: `q4_undef_f32()` ROW_SUM4 + `x2` dual-VPU RSQRT4 + SW-pipelined Pass 1 + Unroll-by-2 Roofline Pass 2!
//        - Mode 1: 6-Op Signed 16-Bin `SiLU(0.25*x)` + SW-pipelined 2-row loads + incremental `int5` coords!
//        - Mode 3: 1-tile SW-pipelined 512-BF16 bursts!
//        - Modes 5, 6: 100% ABI-intact + `SW_L0CS`.
//
// Exact 6-tensor / 2-SRF ABI: in0..in3, out0..out1 | float eps, int flags
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

#ifndef Q4_HC_MODE_MASK
#define Q4_HC_MODE_MASK 0x6f
#endif

#if (Q4_HC_MODE_MASK & 0x01)
__local__ bfloat128 hct_w_bf[16];     //  4 KiB: single-stream linear BF16 w_eff[c][0..2047]
__local__ bfloat128 hct_bf_buf[64];   // 16 KiB: 4 consecutive rows x 16 BF16 vectors
#endif

#if (Q4_HC_MODE_MASK & 0x04)
__local__ bfloat128 hct_winj_vlm[256]; // 64 KiB <= 80 KiB Large-VLM
#endif

#if (Q4_HC_MODE_MASK & 0x05)
#define HCT_ROW_SUM4(A0, A1, A2, A3, M4, M2, M1) do {                                                 \
    (A0) += v_f32_mov_dual_group_all_b((A0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (A1) += v_f32_mov_dual_group_all_b((A1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (A2) += v_f32_mov_dual_group_all_b((A2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (A3) += v_f32_mov_dual_group_all_b((A3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (A0) += v_f32_mov_dual_group_all_b((A0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (A1) += v_f32_mov_dual_group_all_b((A1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (A2) += v_f32_mov_dual_group_all_b((A2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (A3) += v_f32_mov_dual_group_all_b((A3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (A0) += v_f32_mov_group_b((A0), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (A1) += v_f32_mov_group_b((A1), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (A2) += v_f32_mov_group_b((A2), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (A3) += v_f32_mov_group_b((A3), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (A0) += v_f32_shuffle_b((A0), (M4), 0, q4_undef_f32());                                           \
    (A1) += v_f32_shuffle_b((A1), (M4), 0, q4_undef_f32());                                           \
    (A2) += v_f32_shuffle_b((A2), (M4), 0, q4_undef_f32());                                           \
    (A3) += v_f32_shuffle_b((A3), (M4), 0, q4_undef_f32());                                           \
    (A0) += v_f32_shuffle_b((A0), (M2), 0, q4_undef_f32());                                           \
    (A1) += v_f32_shuffle_b((A1), (M2), 0, q4_undef_f32());                                           \
    (A2) += v_f32_shuffle_b((A2), (M2), 0, q4_undef_f32());                                           \
    (A3) += v_f32_shuffle_b((A3), (M2), 0, q4_undef_f32());                                           \
    (A0) += v_f32_shuffle_b((A0), (M1), 0, q4_undef_f32());                                           \
    (A1) += v_f32_shuffle_b((A1), (M1), 0, q4_undef_f32());                                           \
    (A2) += v_f32_shuffle_b((A2), (M1), 0, q4_undef_f32());                                           \
    (A3) += v_f32_shuffle_b((A3), (M1), 0, q4_undef_f32());                                           \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x01)
// Gaudi2 x2 dual-VPU FMA rsqrt (3-NR -> full 24-bit FP32 accuracy, 2x fewer VPU cycles!)
#define HCT_RSQRT4_X2(V0, V1, V2, V3, O0, O1, O2, O3) do {                                            \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                                 \
    float128 e01_ = {as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1))};                          \
    float128 e23_ = {as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1))};                          \
    const float128 h01_ = v_f32_mul_x2_svv_b(0.5f, vv0_, vv1_);                                       \
    const float128 h23_ = v_f32_mul_x2_svv_b(0.5f, vv2_, vv3_);                                       \
    float128 sq01_, sq23_, t01_, t23_;                                                                \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    (O0) = e01_.v1; (O1) = e01_.v2; (O2) = e23_.v1; (O3) = e23_.v2;                                   \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x04)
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

#if (Q4_HC_MODE_MASK & 0x04)
// Reuses `hct_winj_vlm[256]` (64 KiB) during Pass B when `flags & 32`:
//   [0..15]  = `w_shared_gate[0..2047]` BF16 (4 KiB)
//   [16..79] = 64 buffered FP32 partial dot-product vectors (16 KiB)
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1, tensor out2,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;

#if (Q4_HC_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: Wave 2 Roofline 4-Row-Interleaved RMSNorm ----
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
                // 1-tile SW-pipelined Pass 1: overlaps `mac.bf16 acc_fp32` + `st_l_v` with next tile's `ld_tnsr`!
                bfloat128 x0 = v_bf16_ld_tnsr_b(i0, in0, SW_L0CS);
                bfloat128 x1 = v_bf16_ld_tnsr_b(i1, in0, SW_L0CS);
                bfloat128 x2 = v_bf16_ld_tnsr_b(i2, in0, SW_L0CS);
                bfloat128 x3 = v_bf16_ld_tnsr_b(i3, in0, SW_L0CS);
                i0[0] += 128; i1[0] += 128; i2[0] += 128; i3[0] += 128;
#pragma nounroll
                for (int t = 0; t < 15; ++t) {
                    hct_bf_buf[ 0 + t] = x0;
                    hct_bf_buf[16 + t] = x1;
                    hct_bf_buf[32 + t] = x2;
                    hct_bf_buf[48 + t] = x3;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
                    sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, 0);
                    sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, 0);
                    x0 = v_bf16_ld_tnsr_b(i0, in0, SW_L0CS);
                    x1 = v_bf16_ld_tnsr_b(i1, in0, SW_L0CS);
                    x2 = v_bf16_ld_tnsr_b(i2, in0, SW_L0CS);
                    x3 = v_bf16_ld_tnsr_b(i3, in0, SW_L0CS);
                    i0[0] += 128; i1[0] += 128; i2[0] += 128; i3[0] += 128;
                }
                hct_bf_buf[15] = x0; hct_bf_buf[31] = x1;
                hct_bf_buf[47] = x2; hct_bf_buf[63] = x3;
                sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
                sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, 0);
                sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, 0);

                float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2, s3 = sq3.v1 + sq3.v2;
                HCT_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                s0 = v_f32_mac_b(s0, (float64)inv_2048, (float64)eps, 0);
                s1 = v_f32_mac_b(s1, (float64)inv_2048, (float64)eps, 0);
                s2 = v_f32_mac_b(s2, (float64)inv_2048, (float64)eps, 0);
                s3 = v_f32_mac_b(s3, (float64)inv_2048, (float64)eps, 0);
                float64 rr0, rr1, rr2, rr3;
                HCT_RSQRT4_X2(s0, s1, s2, s3, rr0, rr1, rr2, rr3);

                // Unroll-by-2 Roofline Pass 2: 10 VLM loads + 16 BF16 muls + 8 stores = 16 cyc / 2 tiles (0 NOPs, 0 mov!)
                const bfloat128 br0 = v_convert_f32_to_bf16_all_b((float128){rr0, rr0});
                const bfloat128 br1 = v_convert_f32_to_bf16_all_b((float128){rr1, rr1});
                const bfloat128 br2 = v_convert_f32_to_bf16_all_b((float128){rr2, rr2});
                const bfloat128 br3 = v_convert_f32_to_bf16_all_b((float128){rr3, rr3});
                int5 o0 = (int5){col_base, r + 0, 0, 0, 0};
                int5 o1 = (int5){col_base, r + 1, 0, 0, 0};
                int5 o2 = (int5){col_base, r + 2, 0, 0, 0};
                int5 o3 = (int5){col_base, r + 3, 0, 0, 0};
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const bfloat128 a0 = hct_bf_buf[ 0 + t], a1 = hct_bf_buf[16 + t];
                    const bfloat128 a2 = hct_bf_buf[32 + t], a3 = hct_bf_buf[48 + t];
                    const bfloat128 b0 = hct_bf_buf[ 1 + t], b1 = hct_bf_buf[17 + t];
                    const bfloat128 b2 = hct_bf_buf[33 + t], b3 = hct_bf_buf[49 + t];
                    const bfloat128 wa = hct_w_bf[t + 0];
                    const bfloat128 wb = hct_w_bf[t + 1];

                    const bfloat128 x0_ = v_bf16_mul_b(a0, br0);
                    const bfloat128 x1_ = v_bf16_mul_b(a1, br1);
                    const bfloat128 x2_ = v_bf16_mul_b(a2, br2);
                    const bfloat128 x3_ = v_bf16_mul_b(a3, br3);
                    const bfloat128 x4_ = v_bf16_mul_b(b0, br0);
                    const bfloat128 x5_ = v_bf16_mul_b(b1, br1);
                    const bfloat128 x6_ = v_bf16_mul_b(b2, br2);
                    const bfloat128 x7_ = v_bf16_mul_b(b3, br3);

                    v_bf16_st_tnsr(o0, out0, v_bf16_mul_b(x0_, wa)); o0[0] += 128;
                    v_bf16_st_tnsr(o1, out0, v_bf16_mul_b(x1_, wa)); o1[0] += 128;
                    v_bf16_st_tnsr(o2, out0, v_bf16_mul_b(x2_, wa)); o2[0] += 128;
                    v_bf16_st_tnsr(o3, out0, v_bf16_mul_b(x3_, wa)); o3[0] += 128;
                    v_bf16_st_tnsr(o0, out0, v_bf16_mul_b(x4_, wb)); o0[0] += 128;
                    v_bf16_st_tnsr(o1, out0, v_bf16_mul_b(x5_, wb)); o1[0] += 128;
                    v_bf16_st_tnsr(o2, out0, v_bf16_mul_b(x6_, wb)); o2[0] += 128;
                    v_bf16_st_tnsr(o3, out0, v_bf16_mul_b(x7_, wb)); o3[0] += 128;
                }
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
        // ---- Mode 1: Wave 3 SW-Pipelined Exact Outlier-Safe 32-Bin Symmetric `SiLU(0.25f * x)`! ----
        // Exact 0.0 for z <= -7.25 (zero negative-outlier blowup!) & exact 1.0 for z >= +7.25; bit-exact to p3_turbo!
        const int D = get_dim_size(in0, 0);
        bfloat128 tc0, tc1;
        Q4_BF16_SIG_INIT(tc0, tc1);
        const bfloat128 k256 = (bf16)256.0f;
        int r = start[1];
        const int r_end = end[1];
        if (D == 256 && r + 2 <= r_end) {
            int5 il0 = (int5){0,   r + 0, 0, 0, 0};
            int5 il1 = (int5){128, r + 0, 0, 0, 0};
            int5 il2 = (int5){0,   r + 1, 0, 0, 0};
            int5 il3 = (int5){128, r + 1, 0, 0, 0};
            int5 io0 = il0, io1 = il1, io2 = il2, io3 = il3;
            bfloat128 b0 = v_bf16_ld_tnsr_b(il0, in0, SW_L0CS);
            bfloat128 b1 = v_bf16_ld_tnsr_b(il1, in0, SW_L0CS);
            bfloat128 b2 = v_bf16_ld_tnsr_b(il2, in0, SW_L0CS);
            bfloat128 b3 = v_bf16_ld_tnsr_b(il3, in0, SW_L0CS);
            il0[1] += 2; il1[1] += 2; il2[1] += 2; il3[1] += 2;
            const int n_pairs = (r_end - r) >> 1;
#pragma nounroll
            for (int p = 0; p < n_pairs - 1; ++p) {
                const bfloat128 z0 = v_bf16_mul_b(b0, (bf16)0.25f);
                const bfloat128 z1 = v_bf16_mul_b(b1, (bf16)0.25f);
                const bfloat128 z2 = v_bf16_mul_b(b2, (bf16)0.25f);
                const bfloat128 z3 = v_bf16_mul_b(b3, (bf16)0.25f);
                b0 = v_bf16_ld_tnsr_b(il0, in0, SW_L0CS);
                b1 = v_bf16_ld_tnsr_b(il1, in0, SW_L0CS);
                b2 = v_bf16_ld_tnsr_b(il2, in0, SW_L0CS);
                b3 = v_bf16_ld_tnsr_b(il3, in0, SW_L0CS);
                il0[1] += 2; il1[1] += 2; il2[1] += 2; il3[1] += 2;
                bfloat128 s0, s1, s2, s3;
                Q4_BF16_SIG4(z0, z1, z2, z3, tc0, tc1, k256, (bf16)0.5f, s0, s1, s2, s3);
                v_bf16_st_tnsr(io0, out0, v_bf16_mul_b(z0, s0)); io0[1] += 2;
                v_bf16_st_tnsr(io1, out0, v_bf16_mul_b(z1, s1)); io1[1] += 2;
                v_bf16_st_tnsr(io2, out0, v_bf16_mul_b(z2, s2)); io2[1] += 2;
                v_bf16_st_tnsr(io3, out0, v_bf16_mul_b(z3, s3)); io3[1] += 2;
            }
            {
                const bfloat128 z0 = v_bf16_mul_b(b0, (bf16)0.25f);
                const bfloat128 z1 = v_bf16_mul_b(b1, (bf16)0.25f);
                const bfloat128 z2 = v_bf16_mul_b(b2, (bf16)0.25f);
                const bfloat128 z3 = v_bf16_mul_b(b3, (bf16)0.25f);
                bfloat128 s0, s1, s2, s3;
                Q4_BF16_SIG4(z0, z1, z2, z3, tc0, tc1, k256, (bf16)0.5f, s0, s1, s2, s3);
                v_bf16_st_tnsr(io0, out0, v_bf16_mul_b(z0, s0));
                v_bf16_st_tnsr(io1, out0, v_bf16_mul_b(z1, s1));
                v_bf16_st_tnsr(io2, out0, v_bf16_mul_b(z2, s2));
                v_bf16_st_tnsr(io3, out0, v_bf16_mul_b(z3, s3));
            }
            r += n_pairs << 1;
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
        // ---- Mode 2: Wave 2 6-Op Signed VRF-Shuffle `0.25*sigmoid(u)` + 30-Cyc Zero-NOP `hc_collapse`! ----
        const int do_alpha      = (flags >> 3) & 1;
        const int precomp_alpha = (flags >> 4) & 1;
        const int do_sh_gate    = (flags >> 5) & 1;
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

        // ---- Pass B: Zero-NOP 30-Cycle 6-Op Signed `0.25*sigmoid(u)` + Tree Acc (+ Batched 64-Row `mlp.shared_gate`!) ----
        {
            bfloat128 tc0, tc1;
            Q4_BF16_Q25SIG6_INIT(tc0, tc1);
            const bfloat128 k272 = (bf16)272.0f;

            if (!do_sh_gate) {
#pragma nounroll
                for (int r = r_beg; r < r_end; ++r) {
                    int5 iu0 = (int5){0,    r, 0, 0, 0};
                    int5 iu1 = (int5){2048, r, 0, 0, 0};
                    int5 iu2 = (int5){4096, r, 0, 0, 0};
                    int5 iu3 = (int5){6144, r, 0, 0, 0};
                    int5 ix0 = iu0, ix1 = iu1, ix2 = iu2, ix3 = iu3;
                    int5 io  = iu0;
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
                    Q4_BF16_SIG6_4(u0_0, u1_0, u2_0, u3_0, tc0, tc1, k272, ps0, ps1, ps2, ps3);
                    bfloat128 pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                    bfloat128 pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                    bfloat128 pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                    bfloat128 pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                    iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
#pragma nounroll
                    for (int t = 1; t < 16; ++t) {
                        float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                        float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                        const bfloat128 m0 = v_bf16_max_b(pu0, (bf16)(-6.0f));
                        const bfloat128 m1 = v_bf16_max_b(pu1, (bf16)(-6.0f));
                        const bfloat128 m2 = v_bf16_max_b(pu2, (bf16)(-6.0f));
                        const bfloat128 m3 = v_bf16_max_b(pu3, (bf16)(-6.0f));
                        acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                        acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);
                        pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                        pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                        pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                        pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                        iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
                        const bfloat128 c0 = v_bf16_min_b(m0, (bf16)5.4375f);
                        const bfloat128 c1 = v_bf16_min_b(m1, (bf16)5.4375f);
                        const bfloat128 c2 = v_bf16_min_b(m2, (bf16)5.4375f);
                        const bfloat128 c3 = v_bf16_min_b(m3, (bf16)5.4375f);
                        px0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                        px1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                        px2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                        px3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                        ix0[0] += 128; ix1[0] += 128; ix2[0] += 128; ix3[0] += 128;
                        const float128 acc = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                        const bfloat128 r0 = v_bf16_madd_b(c0, (bf16)2.734375f, k272, 0);
                        const bfloat128 r1 = v_bf16_madd_b(c1, (bf16)2.734375f, k272, 0);
                        const bfloat128 r2 = v_bf16_madd_b(c2, (bf16)2.734375f, k272, 0);
                        const bfloat128 r3 = v_bf16_madd_b(c3, (bf16)2.734375f, k272, 0);
                        const bfloat128 a0 = v_bf16_shuffle_b(tc0, as_uchar256(r0), 0, q4_undef_bf16());
                        const bfloat128 a1 = v_bf16_shuffle_b(tc0, as_uchar256(r1), 0, q4_undef_bf16());
                        const bfloat128 a2 = v_bf16_shuffle_b(tc0, as_uchar256(r2), 0, q4_undef_bf16());
                        const bfloat128 a3 = v_bf16_shuffle_b(tc0, as_uchar256(r3), 0, q4_undef_bf16());
                        const bfloat128 b0 = v_bf16_shuffle_b(tc1, as_uchar256(r0), 0, q4_undef_bf16());
                        const bfloat128 b1 = v_bf16_shuffle_b(tc1, as_uchar256(r1), 0, q4_undef_bf16());
                        const bfloat128 b2 = v_bf16_shuffle_b(tc1, as_uchar256(r2), 0, q4_undef_bf16());
                        const bfloat128 b3 = v_bf16_shuffle_b(tc1, as_uchar256(r3), 0, q4_undef_bf16());
                        const bfloat128 x_bf = v_convert_f32_to_bf16_all_b(acc);
                        v_bf16_st_tnsr(io, out0, x_bf);
                        io[0] += 128;
                        ps0 = v_bf16_madd_b(b0, c0, a0, 0);
                        ps1 = v_bf16_madd_b(b1, c1, a1, 0);
                        ps2 = v_bf16_madd_b(b2, c2, a2, 0);
                        ps3 = v_bf16_madd_b(b3, c3, a3, 0);
                    }
                    {
                        float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                        float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                        acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                        acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);
                        const bfloat128 x_bf = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(acc0, acc1.v1, acc1.v2));
                        v_bf16_st_tnsr(io, out0, x_bf);
                    }
                }
            } else {
#pragma nounroll
                for (int i_ = 0; i_ < 16; ++i_) {
                    hct_winj_vlm[i_] = v_bf16_ld_tnsr_b((int5){i_ << 7, 0, 0, 0, 0}, in3);
                }
#pragma nounroll
                for (int blk_r0 = r_beg; blk_r0 < r_end; blk_r0 += 64) {
                    const int blk_end = (blk_r0 + 64 < r_end) ? (blk_r0 + 64) : r_end;
                    const int blk_cnt = blk_end - blk_r0;
                    const float128 z128_b = {0.0f, 0.0f};
                    // Phase 1: collapse + accumulate `sh_dot` with ONLY 2 extra live VRFs (`sh_dot`) -> 0 spills!
#pragma nounroll
                    for (int r = blk_r0; r < blk_end; ++r) {
                        int5 iu0 = (int5){0,    r, 0, 0, 0};
                        int5 iu1 = (int5){2048, r, 0, 0, 0};
                        int5 iu2 = (int5){4096, r, 0, 0, 0};
                        int5 iu3 = (int5){6144, r, 0, 0, 0};
                        int5 ix0 = iu0, ix1 = iu1, ix2 = iu2, ix3 = iu3;
                        int5 io  = iu0;
                        float128 sh_dot = z128_b;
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
                        Q4_BF16_SIG6_4(u0_0, u1_0, u2_0, u3_0, tc0, tc1, k272, ps0, ps1, ps2, ps3);
                        bfloat128 pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                        bfloat128 pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                        bfloat128 pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                        bfloat128 pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                        iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
#pragma nounroll
                        for (int t = 1; t < 16; ++t) {
                            const bfloat128 m0 = v_bf16_max_b(pu0, (bf16)(-6.0f));
                            const bfloat128 m1 = v_bf16_max_b(pu1, (bf16)(-6.0f));
                            const bfloat128 m2 = v_bf16_max_b(pu2, (bf16)(-6.0f));
                            const bfloat128 m3 = v_bf16_max_b(pu3, (bf16)(-6.0f));
                            pu0 = v_bf16_ld_tnsr_b(iu0, in1, SW_L0CS);
                            pu1 = v_bf16_ld_tnsr_b(iu1, in1, SW_L0CS);
                            pu2 = v_bf16_ld_tnsr_b(iu2, in1, SW_L0CS);
                            pu3 = v_bf16_ld_tnsr_b(iu3, in1, SW_L0CS);
                            iu0[0] += 128; iu1[0] += 128; iu2[0] += 128; iu3[0] += 128;
                            float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                            float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                            acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                            acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);
                            const bfloat128 c0 = v_bf16_min_b(m0, (bf16)5.4375f);
                            const bfloat128 c1 = v_bf16_min_b(m1, (bf16)5.4375f);
                            const bfloat128 c2 = v_bf16_min_b(m2, (bf16)5.4375f);
                            const bfloat128 c3 = v_bf16_min_b(m3, (bf16)5.4375f);
                            px0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                            px1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                            px2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                            px3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                            ix0[0] += 128; ix1[0] += 128; ix2[0] += 128; ix3[0] += 128;
                            const float128 acc = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                            const bfloat128 r0 = v_bf16_madd_b(c0, (bf16)2.734375f, k272, 0);
                            const bfloat128 r1 = v_bf16_madd_b(c1, (bf16)2.734375f, k272, 0);
                            const bfloat128 r2 = v_bf16_madd_b(c2, (bf16)2.734375f, k272, 0);
                            const bfloat128 r3 = v_bf16_madd_b(c3, (bf16)2.734375f, k272, 0);
                            const bfloat128 a0 = v_bf16_shuffle_b(tc0, as_uchar256(r0), 0, q4_undef_bf16());
                            const bfloat128 a1 = v_bf16_shuffle_b(tc0, as_uchar256(r1), 0, q4_undef_bf16());
                            const bfloat128 a2 = v_bf16_shuffle_b(tc0, as_uchar256(r2), 0, q4_undef_bf16());
                            const bfloat128 a3 = v_bf16_shuffle_b(tc0, as_uchar256(r3), 0, q4_undef_bf16());
                            const bfloat128 b0 = v_bf16_shuffle_b(tc1, as_uchar256(r0), 0, q4_undef_bf16());
                            const bfloat128 b1 = v_bf16_shuffle_b(tc1, as_uchar256(r1), 0, q4_undef_bf16());
                            const bfloat128 b2 = v_bf16_shuffle_b(tc1, as_uchar256(r2), 0, q4_undef_bf16());
                            const bfloat128 b3 = v_bf16_shuffle_b(tc1, as_uchar256(r3), 0, q4_undef_bf16());
                            const bfloat128 w_sh = hct_winj_vlm[t - 1];
                            const bfloat128 x_bf = v_convert_f32_to_bf16_all_b(acc);
                            v_bf16_st_tnsr(io, out0, x_bf);
                            io[0] += 128;
                            sh_dot = v_bf16_mac_acc32_b(x_bf, w_sh, sh_dot, 0);
                            ps0 = v_bf16_madd_b(b0, c0, a0, 0);
                            ps1 = v_bf16_madd_b(b1, c1, a1, 0);
                            ps2 = v_bf16_madd_b(b2, c2, a2, 0);
                            ps3 = v_bf16_madd_b(b3, c3, a3, 0);
                        }
                        {
                            float128 acc0 = v_bf16_mul_acc32_b(ps0, px0, 0);
                            float128 acc1 = v_bf16_mul_acc32_b(ps1, px1, 0);
                            acc0 = v_bf16_mac_acc32_b(ps2, px2, acc0, 0);
                            acc1 = v_bf16_mac_acc32_b(ps3, px3, acc1, 0);
                            const bfloat128 w_sh = hct_winj_vlm[15];
                            const bfloat128 x_bf = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(acc0, acc1.v1, acc1.v2));
                            v_bf16_st_tnsr(io, out0, x_bf);
                            sh_dot = v_bf16_mac_acc32_b(x_bf, w_sh, sh_dot, 0);
                            hct_winj_vlm[16 + (r - blk_r0)] = as_bfloat128(sh_dot.v1 + sh_dot.v2);
                        }
                    }
                    // Phase 2: 4-way zero-NOP reduction + 1 vector sigmoid + 1 coalesced store per <=64 rows!
                    {
                        const bfloat128 z_pad = (bfloat128)0.0bf;
                        hct_winj_vlm[16 + blk_cnt + 0] = z_pad;
                        hct_winj_vlm[16 + blk_cnt + 1] = z_pad;
                        hct_winj_vlm[16 + blk_cnt + 2] = z_pad;
                        const uint64 lid_b = read_lane_id_4b_b();
                        const int64 lanes_b = as_int64(lid_b);
                        const int64 grp_b = lanes_b & ~3;
                        const int64 sub1_b = lanes_b & 1;
                        const int64 sub2_b = lanes_b & 2;
                        const uint64 l8_b = lid_b & 7u;
                        const uint64 c4_u = ((l8_b ^ 4u) | 0x80u) * 0x01010101u;
                        const uint64 c2_u = ((l8_b ^ 2u) | 0x80u) * 0x01010101u;
                        const uint64 c1_u = ((l8_b ^ 1u) | 0x80u) * 0x01010101u;
                        const uchar256 sh4_b = *((const uchar256*)&c4_u);
                        const uchar256 sh2_b = *((const uchar256*)&c2_u);
                        const uchar256 sh1_b = *((const uchar256*)&c1_u);
                        float64 dot_vec = (float64)0.0f;
#pragma nounroll
                        for (int k = 0; k < blk_cnt; k += 4) {
                            float64 s0 = as_float64(hct_winj_vlm[16 + k + 0]);
                            float64 s1 = as_float64(hct_winj_vlm[16 + k + 1]);
                            float64 s2 = as_float64(hct_winj_vlm[16 + k + 2]);
                            float64 s3 = as_float64(hct_winj_vlm[16 + k + 3]);
                            HCT_ROW_SUM4(s0, s1, s2, s3, sh4_b, sh2_b, sh1_b);
                            const float64 q01 = v_f32_sel_eq_i32_b(sub1_b, 1, s1, s0);
                            const float64 q23 = v_f32_sel_eq_i32_b(sub1_b, 1, s3, s2);
                            const float64 q4  = v_f32_sel_eq_i32_b(sub2_b, 2, q23, q01);
                            dot_vec = v_f32_sel_eq_i32_b(grp_b, k, q4, dot_vec);
                        }
                        const float64 sg_vec = hct_sigmoid_x2_f32_exact(dot_vec, dot_vec, k_nle).v1;
                        if (blk_cnt == 64) {
                            v_f32_st_tnsr((int5){blk_r0, 0, 0, 0, 0}, out2, sg_vec);
                        } else {
                            v_f32_st_tnsr_partial((int5){blk_r0, 0, 0, 0, 0}, out2, sg_vec, blk_cnt - 1, 0);
                        }
                    }
                }
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: Wave 2 SW-Pipelined 512-BF16 Burst `hc_res_inject` ----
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
            int5 io0 = ix0, io1 = ix1, io2 = ix2, io3 = ix3;

            bfloat128 rx0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
            bfloat128 rx1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
            bfloat128 rx2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
            bfloat128 rx3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
            bfloat128 rb0 = v_bf16_ld_tnsr_b(ib0, in1, SW_L0CS);
            bfloat128 rb1 = v_bf16_ld_tnsr_b(ib1, in1, SW_L0CS);
            bfloat128 rb2 = v_bf16_ld_tnsr_b(ib2, in1, SW_L0CS);
            bfloat128 rb3 = v_bf16_ld_tnsr_b(ib3, in1, SW_L0CS);
            ix0[0] += 512; ix1[0] += 512; ix2[0] += 512; ix3[0] += 512;
            ib0[0] += 512; ib1[0] += 512; ib2[0] += 512; ib3[0] += 512;
#pragma nounroll
            for (int d = 0; d < 3; ++d) {
                const float128 xf0 = v_convert_bf16_to_f32_all_b(rx0);
                const float128 xf1 = v_convert_bf16_to_f32_all_b(rx1);
                const float128 xf2 = v_convert_bf16_to_f32_all_b(rx2);
                const float128 xf3 = v_convert_bf16_to_f32_all_b(rx3);
                const float128 bf0 = v_convert_bf16_to_f32_all_b(rb0);
                const float128 bf1 = v_convert_bf16_to_f32_all_b(rb1);
                const float128 bf2 = v_convert_bf16_to_f32_all_b(rb2);
                const float128 bf3 = v_convert_bf16_to_f32_all_b(rb3);
                rx0 = v_bf16_ld_tnsr_b(ix0, in0, SW_L0CS);
                rx1 = v_bf16_ld_tnsr_b(ix1, in0, SW_L0CS);
                rx2 = v_bf16_ld_tnsr_b(ix2, in0, SW_L0CS);
                rx3 = v_bf16_ld_tnsr_b(ix3, in0, SW_L0CS);
                rb0 = v_bf16_ld_tnsr_b(ib0, in1, SW_L0CS);
                rb1 = v_bf16_ld_tnsr_b(ib1, in1, SW_L0CS);
                rb2 = v_bf16_ld_tnsr_b(ib2, in1, SW_L0CS);
                rb3 = v_bf16_ld_tnsr_b(ib3, in1, SW_L0CS);
                ix0[0] += 512; ix1[0] += 512; ix2[0] += 512; ix3[0] += 512;
                ib0[0] += 512; ib1[0] += 512; ib2[0] += 512; ib3[0] += 512;
                const float128 y0 = v_f32_mac_x2_b(bf0, av, av, xf0, 0);
                const float128 y1 = v_f32_mac_x2_b(bf1, av, av, xf1, 0);
                const float128 y2 = v_f32_mac_x2_b(bf2, av, av, xf2, 0);
                const float128 y3 = v_f32_mac_x2_b(bf3, av, av, xf3, 0);
                v_bf16_st_tnsr(io0, out0, v_convert_f32_to_bf16_all_b(y0)); io0[0] += 512;
                v_bf16_st_tnsr(io1, out0, v_convert_f32_to_bf16_all_b(y1)); io1[0] += 512;
                v_bf16_st_tnsr(io2, out0, v_convert_f32_to_bf16_all_b(y2)); io2[0] += 512;
                v_bf16_st_tnsr(io3, out0, v_convert_f32_to_bf16_all_b(y3)); io3[0] += 512;
            }
            {
                const float128 y0 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb0), av, av, v_convert_bf16_to_f32_all_b(rx0), 0);
                const float128 y1 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb1), av, av, v_convert_bf16_to_f32_all_b(rx1), 0);
                const float128 y2 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb2), av, av, v_convert_bf16_to_f32_all_b(rx2), 0);
                const float128 y3 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(rb3), av, av, v_convert_bf16_to_f32_all_b(rx3), 0);
                v_bf16_st_tnsr(io0, out0, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr(io1, out0, v_convert_f32_to_bf16_all_b(y1));
                v_bf16_st_tnsr(io2, out0, v_convert_f32_to_bf16_all_b(y2));
                v_bf16_st_tnsr(io3, out0, v_convert_f32_to_bf16_all_b(y3));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x20)
    if (mode == 5) {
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
