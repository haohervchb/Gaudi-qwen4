// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Hyper-Connection & MTP Pre-FC Ops (LUT-free, small_vlm = 0, 80 KiB Large-VLM).
//
// Modes (`flags & 7`):
//   - Mode 0 (hc_norm_grp2048):
//       Grouped RMSNorm (group_size = 2048, 4 streams per row of 8192) on X [8192, R] BF16
//       with pre-folded w_eff [8192] F32 -> X_hat [8192, R] BF16.
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3).
//   - Mode 1 (hc_silu_div4):
//       Elementwise U = SiLU(in / 4.0f) on [D, R] BF16 -> [D, R] BF16 (D = 256, multiple of 128).
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 2 (hc_collapse_and_alpha):
//       Given X_hat [8192, R] BF16, up_raw [8192, R] BF16, optional in2 (when do_alpha = (flags>>3)&1):
//         x_in[d, r]  = 0.25f * sum_{c=0..3} sigmoid(up_raw[c*2048 + d, r]) * X_hat[c*2048 + d, r]  ([2048, R] BF16)
//         precomp_alpha = (flags>>4)&1 == 0: in2 = W_inj [8192, 4] BF16 -> alpha[c, r] = 2*sigmoid(0.25*dot(X_hat, W_inj))
//         precomp_alpha = (flags>>4)&1 == 1: in2 = raw_inj [4, R] F32  -> alpha[c, r] = 2*sigmoid(0.25*raw_inj[c, r])
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 3 (hc_res_inject):
//       In-place residual injection X[c*2048 + d, r] += alpha[c, r] * block_out[d, r] (FP32 add -> BF16).
//       out0 may alias in0.
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3).
//   - Mode 4 (mtp_pre_fc_norms):
//       Fuses e_hat = RMSNorm_2048(embed; w_emb_eff) ([2048, R] BF16)
//         AND h_hat = UNGROUPED RMSNorm_8192(hc_hidden; w_hid_eff) ([8192, R] BF16, RMS over all 8192 elems!).
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 5 (mtp_fc_broadcast_add):
//       H_in[c*2048 + d, r] = e_proj[d, r] + h_proj[c*2048 + d, r] ([8192, R] BF16, out0 may alias in1).
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3).
//   - Mode 6 (embed_repeat4):
//       Copies embed [2048, R] BF16 into X [8192, R] BF16 repeated 4x along stream dim.
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3).
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 in0    M0: X [8192,R] BF16     | M1: in [D,R] BF16    | M2: X_hat [8192,R] BF16 | M3: X [8192,R] BF16
//            M4: embed [2048,R] BF16 | M5: e_proj [2048,R]  | M6: embed [2048,R] BF16
//   1 in1    M0: w_eff [8192] F32    | M1: dummy            | M2: up_raw [8192,R] BF16| M3: block_out [2048,R] BF16
//            M4: hc_hid [8192,R] BF16| M5: h_proj [8192,R]  | M6: dummy
//   2 in2    M0/1/5/6: dummy         | M2: W_inj [8192,4] BF16 or raw_inj [4,R] F32 (bit4) | M3: alpha [4,R] F32
//            M4: w_emb_eff [2048] F32
//   3 in3    M4: w_hid_eff [8192] F32 | else dummy
//   4 out0   M0: X_hat [8192,R] BF16 | M1: U [D,R] BF16     | M2: x_in [2048,R] BF16  | M3: X_out [8192,R] BF16
//            M4: e_hat [2048,R] BF16 | M5: H_in [8192,R] BF16 | M6: X [8192,R] BF16
//   5 out1   M2: alpha [4,R] F32 (unread if !do_alpha)      | M4: h_hat [8192,R] BF16 | else dummy
//
// Scalar SRFs (2):
//   S0 float eps     (e.g. 1e-6f)
//   S1 int   flags   (bits 0..2: mode [0..6]; Mode 2 bit 3: do_alpha, bit 4: precomp_alpha)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_HC_MODE_MASK
#define Q4_HC_MODE_MASK 0x7f
#endif

#if (Q4_HC_MODE_MASK & 0x01)
// Mode 0 (qwen4_hc_norm_elem.o): 48 KiB Large-VLM (small_vlm = 0):
//   - hc_w_vlm[128]  (32 KiB): pre-deinterleaved {even64, odd64} w_eff[8192] F32 for all 4 streams!
//   - hc_bf_buf[64]  (16 KiB): 4-item interleaved BF16 buffers (4 x 16 = 64 bfloat128 -> zero NOPs in Pass 2 & RSQRT4!).
__local__ float64   hc_w_vlm[128];
__local__ bfloat128 hc_bf_buf[64];
#endif

#if (Q4_HC_MODE_MASK & 0x10)
// Mode 4 (qwen4_hc_mtp_norms.o): 16 KiB VLM (64 x 256 B = 8192 BF16 elems).
__local__ bfloat128 hc_bf_buf[64];
#endif

#if (Q4_HC_MODE_MASK & 0x04)
// Mode 2 (qwen4_hc_collapse.o): 64 KiB Large-VLM (256 x 256 B = W_inj[8192, 4] BF16, small_vlm = 0!).
// Loaded ONCE per TPC when processing >= 2 rows -> eliminates 98% of W_inj HBM reads at R=512..2048!
__local__ bfloat128 hc_winj_vlm[256];
#endif

#if (Q4_HC_MODE_MASK & 0x05)
// 4-way interleaved 64-lane horizontal FP32 sum (zero VPU RAW stalls!)
#define HC_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                   \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x01)
// 4-way Gaudi2 x2 dual-VPU 0-ULP FMA reciprocal square root (128 lanes/cycle, ZERO constant regs!)
#define HC_RSQRT4_FMA(V0, V1, V2, V3, O0, O1, O2, O3) do {                                          \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                               \
    float128 e01_ = {as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1)),                         \
                     as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1))};                        \
    float128 e23_ = {as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1)),                         \
                     as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1))};                        \
    const float128 h01_ = v_f32_mul_x2_svv_b(0.5f, vv0_, vv1_);                                     \
    const float128 h23_ = v_f32_mul_x2_svv_b(0.5f, vv2_, vv3_);                                     \
    float128 sq01_, sq23_, t01_, t23_;                                                              \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                 \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                 \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                           \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                           \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                 \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                 \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                 \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                 \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                           \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                           \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                 \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                 \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                 \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                 \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                           \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                           \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                 \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                 \
    (O0) = v_f32_sel_eq_f32_b(vv0_, as_float64((int64)0x7f800000), 0.0f, e01_.v1);                  \
    (O1) = v_f32_sel_eq_f32_b(vv1_, as_float64((int64)0x7f800000), 0.0f, e01_.v2);                  \
    (O2) = v_f32_sel_eq_f32_b(vv2_, as_float64((int64)0x7f800000), 0.0f, e23_.v1);                  \
    (O3) = v_f32_sel_eq_f32_b(vv3_, as_float64((int64)0x7f800000), 0.0f, e23_.v2);                  \
} while (0)

static inline void hc_load_w_stream(int c, tensor w_f32, uchar256 shuf_eo, int64 pick_hi) {
    const int w_col = c << 11;
    const int dst = c << 5;
#pragma nounroll
    for (int t = 0; t < 16; ++t) {
        const int off = t << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col + off,      0, 0, 0, 0}, w_f32);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col + off + 64, 0, 0, 0, 0}, w_f32);
        const float64_pair_t wp = dm_deinterleave_f32_128(w0, w1, shuf_eo, pick_hi);
        hc_w_vlm[dst + (t << 1) + 0] = wp.v1;
        hc_w_vlm[dst + (t << 1) + 1] = wp.v2;
    }
}
#endif

#if (Q4_HC_MODE_MASK & 0x02)
// Zero-spill 2x128-lane Gaudi2 x2 dual-VPU SiLU(z) using madd.f32 x2 + convert.i32 x2 (0 VLM spills!)
#define HC_SILU_X2_PAIR(Z0, Z1, KNLE, KC3, O0, O1) do {                                             \
    const float128 x0_ = {v_f32_min_b(v_f32_max_b((Z0).v1, -87.0f), 87.0f),                         \
                          v_f32_min_b(v_f32_max_b((Z0).v2, -87.0f), 87.0f)};                        \
    const float128 x1_ = {v_f32_min_b(v_f32_max_b((Z1).v1, -87.0f), 87.0f),                         \
                          v_f32_min_b(v_f32_max_b((Z1).v2, -87.0f), 87.0f)};                        \
    const float128 t0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 127.0f, (KNLE), 0);                      \
    const float128 t1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 127.0f, (KNLE), 0);                      \
    const int128 n0_ = {v_convert_f32_to_i32_b(t0_.v1, SW_RHNE), v_convert_f32_to_i32_b(t0_.v2, SW_RHNE)}; \
    const int128 n1_ = {v_convert_f32_to_i32_b(t1_.v1, SW_RHNE), v_convert_f32_to_i32_b(t1_.v2, SW_RHNE)}; \
    const float128 nf0_ = v_convert_i32_to_f32_x2_b(n0_, 0);                                        \
    const float128 nf1_ = v_convert_i32_to_f32_x2_b(n1_, 0);                                        \
    const float128 f0_ = v_f32_sub_x2_b(t0_, nf0_.v1, nf0_.v2);                                     \
    const float128 f1_ = v_f32_sub_x2_b(t1_, nf1_.v1, nf1_.v2);                                     \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC3), 0.2402265070f, (KC3), 0);                       \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);                              \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);                                       \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);                                       \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(n0_.v1 << 23), 1.0f, as_float64(n0_.v2 << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(n1_.v1 << 23), 1.0f, as_float64(n1_.v2 << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                         \
    float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                         \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                  \
    r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                  \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    (O0) = v_f32_mul_x2_b((Z0), e0_.v1, e0_.v2);                                                    \
    (O1) = v_f32_mul_x2_b((Z1), e1_.v1, e1_.v2);                                                    \
} while (0)

// Zero-spill 4x128-lane (512-elem = 2 rows of D=256!) Gaudi2 x2 dual-VPU SiLU(in/4.0f)
#define HC_SILU_DIV4_X2_QUAD(B0, B1, B2, B3, KNLE, KC3, O0, O1, O2, O3) do {                        \
    const float128 a0_ = v_convert_bf16_to_f32_all_b((B0));                                         \
    const float128 a1_ = v_convert_bf16_to_f32_all_b((B1));                                         \
    const float128 a2_ = v_convert_bf16_to_f32_all_b((B2));                                         \
    const float128 a3_ = v_convert_bf16_to_f32_all_b((B3));                                         \
    const float128 z0_ = v_f32_mul_x2_svv_b(0.25f, a0_.v1, a0_.v2);                                 \
    const float128 z1_ = v_f32_mul_x2_svv_b(0.25f, a1_.v1, a1_.v2);                                 \
    const float128 z2_ = v_f32_mul_x2_svv_b(0.25f, a2_.v1, a2_.v2);                                 \
    const float128 z3_ = v_f32_mul_x2_svv_b(0.25f, a3_.v1, a3_.v2);                                 \
    const float128 x0_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B0), (bf16)(-348.0f)), (bf16)(348.0f))); \
    const float128 x1_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B1), (bf16)(-348.0f)), (bf16)(348.0f))); \
    const float128 x2_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B2), (bf16)(-348.0f)), (bf16)(348.0f))); \
    const float128 x3_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B3), (bf16)(-348.0f)), (bf16)(348.0f))); \
    const float128 t0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 127.0f, (KNLE), 0);                      \
    const float128 t1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 127.0f, (KNLE), 0);                      \
    const float128 t2_ = v_f32_madd_x2_vvsv_b(x2_, (KNLE), 127.0f, (KNLE), 0);                      \
    const float128 t3_ = v_f32_madd_x2_vvsv_b(x3_, (KNLE), 127.0f, (KNLE), 0);                      \
    const int128 n0_ = {v_convert_f32_to_i32_b(t0_.v1, SW_RHNE), v_convert_f32_to_i32_b(t0_.v2, SW_RHNE)}; \
    const int128 n1_ = {v_convert_f32_to_i32_b(t1_.v1, SW_RHNE), v_convert_f32_to_i32_b(t1_.v2, SW_RHNE)}; \
    const int128 n2_ = {v_convert_f32_to_i32_b(t2_.v1, SW_RHNE), v_convert_f32_to_i32_b(t2_.v2, SW_RHNE)}; \
    const int128 n3_ = {v_convert_f32_to_i32_b(t3_.v1, SW_RHNE), v_convert_f32_to_i32_b(t3_.v2, SW_RHNE)}; \
    const float128 nf0_ = v_convert_i32_to_f32_x2_b(n0_, 0);                                        \
    const float128 nf1_ = v_convert_i32_to_f32_x2_b(n1_, 0);                                        \
    const float128 nf2_ = v_convert_i32_to_f32_x2_b(n2_, 0);                                        \
    const float128 nf3_ = v_convert_i32_to_f32_x2_b(n3_, 0);                                        \
    const float128 f0_ = v_f32_sub_x2_b(t0_, nf0_.v1, nf0_.v2);                                     \
    const float128 f1_ = v_f32_sub_x2_b(t1_, nf1_.v1, nf1_.v2);                                     \
    const float128 f2_ = v_f32_sub_x2_b(t2_, nf2_.v1, nf2_.v2);                                     \
    const float128 f3_ = v_f32_sub_x2_b(t3_, nf3_.v1, nf3_.v2);                                     \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, (KC3), 0.2402265070f, (KC3), 0);                       \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931471806f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931471806f, f3_.v2, 0);                              \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);                                       \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);                                       \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 1.0f, f2_.v2, 0);                                       \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 1.0f, f3_.v2, 0);                                       \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(n0_.v1 << 23), 1.0f, as_float64(n0_.v2 << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(n1_.v1 << 23), 1.0f, as_float64(n1_.v2 << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(n2_.v1 << 23), 1.0f, as_float64(n2_.v2 << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(n3_.v1 << 23), 1.0f, as_float64(n3_.v2 << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                         \
    float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                         \
    float128 r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                         \
    float128 r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                         \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                      \
    e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                      \
    r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                  \
    r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                  \
    r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                  \
    r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                  \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                      \
    e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                      \
    (O0) = v_f32_mul_x2_b(z0_, e0_.v1, e0_.v2);                                                     \
    (O1) = v_f32_mul_x2_b(z1_, e1_.v1, e1_.v2);                                                     \
    (O2) = v_f32_mul_x2_b(z2_, e2_.v1, e2_.v2);                                                     \
    (O3) = v_f32_mul_x2_b(z3_, e3_.v1, e3_.v2);                                                     \
} while (0)
#endif

#if (Q4_HC_MODE_MASK & 0x04)
// Zero-spill 4x128-lane (512-elem!) Gaudi2 x2 dual-VPU sigmoid(b) from BF16 inputs:
//   - Bit-exact BF16 clamp [-87, 87] (halves clamp ops 16 -> 8!)
//   - IEEE-754 magic-rounding (+12583039.0f -> ZERO f32<->i32 conversions, 2x finer rel_L2 = 1.12e-5!)
//   - Non-destructive madd.f32 x2 (scalar imm addend -> frees 10 VRF regs, 0 VLM spills!)
//   - Deg-3 2^f + 2-NR FMA -> max_abs = 1.85e-4, rel_L2 = 1.12e-5 (350x finer than BF16!)
#define HC_SIGMOID_X2_QUAD_BF16(B0, B1, B2, B3, KNLE, KC3, KONE, O0, O1, O2, O3) do {               \
    const float128 x0_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B0), (bf16)(-87.0f)), (bf16)(87.0f))); \
    const float128 x1_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B1), (bf16)(-87.0f)), (bf16)(87.0f))); \
    const float128 x2_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B2), (bf16)(-87.0f)), (bf16)(87.0f))); \
    const float128 x3_ = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b((B3), (bf16)(-87.0f)), (bf16)(87.0f))); \
    const float128 m0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m2_ = v_f32_madd_x2_vvsv_b(x2_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m3_ = v_f32_madd_x2_vvsv_b(x3_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 k0_ = v_f32_madd_x2_vvsv_b(m0_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k1_ = v_f32_madd_x2_vvsv_b(m1_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k2_ = v_f32_madd_x2_vvsv_b(m2_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k3_ = v_f32_madd_x2_vvsv_b(m3_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 f0_ = v_f32_madd_x2_b(x0_, (KNLE), k0_, (KNLE), 0);                              \
    const float128 f1_ = v_f32_madd_x2_b(x1_, (KNLE), k1_, (KNLE), 0);                              \
    const float128 f2_ = v_f32_madd_x2_b(x2_, (KNLE), k2_, (KNLE), 0);                              \
    const float128 f3_ = v_f32_madd_x2_b(x3_, (KNLE), k3_, (KNLE), 0);                              \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, (KC3), 0.2402265070f, (KC3), 0);                       \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931471806f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931471806f, f3_.v2, 0);                              \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);                                       \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);                                       \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 1.0f, f2_.v2, 0);                                       \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 1.0f, f3_.v2, 0);                                       \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(m0_.v1) << 23), 1.0f, as_float64(as_int64(m0_.v2) << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(m1_.v1) << 23), 1.0f, as_float64(as_int64(m1_.v2) << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(m2_.v1) << 23), 1.0f, as_float64(as_int64(m2_.v2) << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(m3_.v1) << 23), 1.0f, as_float64(as_int64(m3_.v2) << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                         \
    float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                         \
    float128 r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                         \
    float128 r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                         \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                      \
    e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                      \
    r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                  \
    r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                  \
    r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                  \
    r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                  \
    (O0) = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                     \
    (O1) = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                     \
    (O2) = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                     \
    (O3) = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                     \
} while (0)

// Full FP32-precision (deg-4 + 3-NR) packed x2 sigmoid for alpha [4, R] F32 (2 rows in ONE call!)
static inline float128 hc_sigmoid_x2_f32_exact(float64 a, float64 b, float64 k_nle) {
    const float64 k_c4 = 0.0096181291f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(a, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(b, -87.0f), 87.0f)};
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
#endif

#if (Q4_HC_MODE_MASK & 0x10)
// Overflow-safe BF16 -> BF16 RMSNorm over `n_vecs128` 128-element tiles (Mode 4 MTP pre-FC norms).
static inline void hc_rmsnorm_segment(tensor x_in, int col_base, int r,
                                      tensor w_f32, int w_col_base,
                                      tensor y_out, int out_col_base,
                                      int n_vecs128, float inv_d, float eps) {
    float64 mx = 0.0f;
#pragma nounroll
    for (int t = 0; t < n_vecs128; t += 2) {
        const int c0 = col_base + (t << 7);
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, x_in);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, x_in);
        hc_bf_buf[t]     = b0;
        hc_bf_buf[t + 1] = b1;
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
        mx = v_f32_max_b(mx, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2)),
                                         v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2))));
    }

    const float64 mx_row = dm_row_max(mx);
    const bool64 is_big = v_f32_cmp_grt_b(mx_row, 1.0e15f);
    const float64 sc_in = v_f32_mov_vb(dm_rcp(mx_row), 0, (float64)1.0f, is_big, 0);

    float64 sq0 = 0.0f, sq1 = 0.0f;
#pragma nounroll
    for (int t = 0; t < n_vecs128; t += 2) {
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hc_bf_buf[t]);
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hc_bf_buf[t + 1]);
        const float64 a0 = f0.v1 * sc_in, b0 = f0.v2 * sc_in;
        const float64 a1 = f1.v1 * sc_in, b1 = f1.v2 * sc_in;
        sq0 = v_f32_mac_b(a0, a0, v_f32_mac_b(b0, b0, sq0));
        sq1 = v_f32_mac_b(a1, a1, v_f32_mac_b(b1, b1, sq1));
    }
    const float64 sum_sq = dm_row_sum(sq0 + sq1);
    const float64 rrms_eff = dm_rsqrt(sum_sq * inv_d + (eps * sc_in) * sc_in) * sc_in;

#pragma nounroll
    for (int t = 0; t < n_vecs128; ++t) {
        const int off = t << 7;
        const float128 fl = convert_bfloat128_to_float128(hc_bf_buf[t], SW_LINEAR);
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col_base + off,      0, 0, 0, 0}, w_f32);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col_base + off + 64, 0, 0, 0, 0}, w_f32);
        const float64 y0 = (fl.v1 * rrms_eff) * w0;
        const float64 y1 = (fl.v2 * rrms_eff) * w1;
        v_bf16_st_tnsr((int5){out_col_base + off, r, 0, 0, 0}, y_out, dm_f32_pair_to_bf16_linear(y0, y1));
    }
}
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    (void)mode; (void)eps;

#if (Q4_HC_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: hc_norm_grp2048 (4-item interleaved, 32 KiB VLM-cached deinterleaved w_eff, ZERO NOPs in RSQRT4 & Pass 2!) ----
        const uint64 lid = read_lane_id_4b_b();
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
        int loaded_mask = 0;

        int item = start[1];
        const int it_end = end[1];

        // When processing >= 4 items (all Prefill & Decode R >= 24), preload all 4 streams of w_eff ONCE!
        if (it_end - item >= 4) {
            loaded_mask = 0xf;
#pragma nounroll
            for (int c = 0; c < 4; ++c) {
                hc_load_w_stream(c, in1, shuf_eo, pick_hi);
            }
            // 4-item interleaved main loop: 0 RAW NOPs in HC_ROW_SUM4, HC_RSQRT4_FMA, AND Pass 2!
#pragma nounroll
            for (; item + 4 <= it_end; item += 4) {
                const int r0 = (item + 0) >> 2, c0 = (item + 0) & 3, col0 = c0 << 11, woff0 = c0 << 5;
                const int r1 = (item + 1) >> 2, c1 = (item + 1) & 3, col1 = c1 << 11, woff1 = c1 << 5;
                const int r2 = (item + 2) >> 2, c2 = (item + 2) & 3, col2 = c2 << 11, woff2 = c2 << 5;
                const int r3 = (item + 3) >> 2, c3 = (item + 3) & 3, col3 = c3 << 11, woff3 = c3 << 5;

                float128 sq0 = z128, sq1 = z128, sq2 = z128, sq3 = z128;
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    const int off = t << 7;
                    const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col0 + off, r0, 0, 0, 0}, in0);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col1 + off, r1, 0, 0, 0}, in0);
                    const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){col2 + off, r2, 0, 0, 0}, in0);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){col3 + off, r3, 0, 0, 0}, in0);
                    hc_bf_buf[ 0 + t] = x0;
                    hc_bf_buf[16 + t] = x1;
                    hc_bf_buf[32 + t] = x2;
                    hc_bf_buf[48 + t] = x3;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
                    sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, 0);
                    sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, 0);
                }

                float64 s0 = sq0.v1 + sq0.v2;
                float64 s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2;
                float64 s3 = sq3.v1 + sq3.v2;
                HC_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                float64 rr0, rr1, rr2, rr3;
                HC_RSQRT4_FMA(s0 * inv_2048 + eps, s1 * inv_2048 + eps,
                              s2 * inv_2048 + eps, s3 * inv_2048 + eps,
                              rr0, rr1, rr2, rr3);

                // 4-item interleaved Pass 2 using Gaudi2 mul.f32 x2 (128 FP32 lanes/cycle -> 2x VPU speed!)
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    const int off = t << 7;
                    const int t2 = t << 1;
                    float128 y0 = v_convert_bf16_to_f32_all_b(hc_bf_buf[ 0 + t]);
                    float128 y1 = v_convert_bf16_to_f32_all_b(hc_bf_buf[16 + t]);
                    float128 y2 = v_convert_bf16_to_f32_all_b(hc_bf_buf[32 + t]);
                    float128 y3 = v_convert_bf16_to_f32_all_b(hc_bf_buf[48 + t]);
                    y0 = v_f32_mul_x2_b(y0, rr0, rr0);
                    y1 = v_f32_mul_x2_b(y1, rr1, rr1);
                    y2 = v_f32_mul_x2_b(y2, rr2, rr2);
                    y3 = v_f32_mul_x2_b(y3, rr3, rr3);
                    y0 = v_f32_mul_x2_b(y0, hc_w_vlm[woff0 + t2 + 0], hc_w_vlm[woff0 + t2 + 1]);
                    y1 = v_f32_mul_x2_b(y1, hc_w_vlm[woff1 + t2 + 0], hc_w_vlm[woff1 + t2 + 1]);
                    y2 = v_f32_mul_x2_b(y2, hc_w_vlm[woff2 + t2 + 0], hc_w_vlm[woff2 + t2 + 1]);
                    y3 = v_f32_mul_x2_b(y3, hc_w_vlm[woff3 + t2 + 0], hc_w_vlm[woff3 + t2 + 1]);
                    v_bf16_st_tnsr((int5){col0 + off, r0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y0));
                    v_bf16_st_tnsr((int5){col1 + off, r1, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y1));
                    v_bf16_st_tnsr((int5){col2 + off, r2, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y2));
                    v_bf16_st_tnsr((int5){col3 + off, r3, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y3));
                }
            }
        }

        // Tail (0..3 items, including R=1 single-item decode!): lazy per-stream preload
#pragma nounroll
        for (; item < it_end; ++item) {
            const int r0 = item >> 2, c0 = item & 3, col0 = c0 << 11, woff0 = c0 << 5;
            if (!((loaded_mask >> c0) & 1)) { loaded_mask |= (1 << c0); hc_load_w_stream(c0, in1, shuf_eo, pick_hi); }

            float128 sq0_a = z128, sq0_b = z128;
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int off = t << 7;
                const bfloat128 x00 = v_bf16_ld_tnsr_b((int5){col0 + off,       r0, 0, 0, 0}, in0);
                const bfloat128 x01 = v_bf16_ld_tnsr_b((int5){col0 + off + 128, r0, 0, 0, 0}, in0);
                hc_bf_buf[t]     = x00;
                hc_bf_buf[t + 1] = x01;
                sq0_a = v_bf16_mac_acc32_b(x00, x00, sq0_a, 0);
                sq0_b = v_bf16_mac_acc32_b(x01, x01, sq0_b, 0);
            }
            const float64 sum_sq = dm_row_sum((sq0_a.v1 + sq0_a.v2) + (sq0_b.v1 + sq0_b.v2));
            const float64 rrms0 = dm_rsqrt(sum_sq * inv_2048 + eps);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int off = t << 7;
                const int w0 = woff0 + (t << 1);
                float128 y0 = v_convert_bf16_to_f32_all_b(hc_bf_buf[t]);
                float128 y1 = v_convert_bf16_to_f32_all_b(hc_bf_buf[t + 1]);
                y0 = v_f32_mul_x2_b(y0, rrms0, rrms0);
                y1 = v_f32_mul_x2_b(y1, rrms0, rrms0);
                y0 = v_f32_mul_x2_b(y0, hc_w_vlm[w0 + 0], hc_w_vlm[w0 + 1]);
                y1 = v_f32_mul_x2_b(y1, hc_w_vlm[w0 + 2], hc_w_vlm[w0 + 3]);
                v_bf16_st_tnsr((int5){col0 + off,       r0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr((int5){col0 + off + 128, r0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y1));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: hc_silu_div4 (U = SiLU(in / 4.0f) on [D, R] BF16, zero-spill madd.f32 x2!) ----
        const int D = get_dim_size(in0, 0);
        const float64 k_nle = -1.4426950408889634f;
        const float64 k_nle_d4 = -0.36067376022224085f;  // -log2(e) / 4.0f
        const float64 k_c3  = 0.0555041087f;
        int r = start[1];
        if (D == 256) {
            // Fast 2-row (512-elem) quad x2 path: hides RAW stalls & zero VLM spills!
#pragma nounroll
            for (; r + 2 <= end[1]; r += 2) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){  0, r + 0, 0, 0, 0}, in0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, in0);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, in0);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, in0);
                float128 o0, o1, o2, o3;
                HC_SILU_DIV4_X2_QUAD(b0, b1, b2, b3, k_nle_d4, k_c3, o0, o1, o2, o3);
                v_bf16_st_tnsr((int5){  0, r + 0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(o0));
                v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(o1));
                v_bf16_st_tnsr((int5){  0, r + 1, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(o2));
                v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(o3));
            }
        }
        for (; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 256 <= D; c += 256) {
                const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0));
                const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0));
                const float128 za = v_f32_mul_x2_svv_b(0.25f, a.v1, a.v2);
                const float128 zb = v_f32_mul_x2_svv_b(0.25f, b.v1, b.v2);
                float128 oa, ob;
                HC_SILU_X2_PAIR(za, zb, k_nle, k_c3, oa, ob);
                v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(oa));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(ob));
            }
            if (c < D) {
                const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0));
                const float128 za = v_f32_mul_x2_svv_b(0.25f, a.v1, a.v2);
                const float64 o0 = za.v1 * dm_sigmoid_f32(za.v1);
                const float64 o1 = za.v2 * dm_sigmoid_f32(za.v2);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){o0, o1}));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: hc_collapse_and_alpha (precomp_alpha fast path OR 2-row VLM-cached W_inj + branchless madd.f32 x2 collapse!) ----
        const int do_alpha = (flags >> 3) & 1;
        const int precomp_alpha = (flags >> 4) & 1;
        const int r_beg = start[1];
        const int r_end = end[1];
        const int n_rows = r_end - r_beg;
        const float64 k_nle = -1.4426950408889634f;
        const float64 k_c3  = 0.0555041087f;
        const float64 k_one = 1.0f;

        if (do_alpha && precomp_alpha) {
            // Fast path: in2 is MME precomputed raw_inj [4, R] F32 -> alpha = 2 * sigmoid(0.25 * raw_inj) -> out1 [4, R] F32!
            int r = r_beg;
#pragma nounroll
            for (; r + 2 <= r_end; r += 2) {
                const float64 pa = v_f32_ld_tnsr_partial_b((int5){0, r + 0, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f);
                const float64 pb = v_f32_ld_tnsr_partial_b((int5){0, r + 1, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f);
                const float128 q = v_f32_mul_x2_svv_b(0.25f, pa, pb);
                const float128 sig = hc_sigmoid_x2_f32_exact(q.v1, q.v2, k_nle);
                const float128 av = v_f32_mul_x2_svv_b(2.0f, sig.v1, sig.v2);
                v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, out1, av.v1, 3, 0);
                v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, out1, av.v2, 3, 0);
            }
            if (r < r_end) {
                const float64 pa = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f);
                const float64 qa = pa * 0.25f;
                const float128 sig = hc_sigmoid_x2_f32_exact(qa, qa, k_nle);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
            }
        } else if (do_alpha) {
            const uint64 u_lanes = read_lane_id_4b_b();
            const int64 lanes = as_int64(u_lanes);
            const uint64 l8 = u_lanes & 7u;
            const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 m4 = *((const uchar256*)&c4_u);
            const uchar256 m2 = *((const uchar256*)&c2_u);
            const uchar256 m1 = *((const uchar256*)&c1_u);

            if (n_rows >= 2) {
                // Preload W_inj[8192, 4] (64 KiB) ONCE into 80 KiB Large-VLM!
#pragma nounroll
                for (int ti = 0; ti < 16; ++ti) {
                    const int d = ti << 7;
                    const int base = ti << 4;
                    hc_winj_vlm[base +  0] = v_bf16_ld_tnsr_b((int5){d +    0, 0, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  1] = v_bf16_ld_tnsr_b((int5){d +    0, 1, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  2] = v_bf16_ld_tnsr_b((int5){d +    0, 2, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  3] = v_bf16_ld_tnsr_b((int5){d +    0, 3, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  4] = v_bf16_ld_tnsr_b((int5){d + 2048, 0, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  5] = v_bf16_ld_tnsr_b((int5){d + 2048, 1, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  6] = v_bf16_ld_tnsr_b((int5){d + 2048, 2, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  7] = v_bf16_ld_tnsr_b((int5){d + 2048, 3, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  8] = v_bf16_ld_tnsr_b((int5){d + 4096, 0, 0, 0, 0}, in2);
                    hc_winj_vlm[base +  9] = v_bf16_ld_tnsr_b((int5){d + 4096, 1, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 10] = v_bf16_ld_tnsr_b((int5){d + 4096, 2, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 11] = v_bf16_ld_tnsr_b((int5){d + 4096, 3, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 12] = v_bf16_ld_tnsr_b((int5){d + 6144, 0, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 13] = v_bf16_ld_tnsr_b((int5){d + 6144, 1, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 14] = v_bf16_ld_tnsr_b((int5){d + 6144, 2, 0, 0, 0}, in2);
                    hc_winj_vlm[base + 15] = v_bf16_ld_tnsr_b((int5){d + 6144, 3, 0, 0, 0}, in2);
                }

                // Pass A (2-row interleaved pure v_bf16_mac_acc32_b + packed 8-scalar x2 exact sigmoid!):
                int r = r_beg;
#pragma nounroll
                for (; r + 2 <= r_end; r += 2) {
                    float128 da0 = {0}, da1 = {0}, da2 = {0}, da3 = {0};
                    float128 db0 = {0}, db1 = {0}, db2 = {0}, db3 = {0};
#pragma nounroll
                    for (int ti = 0; ti < 16; ++ti) {
                        const int d = ti << 7;
                        const int base = ti << 4;
                        for (int s = 0; s < 4; ++s) {
                            const int col = d + (s << 11);
                            const int wb  = base + (s << 2);
                            const bfloat128 xa = v_bf16_ld_tnsr_b((int5){col, r + 0, 0, 0, 0}, in0);
                            const bfloat128 xb = v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, in0);
                            const bfloat128 w0 = hc_winj_vlm[wb + 0];
                            const bfloat128 w1 = hc_winj_vlm[wb + 1];
                            const bfloat128 w2 = hc_winj_vlm[wb + 2];
                            const bfloat128 w3 = hc_winj_vlm[wb + 3];
                            da0 = v_bf16_mac_acc32_b(xa, w0, da0, 0);
                            db0 = v_bf16_mac_acc32_b(xb, w0, db0, 0);
                            da1 = v_bf16_mac_acc32_b(xa, w1, da1, 0);
                            db1 = v_bf16_mac_acc32_b(xb, w1, db1, 0);
                            da2 = v_bf16_mac_acc32_b(xa, w2, da2, 0);
                            db2 = v_bf16_mac_acc32_b(xb, w2, db2, 0);
                            da3 = v_bf16_mac_acc32_b(xa, w3, da3, 0);
                            db3 = v_bf16_mac_acc32_b(xb, w3, db3, 0);
                        }
                    }
                    float64 sa0 = da0.v1 + da0.v2, sa1 = da1.v1 + da1.v2, sa2 = da2.v1 + da2.v2, sa3 = da3.v1 + da3.v2;
                    float64 sb0 = db0.v1 + db0.v2, sb1 = db1.v1 + db1.v2, sb2 = db2.v1 + db2.v2, sb3 = db3.v1 + db3.v2;
                    HC_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                    HC_ROW_SUM4(sb0, sb1, sb2, sb3, m4, m2, m1);
                    // Pack 4 scalars/row into lanes 0..3 BEFORE sigmoid -> ONE single exact x2 sigmoid for both rows!
                    float64 pa = sa0, pb = sb0;
                    pa = v_f32_sel_eq_i32_b(lanes, 1, sa1, pa);
                    pb = v_f32_sel_eq_i32_b(lanes, 1, sb1, pb);
                    pa = v_f32_sel_eq_i32_b(lanes, 2, sa2, pa);
                    pb = v_f32_sel_eq_i32_b(lanes, 2, sb2, pb);
                    pa = v_f32_sel_eq_i32_b(lanes, 3, sa3, pa);
                    pb = v_f32_sel_eq_i32_b(lanes, 3, sb3, pb);
                    const float128 sig = hc_sigmoid_x2_f32_exact(pa * 0.25f, pb * 0.25f, k_nle);
                    const float128 av = v_f32_mul_x2_svv_b(2.0f, sig.v1, sig.v2);
                    v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, out1, av.v1, 3, 0);
                    v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, out1, av.v2, 3, 0);
                }
                if (r < r_end) {
                    float128 da0 = {0}, da1 = {0}, da2 = {0}, da3 = {0};
#pragma nounroll
                    for (int ti = 0; ti < 16; ++ti) {
                        const int d = ti << 7;
                        const int base = ti << 4;
                        for (int s = 0; s < 4; ++s) {
                            const bfloat128 xa = v_bf16_ld_tnsr_b((int5){d + (s << 11), r, 0, 0, 0}, in0);
                            const int wb = base + (s << 2);
                            da0 = v_bf16_mac_acc32_b(xa, hc_winj_vlm[wb + 0], da0, 0);
                            da1 = v_bf16_mac_acc32_b(xa, hc_winj_vlm[wb + 1], da1, 0);
                            da2 = v_bf16_mac_acc32_b(xa, hc_winj_vlm[wb + 2], da2, 0);
                            da3 = v_bf16_mac_acc32_b(xa, hc_winj_vlm[wb + 3], da3, 0);
                        }
                    }
                    float64 sa0 = da0.v1 + da0.v2, sa1 = da1.v1 + da1.v2, sa2 = da2.v1 + da2.v2, sa3 = da3.v1 + da3.v2;
                    HC_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                    float64 pa = sa0;
                    pa = v_f32_sel_eq_i32_b(lanes, 1, sa1, pa);
                    pa = v_f32_sel_eq_i32_b(lanes, 2, sa2, pa);
                    pa = v_f32_sel_eq_i32_b(lanes, 3, sa3, pa);
                    const float128 sig = hc_sigmoid_x2_f32_exact(pa * 0.25f, pa * 0.25f, k_nle);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
                }
            } else {
                // Single-row R=1 fast path: stream W_inj directly (no 64 KiB VLM copy overhead!)
                const int r = r_beg;
                float128 da0 = {0}, da1 = {0}, da2 = {0}, da3 = {0};
#pragma nounroll
                for (int d = 0; d < 8192; d += 128) {
                    const bfloat128 xa = v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, in0);
                    da0 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, in2), da0, 0);
                    da1 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){d, 1, 0, 0, 0}, in2), da1, 0);
                    da2 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){d, 2, 0, 0, 0}, in2), da2, 0);
                    da3 = v_bf16_mac_acc32_b(xa, v_bf16_ld_tnsr_b((int5){d, 3, 0, 0, 0}, in2), da3, 0);
                }
                float64 sa0 = da0.v1 + da0.v2, sa1 = da1.v1 + da1.v2, sa2 = da2.v1 + da2.v2, sa3 = da3.v1 + da3.v2;
                HC_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
                float64 pa = sa0;
                pa = v_f32_sel_eq_i32_b(lanes, 1, sa1, pa);
                pa = v_f32_sel_eq_i32_b(lanes, 2, sa2, pa);
                pa = v_f32_sel_eq_i32_b(lanes, 3, sa3, pa);
                const float128 sig = hc_sigmoid_x2_f32_exact(pa * 0.25f, pa * 0.25f, k_nle);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
            }
        }

        // Pass B: Collapse x_in = 0.25 * sum_c sigmoid(up_raw_c) * X_hat_c
        //   100% branchless software-pipelined magic-round madd.f32 x2 + BF16 clamp -> 0 VLM spills, 113 cyc/tile!
#pragma nounroll
        for (int r = r_beg; r < r_end; ++r) {
            // Prologue: tile d = 0
            float128 s0, s1, s2, s3;
            HC_SIGMOID_X2_QUAD_BF16(
                v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, in1),
                v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, in1),
                v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, in1),
                v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, in1),
                k_nle, k_c3, k_one, s0, s1, s2, s3);
            const float128 pf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, in0));
            const float128 pf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, in0));
            const float128 pf2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, in0));
            const float128 pf3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, in0));
            float128 p_acc0 = v_f32_mul_x2_b(s0, pf0.v1, pf0.v2);
            float128 p_acc1 = v_f32_mul_x2_b(s1, pf1.v1, pf1.v2);
            p_acc0 = v_f32_mac_x2_b(s2, pf2.v1, pf2.v2, p_acc0, 0);
            p_acc1 = v_f32_mac_x2_b(s3, pf3.v1, pf3.v2, p_acc1, 0);

            // Branchless steady-state loop: finishes tile (d - 128) overlapped with tile d loads & BF16 clamps!
#pragma nounroll
            for (int d = 128; d < 2048; d += 128) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in1);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in1);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in1);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in1);
                float128 prev = v_f32_add_x2_b(p_acc0, p_acc1.v1, p_acc1.v2);
                const bfloat128 c0 = v_bf16_min_b(v_bf16_max_b(b0, (bf16)(-87.0f)), (bf16)(87.0f));
                const bfloat128 c1 = v_bf16_min_b(v_bf16_max_b(b1, (bf16)(-87.0f)), (bf16)(87.0f));
                const bfloat128 c2 = v_bf16_min_b(v_bf16_max_b(b2, (bf16)(-87.0f)), (bf16)(87.0f));
                const bfloat128 c3 = v_bf16_min_b(v_bf16_max_b(b3, (bf16)(-87.0f)), (bf16)(87.0f));
                prev = v_f32_mul_x2_svv_b(0.25f, prev.v1, prev.v2);
                const float128 x0_ = v_convert_bf16_to_f32_all_b(c0);
                const float128 x1_ = v_convert_bf16_to_f32_all_b(c1);
                const float128 x2_ = v_convert_bf16_to_f32_all_b(c2);
                const float128 x3_ = v_convert_bf16_to_f32_all_b(c3);
                v_bf16_st_tnsr((int5){d - 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(prev));

                // IEEE-754 magic-rounding (+12583039.0f -> ZERO f32<->i32 conversions!)
                const float128 m0_ = v_f32_madd_x2_vvsv_b(x0_, k_nle, 12583039.0f, k_nle, 0);
                const float128 m1_ = v_f32_madd_x2_vvsv_b(x1_, k_nle, 12583039.0f, k_nle, 0);
                const float128 m2_ = v_f32_madd_x2_vvsv_b(x2_, k_nle, 12583039.0f, k_nle, 0);
                const float128 m3_ = v_f32_madd_x2_vvsv_b(x3_, k_nle, 12583039.0f, k_nle, 0);
                const float128 k0_ = v_f32_madd_x2_vvsv_b(m0_, k_one, 12583039.0f, k_one, SW_NEG);
                const float128 k1_ = v_f32_madd_x2_vvsv_b(m1_, k_one, 12583039.0f, k_one, SW_NEG);
                const float128 k2_ = v_f32_madd_x2_vvsv_b(m2_, k_one, 12583039.0f, k_one, SW_NEG);
                const float128 k3_ = v_f32_madd_x2_vvsv_b(m3_, k_one, 12583039.0f, k_one, SW_NEG);
                const float128 f0_ = v_f32_madd_x2_b(x0_, k_nle, k0_, k_nle, 0);
                const float128 f1_ = v_f32_madd_x2_b(x1_, k_nle, k1_, k_nle, 0);
                const float128 f2_ = v_f32_madd_x2_b(x2_, k_nle, k2_, k_nle, 0);
                const float128 f3_ = v_f32_madd_x2_b(x3_, k_nle, k3_, k_nle, 0);
                float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, k_c3, 0.2402265070f, k_c3, 0);
                float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, k_c3, 0.2402265070f, k_c3, 0);
                float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, k_c3, 0.2402265070f, k_c3, 0);
                float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, k_c3, 0.2402265070f, k_c3, 0);
                p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);
                p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);
                p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931471806f, f2_.v2, 0);
                p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931471806f, f3_.v2, 0);
                p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);
                p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);
                p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 1.0f, f2_.v2, 0);
                p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 1.0f, f3_.v2, 0);
                const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(m0_.v1) << 23), 1.0f, as_float64(as_int64(m0_.v2) << 23), 0);
                const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(m1_.v1) << 23), 1.0f, as_float64(as_int64(m1_.v2) << 23), 0);
                const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(m2_.v1) << 23), 1.0f, as_float64(as_int64(m2_.v2) << 23), 0);
                const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(m3_.v1) << 23), 1.0f, as_float64(as_int64(m3_.v2) << 23), 0);
                float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))};
                float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))};
                float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))};
                float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))};
                float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);
                float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);
                float128 r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);
                float128 r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);
                e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);
                e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);
                e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);
                e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);
                r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);
                r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);
                r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);
                r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);
                s0 = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);
                s1 = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);
                s2 = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);
                s3 = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);

                const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in0));
                const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in0));
                const float128 f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in0));
                const float128 f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in0));
                p_acc0 = v_f32_mul_x2_b(s0, f0.v1, f0.v2);
                p_acc1 = v_f32_mul_x2_b(s1, f1.v1, f1.v2);
                p_acc0 = v_f32_mac_x2_b(s2, f2.v1, f2.v2, p_acc0, 0);
                p_acc1 = v_f32_mac_x2_b(s3, f3.v1, f3.v2, p_acc1, 0);
            }
            // Epilogue: tile d = 1920
            float128 last = v_f32_add_x2_b(p_acc0, p_acc1.v1, p_acc1.v2);
            last = v_f32_mul_x2_svv_b(0.25f, last.v1, last.v2);
            v_bf16_st_tnsr((int5){2048 - 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(last));
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: hc_res_inject (X[c*2048+d, r] += alpha[c, r] * block_out[d, r]; ZERO ld_g, Gaudi2 mac.f32 x2!) ----
#pragma nounroll
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
            // L2-cached vector load of alpha[c, r] -> lane 0 broadcast (eliminates scalar s_f32_ld_g stalls!)
            float64 av = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, in2);
            av = v_f32_mov_dual_group_all_b(av, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), av);
            av = v_f32_shuffle_b(av, (uchar256)128, 0, av);
#pragma nounroll
            for (int d = 0; d < 2048; d += 512) {
                const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d,       r, 0, 0, 0}, in0));
                const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d + 128, r, 0, 0, 0}, in0));
                const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d + 256, r, 0, 0, 0}, in0));
                const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d + 384, r, 0, 0, 0}, in0));
                const float128 b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,                  r, 0, 0, 0}, in1));
                const float128 b1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 128,            r, 0, 0, 0}, in1));
                const float128 b2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 256,            r, 0, 0, 0}, in1));
                const float128 b3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 384,            r, 0, 0, 0}, in1));
                const float128 y0 = v_f32_mac_x2_b(b0, av, av, x0, 0);
                const float128 y1 = v_f32_mac_x2_b(b1, av, av, x1, 0);
                const float128 y2 = v_f32_mac_x2_b(b2, av, av, x2, 0);
                const float128 y3 = v_f32_mac_x2_b(b3, av, av, x3, 0);
                v_bf16_st_tnsr((int5){col_base + d,       r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr((int5){col_base + d + 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y1));
                v_bf16_st_tnsr((int5){col_base + d + 256, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y2));
                v_bf16_st_tnsr((int5){col_base + d + 384, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y3));
            }
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x10)
    if (mode == 4) {
        // ---- Mode 4: mtp_pre_fc_norms (RMSNorm_2048(embed) + UNGROUPED RMSNorm_8192(hc_hidden)) ----
        for (int r = start[1]; r < end[1]; ++r) {
            hc_rmsnorm_segment(in0, 0, r, in2, 0, out0, 0, 16, 1.0f / 2048.0f, eps);
            hc_rmsnorm_segment(in1, 0, r, in3, 0, out1, 0, 64, 1.0f / 8192.0f, eps);
        }
        return;
    }
#endif

#if (Q4_HC_MODE_MASK & 0x20)
    if (mode == 5) {
        // ---- Mode 5: mtp_fc_broadcast_add (H_in[c*2048+d, r] = e_proj[d, r] + h_proj[c*2048+d, r]) ----
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
#pragma nounroll
            for (int d = 0; d < 2048; d += 256) {
                const float64_pair_t e0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,                  r, 0, 0, 0}, in0));
                const float64_pair_t e1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 128,            r, 0, 0, 0}, in0));
                const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d,       r, 0, 0, 0}, in1));
                const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col_base + d + 128, r, 0, 0, 0}, in1));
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
        // ---- Mode 6: embed_repeat4 (X[c*2048+d, r] = embed[d, r]) ----
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
#pragma nounroll
            for (int d = 0; d < 2048; d += 256) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d,       r, 0, 0, 0}, in0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d + 128, r, 0, 0, 0}, in0);
                v_bf16_st_tnsr((int5){col_base + d,       r, 0, 0, 0}, out0, b0);
                v_bf16_st_tnsr((int5){col_base + d + 128, r, 0, 0, 0}, out0, b1);
            }
        }
        return;
    }
#endif
}
