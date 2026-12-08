// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) GDN Chunkwise-64 Prefill Support Kernels (LUT-free, small_vlm = 0, 80 KiB Large-VLM).
//
// Modes (`flags & 3`):
//   - Mode 0 (gdn_prefill_l2_scale):
//       Given qkv [8192, R] BF16 (R = n_chunks * 64), g [32, R] F32, beta [32, R] F32:
//         - L2-norm q_scaled [128, 64, n_chunks, 16] BF16 (or F32 if flags & 8) (* 128^-0.5)
//         - L2-norm k_norm   [128, 64, n_chunks, 16] BF16 (or F32 if flags & 8)
//         - Chunk cumulative decay g_cum [64, n_chunks, 32] F32
//         - v_beta     [128, 64, n_chunks, 32] F32 (= v * beta)
//         - k_beta_exp [128, 64, n_chunks, 32] F32 (= k_norm[h>>1] * beta * exp(g_cum))
//       Grid: dim 1 = item in [0 .. n_chunks * 32)  (ch = item >> 5, h = item & 31, h_kv = h >> 1).
//   - Mode 1 (gdn_ordered_rows64):
//       Exact Gaudi2 TPC triangular inverse (I - A)^{-1} adapted from ordered_rows64.c (16 KiB VLM,
//       exact dual-group shuffle 128..135 / 160..167, strict lower-tri masking BEFORE exp(g_i - g_j)!):
//         A[i, j] = -beta[i] * kkt[i, j] * exp(g_cum[i] - g_cum[j])  (for i > j, else 0)
//         L_inv   = (I - A)^{-1}                                      ([64, 64, n_chunks, 32] F32)
//       Grid: dim 1 = item in [0 .. n_chunks * 32)  (ch = item >> 5, h = item & 31, h_kv = h >> 1).
//   - Mode 2 (gdn_chunk_prep_and_mask):
//       Scales q_exp   [128, 64, n_chunks, 32] F32 (or BF16 if flags & 16) = q_scaled[h>>1] * exp(g_cum),
//              k_dec   [128, 64, n_chunks, 32] F32 (or BF16 if flags & 16) = k_norm[h>>1] * exp(g_end - g_cum),
//              qk_decay [64, 64, n_chunks, 32] F32 = tril(qkt[h>>1]) * tril(exp(tril(g_i - g_j))).
//       Grid: dim 1 = item in [0 .. n_chunks * 32)  (ch = chunk_off + (item >> 5), h = item & 31).
//   - Mode 3 (gdn_chunk_combine_and_state):
//       For chunk ch = chunk_off and head h in [0 .. 32):
//         - Sub-op A (v_new):     v_new = U - WS ([128, 64, 32] F32, or BF16 if flags & 64)
//         - Sub-op B (state+out): S_next = S * exp(g_end) + K_dec_T_Vnew ([128, 128, 32] F32)
//                                 out_bf16[h*128, ch*64 + t] = Qwen4RMSNormGated(qS + qk_vnew; w_raw, sigmoid(z))
//       Sub-op selector in `(flags >> 3) & 3`: 0 = both A & B, 1 = A only (v_new), 2 = B only (state + out).
//       Grid: dim 1 = h in [0 .. 32).
//
// Tensors (14 <= 16 TPC limit, dim 0 fastest):
//   0  in0   M0: qkv [8192, R] BF16   | M1: kkt [64,64,nc,16] F32 | M2: q_scaled [128,64,nc,16] | M3: U [128,64,nc/1,32] F32
//   1  in1   M0: g [32, R] F32        | M1: g_cum [64,nc,32] F32  | M2: k_norm [128,64,nc,16]   | M3: WS [128,64,32] F32
//   2  in2   M0: beta [32, R] F32     | M1: beta [64,nc,32] or [32,R] F32 | M2: qkt [64,64,nc,16] F32 | M3: S_in [128,128,32] F32
//   3  in3   M0/1: dummy              | M2: g_cum [64,nc,32] F32  | M3: g_cum [64,nc,32] F32
//   4  in4   M3: K_dec_T_Vnew [128,128,32] F32                    | else dummy
//   5  in5   M3: qS [128,64,32] F32                               | else dummy
//   6  in6   M3: qk_vnew [128,64,32] F32                          | else dummy
//   7  in7   M3: z_in [4096, R] BF16                              | else dummy
//   8  in8   M3: norm_w [128] F32 (1-centered w_raw)              | else dummy
//   9  out0  M0: q_scaled [128,64,nc,16] | M1: L_inv [64,64,nc,32] F32 | M2: q_exp [128,64,nc,32] | M3: v_new [128,64,32]
//  10  out1  M0: k_norm [128,64,nc,16]   | M1: dummy              | M2: k_dec [128,64,nc,32]    | M3: S_out [128,128,32] F32
//  11  out2  M0: g_cum [64,nc,32] F32    | M1: dummy              | M2: qk_decay [64,64,nc,32] F32 | M3: out_bf16 [4096, R] BF16
//  12  out3  M0: v_beta [128,64,nc,32] F32                        | else dummy
//  13  out4  M0: k_beta_exp [128,64,nc,32] F32                    | else dummy
//
// Scalar SRFs (4):
//   S0 float l2_eps     (e.g. 1e-6f)
//   S1 float norm_eps   (e.g. 1e-6f)
//   S2 int   chunk_off  (Mode 2/3 starting chunk index, default 0)
//   S3 int   flags      (bits 0..1: mode [0..3];
//                        Mode 0: bit 3 = qk_is_f32;
//                        Mode 1: bit 3 = beta_is_tok_major [32, R];
//                        Mode 2: bit 3 = qk_in_is_f32, bit 4 = out_is_bf16;
//                        Mode 3: bits 3..4 = sub [0=both, 1=vnew_only, 2=state_out_only],
//                                bit 5 = reset_state, bit 6 = vnew_is_bf16, bit 7 = use_silu_gate)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GPF_MODE_MASK
#define Q4_GPF_MODE_MASK 0x0f
#endif

#if (Q4_GPF_MODE_MASK & 0x02)
// 16 KiB VLM for exact ordered_rows64 triangular inverse (small_vlm = 0!)
__local__ float64 gpf_rows[64];
#endif

#if (Q4_GPF_MODE_MASK & 0x07)
// Exact Gaudi2 dual-group replication + lane k (0..15) broadcast (128..135 for 0..7, 160..167 for 8..15).
static inline float64 gpf_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
}

#if (Q4_GPF_MODE_MASK & 0x04)
static inline float64 gpf_bcast_lane64(float64 v, int idx) {
    const float64 grp = gpf_rep_dg(v, idx >> 4);
    const uchar256 dir = (uchar256)(0x80 | (idx & 7) | ((idx & 8) << 2));
    return v_f32_shuffle_b(grp, dir, 0, grp);
}
#endif
#endif

#if (Q4_GPF_MODE_MASK & 0x03)
// 4-way interleaved broadcast of lane 0 across all 64 lanes (zero VPU RAW stalls, eliminates scalar ld_g!)
#define GPF_BCAST0_4(V0, V1, V2, V3) do {                                                            \
    (V0) = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (V0));       \
    (V1) = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (V1));       \
    (V2) = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (V2));       \
    (V3) = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (V3));       \
    (V0) = v_f32_shuffle_b((V0), (uchar256)128, 0, (V0));                                            \
    (V1) = v_f32_shuffle_b((V1), (uchar256)128, 0, (V1));                                            \
    (V2) = v_f32_shuffle_b((V2), (uchar256)128, 0, (V2));                                            \
    (V3) = v_f32_shuffle_b((V3), (uchar256)128, 0, (V3));                                            \
} while (0)
#endif

#if (Q4_GPF_MODE_MASK & 0x09)
// 4-way interleaved 64-lane horizontal FP32 sum (precomputed shuffle masks, zero VPU RAW stalls!)
#define GPF_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));              \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));              \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));              \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));              \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));              \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));              \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));              \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                 \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                 \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                 \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                 \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                    \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                    \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                    \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                    \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                    \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                    \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                    \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                    \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                    \
} while (0)

// 4-way interleaved 0-ULP FMA reciprocal square root (zero VPU RAW stalls!)
#define GPF_RSQRT4_FMA(V0, V1, V2, V3, O0, O1, O2, O3) do {                                          \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                                \
    float64 e0_ = as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1));                             \
    float64 e1_ = as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1));                             \
    float64 e2_ = as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1));                             \
    float64 e3_ = as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1));                             \
    const float64 nh0_ = -(vv0_ * 0.5f), nh1_ = -(vv1_ * 0.5f);                                      \
    const float64 nh2_ = -(vv2_ * 0.5f), nh3_ = -(vv3_ * 0.5f);                                      \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                         \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                         \
    e2_ = e2_ * v_f32_mac_b(nh2_, e2_ * e2_, (float64)1.5f);                                         \
    e3_ = e3_ * v_f32_mac_b(nh3_, e3_ * e3_, (float64)1.5f);                                         \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                         \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                         \
    e2_ = e2_ * v_f32_mac_b(nh2_, e2_ * e2_, (float64)1.5f);                                         \
    e3_ = e3_ * v_f32_mac_b(nh3_, e3_ * e3_, (float64)1.5f);                                         \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                         \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                         \
    e2_ = e2_ * v_f32_mac_b(nh2_, e2_ * e2_, (float64)1.5f);                                         \
    e3_ = e3_ * v_f32_mac_b(nh3_, e3_ * e3_, (float64)1.5f);                                         \
    const float64 sq0_ = e0_ * e0_, sq1_ = e1_ * e1_, sq2_ = e2_ * e2_, sq3_ = e3_ * e3_;            \
    const float64 se0_ = v_f32_mac_b(e0_, e0_, -sq0_), se1_ = v_f32_mac_b(e1_, e1_, -sq1_);          \
    const float64 se2_ = v_f32_mac_b(e2_, e2_, -sq2_), se3_ = v_f32_mac_b(e3_, e3_, -sq3_);          \
    float64 cr0_ = v_f32_mac_b(-vv0_, sq0_, (float64)1.0f);                                          \
    float64 cr1_ = v_f32_mac_b(-vv1_, sq1_, (float64)1.0f);                                          \
    float64 cr2_ = v_f32_mac_b(-vv2_, sq2_, (float64)1.0f);                                          \
    float64 cr3_ = v_f32_mac_b(-vv3_, sq3_, (float64)1.0f);                                          \
    cr0_ = v_f32_mac_b(-vv0_, se0_, cr0_); cr1_ = v_f32_mac_b(-vv1_, se1_, cr1_);                    \
    cr2_ = v_f32_mac_b(-vv2_, se2_, cr2_); cr3_ = v_f32_mac_b(-vv3_, se3_, cr3_);                    \
    e0_ = v_f32_mac_b(e0_ * 0.5f, cr0_, e0_); e1_ = v_f32_mac_b(e1_ * 0.5f, cr1_, e1_);              \
    e2_ = v_f32_mac_b(e2_ * 0.5f, cr2_, e2_); e3_ = v_f32_mac_b(e3_ * 0.5f, cr3_, e3_);              \
    (O0) = v_f32_sel_eq_f32_b(vv0_, as_float64((int64)0x7f800000), 0.0f, e0_);                       \
    (O1) = v_f32_sel_eq_f32_b(vv1_, as_float64((int64)0x7f800000), 0.0f, e1_);                       \
    (O2) = v_f32_sel_eq_f32_b(vv2_, as_float64((int64)0x7f800000), 0.0f, e2_);                       \
    (O3) = v_f32_sel_eq_f32_b(vv3_, as_float64((int64)0x7f800000), 0.0f, e3_);                       \
} while (0)
#endif

#if (Q4_GPF_MODE_MASK & 0x06)
// 4-way interleaved LUT-free FP32 exp(x) (exact Cody-Waite degree-6 Taylor, zero RAW NOPs!)
#define GPF_EXP4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                            \
    const float64 xc0_ = v_f32_min_b((X0), 87.33654475f);                                            \
    const float64 xc1_ = v_f32_min_b((X1), 87.33654475f);                                            \
    const float64 xc2_ = v_f32_min_b((X2), 87.33654475f);                                            \
    const float64 xc3_ = v_f32_min_b((X3), 87.33654475f);                                            \
    const float64 t0_ = v_f32_max_b(xc0_ * 1.44269504088896341f, -127.0f);                           \
    const float64 t1_ = v_f32_max_b(xc1_ * 1.44269504088896341f, -127.0f);                           \
    const float64 t2_ = v_f32_max_b(xc2_ * 1.44269504088896341f, -127.0f);                           \
    const float64 t3_ = v_f32_max_b(xc3_ * 1.44269504088896341f, -127.0f);                           \
    const float64 ti0_ = v_f32_nearbyint_b(t0_);                                                     \
    const float64 ti1_ = v_f32_nearbyint_b(t1_);                                                     \
    const float64 ti2_ = v_f32_nearbyint_b(t2_);                                                     \
    const float64 ti3_ = v_f32_nearbyint_b(t3_);                                                     \
    float64 g0_ = v_f32_mac_b(ti0_, -0.693145751953125f, xc0_);                                      \
    float64 g1_ = v_f32_mac_b(ti1_, -0.693145751953125f, xc1_);                                      \
    float64 g2_ = v_f32_mac_b(ti2_, -0.693145751953125f, xc2_);                                      \
    float64 g3_ = v_f32_mac_b(ti3_, -0.693145751953125f, xc3_);                                      \
    g0_ = v_f32_mac_b(ti0_, -1.4286068203094172e-6f, g0_);                                           \
    g1_ = v_f32_mac_b(ti1_, -1.4286068203094172e-6f, g1_);                                           \
    g2_ = v_f32_mac_b(ti2_, -1.4286068203094172e-6f, g2_);                                           \
    g3_ = v_f32_mac_b(ti3_, -1.4286068203094172e-6f, g3_);                                           \
    float64 p0_ = 1.0f / 720.0f, p1_ = 1.0f / 720.0f, p2_ = 1.0f / 720.0f, p3_ = 1.0f / 720.0f;      \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 120.0f));                                           \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 120.0f));                                           \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)(1.0f / 120.0f));                                           \
    p3_ = v_f32_mac_b(p3_, g3_, (float64)(1.0f / 120.0f));                                           \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 24.0f));                                            \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 24.0f));                                            \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)(1.0f / 24.0f));                                            \
    p3_ = v_f32_mac_b(p3_, g3_, (float64)(1.0f / 24.0f));                                            \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 6.0f));                                             \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 6.0f));                                             \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)(1.0f / 6.0f));                                             \
    p3_ = v_f32_mac_b(p3_, g3_, (float64)(1.0f / 6.0f));                                             \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)0.5f); p1_ = v_f32_mac_b(p1_, g1_, (float64)0.5f);          \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)0.5f); p3_ = v_f32_mac_b(p3_, g3_, (float64)0.5f);          \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f); p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);          \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)1.0f); p3_ = v_f32_mac_b(p3_, g3_, (float64)1.0f);          \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f); p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);          \
    p2_ = v_f32_mac_b(p2_, g2_, (float64)1.0f); p3_ = v_f32_mac_b(p3_, g3_, (float64)1.0f);          \
    const int64 e0_ = v_convert_f32_to_i32_b(ti0_, SW_RHNE) << 23;                                   \
    const int64 e1_ = v_convert_f32_to_i32_b(ti1_, SW_RHNE) << 23;                                   \
    const int64 e2_ = v_convert_f32_to_i32_b(ti2_, SW_RHNE) << 23;                                   \
    const int64 e3_ = v_convert_f32_to_i32_b(ti3_, SW_RHNE) << 23;                                   \
    (O0) = v_f32_sel_less_f32_b(t0_, -126.0f, 0.0f, as_float64(as_int64(p0_) + e0_));                \
    (O1) = v_f32_sel_less_f32_b(t1_, -126.0f, 0.0f, as_float64(as_int64(p1_) + e1_));                \
    (O2) = v_f32_sel_less_f32_b(t2_, -126.0f, 0.0f, as_float64(as_int64(p2_) + e2_));                \
    (O3) = v_f32_sel_less_f32_b(t3_, -126.0f, 0.0f, as_float64(as_int64(p3_) + e3_));                \
} while (0)
#endif

#if (Q4_GPF_MODE_MASK & 0x08)
// 4-way VPU-interleaved LUT-free sigmoid(x) = 1 / (1 + exp(-x)) tuned for BF16 output (~1.5e-4 rel err, 2-NR FMA!)
#define GPF_SIGMOID4_F32(x0, x1, x2, x3, o0, o1, o2, o3) do {                                       \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((x0), -87.0f), 87.0f);                             \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((x1), -87.0f), 87.0f);                             \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((x2), -87.0f), 87.0f);                             \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((x3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(xc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(xc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(xc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(xc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = 1.0f + p0_ * as_float64(b0_);                                               \
    const float64 d1_ = 1.0f + p1_ * as_float64(b1_);                                               \
    const float64 d2_ = 1.0f + p2_ * as_float64(b2_);                                               \
    const float64 d3_ = 1.0f + p3_ * as_float64(b3_);                                               \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                               \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                              \
    (o0) = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                             \
    (o1) = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                             \
    (o2) = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                             \
    (o3) = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                             \
} while (0)
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor in6, tensor in7, tensor in8,
          tensor out0, tensor out1, tensor out2, tensor out3, tensor out4,
          float l2_eps, float norm_eps, int chunk_off, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 3;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 i_lanes = as_int64(u_lanes);
    (void)mode; (void)l2_eps; (void)norm_eps; (void)chunk_off; (void)u_lanes; (void)i_lanes;

#if (Q4_GPF_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: gdn_prefill_l2_scale (4-token VPU-interleaved zero-NOP L2/rsqrt/BF16-pack!) ----
        const int qk_is_f32 = (flags >> 3) & 1;
        const float q_scale = 0.08838834764831845f;  // 128^-0.5
        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        for (int item = start[1]; item < end[1]; ++item) {
            const int ch = item >> 5;
            const int h = item & 31;
            const int h_kv = h >> 1;
            const int row0 = ch << 6;
            const int q_col = h_kv << 7;
            const int k_col = 2048 + q_col;
            const int v_col = 4096 + (h << 7);

            // 1. Chunk cumulative sum g_cum[0..63] via vectorized L2-cached ld_tnsr (ZERO s_f32_ld_g!) + exp(g_cum)
            float64 acc_g = 0.0f;
            float64 gc_vec = 0.0f;
#pragma nounroll
            for (int t = 0; t < 64; t += 4) {
                const float64 g0 = v_f32_ld_tnsr_b((int5){h, row0 + t + 0, 0, 0, 0}, in1);
                const float64 g1 = v_f32_ld_tnsr_b((int5){h, row0 + t + 1, 0, 0, 0}, in1);
                const float64 g2 = v_f32_ld_tnsr_b((int5){h, row0 + t + 2, 0, 0, 0}, in1);
                const float64 g3 = v_f32_ld_tnsr_b((int5){h, row0 + t + 3, 0, 0, 0}, in1);
                float64 a0 = acc_g + g0;
                float64 a1 = a0 + g1;
                float64 a2 = a1 + g2;
                float64 a3 = a2 + g3;
                acc_g = a3;
                GPF_BCAST0_4(a0, a1, a2, a3);
                gc_vec = v_f32_sel_eq_i32_b(i_lanes, t + 0, a0, gc_vec);
                gc_vec = v_f32_sel_eq_i32_b(i_lanes, t + 1, a1, gc_vec);
                gc_vec = v_f32_sel_eq_i32_b(i_lanes, t + 2, a2, gc_vec);
                gc_vec = v_f32_sel_eq_i32_b(i_lanes, t + 3, a3, gc_vec);
            }
            v_f32_st_tnsr((int5){0, ch, h, 0, 0}, out2, gc_vec);
            const float64 exp_gc = dm_exp_f32(gc_vec);

            // 2. 4-token interleaved L2-norm of K/Q, v_beta, and k_beta_exp (16 quads across 64 tokens, ZERO ld_g!)
#pragma nounroll
            for (int dg = 0; dg < 4; ++dg) {
                const float64 eg_grp = gpf_rep_dg(exp_gc, dg);
                const int t_dg = dg << 4;
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int t0 = t_dg + (q4 << 2);
                    const int r0 = row0 + t0;
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 eg0 = v_f32_shuffle_b(eg_grp, (uchar256)(d0 + 0), 0, eg_grp);
                    const float64 eg1 = v_f32_shuffle_b(eg_grp, (uchar256)(d0 + 1), 0, eg_grp);
                    const float64 eg2 = v_f32_shuffle_b(eg_grp, (uchar256)(d0 + 2), 0, eg_grp);
                    const float64 eg3 = v_f32_shuffle_b(eg_grp, (uchar256)(d0 + 3), 0, eg_grp);

                    float64 b0 = v_f32_ld_tnsr_b((int5){h, r0 + 0, 0, 0, 0}, in2);
                    float64 b1 = v_f32_ld_tnsr_b((int5){h, r0 + 1, 0, 0, 0}, in2);
                    float64 b2 = v_f32_ld_tnsr_b((int5){h, r0 + 2, 0, 0, 0}, in2);
                    float64 b3 = v_f32_ld_tnsr_b((int5){h, r0 + 3, 0, 0, 0}, in2);
                    GPF_BCAST0_4(b0, b1, b2, b3);

                    // 2a. K L2-norm (4-way interleaved ROW_SUM4 + RSQRT4_FMA) -> k_norm (even h) + k_beta_exp
                    const float128 kf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r0 + 0, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 kf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r0 + 1, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 kf2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r0 + 2, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 kf3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r0 + 3, 0, 0, 0}, in0), SW_LINEAR);
                    float64 sk0 = v_f32_mac_b(kf0.v1, kf0.v1, kf0.v2 * kf0.v2);
                    float64 sk1 = v_f32_mac_b(kf1.v1, kf1.v1, kf1.v2 * kf1.v2);
                    float64 sk2 = v_f32_mac_b(kf2.v1, kf2.v1, kf2.v2 * kf2.v2);
                    float64 sk3 = v_f32_mac_b(kf3.v1, kf3.v1, kf3.v2 * kf3.v2);
                    GPF_ROW_SUM4(sk0, sk1, sk2, sk3, m4, m2, m1);
                    float64 rk0, rk1, rk2, rk3;
                    GPF_RSQRT4_FMA(sk0 + l2_eps, sk1 + l2_eps, sk2 + l2_eps, sk3 + l2_eps, rk0, rk1, rk2, rk3);

                    const float64 kn00 = kf0.v1 * rk0, kn01 = kf0.v2 * rk0;
                    const float64 kn10 = kf1.v1 * rk1, kn11 = kf1.v2 * rk1;
                    const float64 kn20 = kf2.v1 * rk2, kn21 = kf2.v2 * rk2;
                    const float64 kn30 = kf3.v1 * rk3, kn31 = kf3.v2 * rk3;

                    const float64 ks0 = b0 * eg0, ks1 = b1 * eg1, ks2 = b2 * eg2, ks3 = b3 * eg3;
                    v_f32_st_tnsr((int5){0,  t0 + 0, ch, h, 0}, out4, kn00 * ks0);
                    v_f32_st_tnsr((int5){64, t0 + 0, ch, h, 0}, out4, kn01 * ks0);
                    v_f32_st_tnsr((int5){0,  t0 + 1, ch, h, 0}, out4, kn10 * ks1);
                    v_f32_st_tnsr((int5){64, t0 + 1, ch, h, 0}, out4, kn11 * ks1);
                    v_f32_st_tnsr((int5){0,  t0 + 2, ch, h, 0}, out4, kn20 * ks2);
                    v_f32_st_tnsr((int5){64, t0 + 2, ch, h, 0}, out4, kn21 * ks2);
                    v_f32_st_tnsr((int5){0,  t0 + 3, ch, h, 0}, out4, kn30 * ks3);
                    v_f32_st_tnsr((int5){64, t0 + 3, ch, h, 0}, out4, kn31 * ks3);

                    if ((h & 1) == 0) {
                        if (qk_is_f32) {
                            v_f32_st_tnsr((int5){0,  t0 + 0, ch, h_kv, 0}, out1, kn00);
                            v_f32_st_tnsr((int5){64, t0 + 0, ch, h_kv, 0}, out1, kn01);
                            v_f32_st_tnsr((int5){0,  t0 + 1, ch, h_kv, 0}, out1, kn10);
                            v_f32_st_tnsr((int5){64, t0 + 1, ch, h_kv, 0}, out1, kn11);
                            v_f32_st_tnsr((int5){0,  t0 + 2, ch, h_kv, 0}, out1, kn20);
                            v_f32_st_tnsr((int5){64, t0 + 2, ch, h_kv, 0}, out1, kn21);
                            v_f32_st_tnsr((int5){0,  t0 + 3, ch, h_kv, 0}, out1, kn30);
                            v_f32_st_tnsr((int5){64, t0 + 3, ch, h_kv, 0}, out1, kn31);
                        } else {
                            bfloat128 kb0, kb1, kb2, kb3;
                            DM_F32_QUAD_TO_BF16_LINEAR(kn00, kn01, kn10, kn11, kn20, kn21, kn30, kn31, kb0, kb1, kb2, kb3);
                            v_bf16_st_tnsr((int5){0, t0 + 0, ch, h_kv, 0}, out1, kb0);
                            v_bf16_st_tnsr((int5){0, t0 + 1, ch, h_kv, 0}, out1, kb1);
                            v_bf16_st_tnsr((int5){0, t0 + 2, ch, h_kv, 0}, out1, kb2);
                            v_bf16_st_tnsr((int5){0, t0 + 3, ch, h_kv, 0}, out1, kb3);
                        }
                    }

                    // 2b. V * beta (4 tokens)
                    const float128 vf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r0 + 0, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 vf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r0 + 1, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 vf2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r0 + 2, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 vf3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r0 + 3, 0, 0, 0}, in0), SW_LINEAR);
                    v_f32_st_tnsr((int5){0,  t0 + 0, ch, h, 0}, out3, vf0.v1 * b0);
                    v_f32_st_tnsr((int5){64, t0 + 0, ch, h, 0}, out3, vf0.v2 * b0);
                    v_f32_st_tnsr((int5){0,  t0 + 1, ch, h, 0}, out3, vf1.v1 * b1);
                    v_f32_st_tnsr((int5){64, t0 + 1, ch, h, 0}, out3, vf1.v2 * b1);
                    v_f32_st_tnsr((int5){0,  t0 + 2, ch, h, 0}, out3, vf2.v1 * b2);
                    v_f32_st_tnsr((int5){64, t0 + 2, ch, h, 0}, out3, vf2.v2 * b2);
                    v_f32_st_tnsr((int5){0,  t0 + 3, ch, h, 0}, out3, vf3.v1 * b3);
                    v_f32_st_tnsr((int5){64, t0 + 3, ch, h, 0}, out3, vf3.v2 * b3);

                    // 2c. Q L2-norm * 128^-0.5 (even heads only, 4-way interleaved!)
                    if ((h & 1) == 0) {
                        const float128 qf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r0 + 0, 0, 0, 0}, in0), SW_LINEAR);
                        const float128 qf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r0 + 1, 0, 0, 0}, in0), SW_LINEAR);
                        const float128 qf2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r0 + 2, 0, 0, 0}, in0), SW_LINEAR);
                        const float128 qf3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r0 + 3, 0, 0, 0}, in0), SW_LINEAR);
                        float64 sq0 = v_f32_mac_b(qf0.v1, qf0.v1, qf0.v2 * qf0.v2);
                        float64 sq1 = v_f32_mac_b(qf1.v1, qf1.v1, qf1.v2 * qf1.v2);
                        float64 sq2 = v_f32_mac_b(qf2.v1, qf2.v1, qf2.v2 * qf2.v2);
                        float64 sq3 = v_f32_mac_b(qf3.v1, qf3.v1, qf3.v2 * qf3.v2);
                        GPF_ROW_SUM4(sq0, sq1, sq2, sq3, m4, m2, m1);
                        float64 rq0, rq1, rq2, rq3;
                        GPF_RSQRT4_FMA(sq0 + l2_eps, sq1 + l2_eps, sq2 + l2_eps, sq3 + l2_eps, rq0, rq1, rq2, rq3);
                        rq0 *= q_scale; rq1 *= q_scale; rq2 *= q_scale; rq3 *= q_scale;
                        const float64 qs00 = qf0.v1 * rq0, qs01 = qf0.v2 * rq0;
                        const float64 qs10 = qf1.v1 * rq1, qs11 = qf1.v2 * rq1;
                        const float64 qs20 = qf2.v1 * rq2, qs21 = qf2.v2 * rq2;
                        const float64 qs30 = qf3.v1 * rq3, qs31 = qf3.v2 * rq3;
                        if (qk_is_f32) {
                            v_f32_st_tnsr((int5){0,  t0 + 0, ch, h_kv, 0}, out0, qs00);
                            v_f32_st_tnsr((int5){64, t0 + 0, ch, h_kv, 0}, out0, qs01);
                            v_f32_st_tnsr((int5){0,  t0 + 1, ch, h_kv, 0}, out0, qs10);
                            v_f32_st_tnsr((int5){64, t0 + 1, ch, h_kv, 0}, out0, qs11);
                            v_f32_st_tnsr((int5){0,  t0 + 2, ch, h_kv, 0}, out0, qs20);
                            v_f32_st_tnsr((int5){64, t0 + 2, ch, h_kv, 0}, out0, qs21);
                            v_f32_st_tnsr((int5){0,  t0 + 3, ch, h_kv, 0}, out0, qs30);
                            v_f32_st_tnsr((int5){64, t0 + 3, ch, h_kv, 0}, out0, qs31);
                        } else {
                            bfloat128 qb0, qb1, qb2, qb3;
                            DM_F32_QUAD_TO_BF16_LINEAR(qs00, qs01, qs10, qs11, qs20, qs21, qs30, qs31, qb0, qb1, qb2, qb3);
                            v_bf16_st_tnsr((int5){0, t0 + 0, ch, h_kv, 0}, out0, qb0);
                            v_bf16_st_tnsr((int5){0, t0 + 1, ch, h_kv, 0}, out0, qb1);
                            v_bf16_st_tnsr((int5){0, t0 + 2, ch, h_kv, 0}, out0, qb2);
                            v_bf16_st_tnsr((int5){0, t0 + 3, ch, h_kv, 0}, out0, qb3);
                        }
                    }
                }
            }
        }
        return;
    }
#endif

#if (Q4_GPF_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: gdn_ordered_rows64 (4-row interleaved exp + 4-acc zero-tail triangular inverse!) ----
        const int beta_tok_major = (flags >> 3) & 1;

        for (int item = start[1]; item < end[1]; ++item) {
            const int ch = item >> 5;
            const int h = item & 31;
            const int h_kv = h >> 1;
            const int row0 = ch << 6;

            const float64 gc_vec = v_f32_ld_tnsr_b((int5){0, ch, h, 0, 0}, in1);
            const float64 beta_chunk = beta_tok_major ? (float64)0.0f : v_f32_ld_tnsr_b((int5){0, ch, h, 0, 0}, in2);

            // Step 1: 4-row interleaved strictly lower-triangular A[row, col] = -beta[row] * kkt * exp(g_i - g_j)
            //         100% vectorized L2 loads (ZERO s_f32_ld_g!) + strict_lower mask BEFORE exp!
#pragma nounroll
            for (int dg = 0; dg < 4; ++dg) {
                const float64 gc_grp = gpf_rep_dg(gc_vec, dg);
                const float64 bt_grp = beta_tok_major ? (float64)0.0f : gpf_rep_dg(beta_chunk, dg);
                const int r_dg = dg << 4;
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int r0 = r_dg + (q4 << 2);
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                    const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                    const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                    const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);

                    float64 b0, b1, b2, b3;
                    if (beta_tok_major) {
                        b0 = v_f32_ld_tnsr_b((int5){h, row0 + r0 + 0, 0, 0, 0}, in2);
                        b1 = v_f32_ld_tnsr_b((int5){h, row0 + r0 + 1, 0, 0, 0}, in2);
                        b2 = v_f32_ld_tnsr_b((int5){h, row0 + r0 + 2, 0, 0, 0}, in2);
                        b3 = v_f32_ld_tnsr_b((int5){h, row0 + r0 + 3, 0, 0, 0}, in2);
                        GPF_BCAST0_4(b0, b1, b2, b3);
                    } else {
                        b0 = v_f32_shuffle_b(bt_grp, (uchar256)(d0 + 0), 0, bt_grp);
                        b1 = v_f32_shuffle_b(bt_grp, (uchar256)(d0 + 1), 0, bt_grp);
                        b2 = v_f32_shuffle_b(bt_grp, (uchar256)(d0 + 2), 0, bt_grp);
                        b3 = v_f32_shuffle_b(bt_grp, (uchar256)(d0 + 3), 0, bt_grp);
                    }

                    const float64 kkt0 = v_f32_ld_tnsr_b((int5){0, r0 + 0, ch, h_kv, 0}, in0);
                    const float64 kkt1 = v_f32_ld_tnsr_b((int5){0, r0 + 1, ch, h_kv, 0}, in0);
                    const float64 kkt2 = v_f32_ld_tnsr_b((int5){0, r0 + 2, ch, h_kv, 0}, in0);
                    const float64 kkt3 = v_f32_ld_tnsr_b((int5){0, r0 + 3, ch, h_kv, 0}, in0);

                    const bool64 sl0 = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 0));
                    const bool64 sl1 = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 1));
                    const bool64 sl2 = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 2));
                    const bool64 sl3 = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 3));

                    const float64 df0 = v_f32_mov_vb(gi0 - gc_vec, 0, (float64)-100.0f, sl0, 0);
                    const float64 df1 = v_f32_mov_vb(gi1 - gc_vec, 0, (float64)-100.0f, sl1, 0);
                    const float64 df2 = v_f32_mov_vb(gi2 - gc_vec, 0, (float64)-100.0f, sl2, 0);
                    const float64 df3 = v_f32_mov_vb(gi3 - gc_vec, 0, (float64)-100.0f, sl3, 0);

                    float64 ex0, ex1, ex2, ex3;
                    GPF_EXP4_F32(df0, df1, df2, df3, ex0, ex1, ex2, ex3);

                    const float64 a0 = v_f32_mov_vb((-b0) * kkt0 * ex0, 0, (float64)0.0f, sl0, 0);
                    const float64 a1 = v_f32_mov_vb((-b1) * kkt1 * ex1, 0, (float64)0.0f, sl1, 0);
                    const float64 a2 = v_f32_mov_vb((-b2) * kkt2 * ex2, 0, (float64)0.0f, sl2, 0);
                    const float64 a3 = v_f32_mov_vb((-b3) * kkt3 * ex3, 0, (float64)0.0f, sl3, 0);

                    gpf_rows[r0 + 0] = a0;
                    gpf_rows[r0 + 1] = a1;
                    gpf_rows[r0 + 2] = a2;
                    gpf_rows[r0 + 3] = a3;
                }
            }

            // Step 2: Exact ordered_rows64 triangular recurrence R = A + A * R
            //         4 independent accumulators (zero RAW NOPs!) + zero tail loop (orig[k] == 0 for k >= row!).
#pragma nounroll
            for (int row = 1; row < 64; ++row) {
                const float64 orig = gpf_rows[row];
                float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma nounroll
                for (int base = 0; base < row; base += 16) {
                    const float64 grp = gpf_rep_dg(orig, base >> 4);
                    const float64 c0  = v_f32_shuffle_b(grp, (uchar256)128, 0, grp);
                    const float64 c1  = v_f32_shuffle_b(grp, (uchar256)129, 0, grp);
                    const float64 c2  = v_f32_shuffle_b(grp, (uchar256)130, 0, grp);
                    const float64 c3  = v_f32_shuffle_b(grp, (uchar256)131, 0, grp);
                    t0 = v_f32_mac_b(gpf_rows[base +  0], c0,  t0);
                    t1 = v_f32_mac_b(gpf_rows[base +  1], c1,  t1);
                    t2 = v_f32_mac_b(gpf_rows[base +  2], c2,  t2);
                    t3 = v_f32_mac_b(gpf_rows[base +  3], c3,  t3);

                    const float64 c4  = v_f32_shuffle_b(grp, (uchar256)132, 0, grp);
                    const float64 c5  = v_f32_shuffle_b(grp, (uchar256)133, 0, grp);
                    const float64 c6  = v_f32_shuffle_b(grp, (uchar256)134, 0, grp);
                    const float64 c7  = v_f32_shuffle_b(grp, (uchar256)135, 0, grp);
                    t0 = v_f32_mac_b(gpf_rows[base +  4], c4,  t0);
                    t1 = v_f32_mac_b(gpf_rows[base +  5], c5,  t1);
                    t2 = v_f32_mac_b(gpf_rows[base +  6], c6,  t2);
                    t3 = v_f32_mac_b(gpf_rows[base +  7], c7,  t3);

                    const float64 c8  = v_f32_shuffle_b(grp, (uchar256)160, 0, grp);
                    const float64 c9  = v_f32_shuffle_b(grp, (uchar256)161, 0, grp);
                    const float64 c10 = v_f32_shuffle_b(grp, (uchar256)162, 0, grp);
                    const float64 c11 = v_f32_shuffle_b(grp, (uchar256)163, 0, grp);
                    t0 = v_f32_mac_b(gpf_rows[base +  8], c8,  t0);
                    t1 = v_f32_mac_b(gpf_rows[base +  9], c9,  t1);
                    t2 = v_f32_mac_b(gpf_rows[base + 10], c10, t2);
                    t3 = v_f32_mac_b(gpf_rows[base + 11], c11, t3);

                    const float64 c12 = v_f32_shuffle_b(grp, (uchar256)164, 0, grp);
                    const float64 c13 = v_f32_shuffle_b(grp, (uchar256)165, 0, grp);
                    const float64 c14 = v_f32_shuffle_b(grp, (uchar256)166, 0, grp);
                    const float64 c15 = v_f32_shuffle_b(grp, (uchar256)167, 0, grp);
                    t0 = v_f32_mac_b(gpf_rows[base + 12], c12, t0);
                    t1 = v_f32_mac_b(gpf_rows[base + 13], c13, t1);
                    t2 = v_f32_mac_b(gpf_rows[base + 14], c14, t2);
                    t3 = v_f32_mac_b(gpf_rows[base + 15], c15, t3);
                }
                const float64 updated = orig + ((t0 + t1) + (t2 + t3));
                const bool64 strict_lower = v_u32_cmp_less_b(u_lanes, (uint64)row);
                gpf_rows[row] = v_f32_mov_vb(updated, 0, orig, strict_lower, 0);
            }

            // Step 3: Emit L_inv = I + R (1.0f on diagonal, 0.0f on strict upper triangle)
#pragma nounroll
            for (int row = 0; row < 64; ++row) {
                const float64 out_row = v_f32_mov_vb((float64)1.0f, 0, gpf_rows[row], v_u32_cmp_eq_b(u_lanes, (uint64)row), 0);
                v_f32_st_tnsr((int5){0, row, ch, h, 0}, out0, out_row);
            }
        }
        return;
    }
#endif

#if (Q4_GPF_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: gdn_chunk_prep_and_mask (4-row interleaved exp + quad BF16 pack!) ----
        const int qk_in_f32  = (flags >> 3) & 1;
        const int out_is_bf16 = (flags >> 4) & 1;

        for (int item = start[1]; item < end[1]; ++item) {
            const int ch_rel = item >> 5;
            const int ch = chunk_off + ch_rel;
            const int h = item & 31;
            const int h_kv = h >> 1;

            const float64 gc_vec = v_f32_ld_tnsr_b((int5){0, ch, h, 0, 0}, in3);
            const float64 g_end  = gpf_bcast_lane64(gc_vec, 63);
            const float64 exp_q  = dm_exp_f32(gc_vec);
            const float64 exp_k  = dm_exp_f32(g_end - gc_vec);

#pragma nounroll
            for (int dg = 0; dg < 4; ++dg) {
                const float64 eq_grp = gpf_rep_dg(exp_q, dg);
                const float64 ek_grp = gpf_rep_dg(exp_k, dg);
                const float64 gc_grp = gpf_rep_dg(gc_vec, dg);
                const int t_dg = dg << 4;
#pragma nounroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int t0 = t_dg + (q4 << 2);
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 eq0 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 0), 0, eq_grp);
                    const float64 eq1 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 1), 0, eq_grp);
                    const float64 eq2 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 2), 0, eq_grp);
                    const float64 eq3 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 3), 0, eq_grp);

                    const float64 ek0 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 0), 0, ek_grp);
                    const float64 ek1 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 1), 0, ek_grp);
                    const float64 ek2 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 2), 0, ek_grp);
                    const float64 ek3 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 3), 0, ek_grp);

                    // 1. q_exp = q_scaled * exp(g_cum) (4 tokens)
                    float64 q00, q01, q10, q11, q20, q21, q30, q31;
                    if (qk_in_f32) {
                        q00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, ch, h_kv, 0}, in0);
                        q01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, ch, h_kv, 0}, in0);
                        q10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, ch, h_kv, 0}, in0);
                        q11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, ch, h_kv, 0}, in0);
                        q20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, ch, h_kv, 0}, in0);
                        q21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, ch, h_kv, 0}, in0);
                        q30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, ch, h_kv, 0}, in0);
                        q31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, ch, h_kv, 0}, in0);
                    } else {
                        const float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 0, ch, h_kv, 0}, in0), SW_LINEAR);
                        const float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 1, ch, h_kv, 0}, in0), SW_LINEAR);
                        const float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 2, ch, h_kv, 0}, in0), SW_LINEAR);
                        const float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 3, ch, h_kv, 0}, in0), SW_LINEAR);
                        q00 = f0.v1; q01 = f0.v2; q10 = f1.v1; q11 = f1.v2;
                        q20 = f2.v1; q21 = f2.v2; q30 = f3.v1; q31 = f3.v2;
                    }
                    q00 *= eq0; q01 *= eq0; q10 *= eq1; q11 *= eq1;
                    q20 *= eq2; q21 *= eq2; q30 *= eq3; q31 *= eq3;
                    if (out_is_bf16) {
                        bfloat128 qb0, qb1, qb2, qb3;
                        DM_F32_QUAD_TO_BF16_LINEAR(q00, q01, q10, q11, q20, q21, q30, q31, qb0, qb1, qb2, qb3);
                        v_bf16_st_tnsr((int5){0, t0 + 0, ch, h, 0}, out0, qb0);
                        v_bf16_st_tnsr((int5){0, t0 + 1, ch, h, 0}, out0, qb1);
                        v_bf16_st_tnsr((int5){0, t0 + 2, ch, h, 0}, out0, qb2);
                        v_bf16_st_tnsr((int5){0, t0 + 3, ch, h, 0}, out0, qb3);
                    } else {
                        v_f32_st_tnsr((int5){0,  t0 + 0, ch, h, 0}, out0, q00);
                        v_f32_st_tnsr((int5){64, t0 + 0, ch, h, 0}, out0, q01);
                        v_f32_st_tnsr((int5){0,  t0 + 1, ch, h, 0}, out0, q10);
                        v_f32_st_tnsr((int5){64, t0 + 1, ch, h, 0}, out0, q11);
                        v_f32_st_tnsr((int5){0,  t0 + 2, ch, h, 0}, out0, q20);
                        v_f32_st_tnsr((int5){64, t0 + 2, ch, h, 0}, out0, q21);
                        v_f32_st_tnsr((int5){0,  t0 + 3, ch, h, 0}, out0, q30);
                        v_f32_st_tnsr((int5){64, t0 + 3, ch, h, 0}, out0, q31);
                    }

                    // 2. k_dec = k_norm * exp(g_end - g_cum) (4 tokens)
                    float64 k00, k01, k10, k11, k20, k21, k30, k31;
                    if (qk_in_f32) {
                        k00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, ch, h_kv, 0}, in1);
                        k01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, ch, h_kv, 0}, in1);
                        k10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, ch, h_kv, 0}, in1);
                        k11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, ch, h_kv, 0}, in1);
                        k20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, ch, h_kv, 0}, in1);
                        k21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, ch, h_kv, 0}, in1);
                        k30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, ch, h_kv, 0}, in1);
                        k31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, ch, h_kv, 0}, in1);
                    } else {
                        const float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 0, ch, h_kv, 0}, in1), SW_LINEAR);
                        const float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 1, ch, h_kv, 0}, in1), SW_LINEAR);
                        const float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 2, ch, h_kv, 0}, in1), SW_LINEAR);
                        const float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 3, ch, h_kv, 0}, in1), SW_LINEAR);
                        k00 = f0.v1; k01 = f0.v2; k10 = f1.v1; k11 = f1.v2;
                        k20 = f2.v1; k21 = f2.v2; k30 = f3.v1; k31 = f3.v2;
                    }
                    k00 *= ek0; k01 *= ek0; k10 *= ek1; k11 *= ek1;
                    k20 *= ek2; k21 *= ek2; k30 *= ek3; k31 *= ek3;
                    if (out_is_bf16) {
                        bfloat128 kb0, kb1, kb2, kb3;
                        DM_F32_QUAD_TO_BF16_LINEAR(k00, k01, k10, k11, k20, k21, k30, k31, kb0, kb1, kb2, kb3);
                        v_bf16_st_tnsr((int5){0, t0 + 0, ch, h, 0}, out1, kb0);
                        v_bf16_st_tnsr((int5){0, t0 + 1, ch, h, 0}, out1, kb1);
                        v_bf16_st_tnsr((int5){0, t0 + 2, ch, h, 0}, out1, kb2);
                        v_bf16_st_tnsr((int5){0, t0 + 3, ch, h, 0}, out1, kb3);
                    } else {
                        v_f32_st_tnsr((int5){0,  t0 + 0, ch, h, 0}, out1, k00);
                        v_f32_st_tnsr((int5){64, t0 + 0, ch, h, 0}, out1, k01);
                        v_f32_st_tnsr((int5){0,  t0 + 1, ch, h, 0}, out1, k10);
                        v_f32_st_tnsr((int5){64, t0 + 1, ch, h, 0}, out1, k11);
                        v_f32_st_tnsr((int5){0,  t0 + 2, ch, h, 0}, out1, k20);
                        v_f32_st_tnsr((int5){64, t0 + 2, ch, h, 0}, out1, k21);
                        v_f32_st_tnsr((int5){0,  t0 + 3, ch, h, 0}, out1, k30);
                        v_f32_st_tnsr((int5){64, t0 + 3, ch, h, 0}, out1, k31);
                    }

                    // 3. Causal masked qk_decay[t, j] (4-row interleaved GPF_EXP4_F32!)
                    const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                    const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                    const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                    const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                    const bool64 le0 = v_u32_cmp_leq_b(u_lanes, (uint64)(t0 + 0));
                    const bool64 le1 = v_u32_cmp_leq_b(u_lanes, (uint64)(t0 + 1));
                    const bool64 le2 = v_u32_cmp_leq_b(u_lanes, (uint64)(t0 + 2));
                    const bool64 le3 = v_u32_cmp_leq_b(u_lanes, (uint64)(t0 + 3));
                    const float64 df0 = v_f32_mov_vb(gi0 - gc_vec, 0, (float64)-100.0f, le0, 0);
                    const float64 df1 = v_f32_mov_vb(gi1 - gc_vec, 0, (float64)-100.0f, le1, 0);
                    const float64 df2 = v_f32_mov_vb(gi2 - gc_vec, 0, (float64)-100.0f, le2, 0);
                    const float64 df3 = v_f32_mov_vb(gi3 - gc_vec, 0, (float64)-100.0f, le3, 0);
                    float64 ex0, ex1, ex2, ex3;
                    GPF_EXP4_F32(df0, df1, df2, df3, ex0, ex1, ex2, ex3);
                    const float64 qkt0 = v_f32_ld_tnsr_b((int5){0, t0 + 0, ch, h_kv, 0}, in2);
                    const float64 qkt1 = v_f32_ld_tnsr_b((int5){0, t0 + 1, ch, h_kv, 0}, in2);
                    const float64 qkt2 = v_f32_ld_tnsr_b((int5){0, t0 + 2, ch, h_kv, 0}, in2);
                    const float64 qkt3 = v_f32_ld_tnsr_b((int5){0, t0 + 3, ch, h_kv, 0}, in2);
                    v_f32_st_tnsr((int5){0, t0 + 0, ch, h, 0}, out2, v_f32_mov_vb(qkt0 * ex0, 0, (float64)0.0f, le0, 0));
                    v_f32_st_tnsr((int5){0, t0 + 1, ch, h, 0}, out2, v_f32_mov_vb(qkt1 * ex1, 0, (float64)0.0f, le1, 0));
                    v_f32_st_tnsr((int5){0, t0 + 2, ch, h, 0}, out2, v_f32_mov_vb(qkt2 * ex2, 0, (float64)0.0f, le2, 0));
                    v_f32_st_tnsr((int5){0, t0 + 3, ch, h, 0}, out2, v_f32_mov_vb(qkt3 * ex3, 0, (float64)0.0f, le3, 0));
                }
            }
        }
        return;
    }
#endif

#if (Q4_GPF_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: gdn_chunk_combine_and_state (4-token interleaved zero-NOP combine + 2x state update + zero ld_g!) ----
        const int sub = (flags >> 3) & 3;
        const int do_vnew      = (sub != 2);
        const int do_state_out = (sub != 1);
        const int reset_state  = (flags >> 5) & 1;
        const int vnew_bf16    = (flags >> 6) & 1;
        const int use_silu     = (flags >> 7) & 1;
        const int ch = chunk_off;
        const int row0 = ch << 6;
        const float inv_128 = 1.0f / 128.0f;

        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const float64 nw_lo = do_state_out ? v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in8) : (float64)0.0f;
        const float64 nw_hi = do_state_out ? v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in8) : (float64)0.0f;
        const int u_is_4d = (get_dim_size(in0, 3) > 1);

        for (int h = start[1]; h < end[1]; ++h) {
            if (do_vnew) {
                if (!vnew_bf16) {
                    if (u_is_4d) {
#pragma nounroll
                        for (int t = 0; t < 64; t += 4) {
                            const float64 v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1);
                            const float64 v01 = v_f32_ld_tnsr_b((int5){64, t + 0, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                            const float64 v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1);
                            const float64 v11 = v_f32_ld_tnsr_b((int5){64, t + 1, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                            const float64 v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1);
                            const float64 v21 = v_f32_ld_tnsr_b((int5){64, t + 2, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                            const float64 v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1);
                            const float64 v31 = v_f32_ld_tnsr_b((int5){64, t + 3, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                            v_f32_st_tnsr((int5){0,  t + 0, h, 0, 0}, out0, v00);
                            v_f32_st_tnsr((int5){64, t + 0, h, 0, 0}, out0, v01);
                            v_f32_st_tnsr((int5){0,  t + 1, h, 0, 0}, out0, v10);
                            v_f32_st_tnsr((int5){64, t + 1, h, 0, 0}, out0, v11);
                            v_f32_st_tnsr((int5){0,  t + 2, h, 0, 0}, out0, v20);
                            v_f32_st_tnsr((int5){64, t + 2, h, 0, 0}, out0, v21);
                            v_f32_st_tnsr((int5){0,  t + 3, h, 0, 0}, out0, v30);
                            v_f32_st_tnsr((int5){64, t + 3, h, 0, 0}, out0, v31);
                        }
                    } else {
#pragma nounroll
                        for (int t = 0; t < 64; t += 4) {
                            const float64 v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1);
                            const float64 v01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                            const float64 v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1);
                            const float64 v11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                            const float64 v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1);
                            const float64 v21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                            const float64 v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1);
                            const float64 v31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                            v_f32_st_tnsr((int5){0,  t + 0, h, 0, 0}, out0, v00);
                            v_f32_st_tnsr((int5){64, t + 0, h, 0, 0}, out0, v01);
                            v_f32_st_tnsr((int5){0,  t + 1, h, 0, 0}, out0, v10);
                            v_f32_st_tnsr((int5){64, t + 1, h, 0, 0}, out0, v11);
                            v_f32_st_tnsr((int5){0,  t + 2, h, 0, 0}, out0, v20);
                            v_f32_st_tnsr((int5){64, t + 2, h, 0, 0}, out0, v21);
                            v_f32_st_tnsr((int5){0,  t + 3, h, 0, 0}, out0, v30);
                            v_f32_st_tnsr((int5){64, t + 3, h, 0, 0}, out0, v31);
                        }
                    }
                } else {
#pragma nounroll
                    for (int t = 0; t < 64; t += 4) {
                        float64 v00, v01, v10, v11, v20, v21, v30, v31;
                        if (u_is_4d) {
                            v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1);
                            v01 = v_f32_ld_tnsr_b((int5){64, t + 0, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                            v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1);
                            v11 = v_f32_ld_tnsr_b((int5){64, t + 1, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                            v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1);
                            v21 = v_f32_ld_tnsr_b((int5){64, t + 2, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                            v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1);
                            v31 = v_f32_ld_tnsr_b((int5){64, t + 3, ch, h, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                        } else {
                            v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1);
                            v01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                            v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1);
                            v11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                            v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1);
                            v21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                            v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1);
                            v31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                        }
                        bfloat128 b0, b1, b2, b3;
                        DM_F32_QUAD_TO_BF16_LINEAR(v00, v01, v10, v11, v20, v21, v30, v31, b0, b1, b2, b3);
                        v_bf16_st_tnsr((int5){0, t + 0, h, 0, 0}, out0, b0);
                        v_bf16_st_tnsr((int5){0, t + 1, h, 0, 0}, out0, b1);
                        v_bf16_st_tnsr((int5){0, t + 2, h, 0, 0}, out0, b2);
                        v_bf16_st_tnsr((int5){0, t + 3, h, 0, 0}, out0, b3);
                    }
                }
            }

            if (do_state_out) {
                // 1. State update: S_next = S * exp(g_end) + K_dec_T_Vnew (2x unrolled, ZERO s_f32_ld_g!)
                float64 ge = v_f32_ld_tnsr_b((int5){63, ch, h, 0, 0}, in3);
                ge = v_f32_mov_dual_group_all_b(ge, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ge);
                ge = v_f32_shuffle_b(ge, (uchar256)128, 0, ge);
                const float64 decay_end = dm_exp_f32(ge);
                if (reset_state) {
#pragma nounroll
                    for (int k = 0; k < 128; k += 2) {
                        const float64 kv0 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in4);
                        const float64 kv1 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in4);
                        const float64 kv2 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in4);
                        const float64 kv3 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in4);
                        v_f32_st_tnsr((int5){0,  k + 0, h, 0, 0}, out1, kv0);
                        v_f32_st_tnsr((int5){64, k + 0, h, 0, 0}, out1, kv1);
                        v_f32_st_tnsr((int5){0,  k + 1, h, 0, 0}, out1, kv2);
                        v_f32_st_tnsr((int5){64, k + 1, h, 0, 0}, out1, kv3);
                    }
                } else {
#pragma nounroll
                    for (int k = 0; k < 128; k += 2) {
                        const float64 kv0 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in4);
                        const float64 kv1 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in4);
                        const float64 kv2 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in4);
                        const float64 kv3 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in4);
                        const float64 si0 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in2);
                        const float64 si1 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in2);
                        const float64 si2 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in2);
                        const float64 si3 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in2);
                        v_f32_st_tnsr((int5){0,  k + 0, h, 0, 0}, out1, v_f32_mac_b(si0, decay_end, kv0));
                        v_f32_st_tnsr((int5){64, k + 0, h, 0, 0}, out1, v_f32_mac_b(si1, decay_end, kv1));
                        v_f32_st_tnsr((int5){0,  k + 1, h, 0, 0}, out1, v_f32_mac_b(si2, decay_end, kv2));
                        v_f32_st_tnsr((int5){64, k + 1, h, 0, 0}, out1, v_f32_mac_b(si3, decay_end, kv3));
                    }
                }

                // 2. Output combine + Qwen4RMSNormGated(sigmoid) -> out_bf16 [4096, R]
                //    4-token ROW_SUM4 + RSQRT4, then 2x (load z pair -> SIGMOID4 -> pack -> store) -> ZERO VLM spills!
                const int z_col = h << 7;
#pragma nounroll
                for (int t = 0; t < 64; t += 4) {
                    const int r0 = row0 + t;
                    float64 o00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in6);
                    float64 o01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in6);
                    float64 o10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in6);
                    float64 o11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in6);
                    float64 o20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in6);
                    float64 o21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in6);
                    float64 o30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in6);
                    float64 o31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in5) + v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in6);

                    float64 sq0 = v_f32_mac_b(o00, o00, o01 * o01);
                    float64 sq1 = v_f32_mac_b(o10, o10, o11 * o11);
                    float64 sq2 = v_f32_mac_b(o20, o20, o21 * o21);
                    float64 sq3 = v_f32_mac_b(o30, o30, o31 * o31);
                    GPF_ROW_SUM4(sq0, sq1, sq2, sq3, m4, m2, m1);
                    float64 rr0, rr1, rr2, rr3;
                    GPF_RSQRT4_FMA(sq0 * inv_128 + norm_eps, sq1 * inv_128 + norm_eps,
                                   sq2 * inv_128 + norm_eps, sq3 * inv_128 + norm_eps,
                                   rr0, rr1, rr2, rr3);

                    o00 = (o00 * rr0) * nw_lo; o01 = (o01 * rr0) * nw_hi;
                    o10 = (o10 * rr1) * nw_lo; o11 = (o11 * rr1) * nw_hi;
                    o20 = (o20 * rr2) * nw_lo; o21 = (o21 * rr2) * nw_hi;
                    o30 = (o30 * rr3) * nw_lo; o31 = (o31 * rr3) * nw_hi;

                    // Pair 0 (tokens t+0, t+1): load z -> SIGMOID4 -> gate -> pack -> store (frees o0,o1 immediately!)
                    {
                        const float128 zf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 0, 0, 0, 0}, in7), SW_LINEAR);
                        const float128 zf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 1, 0, 0, 0}, in7), SW_LINEAR);
                        float64 g00, g01, g10, g11;
                        GPF_SIGMOID4_F32(zf0.v1, zf0.v2, zf1.v1, zf1.v2, g00, g01, g10, g11);
                        if (use_silu) { g00 *= zf0.v1; g01 *= zf0.v2; g10 *= zf1.v1; g11 *= zf1.v2; }
                        o00 *= g00; o01 *= g01; o10 *= g10; o11 *= g11;
                        v_bf16_st_tnsr((int5){z_col, r0 + 0, 0, 0, 0}, out2, dm_f32_pair_to_bf16_linear(o00, o01));
                        v_bf16_st_tnsr((int5){z_col, r0 + 1, 0, 0, 0}, out2, dm_f32_pair_to_bf16_linear(o10, o11));
                    }
                    // Pair 1 (tokens t+2, t+3)
                    {
                        const float128 zf2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 2, 0, 0, 0}, in7), SW_LINEAR);
                        const float128 zf3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 3, 0, 0, 0}, in7), SW_LINEAR);
                        float64 g20, g21, g30, g31;
                        GPF_SIGMOID4_F32(zf2.v1, zf2.v2, zf3.v1, zf3.v2, g20, g21, g30, g31);
                        if (use_silu) { g20 *= zf2.v1; g21 *= zf2.v2; g30 *= zf3.v1; g31 *= zf3.v2; }
                        o20 *= g20; o21 *= g21; o30 *= g30; o31 *= g31;
                        v_bf16_st_tnsr((int5){z_col, r0 + 2, 0, 0, 0}, out2, dm_f32_pair_to_bf16_linear(o20, o21));
                        v_bf16_st_tnsr((int5){z_col, r0 + 3, 0, 0, 0}, out2, dm_f32_pair_to_bf16_linear(o30, o31));
                    }
                }
            }
        }
        return;
    }
#endif
}
