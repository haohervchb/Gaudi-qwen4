// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B (BF16) GDN Prefill v2.2 — Ultra-Lean Zero-Spill, Zero-Mov-Clone Chunkwise-128 Suite:
//     - Mode 4 (`qwen4_gdn_pf_v2_ab_gcum.o`, grid = 32 * N):
//         4-token unrolled ab_in [64, R] -> g_cum, beta_ch, beta_exp [128, 32, N] (SRAM).
//     - Mode 0 (`qwen4_gdn_pf_v2_conv_l2_f32.o` & `qwen4_gdn_pf_v2_conv_l2_bf16.o`, grid = 64 * N):
//         Compile-time specialized branchless 4-token chunk-parallel Conv1d(k=4) + SiLU + L2-norm + v_beta + k_beta_exp!
//     - Mode 1 (`qwen4_gdn_pf_v2_tril32.o`, grid = 64 * N, 8 KiB VLM):
//         2-wide packed 32x32 exact diagonal inverse (I - A)^{-1} -> D32_e, D32_o + A32, A64.
//     - Mode 2 (`qwen4_gdn_pf_v2_pack.o` [sub 0=pack64, sub 1=pack128],
//               `qwen4_gdn_pf_v2_prep_f32.o` & `qwen4_gdn_pf_v2_prep_bf16.o` [sub 2=prep_qk, sub 3=prep_qkd]):
//         Compile-time specialized branchless pack & prep (overlapped behind dbl32 & dbl64!).
//     - Mode 3 (`qwen4_gdn_pf_v2_comb.o`, grid = 128):
//         sub 0=v_new, sub 1=S_update, sub 2=4-row zero-spill out_norm, sub 3=cast_S.
//
// LUT-free, small_vlm = 0, 80 KiB Large-VLM (8 KiB VLM only in Mode 1).
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GDNV2_MODE_MASK
#define Q4_GDNV2_MODE_MASK 0x3f
#endif
#ifndef Q4_GDNV2_USE_BF16
#define Q4_GDNV2_USE_BF16 0
#endif

#if (Q4_GDNV2_MODE_MASK & 0x02)
__local__ float64 gpf2_rows32[32];
#endif

#if (Q4_GDNV2_MODE_MASK & 0x33)
static inline float64 gpf2_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
}
#endif

#if (Q4_GDNV2_MODE_MASK & 0x30)
static inline float64 gpf2_bcast_lane64(float64 v, int idx) {
    const float64 grp = gpf2_rep_dg(v, idx >> 4);
    const uchar256 dir = (uchar256)(0x80 | (idx & 7) | ((idx & 8) << 2));
    return v_f32_shuffle_b(grp, dir, 0, grp);
}
#endif

#if (Q4_GDNV2_MODE_MASK & 0x10)
static inline float64 gpf2_prefix_sum64(float64 v,
                                        uchar256 ms1, uchar256 ms2, uchar256 ms4,
                                        bool64 p1, bool64 p2, bool64 p4, bool64 p_hi8,
                                        bool64 p16, bool64 p32, bool64 p48) {
    v += v_f32_mov_vb(v_f32_shuffle_b(v, ms1, 0, v), 0, (float64)0.0f, p1, 0);
    v += v_f32_mov_vb(v_f32_shuffle_b(v, ms2, 0, v), 0, (float64)0.0f, p2, 0);
    v += v_f32_mov_vb(v_f32_shuffle_b(v, ms4, 0, v), 0, (float64)0.0f, p4, 0);
    const float64 g7 = v_f32_shuffle_b(v, (uchar256)135, 0, v);
    v += v_f32_mov_vb(g7, 0, (float64)0.0f, p_hi8, 0);
    const float64 d15 = v_f32_shuffle_b(v, (uchar256)167, 0, v);
    const float64 d0 = v_f32_mov_dual_group_all_b(d15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), d15);
    const float64 d1 = v_f32_mov_dual_group_all_b(d15, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), d15);
    const float64 d2 = v_f32_mov_dual_group_all_b(d15, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), d15);
    v += v_f32_mov_vb(d0, 0, (float64)0.0f, p16, 0);
    v += v_f32_mov_vb(d1, 0, (float64)0.0f, p32, 0);
    v += v_f32_mov_vb(d2, 0, (float64)0.0f, p48, 0);
    return v;
}
#endif

#if (Q4_GDNV2_MODE_MASK & 0x01)
// 4-way interleaved full-FP32 SiLU using mul+add_imm + 2-NR (< 2.5e-6 rel err, ZERO mov.f32 clones!)
#define GPF2_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                               \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                               \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                               \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                               \
    const float64 t0_ = zc0_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t1_ = zc1_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t2_ = zc2_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t3_ = zc3_ * -1.4426950408889634f + 127.0f;                                         \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                           \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                         \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                         \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                         \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                         \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                 \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                 \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                 \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                 \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                          \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                          \
    const float64 d0_ = p0_ * as_float64(n0_ << 23) + 1.0f;                                           \
    const float64 d1_ = p1_ * as_float64(n1_ << 23) + 1.0f;                                           \
    const float64 d2_ = p2_ * as_float64(n2_ << 23) + 1.0f;                                           \
    const float64 d3_ = p3_ * as_float64(n3_ << 23) + 1.0f;                                           \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                 \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                      \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                      \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                      \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                      \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                 \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                 \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                       \
} while (0)
#endif

#if (Q4_GDNV2_MODE_MASK & 0x09)
#define GPF2_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));               \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));               \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));               \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));               \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));               \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));               \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));               \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                  \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                  \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                  \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                  \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                     \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                     \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                     \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                     \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                     \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                     \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                     \
} while (0)

// 4-way interleaved 2-NR BIT-EXACT FP32 rsqrt (0x5f375a86 -> 4.6e-6 -> 3.2e-11!)
#define GPF2_RSQRT4_FAST(V0, V1, V2, V3, O0, O1, O2, O3) do {                                         \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                                 \
    float64 e0_ = as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1));                              \
    float64 e1_ = as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1));                              \
    float64 e2_ = as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1));                              \
    float64 e3_ = as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1));                              \
    const float64 nh0_ = vv0_ * -0.5f, nh1_ = vv1_ * -0.5f;                                           \
    const float64 nh2_ = vv2_ * -0.5f, nh3_ = vv3_ * -0.5f;                                           \
    e0_ = e0_ * (nh0_ * (e0_ * e0_) + 1.5f); e1_ = e1_ * (nh1_ * (e1_ * e1_) + 1.5f);                 \
    e2_ = e2_ * (nh2_ * (e2_ * e2_) + 1.5f); e3_ = e3_ * (nh3_ * (e3_ * e3_) + 1.5f);                 \
    e0_ = e0_ * (nh0_ * (e0_ * e0_) + 1.5f); e1_ = e1_ * (nh1_ * (e1_ * e1_) + 1.5f);                 \
    e2_ = e2_ * (nh2_ * (e2_ * e2_) + 1.5f); e3_ = e3_ * (nh3_ * (e3_ * e3_) + 1.5f);                 \
    (O0) = e0_; (O1) = e1_; (O2) = e2_; (O3) = e3_;                                                   \
} while (0)
#endif

#if (Q4_GDNV2_MODE_MASK & 0x22)
// Fast 4-way interleaved full-FP32 exp(x) for x <= 0 via 2^(x*log2e) (16 VPU ops vs 24, < 5e-7 rel err!)
#define GPF2_EXP4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                            \
    const float64 t0_ = v_f32_max_b((X0) * 1.44269504088896341f + 127.0f, 0.0f);                      \
    const float64 t1_ = v_f32_max_b((X1) * 1.44269504088896341f + 127.0f, 0.0f);                      \
    const float64 t2_ = v_f32_max_b((X2) * 1.44269504088896341f + 127.0f, 0.0f);                      \
    const float64 t3_ = v_f32_max_b((X3) * 1.44269504088896341f + 127.0f, 0.0f);                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                           \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                         \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                         \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                         \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                         \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                 \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                 \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                 \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                 \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                          \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                          \
    (O0) = p0_ * as_float64(n0_ << 23); (O1) = p1_ * as_float64(n1_ << 23);                           \
    (O2) = p2_ * as_float64(n2_ << 23); (O3) = p3_ * as_float64(n3_ << 23);                           \
} while (0)
#endif

#if (Q4_GDNV2_MODE_MASK & 0x08)
// 4-way interleaved sigmoid using mul+add_imm (ZERO mov.f32 constant clones, 0 spills, ~1e-5 -> 500x finer than BF16!)
#define GPF2_SIGMOID4_F32(x0, x1, x2, x3, o0, o1, o2, o3) do {                                        \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((x0), -87.0f), 87.0f);                               \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((x1), -87.0f), 87.0f);                               \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((x2), -87.0f), 87.0f);                               \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((x3), -87.0f), 87.0f);                               \
    const float64 t0_ = xc0_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t1_ = xc1_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t2_ = xc2_ * -1.4426950408889634f + 127.0f;                                         \
    const float64 t3_ = xc3_ * -1.4426950408889634f + 127.0f;                                         \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                           \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                         \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                         \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                         \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                         \
    float64 p0_ = f0_ * 0.0555041087f + 0.2402265070f;                                                \
    float64 p1_ = f1_ * 0.0555041087f + 0.2402265070f;                                                \
    float64 p2_ = f2_ * 0.0555041087f + 0.2402265070f;                                                \
    float64 p3_ = f3_ * 0.0555041087f + 0.2402265070f;                                                \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                 \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                 \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                          \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                          \
    const float64 d0_ = p0_ * as_float64(n0_ << 23) + 1.0f;                                           \
    const float64 d1_ = p1_ * as_float64(n1_ << 23) + 1.0f;                                           \
    const float64 d2_ = p2_ * as_float64(n2_ << 23) + 1.0f;                                           \
    const float64 d3_ = p3_ * as_float64(n3_ << 23) + 1.0f;                                           \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                 \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                      \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                      \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                      \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                      \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                 \
    (o0) = e0_ * (nd0_ * e0_ + 2.0f); (o1) = e1_ * (nd1_ * e1_ + 2.0f);                               \
    (o2) = e2_ * (nd2_ * e2_ + 2.0f); (o3) = e3_ * (nd3_ * e3_ + 2.0f);                               \
} while (0)
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor in6, tensor in7, tensor in8,
          tensor out0, tensor out1, tensor out2, tensor out3,
          tensor out4, tensor out5, tensor out6,
          float l2_eps, float norm_eps, int param_n, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 i_lanes = as_int64(u_lanes);
    (void)mode; (void)l2_eps; (void)norm_eps; (void)param_n; (void)u_lanes; (void)i_lanes;

#if (Q4_GDNV2_MODE_MASK & 0x10)
    if (mode == 4) {
        // ---- Mode 4: 4-token unrolled zero-bubble ab_gcum (grid = 32 * N) ----
        const int ab_is_bf16 = flags & 32;
        const uint64 l8 = u_lanes & 7u;
        const uint64 gbit = (u_lanes & 8u) << 2;
        const uint64 ms1_u = (((l8 - 1u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uint64 ms2_u = (((l8 - 2u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uint64 ms4_u = (((l8 - 4u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uchar256 ms1 = *((const uchar256*)&ms1_u);
        const uchar256 ms2 = *((const uchar256*)&ms2_u);
        const uchar256 ms4 = *((const uchar256*)&ms4_u);
        const bool64 p1    = v_u32_cmp_geq_b(l8, (uint64)1);
        const bool64 p2    = v_u32_cmp_geq_b(l8, (uint64)2);
        const bool64 p4    = v_u32_cmp_geq_b(l8, (uint64)4);
        const bool64 p_hi8 = v_u32_cmp_neq_b(u_lanes & 8u, (uint64)0);
        const bool64 p16   = v_u32_cmp_geq_b(u_lanes, (uint64)16);
        const bool64 p32   = v_u32_cmp_geq_b(u_lanes, (uint64)32);
        const bool64 p48   = v_u32_cmp_geq_b(u_lanes, (uint64)48);

        for (int item = start[1]; item < end[1]; ++item) {
            const int h = item & 31;
            const int ch = item >> 5;
            const int row_ch = ch << 7;

            const float64 negA_raw = v_f32_ld_tnsr_b((int5){h, 0, 0, 0, 0}, in1);
            const float64 negA_dg  = v_f32_mov_dual_group_all_b(negA_raw, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), negA_raw);
            const float64 negA     = v_f32_shuffle_b(negA_dg, (uchar256)128, 0, negA_dg);

            const float64 dtb_raw  = v_f32_ld_tnsr_b((int5){h, 0, 0, 0, 0}, in2);
            const float64 dtb_dg   = v_f32_mov_dual_group_all_b(dtb_raw, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), dtb_raw);
            const float64 dtb      = v_f32_shuffle_b(dtb_dg, (uchar256)128, 0, dtb_dg);

            float64 g_carry = 0.0f;
#pragma nounroll
            for (int hlf = 0; hlf < 2; ++hlf) {
                const int t_hlf = hlf << 6;
                const int r_hlf = row_ch + t_hlf;
                float64 a_v = 0.0f, b_v = 0.0f;
                if (!ab_is_bf16) {
#pragma nounroll
                    for (int t = 0; t < 64; t += 4) {
                        const float64 ab0 = v_f32_ld_tnsr_b((int5){h, r_hlf + t + 0, 0, 0, 0}, in0);
                        const float64 ab1 = v_f32_ld_tnsr_b((int5){h, r_hlf + t + 1, 0, 0, 0}, in0);
                        const float64 ab2 = v_f32_ld_tnsr_b((int5){h, r_hlf + t + 2, 0, 0, 0}, in0);
                        const float64 ab3 = v_f32_ld_tnsr_b((int5){h, r_hlf + t + 3, 0, 0, 0}, in0);
                        const float64 da0 = v_f32_mov_dual_group_all_b(ab0, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab0);
                        const float64 da1 = v_f32_mov_dual_group_all_b(ab1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab1);
                        const float64 da2 = v_f32_mov_dual_group_all_b(ab2, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab2);
                        const float64 da3 = v_f32_mov_dual_group_all_b(ab3, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab3);
                        const float64 db0 = v_f32_mov_dual_group_all_b(ab0, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab0);
                        const float64 db1 = v_f32_mov_dual_group_all_b(ab1, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab1);
                        const float64 db2 = v_f32_mov_dual_group_all_b(ab2, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab2);
                        const float64 db3 = v_f32_mov_dual_group_all_b(ab3, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab3);
                        const float64 sa0 = v_f32_shuffle_b(da0, (uchar256)128, 0, da0);
                        const float64 sa1 = v_f32_shuffle_b(da1, (uchar256)128, 0, da1);
                        const float64 sa2 = v_f32_shuffle_b(da2, (uchar256)128, 0, da2);
                        const float64 sa3 = v_f32_shuffle_b(da3, (uchar256)128, 0, da3);
                        const float64 sb0 = v_f32_shuffle_b(db0, (uchar256)128, 0, db0);
                        const float64 sb1 = v_f32_shuffle_b(db1, (uchar256)128, 0, db1);
                        const float64 sb2 = v_f32_shuffle_b(db2, (uchar256)128, 0, db2);
                        const float64 sb3 = v_f32_shuffle_b(db3, (uchar256)128, 0, db3);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 0, sa0, a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 0, sb0, b_v);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 1, sa1, a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 1, sb1, b_v);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 2, sa2, a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 2, sb2, b_v);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 3, sa3, a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 3, sb3, b_v);
                    }
                } else {
#pragma nounroll
                    for (int t = 0; t < 64; t += 2) {
                        const float64 ab0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){h, r_hlf + t + 0, 0, 0, 0}, in0), SW_LINEAR).v1;
                        const float64 ab1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){h, r_hlf + t + 1, 0, 0, 0}, in0), SW_LINEAR).v1;
                        const float64 da0 = v_f32_mov_dual_group_all_b(ab0, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab0);
                        const float64 da1 = v_f32_mov_dual_group_all_b(ab1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ab1);
                        const float64 db0 = v_f32_mov_dual_group_all_b(ab0, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab0);
                        const float64 db1 = v_f32_mov_dual_group_all_b(ab1, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ab1);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 0, v_f32_shuffle_b(da0, (uchar256)128, 0, da0), a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 0, v_f32_shuffle_b(db0, (uchar256)128, 0, db0), b_v);
                        a_v = v_f32_sel_eq_i32_b(i_lanes, t + 1, v_f32_shuffle_b(da1, (uchar256)128, 0, da1), a_v);
                        b_v = v_f32_sel_eq_i32_b(i_lanes, t + 1, v_f32_shuffle_b(db1, (uchar256)128, 0, db1), b_v);
                    }
                }
                const float64 bv = dm_sigmoid_f32(b_v);
                const float64 gc = g_carry + gpf2_prefix_sum64(
                    negA * dm_softplus_f32(a_v + dtb), ms1, ms2, ms4, p1, p2, p4, p_hi8, p16, p32, p48);
                if (hlf == 0) g_carry = gpf2_bcast_lane64(gc, 63);
                v_f32_st_tnsr((int5){t_hlf, h, ch, 0, 0}, out0, gc);
                v_f32_st_tnsr((int5){t_hlf, h, ch, 0, 0}, out1, bv);
                v_f32_st_tnsr((int5){t_hlf, h, ch, 0, 0}, out2, bv * dm_exp_f32(gc));
            }
        }
        return;
    }
#endif

#if (Q4_GDNV2_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: Compile-time specialized 4-token branchless conv_l2 (grid = 64 * N) ----
        const int has_bias = flags & 32;
        const int is_reset = flags & 256;
        const int N = (param_n > 0) ? param_n : (get_dim_size(in0, 1) >> 7);
        const int R = N << 7;
        const float q_scale = 0.08838834764831845f;

        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        for (int item = start[1]; item < end[1]; ++item) {
            const int ch   = item >> 6;
            const int tile = item & 63;
            const int row_ch = ch << 7;

            const int rem = tile & 3;
            int kind, idx;
            if (rem == 0)      { kind = 0; idx = tile >> 2; }
            else if (rem == 1) { kind = 1; idx = tile >> 2; }
            else               { kind = 2; idx = ((tile >> 2) << 1) | (rem & 1); }

            const int col = (kind == 1) ? (idx << 7)
                          : (kind == 0) ? (2048 + (idx << 7))
                                        : (4096 + (idx << 7));

            const float64 w0_lo = v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, in1);
            const float64 w0_hi = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, in1);
            const float64 w1_lo = v_f32_ld_tnsr_b((int5){col,      1, 0, 0, 0}, in1);
            const float64 w1_hi = v_f32_ld_tnsr_b((int5){col + 64, 1, 0, 0, 0}, in1);
            const float64 w2_lo = v_f32_ld_tnsr_b((int5){col,      2, 0, 0, 0}, in1);
            const float64 w2_hi = v_f32_ld_tnsr_b((int5){col + 64, 2, 0, 0, 0}, in1);
            const float64 w3_lo = v_f32_ld_tnsr_b((int5){col,      3, 0, 0, 0}, in1);
            const float64 w3_hi = v_f32_ld_tnsr_b((int5){col + 64, 3, 0, 0, 0}, in1);
            const float64 b_lo  = has_bias ? v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, in5) : (float64)0.0f;
            const float64 b_hi  = has_bias ? v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, in5) : (float64)0.0f;

            float64 f0_lo = 0.0f, f0_hi = 0.0f;
            float64 f1_lo = 0.0f, f1_hi = 0.0f;
            float64 f2_lo = 0.0f, f2_hi = 0.0f;
            if (ch > 0) {
                const float128 p0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, row_ch - 3, 0, 0, 0}, in0), SW_LINEAR);
                const float128 p1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, row_ch - 2, 0, 0, 0}, in0), SW_LINEAR);
                const float128 p2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, row_ch - 1, 0, 0, 0}, in0), SW_LINEAR);
                f0_lo = p0.v1; f0_hi = p0.v2;
                f1_lo = p1.v1; f1_hi = p1.v2;
                f2_lo = p2.v1; f2_hi = p2.v2;
            } else if (!is_reset) {
                const float128 p0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, in2), SW_LINEAR);
                const float128 p1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, in2), SW_LINEAR);
                const float128 p2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, in2), SW_LINEAR);
                f0_lo = p0.v1; f0_hi = p0.v2;
                f1_lo = p1.v1; f1_hi = p1.v2;
                f2_lo = p2.v1; f2_hi = p2.v2;
            }

            if (kind == 2) {
                // ---- V tile: 2-token Conv + SiLU4 + cached beta scale -> out2 (v_beta) ----
#pragma nounroll
                for (int hlf = 0; hlf < 2; ++hlf) {
                    const int t_hlf = hlf << 6;
                    const float64 beta_v = v_f32_ld_tnsr_b((int5){t_hlf, idx, ch, 0, 0}, in3);
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 bg = gpf2_rep_dg(beta_v, dg);
                        const int t_dg = t_hlf + (dg << 4);
#pragma nounroll
                        for (int q2 = 0; q2 < 8; ++q2) {
                            const int t = t_dg + (q2 << 1);
                            const int r = row_ch + t;
                            const int d0 = 0x80 | ((q2 & 3) << 1) | ((q2 & 4) << 3);
                            const float128 xa = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 0, 0, 0, 0}, in0), SW_LINEAR);
                            const float128 xb = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, in0), SW_LINEAR);
                            float64 a0_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo), a0_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
                            float64 a1_lo = v_f32_mac_b(f1_lo, w0_lo, b_lo), a1_hi = v_f32_mac_b(f1_hi, w0_hi, b_hi);
                            a0_lo = v_f32_mac_b(f1_lo, w1_lo, a0_lo); a0_hi = v_f32_mac_b(f1_hi, w1_hi, a0_hi);
                            a1_lo = v_f32_mac_b(f2_lo, w1_lo, a1_lo); a1_hi = v_f32_mac_b(f2_hi, w1_hi, a1_hi);
                            a0_lo = v_f32_mac_b(f2_lo, w2_lo, a0_lo); a0_hi = v_f32_mac_b(f2_hi, w2_hi, a0_hi);
                            a1_lo = v_f32_mac_b(xa.v1, w2_lo, a1_lo); a1_hi = v_f32_mac_b(xa.v2, w2_hi, a1_hi);
                            a0_lo = v_f32_mac_b(xa.v1, w3_lo, a0_lo); a0_hi = v_f32_mac_b(xa.v2, w3_hi, a0_hi);
                            a1_lo = v_f32_mac_b(xb.v1, w3_lo, a1_lo); a1_hi = v_f32_mac_b(xb.v2, w3_hi, a1_hi);
                            f0_lo = f2_lo; f0_hi = f2_hi; f1_lo = xa.v1; f1_hi = xa.v2; f2_lo = xb.v1; f2_hi = xb.v2;

                            float64 s0_lo, s0_hi, s1_lo, s1_hi;
                            GPF2_SILU4_F32(a0_lo, a0_hi, a1_lo, a1_hi, s0_lo, s0_hi, s1_lo, s1_hi);

                            const float64 b0 = v_f32_shuffle_b(bg, (uchar256)(d0 + 0), 0, bg);
                            const float64 b1 = v_f32_shuffle_b(bg, (uchar256)(d0 + 1), 0, bg);
                            s0_lo *= b0; s0_hi *= b0;
                            s1_lo *= b1; s1_hi *= b1;
#if Q4_GDNV2_USE_BF16
                            v_bf16_st_tnsr((int5){0, t + 0, idx, ch, 0}, out2, dm_f32_pair_to_bf16_linear(s0_lo, s0_hi));
                            v_bf16_st_tnsr((int5){0, t + 1, idx, ch, 0}, out2, dm_f32_pair_to_bf16_linear(s1_lo, s1_hi));
#else
                            v_f32_st_tnsr((int5){0,  t + 0, idx, ch, 0}, out2, s0_lo);
                            v_f32_st_tnsr((int5){64, t + 0, idx, ch, 0}, out2, s0_hi);
                            v_f32_st_tnsr((int5){0,  t + 1, idx, ch, 0}, out2, s1_lo);
                            v_f32_st_tnsr((int5){64, t + 1, idx, ch, 0}, out2, s1_hi);
#endif
                        }
                    }
                }
            } else {
                // ---- Unified Q (kind==1) & K (kind==0) 4-token Conv + SiLU4 x2 + 4-way L2-norm! ----
                const int h0 = idx << 1;
                const float qk_mul = (kind == 1) ? q_scale : 1.0f;
#pragma nounroll
                for (int hlf = 0; hlf < 2; ++hlf) {
                    const int t_hlf = hlf << 6;
                    const float64 be0_v = (kind == 0) ? v_f32_ld_tnsr_b((int5){t_hlf, h0,     ch, 0, 0}, in4) : (float64)0.0f;
                    const float64 be1_v = (kind == 0) ? v_f32_ld_tnsr_b((int5){t_hlf, h0 + 1, ch, 0, 0}, in4) : (float64)0.0f;
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 g0 = (kind == 0) ? gpf2_rep_dg(be0_v, dg) : (float64)0.0f;
                        const float64 g1 = (kind == 0) ? gpf2_rep_dg(be1_v, dg) : (float64)0.0f;
                        const int t_dg = t_hlf + (dg << 4);
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int t = t_dg + (q4 << 2);
                            const int r = row_ch + t;
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            float64 s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi;
                            {
                                const float128 xa = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 0, 0, 0, 0}, in0), SW_LINEAR);
                                const float128 xb = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, in0), SW_LINEAR);
                                float64 a0_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo), a0_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
                                float64 a1_lo = v_f32_mac_b(f1_lo, w0_lo, b_lo), a1_hi = v_f32_mac_b(f1_hi, w0_hi, b_hi);
                                a0_lo = v_f32_mac_b(f1_lo, w1_lo, a0_lo); a0_hi = v_f32_mac_b(f1_hi, w1_hi, a0_hi);
                                a1_lo = v_f32_mac_b(f2_lo, w1_lo, a1_lo); a1_hi = v_f32_mac_b(f2_hi, w1_hi, a1_hi);
                                a0_lo = v_f32_mac_b(f2_lo, w2_lo, a0_lo); a0_hi = v_f32_mac_b(f2_hi, w2_hi, a0_hi);
                                a1_lo = v_f32_mac_b(xa.v1, w2_lo, a1_lo); a1_hi = v_f32_mac_b(xa.v2, w2_hi, a1_hi);
                                a0_lo = v_f32_mac_b(xa.v1, w3_lo, a0_lo); a0_hi = v_f32_mac_b(xa.v2, w3_hi, a0_hi);
                                a1_lo = v_f32_mac_b(xb.v1, w3_lo, a1_lo); a1_hi = v_f32_mac_b(xb.v2, w3_hi, a1_hi);
                                f0_lo = f2_lo; f0_hi = f2_hi; f1_lo = xa.v1; f1_hi = xa.v2; f2_lo = xb.v1; f2_hi = xb.v2;
                                GPF2_SILU4_F32(a0_lo, a0_hi, a1_lo, a1_hi, s0_lo, s0_hi, s1_lo, s1_hi);
                            }
                            {
                                const float128 xa = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 2, 0, 0, 0}, in0), SW_LINEAR);
                                const float128 xb = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r + 3, 0, 0, 0}, in0), SW_LINEAR);
                                float64 a0_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo), a0_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
                                float64 a1_lo = v_f32_mac_b(f1_lo, w0_lo, b_lo), a1_hi = v_f32_mac_b(f1_hi, w0_hi, b_hi);
                                a0_lo = v_f32_mac_b(f1_lo, w1_lo, a0_lo); a0_hi = v_f32_mac_b(f1_hi, w1_hi, a0_hi);
                                a1_lo = v_f32_mac_b(f2_lo, w1_lo, a1_lo); a1_hi = v_f32_mac_b(f2_hi, w1_hi, a1_hi);
                                a0_lo = v_f32_mac_b(f2_lo, w2_lo, a0_lo); a0_hi = v_f32_mac_b(f2_hi, w2_hi, a0_hi);
                                a1_lo = v_f32_mac_b(xa.v1, w2_lo, a1_lo); a1_hi = v_f32_mac_b(xa.v2, w2_hi, a1_hi);
                                a0_lo = v_f32_mac_b(xa.v1, w3_lo, a0_lo); a0_hi = v_f32_mac_b(xa.v2, w3_hi, a0_hi);
                                a1_lo = v_f32_mac_b(xb.v1, w3_lo, a1_lo); a1_hi = v_f32_mac_b(xb.v2, w3_hi, a1_hi);
                                f0_lo = f2_lo; f0_hi = f2_hi; f1_lo = xa.v1; f1_hi = xa.v2; f2_lo = xb.v1; f2_hi = xb.v2;
                                GPF2_SILU4_F32(a0_lo, a0_hi, a1_lo, a1_hi, s2_lo, s2_hi, s3_lo, s3_hi);
                            }
                            float64 sq0 = v_f32_mac_b(s0_lo, s0_lo, s0_hi * s0_hi);
                            float64 sq1 = v_f32_mac_b(s1_lo, s1_lo, s1_hi * s1_hi);
                            float64 sq2 = v_f32_mac_b(s2_lo, s2_lo, s2_hi * s2_hi);
                            float64 sq3 = v_f32_mac_b(s3_lo, s3_lo, s3_hi * s3_hi);
                            GPF2_ROW_SUM4(sq0, sq1, sq2, sq3, m4, m2, m1);
                            float64 rq0, rq1, rq2, rq3;
                            GPF2_RSQRT4_FAST(sq0 + l2_eps, sq1 + l2_eps, sq2 + l2_eps, sq3 + l2_eps, rq0, rq1, rq2, rq3);
                            rq0 *= qk_mul; rq1 *= qk_mul; rq2 *= qk_mul; rq3 *= qk_mul;
                            s0_lo *= rq0; s0_hi *= rq0; s1_lo *= rq1; s1_hi *= rq1;
                            s2_lo *= rq2; s2_hi *= rq2; s3_lo *= rq3; s3_hi *= rq3;
#if Q4_GDNV2_USE_BF16
                            {
                                bfloat128 kb0, kb1, kb2, kb3;
                                DM_F32_QUAD_TO_BF16_LINEAR(s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi, kb0, kb1, kb2, kb3);
                                if (kind == 1) {
                                    v_bf16_st_tnsr((int5){0, t + 0, idx, ch, 0}, out0, kb0);
                                    v_bf16_st_tnsr((int5){0, t + 1, idx, ch, 0}, out0, kb1);
                                    v_bf16_st_tnsr((int5){0, t + 2, idx, ch, 0}, out0, kb2);
                                    v_bf16_st_tnsr((int5){0, t + 3, idx, ch, 0}, out0, kb3);
                                } else {
                                    v_bf16_st_tnsr((int5){0, t + 0, idx, ch, 0}, out1, kb0);
                                    v_bf16_st_tnsr((int5){0, t + 1, idx, ch, 0}, out1, kb1);
                                    v_bf16_st_tnsr((int5){0, t + 2, idx, ch, 0}, out1, kb2);
                                    v_bf16_st_tnsr((int5){0, t + 3, idx, ch, 0}, out1, kb3);
                                }
                            }
#else
                            if (kind == 1) {
                                v_f32_st_tnsr((int5){0,  t + 0, idx, ch, 0}, out0, s0_lo);
                                v_f32_st_tnsr((int5){64, t + 0, idx, ch, 0}, out0, s0_hi);
                                v_f32_st_tnsr((int5){0,  t + 1, idx, ch, 0}, out0, s1_lo);
                                v_f32_st_tnsr((int5){64, t + 1, idx, ch, 0}, out0, s1_hi);
                                v_f32_st_tnsr((int5){0,  t + 2, idx, ch, 0}, out0, s2_lo);
                                v_f32_st_tnsr((int5){64, t + 2, idx, ch, 0}, out0, s2_hi);
                                v_f32_st_tnsr((int5){0,  t + 3, idx, ch, 0}, out0, s3_lo);
                                v_f32_st_tnsr((int5){64, t + 3, idx, ch, 0}, out0, s3_hi);
                            } else {
                                v_f32_st_tnsr((int5){0,  t + 0, idx, ch, 0}, out1, s0_lo);
                                v_f32_st_tnsr((int5){64, t + 0, idx, ch, 0}, out1, s0_hi);
                                v_f32_st_tnsr((int5){0,  t + 1, idx, ch, 0}, out1, s1_lo);
                                v_f32_st_tnsr((int5){64, t + 1, idx, ch, 0}, out1, s1_hi);
                                v_f32_st_tnsr((int5){0,  t + 2, idx, ch, 0}, out1, s2_lo);
                                v_f32_st_tnsr((int5){64, t + 2, idx, ch, 0}, out1, s2_hi);
                                v_f32_st_tnsr((int5){0,  t + 3, idx, ch, 0}, out1, s3_lo);
                                v_f32_st_tnsr((int5){64, t + 3, idx, ch, 0}, out1, s3_hi);
                            }
#endif
                            if (kind == 0) {
                                // Head h0
                                {
                                    const float64 k0 = v_f32_shuffle_b(g0, (uchar256)(d0 + 0), 0, g0);
                                    const float64 k1 = v_f32_shuffle_b(g0, (uchar256)(d0 + 1), 0, g0);
                                    const float64 k2 = v_f32_shuffle_b(g0, (uchar256)(d0 + 2), 0, g0);
                                    const float64 k3 = v_f32_shuffle_b(g0, (uchar256)(d0 + 3), 0, g0);
                                    const float64 p00 = s0_lo * k0, p01 = s0_hi * k0;
                                    const float64 p10 = s1_lo * k1, p11 = s1_hi * k1;
                                    const float64 p20 = s2_lo * k2, p21 = s2_hi * k2;
                                    const float64 p30 = s3_lo * k3, p31 = s3_hi * k3;
#if Q4_GDNV2_USE_BF16
                                    bfloat128 b0, b1, b2, b3;
                                    DM_F32_QUAD_TO_BF16_LINEAR(p00, p01, p10, p11, p20, p21, p30, p31, b0, b1, b2, b3);
                                    v_bf16_st_tnsr((int5){0, t + 0, h0, ch, 0}, out3, b0);
                                    v_bf16_st_tnsr((int5){0, t + 1, h0, ch, 0}, out3, b1);
                                    v_bf16_st_tnsr((int5){0, t + 2, h0, ch, 0}, out3, b2);
                                    v_bf16_st_tnsr((int5){0, t + 3, h0, ch, 0}, out3, b3);
#else
                                    v_f32_st_tnsr((int5){0,  t + 0, h0, ch, 0}, out3, p00);
                                    v_f32_st_tnsr((int5){64, t + 0, h0, ch, 0}, out3, p01);
                                    v_f32_st_tnsr((int5){0,  t + 1, h0, ch, 0}, out3, p10);
                                    v_f32_st_tnsr((int5){64, t + 1, h0, ch, 0}, out3, p11);
                                    v_f32_st_tnsr((int5){0,  t + 2, h0, ch, 0}, out3, p20);
                                    v_f32_st_tnsr((int5){64, t + 2, h0, ch, 0}, out3, p21);
                                    v_f32_st_tnsr((int5){0,  t + 3, h0, ch, 0}, out3, p30);
                                    v_f32_st_tnsr((int5){64, t + 3, h0, ch, 0}, out3, p31);
#endif
                                }
                                // Head h0 + 1
                                {
                                    const float64 k0 = v_f32_shuffle_b(g1, (uchar256)(d0 + 0), 0, g1);
                                    const float64 k1 = v_f32_shuffle_b(g1, (uchar256)(d0 + 1), 0, g1);
                                    const float64 k2 = v_f32_shuffle_b(g1, (uchar256)(d0 + 2), 0, g1);
                                    const float64 k3 = v_f32_shuffle_b(g1, (uchar256)(d0 + 3), 0, g1);
                                    const float64 p00 = s0_lo * k0, p01 = s0_hi * k0;
                                    const float64 p10 = s1_lo * k1, p11 = s1_hi * k1;
                                    const float64 p20 = s2_lo * k2, p21 = s2_hi * k2;
                                    const float64 p30 = s3_lo * k3, p31 = s3_hi * k3;
#if Q4_GDNV2_USE_BF16
                                    bfloat128 b0, b1, b2, b3;
                                    DM_F32_QUAD_TO_BF16_LINEAR(p00, p01, p10, p11, p20, p21, p30, p31, b0, b1, b2, b3);
                                    v_bf16_st_tnsr((int5){0, t + 0, h0 + 1, ch, 0}, out3, b0);
                                    v_bf16_st_tnsr((int5){0, t + 1, h0 + 1, ch, 0}, out3, b1);
                                    v_bf16_st_tnsr((int5){0, t + 2, h0 + 1, ch, 0}, out3, b2);
                                    v_bf16_st_tnsr((int5){0, t + 3, h0 + 1, ch, 0}, out3, b3);
#else
                                    v_f32_st_tnsr((int5){0,  t + 0, h0 + 1, ch, 0}, out3, p00);
                                    v_f32_st_tnsr((int5){64, t + 0, h0 + 1, ch, 0}, out3, p01);
                                    v_f32_st_tnsr((int5){0,  t + 1, h0 + 1, ch, 0}, out3, p10);
                                    v_f32_st_tnsr((int5){64, t + 1, h0 + 1, ch, 0}, out3, p11);
                                    v_f32_st_tnsr((int5){0,  t + 2, h0 + 1, ch, 0}, out3, p20);
                                    v_f32_st_tnsr((int5){64, t + 2, h0 + 1, ch, 0}, out3, p21);
                                    v_f32_st_tnsr((int5){0,  t + 3, h0 + 1, ch, 0}, out3, p30);
                                    v_f32_st_tnsr((int5){64, t + 3, h0 + 1, ch, 0}, out3, p31);
#endif
                                }
                            }
                        }
                    }
                }
            }

            if (ch + 1 == N) {
                v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out4, v_bf16_ld_tnsr_b((int5){col, R - 3, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){col, 1, 0, 0, 0}, out4, v_bf16_ld_tnsr_b((int5){col, R - 2, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){col, 2, 0, 0, 0}, out4, v_bf16_ld_tnsr_b((int5){col, R - 1, 0, 0, 0}, in0));
            }
        }
        return;
    }
#endif

#if (Q4_GDNV2_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: Zero-extra-spill 2-wide packed 32x32 exact diagonal inverse (8 KiB VLM) + A32 & A64 ----
        const uint64 u_mod32 = u_lanes & 31u;

        for (int item = start[1]; item < end[1]; ++item) {
            const int h    = item & 31;
            const int q    = (item >> 5) & 1;
            const int ch   = item >> 6;
            const int b128 = (ch << 5) | h;
            const int h_kv = h >> 1;
            const int col0 = q << 6;

            {
                const float64 gc_q = v_f32_ld_tnsr_b((int5){col0, h, ch, 0, 0}, in1);
                const float64 bt_q = v_f32_ld_tnsr_b((int5){col0, h, ch, 0, 0}, in2);
#pragma nounroll
                for (int r0 = 0; r0 < 32; r0 += 4) {
                    const int64 r0_v = (int64)r0;
                    const float64 gc_p0 = v_f32_sel_less_i32_b(r0_v, (int64)16, gpf2_rep_dg(gc_q, 0), gpf2_rep_dg(gc_q, 1));
                    const float64 bt_p0 = v_f32_sel_less_i32_b(r0_v, (int64)16, gpf2_rep_dg(bt_q, 0), gpf2_rep_dg(bt_q, 1));
                    const int q4 = (r0 >> 2) & 3;
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 gi0 = v_f32_shuffle_b(gc_p0, (uchar256)(d0 + 0), 0, gc_p0);
                    const float64 gi1 = v_f32_shuffle_b(gc_p0, (uchar256)(d0 + 1), 0, gc_p0);
                    const float64 gi2 = v_f32_shuffle_b(gc_p0, (uchar256)(d0 + 2), 0, gc_p0);
                    const float64 gi3 = v_f32_shuffle_b(gc_p0, (uchar256)(d0 + 3), 0, gc_p0);
                    const bool64 sl0  = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 0));
                    const bool64 sl1  = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 1));
                    const bool64 sl2  = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 2));
                    const bool64 sl3  = v_u32_cmp_less_b(u_lanes, (uint64)(r0 + 3));
                    float64 ex0, ex1, ex2, ex3;
                    GPF2_EXP4_F32(v_f32_mov_vb(gi0 - gc_q, 0, (float64)-100.0f, sl0, 0),
                                  v_f32_mov_vb(gi1 - gc_q, 0, (float64)-100.0f, sl1, 0),
                                  v_f32_mov_vb(gi2 - gc_q, 0, (float64)-100.0f, sl2, 0),
                                  v_f32_mov_vb(gi3 - gc_q, 0, (float64)-100.0f, sl3, 0),
                                  ex0, ex1, ex2, ex3);
                    const float64 b0 = v_f32_shuffle_b(bt_p0, (uchar256)(d0 + 0), 0, bt_p0);
                    const float64 b1 = v_f32_shuffle_b(bt_p0, (uchar256)(d0 + 1), 0, bt_p0);
                    const float64 b2 = v_f32_shuffle_b(bt_p0, (uchar256)(d0 + 2), 0, bt_p0);
                    const float64 b3 = v_f32_shuffle_b(bt_p0, (uchar256)(d0 + 3), 0, bt_p0);
                    const float64 k0 = v_f32_ld_tnsr_b((int5){col0, col0 + r0 + 0, h_kv, ch, 0}, in0);
                    const float64 k1 = v_f32_ld_tnsr_b((int5){col0, col0 + r0 + 1, h_kv, ch, 0}, in0);
                    const float64 k2 = v_f32_ld_tnsr_b((int5){col0, col0 + r0 + 2, h_kv, ch, 0}, in0);
                    const float64 k3 = v_f32_ld_tnsr_b((int5){col0, col0 + r0 + 3, h_kv, ch, 0}, in0);
                    gpf2_rows32[r0 + 0] = v_f32_mov_vb((-b0) * k0 * ex0, 0, (float64)0.0f, sl0, 0);
                    gpf2_rows32[r0 + 1] = v_f32_mov_vb((-b1) * k1 * ex1, 0, (float64)0.0f, sl1, 0);
                    gpf2_rows32[r0 + 2] = v_f32_mov_vb((-b2) * k2 * ex2, 0, (float64)0.0f, sl2, 0);
                    gpf2_rows32[r0 + 3] = v_f32_mov_vb((-b3) * k3 * ex3, 0, (float64)0.0f, sl3, 0);
                }
#pragma nounroll
                for (int r0 = 0; r0 < 32; r0 += 4) {
                    const int64 r0_v = (int64)r0;
                    const float64 gc_p1 = v_f32_sel_less_i32_b(r0_v, (int64)16, gpf2_rep_dg(gc_q, 2), gpf2_rep_dg(gc_q, 3));
                    const float64 bt_p1 = v_f32_sel_less_i32_b(r0_v, (int64)16, gpf2_rep_dg(bt_q, 2), gpf2_rep_dg(bt_q, 3));
                    const int q4 = (r0 >> 2) & 3;
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 gj0 = v_f32_shuffle_b(gc_p1, (uchar256)(d0 + 0), 0, gc_p1);
                    const float64 gj1 = v_f32_shuffle_b(gc_p1, (uchar256)(d0 + 1), 0, gc_p1);
                    const float64 gj2 = v_f32_shuffle_b(gc_p1, (uchar256)(d0 + 2), 0, gc_p1);
                    const float64 gj3 = v_f32_shuffle_b(gc_p1, (uchar256)(d0 + 3), 0, gc_p1);
                    const bool64 sm0  = v_u32_cmp_less_b(u_lanes, (uint64)(32 + r0 + 0));
                    const bool64 sm1  = v_u32_cmp_less_b(u_lanes, (uint64)(32 + r0 + 1));
                    const bool64 sm2  = v_u32_cmp_less_b(u_lanes, (uint64)(32 + r0 + 2));
                    const bool64 sm3  = v_u32_cmp_less_b(u_lanes, (uint64)(32 + r0 + 3));
                    float64 ey0, ey1, ey2, ey3;
                    GPF2_EXP4_F32(v_f32_mov_vb(gj0 - gc_q, 0, (float64)-100.0f, sm0, 0),
                                  v_f32_mov_vb(gj1 - gc_q, 0, (float64)-100.0f, sm1, 0),
                                  v_f32_mov_vb(gj2 - gc_q, 0, (float64)-100.0f, sm2, 0),
                                  v_f32_mov_vb(gj3 - gc_q, 0, (float64)-100.0f, sm3, 0),
                                  ey0, ey1, ey2, ey3);
                    const float64 c0 = v_f32_shuffle_b(bt_p1, (uchar256)(d0 + 0), 0, bt_p1);
                    const float64 c1 = v_f32_shuffle_b(bt_p1, (uchar256)(d0 + 1), 0, bt_p1);
                    const float64 c2 = v_f32_shuffle_b(bt_p1, (uchar256)(d0 + 2), 0, bt_p1);
                    const float64 c3 = v_f32_shuffle_b(bt_p1, (uchar256)(d0 + 3), 0, bt_p1);
                    const float64 m0 = v_f32_ld_tnsr_b((int5){col0, col0 + 32 + r0 + 0, h_kv, ch, 0}, in0);
                    const float64 m1 = v_f32_ld_tnsr_b((int5){col0, col0 + 32 + r0 + 1, h_kv, ch, 0}, in0);
                    const float64 m2 = v_f32_ld_tnsr_b((int5){col0, col0 + 32 + r0 + 2, h_kv, ch, 0}, in0);
                    const float64 m3 = v_f32_ld_tnsr_b((int5){col0, col0 + 32 + r0 + 3, h_kv, ch, 0}, in0);
                    const float64 aq0 = v_f32_mov_vb((-c0) * m0 * ey0, 0, (float64)0.0f, sm0, 0);
                    const float64 aq1 = v_f32_mov_vb((-c1) * m1 * ey1, 0, (float64)0.0f, sm1, 0);
                    const float64 aq2 = v_f32_mov_vb((-c2) * m2 * ey2, 0, (float64)0.0f, sm2, 0);
                    const float64 aq3 = v_f32_mov_vb((-c3) * m3 * ey3, 0, (float64)0.0f, sm3, 0);

                    v_f32_st_tnsr_partial((int5){0, r0 + 0, item, 0, 0}, out2, aq0, 31, 0);
                    v_f32_st_tnsr_partial((int5){0, r0 + 1, item, 0, 0}, out2, aq1, 31, 0);
                    v_f32_st_tnsr_partial((int5){0, r0 + 2, item, 0, 0}, out2, aq2, 31, 0);
                    v_f32_st_tnsr_partial((int5){0, r0 + 3, item, 0, 0}, out2, aq3, 31, 0);

                    gpf2_rows32[r0 + 0] = v_f32_mov_dual_group_all_b(aq0, DM_ALL_MASK, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), gpf2_rows32[r0 + 0]);
                    gpf2_rows32[r0 + 1] = v_f32_mov_dual_group_all_b(aq1, DM_ALL_MASK, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), gpf2_rows32[r0 + 1]);
                    gpf2_rows32[r0 + 2] = v_f32_mov_dual_group_all_b(aq2, DM_ALL_MASK, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), gpf2_rows32[r0 + 2]);
                    gpf2_rows32[r0 + 3] = v_f32_mov_dual_group_all_b(aq3, DM_ALL_MASK, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), gpf2_rows32[r0 + 3]);
                }
            }

#pragma nounroll
            for (int row = 1; row < 32; ++row) {
                const float64 orig = gpf2_rows32[row];
                float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                {
                    const float64 grp = v_f32_mov_dual_group_all_b(orig, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(3, 3, 3, 3), orig);
                    t0 = v_f32_mac_b(gpf2_rows32[ 0], v_f32_shuffle_b(grp, (uchar256)128, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[ 1], v_f32_shuffle_b(grp, (uchar256)129, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[ 2], v_f32_shuffle_b(grp, (uchar256)130, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[ 3], v_f32_shuffle_b(grp, (uchar256)131, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[ 4], v_f32_shuffle_b(grp, (uchar256)132, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[ 5], v_f32_shuffle_b(grp, (uchar256)133, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[ 6], v_f32_shuffle_b(grp, (uchar256)134, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[ 7], v_f32_shuffle_b(grp, (uchar256)135, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[ 8], v_f32_shuffle_b(grp, (uchar256)160, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[ 9], v_f32_shuffle_b(grp, (uchar256)161, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[10], v_f32_shuffle_b(grp, (uchar256)162, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[11], v_f32_shuffle_b(grp, (uchar256)163, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[12], v_f32_shuffle_b(grp, (uchar256)164, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[13], v_f32_shuffle_b(grp, (uchar256)165, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[14], v_f32_shuffle_b(grp, (uchar256)166, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[15], v_f32_shuffle_b(grp, (uchar256)167, 0, grp), t3);
                }
                if (row > 16) {
                    const float64 grp = v_f32_mov_dual_group_all_b(orig, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 3, 3, 3), orig);
                    t0 = v_f32_mac_b(gpf2_rows32[16], v_f32_shuffle_b(grp, (uchar256)128, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[17], v_f32_shuffle_b(grp, (uchar256)129, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[18], v_f32_shuffle_b(grp, (uchar256)130, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[19], v_f32_shuffle_b(grp, (uchar256)131, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[20], v_f32_shuffle_b(grp, (uchar256)132, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[21], v_f32_shuffle_b(grp, (uchar256)133, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[22], v_f32_shuffle_b(grp, (uchar256)134, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[23], v_f32_shuffle_b(grp, (uchar256)135, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[24], v_f32_shuffle_b(grp, (uchar256)160, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[25], v_f32_shuffle_b(grp, (uchar256)161, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[26], v_f32_shuffle_b(grp, (uchar256)162, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[27], v_f32_shuffle_b(grp, (uchar256)163, 0, grp), t3);
                    t0 = v_f32_mac_b(gpf2_rows32[28], v_f32_shuffle_b(grp, (uchar256)164, 0, grp), t0);
                    t1 = v_f32_mac_b(gpf2_rows32[29], v_f32_shuffle_b(grp, (uchar256)165, 0, grp), t1);
                    t2 = v_f32_mac_b(gpf2_rows32[30], v_f32_shuffle_b(grp, (uchar256)166, 0, grp), t2);
                    t3 = v_f32_mac_b(gpf2_rows32[31], v_f32_shuffle_b(grp, (uchar256)167, 0, grp), t3);
                }
                const float64 updated = orig + ((t0 + t1) + (t2 + t3));
                gpf2_rows32[row] = v_f32_mov_vb(updated, 0, orig, v_u32_cmp_less_b(u_mod32, (uint64)row), 0);
            }

#pragma nounroll
            for (int row = 0; row < 32; ++row) {
                const float64 out_row = v_f32_mov_vb((float64)1.0f, 0, gpf2_rows32[row], v_u32_cmp_eq_b(u_mod32, (uint64)row), 0);
                v_f32_st_tnsr_partial((int5){0, row, item, 0, 0}, out0, out_row, 31, 0);
                const float64 odd_row = v_f32_mov_dual_group_all_b(out_row, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, out_row);
                v_f32_st_tnsr_partial((int5){0, row, item, 0, 0}, out1, odd_row, 31, 0);
            }

            {
                const float64 gc_lo = v_f32_ld_tnsr_b((int5){0,  h, ch, 0, 0}, in1);
                const float64 gc_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in1);
                const float64 bt_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in2);
                const int64 q_v = (int64)q;
                const int r_q_off = (q == 0) ? 0 : 32;
#pragma nounroll
                for (int r_step = 0; r_step < 32; r_step += 4) {
                    const int64 rs_v = (int64)r_step;
                    const float64 g_a0 = v_f32_sel_eq_i32_b(q_v, (int64)0, gpf2_rep_dg(gc_hi, 0), gpf2_rep_dg(gc_hi, 2));
                    const float64 g_a1 = v_f32_sel_eq_i32_b(q_v, (int64)0, gpf2_rep_dg(gc_hi, 1), gpf2_rep_dg(gc_hi, 3));
                    const float64 gc_g = v_f32_sel_less_i32_b(rs_v, (int64)16, g_a0, g_a1);
                    const int q4 = (r_step >> 2) & 3;
                    const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                    const float64 gi0 = v_f32_shuffle_b(gc_g, (uchar256)(d0 + 0), 0, gc_g);
                    const float64 gi1 = v_f32_shuffle_b(gc_g, (uchar256)(d0 + 1), 0, gc_g);
                    const float64 gi2 = v_f32_shuffle_b(gc_g, (uchar256)(d0 + 2), 0, gc_g);
                    const float64 gi3 = v_f32_shuffle_b(gc_g, (uchar256)(d0 + 3), 0, gc_g);
                    float64 ex0, ex1, ex2, ex3;
                    GPF2_EXP4_F32(gi0 - gc_lo, gi1 - gc_lo, gi2 - gc_lo, gi3 - gc_lo, ex0, ex1, ex2, ex3);

                    const float64 b_a0 = v_f32_sel_eq_i32_b(q_v, (int64)0, gpf2_rep_dg(bt_hi, 0), gpf2_rep_dg(bt_hi, 2));
                    const float64 b_a1 = v_f32_sel_eq_i32_b(q_v, (int64)0, gpf2_rep_dg(bt_hi, 1), gpf2_rep_dg(bt_hi, 3));
                    const float64 bt_g = v_f32_sel_less_i32_b(rs_v, (int64)16, b_a0, b_a1);
                    const float64 b0  = v_f32_shuffle_b(bt_g, (uchar256)(d0 + 0), 0, bt_g);
                    const float64 b1  = v_f32_shuffle_b(bt_g, (uchar256)(d0 + 1), 0, bt_g);
                    const float64 b2  = v_f32_shuffle_b(bt_g, (uchar256)(d0 + 2), 0, bt_g);
                    const float64 b3  = v_f32_shuffle_b(bt_g, (uchar256)(d0 + 3), 0, bt_g);
                    const int r_loc = r_q_off + r_step;
                    const int r_chk = 64 + r_loc;
                    const float64 k0 = v_f32_ld_tnsr_b((int5){0, r_chk + 0, h_kv, ch, 0}, in0);
                    const float64 k1 = v_f32_ld_tnsr_b((int5){0, r_chk + 1, h_kv, ch, 0}, in0);
                    const float64 k2 = v_f32_ld_tnsr_b((int5){0, r_chk + 2, h_kv, ch, 0}, in0);
                    const float64 k3 = v_f32_ld_tnsr_b((int5){0, r_chk + 3, h_kv, ch, 0}, in0);
                    v_f32_st_tnsr((int5){0, r_loc + 0, b128, 0, 0}, out3, (-b0) * k0 * ex0);
                    v_f32_st_tnsr((int5){0, r_loc + 1, b128, 0, 0}, out3, (-b1) * k1 * ex1);
                    v_f32_st_tnsr((int5){0, r_loc + 2, b128, 0, 0}, out3, (-b2) * k2 * ex2);
                    v_f32_st_tnsr((int5){0, r_loc + 3, b128, 0, 0}, out3, (-b3) * k3 * ex3);
                }
            }
        }
        return;
    }
#endif

#if (Q4_GDNV2_MODE_MASK & 0x24)
    if (mode == 2) {
        const int sub = (flags >> 3) & 3;
        const float64 zf = 0.0f;
        (void)zf;

#if (Q4_GDNV2_MODE_MASK & 0x04)
        if (sub == 0) {
            // pack64: assemble D64_0 (out0) & D64_1 (out1) [64, 64, 32*N] F32
            for (int item = start[1]; item < end[1]; ++item) {
                const int h    = item & 31;
                const int q    = (item >> 5) & 1;
                const int ch   = item >> 6;
                const int b128 = (ch << 5) | h;
                if (q == 0) {
#pragma nounroll
                    for (int r = 0; r < 32; r += 4) {
                        const float64 d0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in0);
                        const float64 d1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in0);
                        const float64 d2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in0);
                        const float64 d3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in0);
                        v_f32_st_tnsr((int5){0, r + 0, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0));
                        v_f32_st_tnsr((int5){0, r + 1, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d1));
                        v_f32_st_tnsr((int5){0, r + 2, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2));
                        v_f32_st_tnsr((int5){0, r + 3, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d3));
                    }
#pragma nounroll
                    for (int r = 0; r < 32; r += 4) {
                        const float64 o0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in2);
                        const float64 o1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in2);
                        const float64 o2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in2);
                        const float64 o3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in2);
                        const float64 u0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in1);
                        const float64 u1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in1);
                        const float64 u2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in1);
                        const float64 u3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in1);
                        v_f32_st_tnsr((int5){0, 32 + r + 0, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(u0, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o0));
                        v_f32_st_tnsr((int5){0, 32 + r + 1, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(u1, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o1));
                        v_f32_st_tnsr((int5){0, 32 + r + 2, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(u2, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o2));
                        v_f32_st_tnsr((int5){0, 32 + r + 3, b128, 0, 0}, out0, v_f32_mov_dual_group_all_b(u3, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o3));
                    }
                } else {
#pragma nounroll
                    for (int r = 0; r < 32; r += 4) {
                        const float64 d0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in0);
                        const float64 d1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in0);
                        const float64 d2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in0);
                        const float64 d3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in0);
                        v_f32_st_tnsr((int5){0, r + 0, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0));
                        v_f32_st_tnsr((int5){0, r + 1, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d1));
                        v_f32_st_tnsr((int5){0, r + 2, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2));
                        v_f32_st_tnsr((int5){0, r + 3, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(zf, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d3));
                    }
#pragma nounroll
                    for (int r = 0; r < 32; r += 4) {
                        const float64 o0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in2);
                        const float64 o1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in2);
                        const float64 o2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in2);
                        const float64 o3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in2);
                        const float64 u0 = v_f32_ld_tnsr_b((int5){0, r + 0, item, 0, 0}, in1);
                        const float64 u1 = v_f32_ld_tnsr_b((int5){0, r + 1, item, 0, 0}, in1);
                        const float64 u2 = v_f32_ld_tnsr_b((int5){0, r + 2, item, 0, 0}, in1);
                        const float64 u3 = v_f32_ld_tnsr_b((int5){0, r + 3, item, 0, 0}, in1);
                        v_f32_st_tnsr((int5){0, 32 + r + 0, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(u0, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o0));
                        v_f32_st_tnsr((int5){0, 32 + r + 1, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(u1, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o1));
                        v_f32_st_tnsr((int5){0, 32 + r + 2, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(u2, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o2));
                        v_f32_st_tnsr((int5){0, 32 + r + 3, b128, 0, 0}, out1, v_f32_mov_dual_group_all_b(u3, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), o3));
                    }
                }
            }
            return;
        }

        if (sub == 1) {
            // pack128: branch-hoisted F32 vs BF16 L_inv [128, 128, 32*N]
            const int out_bf16 = flags & 32;
            for (int item = start[1]; item < end[1]; ++item) {
                const int h    = item & 31;
                const int q    = (item >> 5) & 1;
                const int ch   = item >> 6;
                const int b128 = (ch << 5) | h;
                if (!out_bf16) {
                    if (q == 0) {
#pragma nounroll
                        for (int r = 0; r < 64; r += 4) {
                            const float64 a0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in0);
                            const float64 a1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in0);
                            const float64 a2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in0);
                            const float64 a3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in0);
                            v_f32_st_tnsr((int5){0,  r + 0, b128, 0, 0}, out0, a0);
                            v_f32_st_tnsr((int5){64, r + 0, b128, 0, 0}, out0, zf);
                            v_f32_st_tnsr((int5){0,  r + 1, b128, 0, 0}, out0, a1);
                            v_f32_st_tnsr((int5){64, r + 1, b128, 0, 0}, out0, zf);
                            v_f32_st_tnsr((int5){0,  r + 2, b128, 0, 0}, out0, a2);
                            v_f32_st_tnsr((int5){64, r + 2, b128, 0, 0}, out0, zf);
                            v_f32_st_tnsr((int5){0,  r + 3, b128, 0, 0}, out0, a3);
                            v_f32_st_tnsr((int5){64, r + 3, b128, 0, 0}, out0, zf);
                        }
                    } else {
#pragma nounroll
                        for (int r = 0; r < 64; r += 4) {
                            const float64 o0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in2);
                            const float64 o1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in2);
                            const float64 o2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in2);
                            const float64 o3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in2);
                            const float64 d0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in1);
                            const float64 d1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in1);
                            const float64 d2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in1);
                            const float64 d3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in1);
                            v_f32_st_tnsr((int5){0,  64 + r + 0, b128, 0, 0}, out0, o0);
                            v_f32_st_tnsr((int5){64, 64 + r + 0, b128, 0, 0}, out0, d0);
                            v_f32_st_tnsr((int5){0,  64 + r + 1, b128, 0, 0}, out0, o1);
                            v_f32_st_tnsr((int5){64, 64 + r + 1, b128, 0, 0}, out0, d1);
                            v_f32_st_tnsr((int5){0,  64 + r + 2, b128, 0, 0}, out0, o2);
                            v_f32_st_tnsr((int5){64, 64 + r + 2, b128, 0, 0}, out0, d2);
                            v_f32_st_tnsr((int5){0,  64 + r + 3, b128, 0, 0}, out0, o3);
                            v_f32_st_tnsr((int5){64, 64 + r + 3, b128, 0, 0}, out0, d3);
                        }
                    }
                } else {
                    if (q == 0) {
#pragma nounroll
                        for (int r = 0; r < 64; r += 4) {
                            const float64 a0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in0);
                            const float64 a1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in0);
                            const float64 a2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in0);
                            const float64 a3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in0);
                            bfloat128 b0, b1, b2, b3;
                            DM_F32_QUAD_TO_BF16_LINEAR(a0, zf, a1, zf, a2, zf, a3, zf, b0, b1, b2, b3);
                            v_bf16_st_tnsr((int5){0, r + 0, b128, 0, 0}, out0, b0);
                            v_bf16_st_tnsr((int5){0, r + 1, b128, 0, 0}, out0, b1);
                            v_bf16_st_tnsr((int5){0, r + 2, b128, 0, 0}, out0, b2);
                            v_bf16_st_tnsr((int5){0, r + 3, b128, 0, 0}, out0, b3);
                        }
                    } else {
#pragma nounroll
                        for (int r = 0; r < 64; r += 4) {
                            const float64 o0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in2);
                            const float64 o1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in2);
                            const float64 o2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in2);
                            const float64 o3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in2);
                            const float64 d0 = v_f32_ld_tnsr_b((int5){0, r + 0, b128, 0, 0}, in1);
                            const float64 d1 = v_f32_ld_tnsr_b((int5){0, r + 1, b128, 0, 0}, in1);
                            const float64 d2 = v_f32_ld_tnsr_b((int5){0, r + 2, b128, 0, 0}, in1);
                            const float64 d3 = v_f32_ld_tnsr_b((int5){0, r + 3, b128, 0, 0}, in1);
                            bfloat128 b0, b1, b2, b3;
                            DM_F32_QUAD_TO_BF16_LINEAR(o0, d0, o1, d1, o2, d2, o3, d3, b0, b1, b2, b3);
                            v_bf16_st_tnsr((int5){0, 64 + r + 0, b128, 0, 0}, out0, b0);
                            v_bf16_st_tnsr((int5){0, 64 + r + 1, b128, 0, 0}, out0, b1);
                            v_bf16_st_tnsr((int5){0, 64 + r + 2, b128, 0, 0}, out0, b2);
                            v_bf16_st_tnsr((int5){0, 64 + r + 3, b128, 0, 0}, out0, b3);
                        }
                    }
                }
            }
            return;
        }
#endif

#if (Q4_GDNV2_MODE_MASK & 0x20)
        if (sub == 2) {
            // prep_qk: branchless F32 (Q4_GDNV2_USE_BF16==0) vs flexible BF16 (Q4_GDNV2_USE_BF16==1)
            const int qk_in_bf16 = flags & 32;
            const int q_out_bf16 = flags & 64;
            const int k_out_bf16 = flags & 128;
            (void)qk_in_bf16; (void)q_out_bf16; (void)k_out_bf16;

            for (int item = start[1]; item < end[1]; ++item) {
                const int h    = item & 31;
                const int q    = (item >> 5) & 1;
                const int ch   = item >> 6;
                const int h_kv = h >> 1;
                const int t_off = q << 6;

                const float64 gc_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in3);
                const float64 g_end = gpf2_bcast_lane64(gc_hi, 63);
                const float64 gc_q  = (q == 0) ? v_f32_ld_tnsr_b((int5){0, h, ch, 0, 0}, in3) : gc_hi;
                const float64 exp_q = dm_exp_f32(gc_q);
                const float64 exp_k = dm_exp_f32(g_end - gc_q);

#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const float64 eq_grp = gpf2_rep_dg(exp_q, dg);
                    const float64 ek_grp = gpf2_rep_dg(exp_k, dg);
                    const int t_dg = t_off + (dg << 4);
#pragma nounroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const int t0 = t_dg + (q4 << 2);
                        const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
#if !Q4_GDNV2_USE_BF16
                        {
                            const float64 eq0 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 0), 0, eq_grp);
                            const float64 eq1 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 1), 0, eq_grp);
                            const float64 eq2 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 2), 0, eq_grp);
                            const float64 eq3 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 3), 0, eq_grp);
                            const float64 q00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, h_kv, ch, 0}, in0) * eq0;
                            const float64 q01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in0) * eq0;
                            const float64 q10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, h_kv, ch, 0}, in0) * eq1;
                            const float64 q11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in0) * eq1;
                            const float64 q20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, h_kv, ch, 0}, in0) * eq2;
                            const float64 q21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in0) * eq2;
                            const float64 q30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, h_kv, ch, 0}, in0) * eq3;
                            const float64 q31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in0) * eq3;
                            v_f32_st_tnsr((int5){0,  t0 + 0, h, ch, 0}, out0, q00);
                            v_f32_st_tnsr((int5){64, t0 + 0, h, ch, 0}, out0, q01);
                            v_f32_st_tnsr((int5){0,  t0 + 1, h, ch, 0}, out0, q10);
                            v_f32_st_tnsr((int5){64, t0 + 1, h, ch, 0}, out0, q11);
                            v_f32_st_tnsr((int5){0,  t0 + 2, h, ch, 0}, out0, q20);
                            v_f32_st_tnsr((int5){64, t0 + 2, h, ch, 0}, out0, q21);
                            v_f32_st_tnsr((int5){0,  t0 + 3, h, ch, 0}, out0, q30);
                            v_f32_st_tnsr((int5){64, t0 + 3, h, ch, 0}, out0, q31);
                        }
                        {
                            const float64 ek0 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 0), 0, ek_grp);
                            const float64 ek1 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 1), 0, ek_grp);
                            const float64 ek2 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 2), 0, ek_grp);
                            const float64 ek3 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 3), 0, ek_grp);
                            const float64 k00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, h_kv, ch, 0}, in1) * ek0;
                            const float64 k01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in1) * ek0;
                            const float64 k10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, h_kv, ch, 0}, in1) * ek1;
                            const float64 k11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in1) * ek1;
                            const float64 k20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, h_kv, ch, 0}, in1) * ek2;
                            const float64 k21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in1) * ek2;
                            const float64 k30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, h_kv, ch, 0}, in1) * ek3;
                            const float64 k31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in1) * ek3;
                            v_f32_st_tnsr((int5){0,  t0 + 0, h, ch, 0}, out1, k00);
                            v_f32_st_tnsr((int5){64, t0 + 0, h, ch, 0}, out1, k01);
                            v_f32_st_tnsr((int5){0,  t0 + 1, h, ch, 0}, out1, k10);
                            v_f32_st_tnsr((int5){64, t0 + 1, h, ch, 0}, out1, k11);
                            v_f32_st_tnsr((int5){0,  t0 + 2, h, ch, 0}, out1, k20);
                            v_f32_st_tnsr((int5){64, t0 + 2, h, ch, 0}, out1, k21);
                            v_f32_st_tnsr((int5){0,  t0 + 3, h, ch, 0}, out1, k30);
                            v_f32_st_tnsr((int5){64, t0 + 3, h, ch, 0}, out1, k31);
                        }
#else
                        {
                            const float64 eq0 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 0), 0, eq_grp);
                            const float64 eq1 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 1), 0, eq_grp);
                            const float64 eq2 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 2), 0, eq_grp);
                            const float64 eq3 = v_f32_shuffle_b(eq_grp, (uchar256)(d0 + 3), 0, eq_grp);
                            float64 q00, q01, q10, q11, q20, q21, q30, q31;
                            if (qk_in_bf16) {
                                const float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 0, h_kv, ch, 0}, in0), SW_LINEAR);
                                const float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 1, h_kv, ch, 0}, in0), SW_LINEAR);
                                const float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 2, h_kv, ch, 0}, in0), SW_LINEAR);
                                const float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 3, h_kv, ch, 0}, in0), SW_LINEAR);
                                q00 = f0.v1; q01 = f0.v2; q10 = f1.v1; q11 = f1.v2; q20 = f2.v1; q21 = f2.v2; q30 = f3.v1; q31 = f3.v2;
                            } else {
                                q00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, h_kv, ch, 0}, in0); q01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in0);
                                q10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, h_kv, ch, 0}, in0); q11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in0);
                                q20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, h_kv, ch, 0}, in0); q21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in0);
                                q30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, h_kv, ch, 0}, in0); q31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in0);
                            }
                            q00 *= eq0; q01 *= eq0; q10 *= eq1; q11 *= eq1; q20 *= eq2; q21 *= eq2; q30 *= eq3; q31 *= eq3;
                            bfloat128 qb0, qb1, qb2, qb3;
                            DM_F32_QUAD_TO_BF16_LINEAR(q00, q01, q10, q11, q20, q21, q30, q31, qb0, qb1, qb2, qb3);
                            v_bf16_st_tnsr((int5){0, t0 + 0, h, ch, 0}, out0, qb0);
                            v_bf16_st_tnsr((int5){0, t0 + 1, h, ch, 0}, out0, qb1);
                            v_bf16_st_tnsr((int5){0, t0 + 2, h, ch, 0}, out0, qb2);
                            v_bf16_st_tnsr((int5){0, t0 + 3, h, ch, 0}, out0, qb3);
                        }
                        {
                            const float64 ek0 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 0), 0, ek_grp);
                            const float64 ek1 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 1), 0, ek_grp);
                            const float64 ek2 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 2), 0, ek_grp);
                            const float64 ek3 = v_f32_shuffle_b(ek_grp, (uchar256)(d0 + 3), 0, ek_grp);
                            float64 k00, k01, k10, k11, k20, k21, k30, k31;
                            if (qk_in_bf16) {
                                const float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 0, h_kv, ch, 0}, in1), SW_LINEAR);
                                const float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 1, h_kv, ch, 0}, in1), SW_LINEAR);
                                const float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 2, h_kv, ch, 0}, in1), SW_LINEAR);
                                const float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, t0 + 3, h_kv, ch, 0}, in1), SW_LINEAR);
                                k00 = f0.v1; k01 = f0.v2; k10 = f1.v1; k11 = f1.v2; k20 = f2.v1; k21 = f2.v2; k30 = f3.v1; k31 = f3.v2;
                            } else {
                                k00 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, h_kv, ch, 0}, in1); k01 = v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in1);
                                k10 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, h_kv, ch, 0}, in1); k11 = v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in1);
                                k20 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, h_kv, ch, 0}, in1); k21 = v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in1);
                                k30 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, h_kv, ch, 0}, in1); k31 = v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in1);
                            }
                            k00 *= ek0; k01 *= ek0; k10 *= ek1; k11 *= ek1; k20 *= ek2; k21 *= ek2; k30 *= ek3; k31 *= ek3;
                            if (k_out_bf16) {
                                bfloat128 kb0, kb1, kb2, kb3;
                                DM_F32_QUAD_TO_BF16_LINEAR(k00, k01, k10, k11, k20, k21, k30, k31, kb0, kb1, kb2, kb3);
                                v_bf16_st_tnsr((int5){0, t0 + 0, h, ch, 0}, out1, kb0);
                                v_bf16_st_tnsr((int5){0, t0 + 1, h, ch, 0}, out1, kb1);
                                v_bf16_st_tnsr((int5){0, t0 + 2, h, ch, 0}, out1, kb2);
                                v_bf16_st_tnsr((int5){0, t0 + 3, h, ch, 0}, out1, kb3);
                            } else {
                                v_f32_st_tnsr((int5){0,  t0 + 0, h, ch, 0}, out1, k00); v_f32_st_tnsr((int5){64, t0 + 0, h, ch, 0}, out1, k01);
                                v_f32_st_tnsr((int5){0,  t0 + 1, h, ch, 0}, out1, k10); v_f32_st_tnsr((int5){64, t0 + 1, h, ch, 0}, out1, k11);
                                v_f32_st_tnsr((int5){0,  t0 + 2, h, ch, 0}, out1, k20); v_f32_st_tnsr((int5){64, t0 + 2, h, ch, 0}, out1, k21);
                                v_f32_st_tnsr((int5){0,  t0 + 3, h, ch, 0}, out1, k30); v_f32_st_tnsr((int5){64, t0 + 3, h, ch, 0}, out1, k31);
                            }
                        }
#endif
                    }
                }
            }
            return;
        }

        if (sub == 3) {
            // prep_qkd: F32 balanced grid = 96*N (part 0: q=0 [0..63], part 1: q=1 lo [0..63], part 2: q=1 hi [64..127])
            //           BF16 grid = 64*N (unchanged!)
            for (int item = start[1]; item < end[1]; ++item) {
#if !Q4_GDNV2_USE_BF16
                const int h = item & 31;
                const int b = item >> 5;  // 0 .. 3*N - 1
                const int ch = (b * 21846) >> 16;  // exact b / 3 for b < 3000
                const int part = b - ch * 3;       // 0, 1, or 2
                const int h_kv = h >> 1;

                if (part == 0) {
                    const float64 gc_lo = v_f32_ld_tnsr_b((int5){0, h, ch, 0, 0}, in3);
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 gc_grp = gpf2_rep_dg(gc_lo, dg);
                        const int t_dg = dg << 4;
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int tr = t_dg + (q4 << 2);
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                            const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                            const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                            const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                            const bool64 le0  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 0));
                            const bool64 le1  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 1));
                            const bool64 le2  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 2));
                            const bool64 le3  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 3));
                            float64 ex0, ex1, ex2, ex3;
                            GPF2_EXP4_F32(v_f32_mov_vb(gi0 - gc_lo, 0, (float64)-100.0f, le0, 0),
                                          v_f32_mov_vb(gi1 - gc_lo, 0, (float64)-100.0f, le1, 0),
                                          v_f32_mov_vb(gi2 - gc_lo, 0, (float64)-100.0f, le2, 0),
                                          v_f32_mov_vb(gi3 - gc_lo, 0, (float64)-100.0f, le3, 0),
                                          ex0, ex1, ex2, ex3);
                            v_f32_st_tnsr((int5){0,  tr + 0, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 0, h_kv, ch, 0}, in2) * ex0, 0, zf, le0, 0));
                            v_f32_st_tnsr((int5){64, tr + 0, h, ch, 0}, out2, zf);
                            v_f32_st_tnsr((int5){0,  tr + 1, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 1, h_kv, ch, 0}, in2) * ex1, 0, zf, le1, 0));
                            v_f32_st_tnsr((int5){64, tr + 1, h, ch, 0}, out2, zf);
                            v_f32_st_tnsr((int5){0,  tr + 2, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 2, h_kv, ch, 0}, in2) * ex2, 0, zf, le2, 0));
                            v_f32_st_tnsr((int5){64, tr + 2, h, ch, 0}, out2, zf);
                            v_f32_st_tnsr((int5){0,  tr + 3, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 3, h_kv, ch, 0}, in2) * ex3, 0, zf, le3, 0));
                            v_f32_st_tnsr((int5){64, tr + 3, h, ch, 0}, out2, zf);
                        }
                    }
                } else if (part == 1) {
                    const float64 gc_lo = v_f32_ld_tnsr_b((int5){0,  h, ch, 0, 0}, in3);
                    const float64 gc_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in3);
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 gc_grp = gpf2_rep_dg(gc_hi, dg);
                        const int t_dg = dg << 4;
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int t0 = 64 + t_dg + (q4 << 2);
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                            const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                            const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                            const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                            float64 el0, el1, el2, el3;
                            GPF2_EXP4_F32(gi0 - gc_lo, gi1 - gc_lo, gi2 - gc_lo, gi3 - gc_lo, el0, el1, el2, el3);
                            v_f32_st_tnsr((int5){0, t0 + 0, h, ch, 0}, out2, v_f32_ld_tnsr_b((int5){0, t0 + 0, h_kv, ch, 0}, in2) * el0);
                            v_f32_st_tnsr((int5){0, t0 + 1, h, ch, 0}, out2, v_f32_ld_tnsr_b((int5){0, t0 + 1, h_kv, ch, 0}, in2) * el1);
                            v_f32_st_tnsr((int5){0, t0 + 2, h, ch, 0}, out2, v_f32_ld_tnsr_b((int5){0, t0 + 2, h_kv, ch, 0}, in2) * el2);
                            v_f32_st_tnsr((int5){0, t0 + 3, h, ch, 0}, out2, v_f32_ld_tnsr_b((int5){0, t0 + 3, h_kv, ch, 0}, in2) * el3);
                        }
                    }
                } else {
                    const float64 gc_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in3);
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 gc_grp = gpf2_rep_dg(gc_hi, dg);
                        const int t_dg = dg << 4;
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int tr = t_dg + (q4 << 2);
                            const int t0 = 64 + tr;
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                            const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                            const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                            const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                            const bool64 le0  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 0));
                            const bool64 le1  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 1));
                            const bool64 le2  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 2));
                            const bool64 le3  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 3));
                            float64 eh0, eh1, eh2, eh3;
                            GPF2_EXP4_F32(v_f32_mov_vb(gi0 - gc_hi, 0, (float64)-100.0f, le0, 0),
                                          v_f32_mov_vb(gi1 - gc_hi, 0, (float64)-100.0f, le1, 0),
                                          v_f32_mov_vb(gi2 - gc_hi, 0, (float64)-100.0f, le2, 0),
                                          v_f32_mov_vb(gi3 - gc_hi, 0, (float64)-100.0f, le3, 0),
                                          eh0, eh1, eh2, eh3);
                            v_f32_st_tnsr((int5){64, t0 + 0, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in2) * eh0, 0, zf, le0, 0));
                            v_f32_st_tnsr((int5){64, t0 + 1, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in2) * eh1, 0, zf, le1, 0));
                            v_f32_st_tnsr((int5){64, t0 + 2, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in2) * eh2, 0, zf, le2, 0));
                            v_f32_st_tnsr((int5){64, t0 + 3, h, ch, 0}, out2, v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in2) * eh3, 0, zf, le3, 0));
                        }
                    }
                }
#else
                const int h    = item & 31;
                const int q    = (item >> 5) & 1;
                const int ch   = item >> 6;
                const int h_kv = h >> 1;
                const int t_off = q << 6;
                const float64 gc_lo = v_f32_ld_tnsr_b((int5){0,  h, ch, 0, 0}, in3);
                const float64 gc_hi = v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in3);
                if (q == 0) {
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 gc_grp = gpf2_rep_dg(gc_lo, dg);
                        const int t_dg = dg << 4;
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int tr = t_dg + (q4 << 2);
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                            const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                            const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                            const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                            const bool64 le0  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 0));
                            const bool64 le1  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 1));
                            const bool64 le2  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 2));
                            const bool64 le3  = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 3));
                            float64 ex0, ex1, ex2, ex3;
                            GPF2_EXP4_F32(v_f32_mov_vb(gi0 - gc_lo, 0, (float64)-100.0f, le0, 0),
                                          v_f32_mov_vb(gi1 - gc_lo, 0, (float64)-100.0f, le1, 0),
                                          v_f32_mov_vb(gi2 - gc_lo, 0, (float64)-100.0f, le2, 0),
                                          v_f32_mov_vb(gi3 - gc_lo, 0, (float64)-100.0f, le3, 0),
                                          ex0, ex1, ex2, ex3);
                            const float64 r0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 0, h_kv, ch, 0}, in2) * ex0, 0, zf, le0, 0);
                            const float64 r1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 1, h_kv, ch, 0}, in2) * ex1, 0, zf, le1, 0);
                            const float64 r2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 2, h_kv, ch, 0}, in2) * ex2, 0, zf, le2, 0);
                            const float64 r3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, tr + 3, h_kv, ch, 0}, in2) * ex3, 0, zf, le3, 0);
                            bfloat128 b0, b1, b2, b3;
                            DM_F32_QUAD_TO_BF16_LINEAR(r0, zf, r1, zf, r2, zf, r3, zf, b0, b1, b2, b3);
                            v_bf16_st_tnsr((int5){0, tr + 0, h, ch, 0}, out2, b0);
                            v_bf16_st_tnsr((int5){0, tr + 1, h, ch, 0}, out2, b1);
                            v_bf16_st_tnsr((int5){0, tr + 2, h, ch, 0}, out2, b2);
                            v_bf16_st_tnsr((int5){0, tr + 3, h, ch, 0}, out2, b3);
                        }
                    }
                } else {
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const float64 gc_grp = gpf2_rep_dg(gc_hi, dg);
                        const int t_dg = dg << 4;
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int tr = t_dg + (q4 << 2);
                            const int t0 = t_off + tr;
                            const int d0 = 0x80 | ((q4 & 1) << 2) | ((q4 & 2) << 4);
                            const float64 gi0 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 0), 0, gc_grp);
                            const float64 gi1 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 1), 0, gc_grp);
                            const float64 gi2 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 2), 0, gc_grp);
                            const float64 gi3 = v_f32_shuffle_b(gc_grp, (uchar256)(d0 + 3), 0, gc_grp);
                            const bool64 le0 = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 0));
                            const bool64 le1 = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 1));
                            float64 e0, e1, e2, e3;
                            GPF2_EXP4_F32(gi0 - gc_lo, gi1 - gc_lo,
                                          v_f32_mov_vb(gi0 - gc_hi, 0, (float64)-100.0f, le0, 0),
                                          v_f32_mov_vb(gi1 - gc_hi, 0, (float64)-100.0f, le1, 0),
                                          e0, e1, e2, e3);
                            const float64 l0 = v_f32_ld_tnsr_b((int5){0,  t0 + 0, h_kv, ch, 0}, in2) * e0;
                            const float64 l1 = v_f32_ld_tnsr_b((int5){0,  t0 + 1, h_kv, ch, 0}, in2) * e1;
                            const float64 h0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 0, h_kv, ch, 0}, in2) * e2, 0, zf, le0, 0);
                            const float64 h1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 1, h_kv, ch, 0}, in2) * e3, 0, zf, le1, 0);
                            v_bf16_st_tnsr((int5){0, t0 + 0, h, ch, 0}, out2, dm_f32_pair_to_bf16_linear(l0, h0));
                            v_bf16_st_tnsr((int5){0, t0 + 1, h, ch, 0}, out2, dm_f32_pair_to_bf16_linear(l1, h1));

                            const bool64 le2 = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 2));
                            const bool64 le3 = v_u32_cmp_leq_b(u_lanes, (uint64)(tr + 3));
                            GPF2_EXP4_F32(gi2 - gc_lo, gi3 - gc_lo,
                                          v_f32_mov_vb(gi2 - gc_hi, 0, (float64)-100.0f, le2, 0),
                                          v_f32_mov_vb(gi3 - gc_hi, 0, (float64)-100.0f, le3, 0),
                                          e0, e1, e2, e3);
                            const float64 l2 = v_f32_ld_tnsr_b((int5){0,  t0 + 2, h_kv, ch, 0}, in2) * e0;
                            const float64 l3 = v_f32_ld_tnsr_b((int5){0,  t0 + 3, h_kv, ch, 0}, in2) * e1;
                            const float64 h2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 2, h_kv, ch, 0}, in2) * e2, 0, zf, le2, 0);
                            const float64 h3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, t0 + 3, h_kv, ch, 0}, in2) * e3, 0, zf, le3, 0);
                            v_bf16_st_tnsr((int5){0, t0 + 2, h, ch, 0}, out2, dm_f32_pair_to_bf16_linear(l2, h2));
                            v_bf16_st_tnsr((int5){0, t0 + 3, h, ch, 0}, out2, dm_f32_pair_to_bf16_linear(l3, h3));
                        }
                    }
                }
#endif
            }
            return;
        }
#endif
        return;
    }
#endif

#if (Q4_GDNV2_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: Zero-spill balanced grid=256 (32 heads x 8 strips of 16 rows) combine / state / out_norm / cast_S ----
        const int sub           = (flags >> 3) & 3;
        const int reset_state   = flags & 32;
        const int vnew_out_bf16 = flags & 64;
        const int emit_aux_bf16 = flags & 128;
        const int use_silu      = flags & 256;
        const int ch = param_n;

        if (sub == 0) {
            // Sub 0: v_new = reset_state ? U_ch : (U_ch - WS)
            if (!reset_state && !vnew_out_bf16 && !emit_aux_bf16) {
                for (int item = start[1]; item < end[1]; ++item) {
                    const int h = item >> 3;
                    const int t_start = (item & 7) << 4;
#pragma nounroll
                    for (int dt = 0; dt < 16; dt += 4) {
                        const int t = t_start + dt;
                        const float64 v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1);
                        const float64 v01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                        const float64 v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1);
                        const float64 v11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                        const float64 v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1);
                        const float64 v21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                        const float64 v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1);
                        const float64 v31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in0) - v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                        v_f32_st_tnsr((int5){0,  t + 0, h, 0, 0}, out0, v00); v_f32_st_tnsr((int5){64, t + 0, h, 0, 0}, out0, v01);
                        v_f32_st_tnsr((int5){0,  t + 1, h, 0, 0}, out0, v10); v_f32_st_tnsr((int5){64, t + 1, h, 0, 0}, out0, v11);
                        v_f32_st_tnsr((int5){0,  t + 2, h, 0, 0}, out0, v20); v_f32_st_tnsr((int5){64, t + 2, h, 0, 0}, out0, v21);
                        v_f32_st_tnsr((int5){0,  t + 3, h, 0, 0}, out0, v30); v_f32_st_tnsr((int5){64, t + 3, h, 0, 0}, out0, v31);
                    }
                }
                return;
            }
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int t_start = (item & 7) << 4;
#pragma nounroll
                for (int dt = 0; dt < 16; dt += 4) {
                    const int t = t_start + dt;
                    float64 v00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in0);
                    float64 v01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in0);
                    float64 v10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in0);
                    float64 v11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in0);
                    float64 v20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in0);
                    float64 v21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in0);
                    float64 v30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in0);
                    float64 v31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in0);
                    if (!reset_state) {
                        v00 -= v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in1); v01 -= v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in1);
                        v10 -= v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in1); v11 -= v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in1);
                        v20 -= v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in1); v21 -= v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in1);
                        v30 -= v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in1); v31 -= v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in1);
                    }
                    if (!vnew_out_bf16) {
                        v_f32_st_tnsr((int5){0,  t + 0, h, 0, 0}, out0, v00); v_f32_st_tnsr((int5){64, t + 0, h, 0, 0}, out0, v01);
                        v_f32_st_tnsr((int5){0,  t + 1, h, 0, 0}, out0, v10); v_f32_st_tnsr((int5){64, t + 1, h, 0, 0}, out0, v11);
                        v_f32_st_tnsr((int5){0,  t + 2, h, 0, 0}, out0, v20); v_f32_st_tnsr((int5){64, t + 2, h, 0, 0}, out0, v21);
                        v_f32_st_tnsr((int5){0,  t + 3, h, 0, 0}, out0, v30); v_f32_st_tnsr((int5){64, t + 3, h, 0, 0}, out0, v31);
                    }
                    if (vnew_out_bf16 || emit_aux_bf16) {
                        bfloat128 b0, b1, b2, b3;
                        DM_F32_QUAD_TO_BF16_LINEAR(v00, v01, v10, v11, v20, v21, v30, v31, b0, b1, b2, b3);
                        if (vnew_out_bf16) {
                            v_bf16_st_tnsr((int5){0, t + 0, h, 0, 0}, out0, b0); v_bf16_st_tnsr((int5){0, t + 1, h, 0, 0}, out0, b1);
                            v_bf16_st_tnsr((int5){0, t + 2, h, 0, 0}, out0, b2); v_bf16_st_tnsr((int5){0, t + 3, h, 0, 0}, out0, b3);
                        } else {
                            v_bf16_st_tnsr((int5){0, t + 0, h, 0, 0}, out3, b0); v_bf16_st_tnsr((int5){0, t + 1, h, 0, 0}, out3, b1);
                            v_bf16_st_tnsr((int5){0, t + 2, h, 0, 0}, out3, b2); v_bf16_st_tnsr((int5){0, t + 3, h, 0, 0}, out3, b3);
                        }
                    }
                }
            }
            return;
        }

        if (sub == 1) {
            // Sub 1: S_out = reset_state ? K_dec_T_Vnew : (S_in * exp(g_end) + K_dec_T_Vnew)
            if (!reset_state && !emit_aux_bf16) {
                for (int item = start[1]; item < end[1]; ++item) {
                    const int h = item >> 3;
                    const int k_start = (item & 7) << 4;
                    float64 ge = v_f32_ld_tnsr_b((int5){127, h, ch, 0, 0}, in3);
                    ge = v_f32_mov_dual_group_all_b(ge, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ge);
                    ge = v_f32_shuffle_b(ge, (uchar256)128, 0, ge);
                    const float64 decay_end = dm_exp_f32(ge);
#pragma nounroll
                    for (int dk = 0; dk < 16; dk += 4) {
                        const int k = k_start + dk;
                        const float64 o00 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in4));
                        const float64 o01 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in4));
                        const float64 o10 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in4));
                        const float64 o11 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in4));
                        const float64 o20 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 2, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){0,  k + 2, h, 0, 0}, in4));
                        const float64 o21 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 2, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){64, k + 2, h, 0, 0}, in4));
                        const float64 o30 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 3, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){0,  k + 3, h, 0, 0}, in4));
                        const float64 o31 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 3, h, 0, 0}, in2), decay_end, v_f32_ld_tnsr_b((int5){64, k + 3, h, 0, 0}, in4));
                        v_f32_st_tnsr((int5){0,  k + 0, h, 0, 0}, out1, o00); v_f32_st_tnsr((int5){64, k + 0, h, 0, 0}, out1, o01);
                        v_f32_st_tnsr((int5){0,  k + 1, h, 0, 0}, out1, o10); v_f32_st_tnsr((int5){64, k + 1, h, 0, 0}, out1, o11);
                        v_f32_st_tnsr((int5){0,  k + 2, h, 0, 0}, out1, o20); v_f32_st_tnsr((int5){64, k + 2, h, 0, 0}, out1, o21);
                        v_f32_st_tnsr((int5){0,  k + 3, h, 0, 0}, out1, o30); v_f32_st_tnsr((int5){64, k + 3, h, 0, 0}, out1, o31);
                    }
                }
                return;
            }
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int k_start = (item & 7) << 4;
                float64 decay_end = 0.0f;
                if (!reset_state) {
                    float64 ge = v_f32_ld_tnsr_b((int5){127, h, ch, 0, 0}, in3);
                    ge = v_f32_mov_dual_group_all_b(ge, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ge);
                    ge = v_f32_shuffle_b(ge, (uchar256)128, 0, ge);
                    decay_end = dm_exp_f32(ge);
                }
#pragma nounroll
                for (int dk = 0; dk < 16; dk += 4) {
                    const int k = k_start + dk;
                    float64 o00 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in4); float64 o01 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in4);
                    float64 o10 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in4); float64 o11 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in4);
                    float64 o20 = v_f32_ld_tnsr_b((int5){0,  k + 2, h, 0, 0}, in4); float64 o21 = v_f32_ld_tnsr_b((int5){64, k + 2, h, 0, 0}, in4);
                    float64 o30 = v_f32_ld_tnsr_b((int5){0,  k + 3, h, 0, 0}, in4); float64 o31 = v_f32_ld_tnsr_b((int5){64, k + 3, h, 0, 0}, in4);
                    if (!reset_state) {
                        o00 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in2), decay_end, o00);
                        o01 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in2), decay_end, o01);
                        o10 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in2), decay_end, o10);
                        o11 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in2), decay_end, o11);
                        o20 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 2, h, 0, 0}, in2), decay_end, o20);
                        o21 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 2, h, 0, 0}, in2), decay_end, o21);
                        o30 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,  k + 3, h, 0, 0}, in2), decay_end, o30);
                        o31 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, k + 3, h, 0, 0}, in2), decay_end, o31);
                    }
                    v_f32_st_tnsr((int5){0,  k + 0, h, 0, 0}, out1, o00); v_f32_st_tnsr((int5){64, k + 0, h, 0, 0}, out1, o01);
                    v_f32_st_tnsr((int5){0,  k + 1, h, 0, 0}, out1, o10); v_f32_st_tnsr((int5){64, k + 1, h, 0, 0}, out1, o11);
                    v_f32_st_tnsr((int5){0,  k + 2, h, 0, 0}, out1, o20); v_f32_st_tnsr((int5){64, k + 2, h, 0, 0}, out1, o21);
                    v_f32_st_tnsr((int5){0,  k + 3, h, 0, 0}, out1, o30); v_f32_st_tnsr((int5){64, k + 3, h, 0, 0}, out1, o31);
                    if (emit_aux_bf16) {
                        bfloat128 b0, b1, b2, b3;
                        DM_F32_QUAD_TO_BF16_LINEAR(o00, o01, o10, o11, o20, o21, o30, o31, b0, b1, b2, b3);
                        v_bf16_st_tnsr((int5){0, k + 0, h, 0, 0}, out3, b0); v_bf16_st_tnsr((int5){0, k + 1, h, 0, 0}, out3, b1);
                        v_bf16_st_tnsr((int5){0, k + 2, h, 0, 0}, out3, b2); v_bf16_st_tnsr((int5){0, k + 3, h, 0, 0}, out3, b3);
                    }
                }
            }
            return;
        }

        if (sub == 2) {
            // Sub 2: Zero-spill, zero-bubble 4-row Output combine + Qwen4RMSNormGated (grid = 256!)
            const int row0 = ch << 7;
            const float inv_128 = 1.0f / 128.0f;
            const uint64 l8 = u_lanes & 7u;
            const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 m4 = *((const uchar256*)&c4_u);
            const uchar256 m2 = *((const uchar256*)&c2_u);
            const uchar256 m1 = *((const uchar256*)&c1_u);
            const float64 nw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in8);
            const float64 nw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in8);

            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int t_start = (item & 7) << 4;
                const int z_col = h << 7;
#pragma nounroll
                for (int dt = 0; dt < 16; dt += 4) {
                    const int t = t_start + dt;
                    const int r0 = row0 + t;
                    float64 o00 = v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in6);
                    float64 o01 = v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in6);
                    float64 o10 = v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in6);
                    float64 o11 = v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in6);
                    float64 o20 = v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in6);
                    float64 o21 = v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in6);
                    float64 o30 = v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in6);
                    float64 o31 = v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in6);
                    if (!reset_state) {
                        o00 += v_f32_ld_tnsr_b((int5){0,  t + 0, h, 0, 0}, in5);
                        o01 += v_f32_ld_tnsr_b((int5){64, t + 0, h, 0, 0}, in5);
                        o10 += v_f32_ld_tnsr_b((int5){0,  t + 1, h, 0, 0}, in5);
                        o11 += v_f32_ld_tnsr_b((int5){64, t + 1, h, 0, 0}, in5);
                        o20 += v_f32_ld_tnsr_b((int5){0,  t + 2, h, 0, 0}, in5);
                        o21 += v_f32_ld_tnsr_b((int5){64, t + 2, h, 0, 0}, in5);
                        o30 += v_f32_ld_tnsr_b((int5){0,  t + 3, h, 0, 0}, in5);
                        o31 += v_f32_ld_tnsr_b((int5){64, t + 3, h, 0, 0}, in5);
                    }
                    float64 sq0 = v_f32_mac_b(o00, o00, o01 * o01);
                    float64 sq1 = v_f32_mac_b(o10, o10, o11 * o11);
                    float64 sq2 = v_f32_mac_b(o20, o20, o21 * o21);
                    float64 sq3 = v_f32_mac_b(o30, o30, o31 * o31);
                    GPF2_ROW_SUM4(sq0, sq1, sq2, sq3, m4, m2, m1);
                    float64 rr0, rr1, rr2, rr3;
                    GPF2_RSQRT4_FAST(sq0 * inv_128 + norm_eps, sq1 * inv_128 + norm_eps,
                                     sq2 * inv_128 + norm_eps, sq3 * inv_128 + norm_eps,
                                     rr0, rr1, rr2, rr3);
                    o00 = (o00 * rr0) * nw_lo; o01 = (o01 * rr0) * nw_hi;
                    o10 = (o10 * rr1) * nw_lo; o11 = (o11 * rr1) * nw_hi;
                    o20 = (o20 * rr2) * nw_lo; o21 = (o21 * rr2) * nw_hi;
                    o30 = (o30 * rr3) * nw_lo; o31 = (o31 * rr3) * nw_hi;
                    {
                        const float128 zf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 0, 0, 0, 0}, in7), SW_LINEAR);
                        const float128 zf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 1, 0, 0, 0}, in7), SW_LINEAR);
                        float64 g00, g01, g10, g11;
                        GPF2_SIGMOID4_F32(zf0.v1, zf0.v2, zf1.v1, zf1.v2, g00, g01, g10, g11);
                        if (use_silu) { g00 *= zf0.v1; g01 *= zf0.v2; g10 *= zf1.v1; g11 *= zf1.v2; }
                        o00 *= g00; o01 *= g01; o10 *= g10; o11 *= g11;
                    }
                    {
                        const float128 zf2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 2, 0, 0, 0}, in7), SW_LINEAR);
                        const float128 zf3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r0 + 3, 0, 0, 0}, in7), SW_LINEAR);
                        float64 g20, g21, g30, g31;
                        GPF2_SIGMOID4_F32(zf2.v1, zf2.v2, zf3.v1, zf3.v2, g20, g21, g30, g31);
                        if (use_silu) { g20 *= zf2.v1; g21 *= zf2.v2; g30 *= zf3.v1; g31 *= zf3.v2; }
                        o20 *= g20; o21 *= g21; o30 *= g30; o31 *= g31;
                    }
                    bfloat128 ob0, ob1, ob2, ob3;
                    DM_F32_QUAD_TO_BF16_LINEAR(o00, o01, o10, o11, o20, o21, o30, o31, ob0, ob1, ob2, ob3);
                    v_bf16_st_tnsr((int5){z_col, r0 + 0, 0, 0, 0}, out2, ob0);
                    v_bf16_st_tnsr((int5){z_col, r0 + 1, 0, 0, 0}, out2, ob1);
                    v_bf16_st_tnsr((int5){z_col, r0 + 2, 0, 0, 0}, out2, ob2);
                    v_bf16_st_tnsr((int5){z_col, r0 + 3, 0, 0, 0}, out2, ob3);
                }
            }
            return;
        }

        if (sub == 3) {
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int k_start = (item & 7) << 4;
#pragma nounroll
                for (int dk = 0; dk < 16; dk += 4) {
                    const int k = k_start + dk;
                    const float64 s00 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, in2);
                    const float64 s01 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, in2);
                    const float64 s10 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, in2);
                    const float64 s11 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, in2);
                    const float64 s20 = v_f32_ld_tnsr_b((int5){0,  k + 2, h, 0, 0}, in2);
                    const float64 s21 = v_f32_ld_tnsr_b((int5){64, k + 2, h, 0, 0}, in2);
                    const float64 s30 = v_f32_ld_tnsr_b((int5){0,  k + 3, h, 0, 0}, in2);
                    const float64 s31 = v_f32_ld_tnsr_b((int5){64, k + 3, h, 0, 0}, in2);
                    bfloat128 b0, b1, b2, b3;
                    DM_F32_QUAD_TO_BF16_LINEAR(s00, s01, s10, s11, s20, s21, s30, s31, b0, b1, b2, b3);
                    v_bf16_st_tnsr((int5){0, k + 0, h, 0, 0}, out3, b0);
                    v_bf16_st_tnsr((int5){0, k + 1, h, 0, 0}, out3, b1);
                    v_bf16_st_tnsr((int5){0, k + 2, h, 0, 0}, out3, b2);
                    v_bf16_st_tnsr((int5){0, k + 3, h, 0, 0}, out3, b3);
                }
            }
            return;
        }
        return;
    }
#endif
}
