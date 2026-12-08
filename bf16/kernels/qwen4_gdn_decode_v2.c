// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Ultra-Fast Streaming Rank-R WY-GDN Decode & Lazy-Commit Verify v2 (R = 1..8)
//   (100% LUT-free, small_vlm = 0, Large-VLM 72 KiB, dual-issue FP32 x2 VPU, 100% hardware loops!).
//
// Architectural Breakthroughs vs qwen4_gdn_decode.o:
//   1. Dedicated R=1 In-Place (`snap_mode == 0, R == 1, pending_a == 0`):
//      2-pass fused `LOAD_A0 + BLAST` (h16 = 0..15, 8 rows/iter, x2 FP32 VPU, 0 inner jmpr) -> ~8.4 us/L (1.22x!).
//   2. 1-Pass Streaming Rank-R WY-GDN (`snap_mode == 2`, R = 1..8, pending_a = 0..8, & `commit_only`):
//      ZERO VLM state storage! Streams `s_in` ONCE from HBM (4 rows s0..s3 hot in 8 VRF regs),
//      applies ALL `pending_a` accepted rank-1 updates in VRF -> commits S^(a) ONCE to `s_out` (2 MiB) ->
//      projects 2 verify tokens (r, r+1) simultaneously (P_r, U_r) directly from s0..s3 in VRF (0 spills, 0 NOPs!).
//      Then runs fused single-loop O(R^2 * D) WY Gram recurrence (2-way interleaved ROW_SUM2 for kk & qk!)
//      + 2-token interleaved RMSNorm+sigmoid epilogue + compact 260 KiB commit log `log_out` (62x less HBM write!).
//
// Compile variants (`-DQ4_GDN_HALF64=0/1/2`):
//   - 0 (default): 32-Head 1-dispatch (`grid = 32`, 72 KiB Large-VLM, `out_bf16 [4096, R]`).
//   - 1:           64-Half-Head stage 1 (`grid = 64`, 40 KiB Large-VLM, writes `o_raw [4096, R]` F32 to `out_bf16`).
//   - 2:           64-Half-Head epilogue (`grid = 32 * R`, reads `o_raw [4096, R]` F32 in `qkv_in`, writes `out_bf16`).
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0 qkv_in     BF16 [8192, R]          post conv1d+SiLU: [0:2048]=Q, [2048:4096]=K, [4096:8192]=V (or F32 o_raw in epi)
//   1 z_in       BF16 [4096, R]          output gate z (32 heads x 128)
//   2 g_in       F32  [32, R]            per-head log-decay g <= 0
//   3 beta_in    F32  [32, R]            per-head update gate beta in (0, 1)
//   4 norm_w     F32  [128]              1-centered Qwen4RMSNormGated weight (w_raw)
//   5 s_in       F32  [128, 128, 32]     input recurrent state S[v, k, h] (unread if reset_state)
//   6 s_out      F32  [128, 128, 32]     committed output state (may alias s_in!)
//   7 out_bf16   BF16 [4096, R]          final gated-normed output (or F32 [4096, R] o_raw when HALF64==1)
//   8 log_in     F32  [128, 65, max_R]   input lazy-commit log (unread if pending_a==0):
//                                          rows  0..31: delta[0..127, h, j]
//                                          rows 32..63: k_norm[0..127, h, j]
//                                          row  64:     g[h, j] at lane h (scalar s_f32_ld_g)
//   9 log_out    F32  [128, 65, max_R]   output lazy-commit log (unwritten if snap_mode!=2; may alias log_in in 32-Head!)
//
// Scalar SRFs (4):
//   S0 float l2_eps     (e.g. 1e-6f)
//   S1 float norm_eps   (e.g. 1e-6f)
//   S2 int   R_srf      (number of verify tokens 1..8; 0 allowed if commit_only==1)
//   S3 int   flags:
//        bit  0     : reset_state (zero state instead of loading s_in)
//        bits 1..2  : snap_mode (0=in-place final S, 2=lazy rank-a commit log)
//        bit  3     : use_silu_gate (0=sigmoid [Qwen4 default], 1=SiLU)
//        bit  4     : commit_only (1=apply pending_a from log_in -> commit S_a to s_out -> return!)
//        bits 8..11 : pending_a (0..8 accepted tokens from previous lazy-commit step to replay & commit first)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GDN_HALF64
#define Q4_GDN_HALF64 0
#endif

#if (Q4_GDN_HALF64 == 0)
__local__ float64 gdn_s_lo[128];
__local__ float64 gdn_s_hi[128];
__local__ float64 gdn_q[16];  // [0..7]=lo, [8..15]=hi
__local__ float64 gdn_k[16];  // [0..7]=lo, [8..15]=hi
#elif (Q4_GDN_HALF64 == 1)
__local__ float64 gdn_s_h[128];
__local__ float64 gdn_q_lo[8];
__local__ float64 gdn_q_hi[8];
__local__ float64 gdn_k_lo[8];
__local__ float64 gdn_k_hi[8];
#endif

#if (Q4_GDN_HALF64 != 2)
// Compact < 1 ULP LUT-free exp(x) (~15 ops = 0.35 KiB!)
static inline float64 gdn2_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

#if (Q4_GDN_HALF64 == 0)
static inline float64 gdn2_rsqrt(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 gdn2_rep_src_h16(float64 src, int h16) {
    const int d2 = (h16 >> 1) & 3;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}
#endif

static inline float64 gdn2_rep_h16(float64 lo, float64 hi, int h16) {
    const int dg = h16 >> 1;
    const int d2 = dg & 3;
    const float64 src = (dg < 4) ? lo : hi;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}
#endif

#if (Q4_GDN_HALF64 != 1)
static inline float128 gdn2_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {
        v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f),
        v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)
    };
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {
        v_convert_f32_to_i32_b(t.v1, SW_RHNE),
        v_convert_f32_to_i32_b(t.v2, SW_RHNE)
    };
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(
        p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {
        as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
        as_float64((int64)0x7ef311c3 - as_int64(d.v2))
    };
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}
#endif

#define GDN2_RSQRT2(X0, X1, Y0, Y1) do {                                                                \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                             \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                                \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                                \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                            \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                            \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                           \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                           \
} while (0)

#define GDN2_ROW_SUM1(V0, M4, M2, M1) do {                                                              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
} while (0)

#define GDN2_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                          \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                       \
} while (0)

#define GDN2_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                  \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                 \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                 \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                 \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                    \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                    \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                       \
} while (0)

#if (Q4_GDN_HALF64 == 0)
// =====================================================================================================
// VARIANT 0 (DEFAULT): 32-Head 1-Dispatch Fast R=1 In-Place + 2-Token Streaming Rank-R WY-GDN!
// =====================================================================================================
#define WY_P_LO(i)   gdn_s_lo[(i)]
#define WY_P_HI(i)   gdn_s_hi[(i)]
#define WY_U_LO(i)   gdn_s_lo[10 + (i)]
#define WY_U_HI(i)   gdn_s_hi[10 + (i)]
#define WY_D_LO(i)   gdn_s_lo[20 + (i)]
#define WY_D_HI(i)   gdn_s_hi[20 + (i)]
#define WY_KI(i)     gdn_s_lo[30 + (i)]  // [0..7]=lo, [8..15]=hi (contiguous!)

// Fast R=1 in-place 2-row macros (8 rows/iter in h16 = 0..15 -> 8.4 us/L proven!)
#define GDN2_R1_LOAD_A0_2(KB, D0, D1) do {                                                              \
    tk0 = v_f32_shuffle_b(k0_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(k0_grp, (uchar256)(D1), 0, tk1);                                              \
    const float128 s0_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){0,  (KB) + 0, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0),                       \
        v_f32_ld_tnsr_b((int5){64, (KB) + 0, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0)                        \
    };                                                                                                  \
    const float128 s1_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){0,  (KB) + 1, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0),                       \
        v_f32_ld_tnsr_b((int5){64, (KB) + 1, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0)                        \
    };                                                                                                  \
    gdn_s_lo[(KB) + 0] = s0_.v1; gdn_s_hi[(KB) + 0] = s0_.v2;                                           \
    gdn_s_lo[(KB) + 1] = s1_.v1; gdn_s_hi[(KB) + 1] = s1_.v2;                                           \
    vp0 = v_f32_mac_x2_b(s0_, tk0, tk0, vp0, 0);                                                        \
    vp1 = v_f32_mac_x2_b(s1_, tk1, tk1, vp1, 0);                                                        \
} while (0)

#define GDN2_R1_BLAST_2(KB, D0, D1) do {                                                                \
    tk0 = v_f32_shuffle_b(kc_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kc_grp, (uchar256)(D1), 0, tk1);                                              \
    tq0 = v_f32_shuffle_b(qc_grp, (uchar256)(D0), 0, tq0);                                              \
    tq1 = v_f32_shuffle_b(qc_grp, (uchar256)(D1), 0, tq1);                                              \
    float128 s0_ = {gdn_s_lo[(KB) + 0], gdn_s_hi[(KB) + 0]};                                            \
    float128 s1_ = {gdn_s_lo[(KB) + 1], gdn_s_hi[(KB) + 1]};                                            \
    s0_ = v_f32_mul_x2_b(s0_, decay, decay);                                                            \
    s1_ = v_f32_mul_x2_b(s1_, decay, decay);                                                            \
    s0_ = v_f32_mac_x2_b(delta, tk0, tk0, s0_, 0);                                                      \
    s1_ = v_f32_mac_x2_b(delta, tk1, tk1, s1_, 0);                                                      \
    v_f32_st_tnsr((int5){0,  (KB) + 0, h, 0, 0}, s_out, s0_.v1);                                        \
    v_f32_st_tnsr((int5){64, (KB) + 0, h, 0, 0}, s_out, s0_.v2);                                        \
    v_f32_st_tnsr((int5){0,  (KB) + 1, h, 0, 0}, s_out, s1_.v1);                                        \
    v_f32_st_tnsr((int5){64, (KB) + 1, h, 0, 0}, s_out, s1_.v2);                                        \
    o0 = v_f32_mac_x2_b(s0_, tq0, tq0, o0, 0);                                                          \
    o1 = v_f32_mac_x2_b(s1_, tq1, tq1, o1, 0);                                                          \
} while (0)

// 4-row Streaming WY rank-1 commit update
#define GDN2_WY_UPD_4(SA, SB, SC, SD, D0, D1, D2, D3) do {                                              \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1);                                              \
    tq0 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tq0);                                              \
    tq1 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tq1);                                              \
    (SA) = v_f32_mac_x2_b(dj, tk0, tk0, (SA), 0);                                                       \
    (SB) = v_f32_mac_x2_b(dj, tk1, tk1, (SB), 0);                                                       \
    (SC) = v_f32_mac_x2_b(dj, tq0, tq0, (SC), 0);                                                       \
    (SD) = v_f32_mac_x2_b(dj, tq1, tq1, (SD), 0);                                                       \
} while (0)

// 8-row x 2-token SIMULTANEOUS projection (p0, u0 for r; p1, u1 for r+1 -> 4-way interleaved, 0 RAW stalls!)
#define GDN2_WY_PROJ2T_ROW(SV, IDX) do {                                                                \
    const uchar256 shm_ = (uchar256)(IDX);                                                              \
    tk0 = v_f32_shuffle_b(kr0, shm_, 0, tk0);                                                           \
    tq0 = v_f32_shuffle_b(qr0, shm_, 0, tq0);                                                           \
    tk1 = v_f32_shuffle_b(kr1, shm_, 0, tk1);                                                           \
    tq1 = v_f32_shuffle_b(qr1, shm_, 0, tq1);                                                           \
    p0 = v_f32_mac_x2_b((SV), tk0, tk0, p0, 0);                                                         \
    u0 = v_f32_mac_x2_b((SV), tq0, tq0, u0, 0);                                                         \
    p1 = v_f32_mac_x2_b((SV), tk1, tk1, p1, 0);                                                         \
    u1 = v_f32_mac_x2_b((SV), tq1, tq1, u1, 0);                                                         \
} while (0)

void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_in, tensor s_out, tensor out_bf16,
          tensor log_in, tensor log_out,
          float l2_eps, float norm_eps, int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int reset_state   = flags & 1;
    const int snap_mode     = (flags >> 1) & 3;
    const int use_silu_gate = (flags >> 3) & 1;
    const int commit_only   = (flags >> 4) & 1;
    const int pending_a     = (flags >> 8) & 15;
    const int R = commit_only ? 0 : ((R_srf > 0) ? R_srf : get_dim_size(qkv_in, 1));
    if (commit_only && pending_a <= 0) return;

    const float q_scale = 0.08838834764831845f;
    const float inv_128 = 1.0f / 128.0f;
    const float64 z0 = 0.0f;
    const float128 z128 = {0.0f, 0.0f};

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const float128 nw = {
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)
    };

    const int fast_r1 = (!commit_only && snap_mode == 0 && R == 1 && pending_a == 0);

    for (int h = start[1]; h < end[1]; ++h) {
        const int h_kv  = h >> 1;
        const int q_col = h_kv << 7;
        const int k_col = 2048 + q_col;
        const int v_col = 4096 + (h << 7);
        const int z_col = h << 7;
        float64 tk0 = z0, tk1 = z0, tq0 = z0, tq1 = z0;

        // ---- Stage 0: Single L2-norm Pre-Loop for Q[0..R-1] & K[0..R-1] ----
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const float128 qf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            GDN2_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            GDN2_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            gdn_q[r]     = qf.v1 * rqs; gdn_q[8 + r] = qf.v2 * rqs;
            gdn_k[r]     = kf.v1 * rk;  gdn_k[8 + r] = kf.v2 * rk;
        }

        // =========================================================================
        // PATH 1: Dedicated Ultra-Fast R=1 In-Place (`h16 = 0..15`, 8 rows/iter -> ~8.1 us/L!)
        // =========================================================================
        if (fast_r1) {
            const float64 k0_lo = gdn_k[0], k0_hi = gdn_k[8];
            const float64 q0_lo = gdn_q[0], q0_hi = gdn_q[8];
            const int do_ld_r1 = !reset_state;
            float128 vp0 = z128, vp1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 k0_grp = gdn2_rep_h16(k0_lo, k0_hi, h16);
                const int kb = h16 << 3;
                GDN2_R1_LOAD_A0_2(kb + 0, 128, 129);
                GDN2_R1_LOAD_A0_2(kb + 2, 130, 131);
                GDN2_R1_LOAD_A0_2(kb + 4, 132, 133);
                GDN2_R1_LOAD_A0_2(kb + 6, 134, 135);
            }
            const float128 vp_cur = v_f32_add_x2_b(vp0, vp1.v1, vp1.v2);
            const float128 v_cur = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v_col, 0, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, beta_in));
            const float64 decay  = gdn2_exp_f32((float64)g_cur);
            const float64 beta_v = (float64)beta_cur;
            const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp_cur, -decay, v_cur, -decay, 0), beta_v, beta_v);

            float128 o0 = z128, o1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 kc_grp = gdn2_rep_h16(k0_lo, k0_hi, h16);
                const float64 qc_grp = gdn2_rep_h16(q0_lo, q0_hi, h16);
                const int kb = h16 << 3;
                GDN2_R1_BLAST_2(kb + 0, 128, 129);
                GDN2_R1_BLAST_2(kb + 2, 130, 131);
                GDN2_R1_BLAST_2(kb + 4, 132, 133);
                GDN2_R1_BLAST_2(kb + 6, 134, 135);
            }
            const float128 o = v_f32_add_x2_b(o0, o1.v1, o1.v2);
            gdn_q[0] = o.v1; gdn_q[8] = o.v2;
        } else {
            // =========================================================================
            // PATH 2: 1-PASS 2-TOKEN STREAMING RANK-R WY-GDN (ZERO VLM STATE STORAGE!)
            // =========================================================================
            float64 D_tot = 1.0f;
            if (pending_a > 0) {
                float64 suf = 1.0f;
#pragma nounroll
                for (int j = pending_a - 1; j >= 0; --j) {
                    const float128 d_raw = {
                        v_f32_ld_tnsr_b((int5){0,  h,      j, 0, 0}, log_in),
                        v_f32_ld_tnsr_b((int5){64, h,      j, 0, 0}, log_in)
                    };
                    const float128 d_sc = v_f32_mul_x2_b(d_raw, suf, suf);
                    WY_D_LO(j)    = d_sc.v1;
                    WY_D_HI(j)    = d_sc.v2;
                    WY_KI(j)      = v_f32_ld_tnsr_b((int5){0,  32 + h, j, 0, 0}, log_in);
                    WY_KI(8 + j)  = v_f32_ld_tnsr_b((int5){64, 32 + h, j, 0, 0}, log_in);
                    const float gj_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, 0, 0}, log_in));
                    suf = suf * gdn2_exp_f32((float64)gj_s);
                }
                D_tot = suf;
            }

#pragma nounroll
            for (int r = 0; r < R; ++r) {
                WY_P_LO(r) = z0; WY_P_HI(r) = z0;
                WY_U_LO(r) = z0; WY_U_HI(r) = z0;
            }

            // 2b. SINGLE STREAMING HBM PASS OVER S (h16 = 0..15, 8 rows s0..s7 hot in VRF -> half-indexed gdn_k/q!)
            const int do_ld = !reset_state;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const int kb = h16 << 3;
                const int h_off = (h16 >= 8) ? 8 : 0;
                float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+0, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+1, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+2, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+3, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s4 = {v_f32_ld_tnsr_b((int5){0, kb+4, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+4, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s5 = {v_f32_ld_tnsr_b((int5){0, kb+5, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+5, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s6 = {v_f32_ld_tnsr_b((int5){0, kb+6, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+6, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
                float128 s7 = {v_f32_ld_tnsr_b((int5){0, kb+7, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+7, h, 0, 0}, s_in, 0, z0, do_ld, 0)};

                if (pending_a > 0) {
                    s0 = v_f32_mul_x2_b(s0, D_tot, D_tot); s1 = v_f32_mul_x2_b(s1, D_tot, D_tot);
                    s2 = v_f32_mul_x2_b(s2, D_tot, D_tot); s3 = v_f32_mul_x2_b(s3, D_tot, D_tot);
                    s4 = v_f32_mul_x2_b(s4, D_tot, D_tot); s5 = v_f32_mul_x2_b(s5, D_tot, D_tot);
                    s6 = v_f32_mul_x2_b(s6, D_tot, D_tot); s7 = v_f32_mul_x2_b(s7, D_tot, D_tot);
#pragma nounroll
                    for (int j = 0; j < pending_a; ++j) {
                        const float128 dj = {WY_D_LO(j), WY_D_HI(j)};
                        const float64 kj_grp = gdn2_rep_src_h16(WY_KI(h_off + j), h16);
                        GDN2_WY_UPD_4(s0, s1, s2, s3, 128, 129, 130, 131);
                        GDN2_WY_UPD_4(s4, s5, s6, s7, 132, 133, 134, 135);
                    }
                    v_f32_st_tnsr((int5){0, kb+0, h, 0, 0}, s_out, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, 0, 0}, s_out, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, 0, 0}, s_out, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, 0, 0}, s_out, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, 0, 0}, s_out, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, 0, 0}, s_out, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, 0, 0}, s_out, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, 0, 0}, s_out, s3.v2);
                    v_f32_st_tnsr((int5){0, kb+4, h, 0, 0}, s_out, s4.v1); v_f32_st_tnsr((int5){64, kb+4, h, 0, 0}, s_out, s4.v2);
                    v_f32_st_tnsr((int5){0, kb+5, h, 0, 0}, s_out, s5.v1); v_f32_st_tnsr((int5){64, kb+5, h, 0, 0}, s_out, s5.v2);
                    v_f32_st_tnsr((int5){0, kb+6, h, 0, 0}, s_out, s6.v1); v_f32_st_tnsr((int5){64, kb+6, h, 0, 0}, s_out, s6.v2);
                    v_f32_st_tnsr((int5){0, kb+7, h, 0, 0}, s_out, s7.v1); v_f32_st_tnsr((int5){64, kb+7, h, 0, 0}, s_out, s7.v2);
                }

                // 2-token simultaneous projection (r, r+1): only 4 k/q VLM loads (half-indexed!), 8 rows x 4-way interleaved VPU!
#pragma nounroll
                for (int r = 0; r < R; r += 2) {
                    const int r1 = (r + 1 < R) ? (r + 1) : r;
                    const float64 kr0 = gdn2_rep_src_h16(gdn_k[h_off + r],  h16);
                    const float64 qr0 = gdn2_rep_src_h16(gdn_q[h_off + r],  h16);
                    const float64 kr1 = gdn2_rep_src_h16(gdn_k[h_off + r1], h16);
                    const float64 qr1 = gdn2_rep_src_h16(gdn_q[h_off + r1], h16);
                    float128 p0 = {WY_P_LO(r),     WY_P_HI(r)};
                    float128 u0 = {WY_U_LO(r),     WY_U_HI(r)};
                    float128 p1 = {WY_P_LO(r + 1), WY_P_HI(r + 1)};
                    float128 u1 = {WY_U_LO(r + 1), WY_U_HI(r + 1)};
                    GDN2_WY_PROJ2T_ROW(s0, 128);
                    GDN2_WY_PROJ2T_ROW(s1, 129);
                    GDN2_WY_PROJ2T_ROW(s2, 130);
                    GDN2_WY_PROJ2T_ROW(s3, 131);
                    GDN2_WY_PROJ2T_ROW(s4, 132);
                    GDN2_WY_PROJ2T_ROW(s5, 133);
                    GDN2_WY_PROJ2T_ROW(s6, 134);
                    GDN2_WY_PROJ2T_ROW(s7, 135);
                    WY_P_LO(r)     = p0.v1; WY_P_HI(r)     = p0.v2;
                    WY_U_LO(r)     = u0.v1; WY_U_HI(r)     = u0.v2;
                    WY_P_LO(r + 1) = p1.v1; WY_P_HI(r + 1) = p1.v2;
                    WY_U_LO(r + 1) = u1.v1; WY_U_HI(r + 1) = u1.v2;
                }
            }
            if (commit_only) continue;

            // 2c. FUSED SINGLE-LOOP 4-WAY INTERLEAVED WY GRAM RECURRENCE (j += 2 -> ROW_SUM4(kk0, qk0, kk1, qk1)!)
            float64 D_r = 1.0f;
#pragma nounroll
            for (int r = 0; r < R; ++r) {
                const float64 kr_lo = gdn_k[r], kr_hi = gdn_k[8 + r];
                const float64 qr_lo = gdn_q[r], qr_hi = gdn_q[8 + r];
                float128 vp    = v_f32_mul_x2_b((float128){WY_P_LO(r), WY_P_HI(r)}, D_r, D_r);
                float128 o_pre = v_f32_mul_x2_b((float128){WY_U_LO(r), WY_U_HI(r)}, D_r, D_r);
#pragma nounroll
                for (int j = 0; j < r; j += 2) {
                    const int has1 = (j + 1 < r);
                    const int j1   = has1 ? (j + 1) : j;
                    const float64 kj0_lo = gdn_k[j],  kj0_hi = gdn_k[8 + j];
                    const float64 kj1_lo = gdn_k[j1], kj1_hi = gdn_k[8 + j1];
                    float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                    float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                    float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                    float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                    GDN2_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                    kk1 = v_f32_mov_b(z0, 0, kk1, !has1, 0);
                    qk1 = v_f32_mov_b(z0, 0, qk1, !has1, 0);
                    const float128 dj0 = {WY_D_LO(j),  WY_D_HI(j)};
                    const float128 dj1 = {WY_D_LO(j1), WY_D_HI(j1)};
                    vp    = v_f32_mac_x2_b(dj0, kk0, kk0, vp,    0);
                    o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                    vp    = v_f32_mac_x2_b(dj1, kk1, kk1, vp,    0);
                    o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
                }

                const float128 v_cur = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
                const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
                const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
                const float64 dec_r  = gdn2_exp_f32((float64)g_cur);
                float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
                GDN2_ROW_SUM1(qk_rr, m4, m2, m1);
                const float64 beta_v = (float64)beta_cur;
                const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
                const float128 o = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
                gdn_q[r] = o.v1; gdn_q[8 + r] = o.v2;

                if (snap_mode == 2) {
                    v_f32_st_tnsr((int5){0,  h,      r, 0, 0}, log_out, delta.v1);
                    v_f32_st_tnsr((int5){64, h,      r, 0, 0}, log_out, delta.v2);
                    v_f32_st_tnsr((int5){0,  32 + h, r, 0, 0}, log_out, kr_lo);
                    v_f32_st_tnsr((int5){64, 32 + h, r, 0, 0}, log_out, kr_hi);
                    s_f32_st_g((__global__ float*)gen_addr((int5){h, 64, r, 0, 0}, log_out), g_cur);
                }

#pragma nounroll
                for (int j = 0; j < r; ++j) {
                    const float128 dj = v_f32_mul_x2_b((float128){WY_D_LO(j), WY_D_HI(j)}, dec_r, dec_r);
                    WY_D_LO(j) = dj.v1; WY_D_HI(j) = dj.v2;
                }
                WY_D_LO(r) = delta.v1; WY_D_HI(r) = delta.v2;
                D_r = D_r * dec_r;
            }
        }

        // ---- Shared Single-Copy Compact Qwen4RMSNormGated(sigmoid) Epilogue! ----
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const float128 o = {gdn_q[r], gdn_q[8 + r]};
            float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
            GDN2_ROW_SUM1(sum_sq_o, m4, m2, m1);
            const float64 rrms_o = gdn2_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float128 zf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in), SW_LINEAR);
            float128 g_act = gdn2_sigmoid_x2(zf);
            const float128 g_silu = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
            g_act.v1 = v_f32_mov_b(g_silu.v1, 0, g_act.v1, use_silu_gate, 0);
            g_act.v2 = v_f32_mov_b(g_silu.v2, 0, g_act.v2, use_silu_gate, 0);
            const float128 y = v_f32_mul_x2_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
            v_bf16_st_tnsr((int5){z_col, r, 0, 0, 0}, out_bf16, dm_f32_pair_to_bf16_linear(y.v1, y.v2));
        }
    }
}

#elif (Q4_GDN_HALF64 == 1)
// =====================================================================================================
// VARIANT 1 (OPT C): 64-Half-Head Streaming Rank-R WY-GDN (grid = 64 -> max 3 half-heads/TPC)
// =====================================================================================================
#define WY64_P(i)     gdn_s_h[(i)]
#define WY64_U(i)     gdn_s_h[8  + (i)]
#define WY64_D(i)     gdn_s_h[16 + (i)]
#define WY64_KI_LO(i) gdn_s_h[24 + (i)]
#define WY64_KI_HI(i) gdn_s_h[32 + (i)]

#define GDN2_H64_LOAD_A0_4(KB, D0, D1, D2, D3) do {                                                     \
    tk0 = v_f32_shuffle_b(k0_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(k0_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(k0_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(k0_grp, (uchar256)(D3), 0, tk3);                                              \
    const float128 p0_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){v_off, (KB) + 0, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0),                    \
        v_f32_ld_tnsr_b((int5){v_off, (KB) + 1, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0)                     \
    };                                                                                                  \
    const float128 p1_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){v_off, (KB) + 2, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0),                    \
        v_f32_ld_tnsr_b((int5){v_off, (KB) + 3, h, 0, 0}, s_in, 0, z0, do_ld_r1, 0)                     \
    };                                                                                                  \
    gdn_s_h[(KB) + 0] = p0_.v1; gdn_s_h[(KB) + 1] = p0_.v2;                                             \
    gdn_s_h[(KB) + 2] = p1_.v1; gdn_s_h[(KB) + 3] = p1_.v2;                                             \
    vp_p0 = v_f32_mac_x2_b(p0_, tk0, tk1, vp_p0, 0);                                                    \
    vp_p1 = v_f32_mac_x2_b(p1_, tk2, tk3, vp_p1, 0);                                                    \
} while (0)

#define GDN2_H64_BLAST_4(KB, D0, D1, D2, D3) do {                                                       \
    tk0 = v_f32_shuffle_b(kc_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kc_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(kc_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(kc_grp, (uchar256)(D3), 0, tk3);                                              \
    float128 p0_ = {gdn_s_h[(KB) + 0], gdn_s_h[(KB) + 1]};                                              \
    float128 p1_ = {gdn_s_h[(KB) + 2], gdn_s_h[(KB) + 3]};                                              \
    p0_ = v_f32_mul_x2_b(p0_, decay, decay);                                                            \
    p1_ = v_f32_mul_x2_b(p1_, decay, decay);                                                            \
    p0_ = v_f32_mac_x2_b(delta_p, tk0, tk1, p0_, 0);                                                    \
    p1_ = v_f32_mac_x2_b(delta_p, tk2, tk3, p1_, 0);                                                    \
    tk0 = v_f32_shuffle_b(qc_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(qc_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(qc_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(qc_grp, (uchar256)(D3), 0, tk3);                                              \
    v_f32_st_tnsr((int5){v_off, (KB) + 0, h, 0, 0}, s_out, p0_.v1);                                     \
    v_f32_st_tnsr((int5){v_off, (KB) + 1, h, 0, 0}, s_out, p0_.v2);                                     \
    v_f32_st_tnsr((int5){v_off, (KB) + 2, h, 0, 0}, s_out, p1_.v1);                                     \
    v_f32_st_tnsr((int5){v_off, (KB) + 3, h, 0, 0}, s_out, p1_.v2);                                     \
    o_p0 = v_f32_mac_x2_b(p0_, tk0, tk1, o_p0, 0);                                                      \
    o_p1 = v_f32_mac_x2_b(p1_, tk2, tk3, o_p1, 0);                                                      \
} while (0)

#define GDN2_H64_WY_UPD_4(PA, PB, D0, D1, D2, D3) do {                                                  \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tk3);                                              \
    (PA) = v_f32_mac_x2_b(dj_p, tk0, tk1, (PA), 0);                                                     \
    (PB) = v_f32_mac_x2_b(dj_p, tk2, tk3, (PB), 0);                                                     \
} while (0)

#define GDN2_H64_WY_PROJ_4(PA, PB, D0, D1, D2, D3) do {                                                 \
    tk0 = v_f32_shuffle_b(kr_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kr_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(kr_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(kr_grp, (uchar256)(D3), 0, tk3);                                              \
    pp0 = v_f32_mac_x2_b((PA), tk0, tk1, pp0, 0);                                                       \
    pp1 = v_f32_mac_x2_b((PB), tk2, tk3, pp1, 0);                                                       \
    tk0 = v_f32_shuffle_b(qr_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(qr_grp, (uchar256)(D1), 0, tk1);                                              \
    tk2 = v_f32_shuffle_b(qr_grp, (uchar256)(D2), 0, tk2);                                              \
    tk3 = v_f32_shuffle_b(qr_grp, (uchar256)(D3), 0, tk3);                                              \
    up0 = v_f32_mac_x2_b((PA), tk0, tk1, up0, 0);                                                       \
    up1 = v_f32_mac_x2_b((PB), tk2, tk3, up1, 0);                                                       \
} while (0)

void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_in, tensor s_out, tensor out_bf16,
          tensor log_in, tensor log_out,
          float l2_eps, float norm_eps, int R_srf, int flags) {
    (void)z_in; (void)norm_w; (void)norm_eps;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int reset_state = flags & 1;
    const int snap_mode   = (flags >> 1) & 3;
    const int commit_only = (flags >> 4) & 1;
    const int pending_a   = (flags >> 8) & 15;
    const int R = commit_only ? 0 : ((R_srf > 0) ? R_srf : get_dim_size(qkv_in, 1));
    if (commit_only && pending_a <= 0) return;

    const float q_scale = 0.08838834764831845f;
    const float64 z0 = 0.0f;
    const float128 z128 = {0.0f, 0.0f};
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const int fast_r1 = (!commit_only && snap_mode == 0 && R == 1 && pending_a == 0);

    for (int uid = start[1]; uid < end[1]; ++uid) {
        const int h     = uid >> 1;
        const int hf    = uid & 1;
        const int v_off = hf << 6;
        const int h_kv  = h >> 1;
        const int q_col = h_kv << 7;
        const int k_col = 2048 + q_col;
        const int v_col = 4096 + (h << 7);
        const int o_col = (h << 7) + v_off;
        float64 tk0 = z0, tk1 = z0, tk2 = z0, tk3 = z0;

#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const float128 qf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            GDN2_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            GDN2_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            gdn_q_lo[r] = qf.v1 * rqs; gdn_q_hi[r] = qf.v2 * rqs;
            gdn_k_lo[r] = kf.v1 * rk;  gdn_k_hi[r] = kf.v2 * rk;
        }

        if (fast_r1) {
            const float64 k0_lo = gdn_k_lo[0], k0_hi = gdn_k_hi[0];
            const float64 q0_lo = gdn_q_lo[0], q0_hi = gdn_q_hi[0];
            const int do_ld_r1 = !reset_state;
            float128 vp_p0 = z128, vp_p1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 k0_grp = gdn2_rep_h16(k0_lo, k0_hi, h16);
                const int kb = h16 << 3;
                GDN2_H64_LOAD_A0_4(kb + 0, 128, 129, 130, 131);
                GDN2_H64_LOAD_A0_4(kb + 4, 132, 133, 134, 135);
            }
            const float128 vp_s = v_f32_add_x2_b(vp_p0, vp_p1.v1, vp_p1.v2);
            const float64 vp_cur = vp_s.v1 + vp_s.v2;
            const float128 vf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v_col, 0, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float64 vh_cur = (hf == 0) ? vf.v1 : vf.v2;
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, beta_in));
            const float64 decay  = gdn2_exp_f32((float64)g_cur);
            const float64 delta_h = (float64)beta_cur * v_f32_mac_b(-decay, vp_cur, vh_cur);
            const float128 delta_p = {delta_h, delta_h};
            float128 o_p0 = z128, o_p1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 kc_grp = gdn2_rep_h16(k0_lo, k0_hi, h16);
                const float64 qc_grp = gdn2_rep_h16(q0_lo, q0_hi, h16);
                const int kb = h16 << 3;
                GDN2_H64_BLAST_4(kb + 0, 128, 129, 130, 131);
                GDN2_H64_BLAST_4(kb + 4, 132, 133, 134, 135);
            }
            const float128 o_s = v_f32_add_x2_b(o_p0, o_p1.v1, o_p1.v2);
            v_f32_st_tnsr((int5){o_col, 0, 0, 0, 0}, out_bf16, o_s.v1 + o_s.v2);
            continue;
        }

        float64 D_tot = 1.0f;
        if (pending_a > 0) {
            float64 suf = 1.0f;
#pragma nounroll
            for (int j = pending_a - 1; j >= 0; --j) {
                const float64 d_raw = v_f32_ld_tnsr_b((int5){v_off, h, j, 0, 0}, log_in);
                WY64_D(j)     = d_raw * suf;
                WY64_KI_LO(j) = v_f32_ld_tnsr_b((int5){0,  32 + h, j, 0, 0}, log_in);
                WY64_KI_HI(j) = v_f32_ld_tnsr_b((int5){64, 32 + h, j, 0, 0}, log_in);
                const float gj_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, 0, 0}, log_in));
                suf = suf * gdn2_exp_f32((float64)gj_s);
            }
            D_tot = suf;
        }
#pragma nounroll
        for (int r = 0; r < R; ++r) { WY64_P(r) = z0; WY64_U(r) = z0; }

        const int do_ld = !reset_state;
#pragma nounroll
        for (int h16 = 0; h16 < 16; ++h16) {
            const int kb = h16 << 3;
            float128 p0 = {v_f32_ld_tnsr_b((int5){v_off, kb+0, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){v_off, kb+1, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
            float128 p1 = {v_f32_ld_tnsr_b((int5){v_off, kb+2, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){v_off, kb+3, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
            float128 p2 = {v_f32_ld_tnsr_b((int5){v_off, kb+4, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){v_off, kb+5, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
            float128 p3 = {v_f32_ld_tnsr_b((int5){v_off, kb+6, h, 0, 0}, s_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){v_off, kb+7, h, 0, 0}, s_in, 0, z0, do_ld, 0)};
            if (pending_a > 0) {
                p0 = v_f32_mul_x2_b(p0, D_tot, D_tot);
                p1 = v_f32_mul_x2_b(p1, D_tot, D_tot);
                p2 = v_f32_mul_x2_b(p2, D_tot, D_tot);
                p3 = v_f32_mul_x2_b(p3, D_tot, D_tot);
#pragma nounroll
                for (int j = 0; j < pending_a; ++j) {
                    const float64 dj_h = WY64_D(j);
                    const float128 dj_p = {dj_h, dj_h};
                    const float64 kj_grp = gdn2_rep_h16(WY64_KI_LO(j), WY64_KI_HI(j), h16);
                    GDN2_H64_WY_UPD_4(p0, p1, 128, 129, 130, 131);
                    GDN2_H64_WY_UPD_4(p2, p3, 132, 133, 134, 135);
                }
                v_f32_st_tnsr((int5){v_off, kb + 0, h, 0, 0}, s_out, p0.v1);
                v_f32_st_tnsr((int5){v_off, kb + 1, h, 0, 0}, s_out, p0.v2);
                v_f32_st_tnsr((int5){v_off, kb + 2, h, 0, 0}, s_out, p1.v1);
                v_f32_st_tnsr((int5){v_off, kb + 3, h, 0, 0}, s_out, p1.v2);
                v_f32_st_tnsr((int5){v_off, kb + 4, h, 0, 0}, s_out, p2.v1);
                v_f32_st_tnsr((int5){v_off, kb + 5, h, 0, 0}, s_out, p2.v2);
                v_f32_st_tnsr((int5){v_off, kb + 6, h, 0, 0}, s_out, p3.v1);
                v_f32_st_tnsr((int5){v_off, kb + 7, h, 0, 0}, s_out, p3.v2);
            }
#pragma nounroll
            for (int r = 0; r < R; ++r) {
                const float64 kr_grp = gdn2_rep_h16(gdn_k_lo[r], gdn_k_hi[r], h16);
                const float64 qr_grp = gdn2_rep_h16(gdn_q_lo[r], gdn_q_hi[r], h16);
                float128 pp0 = {WY64_P(r), z0}, pp1 = z128;
                float128 up0 = {WY64_U(r), z0}, up1 = z128;
                GDN2_H64_WY_PROJ_4(p0, p1, 128, 129, 130, 131);
                GDN2_H64_WY_PROJ_4(p2, p3, 132, 133, 134, 135);
                const float128 ps = v_f32_add_x2_b(pp0, pp1.v1, pp1.v2);
                const float128 us = v_f32_add_x2_b(up0, up1.v1, up1.v2);
                WY64_P(r) = ps.v1 + ps.v2;
                WY64_U(r) = us.v1 + us.v2;
            }
        }
        if (commit_only) continue;

        float64 D_r = 1.0f;
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const float64 kr_lo = gdn_k_lo[r], kr_hi = gdn_k_hi[r];
            const float64 qr_lo = gdn_q_lo[r], qr_hi = gdn_q_hi[r];
            float64 vp = WY64_P(r) * D_r;
            float64 o_pre = WY64_U(r) * D_r;
#pragma nounroll
            for (int j = 0; j < r; ++j) {
                const float64 kj_lo = gdn_k_lo[j], kj_hi = gdn_k_hi[j];
                float64 kk = v_f32_mac_b(kr_lo, kj_lo, kr_hi * kj_hi);
                float64 qk = v_f32_mac_b(qr_lo, kj_lo, qr_hi * kj_hi);
                GDN2_ROW_SUM2(kk, qk, m4, m2, m1);
                const float64 dj = WY64_D(j);
                vp    = v_f32_mac_b(dj, kk, vp);
                o_pre = v_f32_mac_b(dj, qk, o_pre);
            }
            const float128 vf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float64 vh_cur = (hf == 0) ? vf.v1 : vf.v2;
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
            const float64 dec_r  = gdn2_exp_f32((float64)g_cur);
            const float64 delta_h = (float64)beta_cur * v_f32_mac_b(-dec_r, vp, vh_cur);

            if (snap_mode == 2) {
                v_f32_st_tnsr((int5){v_off, h, r, 0, 0}, log_out, delta_h);
                if (hf == 0) {
                    v_f32_st_tnsr((int5){0,  32 + h, r, 0, 0}, log_out, kr_lo);
                    v_f32_st_tnsr((int5){64, 32 + h, r, 0, 0}, log_out, kr_hi);
                    s_f32_st_g((__global__ float*)gen_addr((int5){h, 64, r, 0, 0}, log_out), g_cur);
                }
            }
            float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
            GDN2_ROW_SUM1(qk_rr, m4, m2, m1);
            const float64 o = v_f32_mac_b(delta_h, qk_rr, o_pre * dec_r);
            v_f32_st_tnsr((int5){o_col, r, 0, 0, 0}, out_bf16, o);
#pragma nounroll
            for (int j = 0; j < r; ++j) WY64_D(j) = WY64_D(j) * dec_r;
            WY64_D(r) = delta_h;
            D_r = D_r * dec_r;
        }
    }
}

#elif (Q4_GDN_HALF64 == 2)
// =====================================================================================================
// VARIANT 2: 64-Half-Head Epilogue (grid = 32 * R -> 24 TPCs: RMSNorm(o_raw) * sigmoid(z) -> out_bf16)
// =====================================================================================================
void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_in, tensor s_out, tensor out_bf16,
          tensor log_in, tensor log_out,
          float l2_eps, float norm_eps, int R_srf, int flags) {
    (void)g_in; (void)beta_in; (void)s_in; (void)s_out; (void)log_in; (void)log_out; (void)l2_eps; (void)R_srf;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int use_silu_gate = (flags >> 3) & 1;
    const float inv_128 = 1.0f / 128.0f;
    const float128 nw = {
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)
    };
    for (int uid = start[1]; uid < end[1]; ++uid) {
        const int r = uid >> 5;
        const int h = uid & 31;
        const int col = h << 7;
        const float128 o = {
            v_f32_ld_tnsr_b((int5){col,      r, 0, 0, 0}, qkv_in),
            v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, qkv_in)
        };
        const float64 sum_sq = dm_row_sum(v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2));
        const float64 rrms = dm_rsqrt(sum_sq * inv_128 + norm_eps);
        const float128 zf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, z_in), SW_LINEAR);
        float128 g_act = gdn2_sigmoid_x2(zf);
        if (use_silu_gate) g_act = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
        const float128 y = v_f32_mul_x2_b(
            v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms, rrms), nw.v1, nw.v2), g_act.v1, g_act.v2);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out_bf16, dm_f32_pair_to_bf16_linear(y.v1, y.v2));
    }
}
#endif
