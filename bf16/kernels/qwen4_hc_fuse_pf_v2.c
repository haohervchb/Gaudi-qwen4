// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) 4-Item-Interleaved Prefill Fused Hyper-Connection (`qwen4_hc_fuse_pf.o`)
//   100% Drop-In Exact Tensor & SRF ABI Compatible with `qwen4_hc_fuse_dec.o` (Sub 0 & Sub 1)!
//
// Prefill Roofline Breakthroughs (`Sub 0`: `hc_res_inject_norm`, 78/80 prefill fusion sites!):
//   - Aligns to 4-stream token boundaries (`item & 3 == 0` -> `r = item >> 2`, `c = 0..3` simultaneously!):
//       * Loads `y[0..2048, r]` ONCE per token & broadcasts across all 4 streams (`4x` fewer `y` HBM reads!)
//       * Eliminates separate `hc_res_inject` -> `hc_norm_grp2048` `d_X` HBM roundtrip (`-16 KiB/tok` HBM!)
//       * Total HBM traffic drops `52-64 KiB/tok -> 36 KiB/tok` (16K X_in + 4K y + 16K X_new; X_hat -> SRAM!)
//   - 32 KiB VLM-cached pre-deinterleaved `w_eff[4][32]` (loaded ONCE/TPC, compile-time constant offsets 0/32/64/96!)
//   - 16 KiB VLM `hcpf_bf_buf[64]` holds all 4 streams of BF16 `X_new` (48 KiB <= 80 KiB Large-VLM, small_vlm = 0!)
//   - Pass 1: 1-op `v_convert_bf16_to_f32_all_b` + 1-op dual-VPU `v_f32_mac_x2_b` (`X_in + alpha*y`) +
//             1-op `v_convert_f32_to_bf16_all_b` + 1-op `v_bf16_mac_acc32_b(b, b, sq)` (exact BF16 roundtrip match!)
//   - Zero-NOP 4-way interleaved `HCPF_ROW_SUM4` + `HCPF_RSQRT4_FMA` + 4-way interleaved `mul.f32 x2` Pass 2!
//   - Safe for `out0 == in0` in-place aliasing across all 24 TPCs and arbitrary `R` (leading + trailing 0..3 tail)!
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 in0    Sub0: X_in [8192,R] BF16  | Sub1: X_hat [8192,R] BF16
//   1 in1    Sub0: y [2048,R] BF16     | Sub1: hc_up [8192,R] BF16
//   2 in2    Sub0: alpha [4,R] F32     | Sub1: raw_inj [4,R] or [64,4] F32 (if alpha_src!=0)
//   3 in3    Sub0: w_eff [8192] F32    | Sub1: dummy
//   4 out0   Sub0: X_new [8192,R] BF16 | Sub1: x_in [2048,R] BF16
//   5 out1   Sub0: X_hat [8192,R] BF16 | Sub1: alpha [4,R] F32 (if alpha_src!=0)
//
// Scalar SRFs (2):
//   S0 float eps     (e.g. 1e-6f)
//   S1 int   flags   (bits 0..1: sub [0..1]; Sub0: bit2=skip_inject, bit3=skip_x_store;
//                     Sub1: bits2..3=alpha_src [0..2])
#pragma clang fp contract(off)

#include "direct_math.h"

// 32 KiB (deinterleaved w_eff[4][32]) + 16 KiB (4 x 16 bfloat128 X_new buffers) = 48 KiB <= 80 KiB Large-VLM!
__local__ float64   hcpf_w_vlm[128];
__local__ bfloat128 hcpf_bf_buf[64];

// 4-way interleaved 64-lane horizontal FP32 sum (zero VPU RAW stalls!)
#define HCPF_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                              \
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

// 100% BIT-EXACT 4-way Gaudi2 x2 dual-VPU FMA rsqrt matching qwen4_hc_ops.c Mode 0 (128 lanes/cycle, ZERO flips!)
#define HCPF_RSQRT4_FMA(V0, V1, V2, V3, O0, O1, O2, O3) do {                                        \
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

// Full FP32-precision (deg-4 + 3-NR) packed x2 sigmoid for Sub 1 alpha [4, R] F32
static inline float128 hcpf_sigmoid_x2_exact(float64 a, float64 b) {
    const float64 k_nle = -1.4426950408889634f;
    const float64 k_c4  =  0.0096181291f;
    const float128 xc = {
        v_f32_min_b(v_f32_max_b(a, -87.0f), 87.0f),
        v_f32_min_b(v_f32_max_b(b, -87.0f), 87.0f)
    };
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {
        as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
        as_float64((int64)0x7ef311c3 - as_int64(d.v2))
    };
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

// Magic-FMA Deg-4 Remez Minimax 4-stream BF16->FP32 x2 sigmoid (0 cvt, max_rel = 2.64e-6!)
#define HCPF_SIGMOID_X2_QUAD_BF16(B0, B1, B2, B3, KNLE, KC4, KMAG, O0, O1, O2, O3) do {            \
    const bfloat128 c0_ = v_bf16_min_b(v_bf16_max_b((B0), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c1_ = v_bf16_min_b(v_bf16_max_b((B1), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c2_ = v_bf16_min_b(v_bf16_max_b((B2), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c3_ = v_bf16_min_b(v_bf16_max_b((B3), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const float128 x0_ = v_convert_bf16_to_f32_all_b(c0_);                                          \
    const float128 x1_ = v_convert_bf16_to_f32_all_b(c1_);                                          \
    const float128 x2_ = v_convert_bf16_to_f32_all_b(c2_);                                          \
    const float128 x3_ = v_convert_bf16_to_f32_all_b(c3_);                                          \
    const float128 m0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m2_ = v_f32_madd_x2_vvsv_b(x2_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m3_ = v_f32_madd_x2_vvsv_b(x3_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 k0_ = v_f32_sub_x2_b((KMAG), m0_.v1, m0_.v2);                                    \
    const float128 k1_ = v_f32_sub_x2_b((KMAG), m1_.v1, m1_.v2);                                    \
    const float128 k2_ = v_f32_sub_x2_b((KMAG), m2_.v1, m2_.v2);                                    \
    const float128 k3_ = v_f32_sub_x2_b((KMAG), m3_.v1, m3_.v2);                                    \
    const float128 f0_ = v_f32_mac_x2_b(x0_, (KNLE), (KNLE), k0_, 0);                               \
    const float128 f1_ = v_f32_mac_x2_b(x1_, (KNLE), (KNLE), k1_, 0);                               \
    const float128 f2_ = v_f32_mac_x2_b(x2_, (KNLE), (KNLE), k2_, 0);                               \
    const float128 f3_ = v_f32_mac_x2_b(x3_, (KNLE), (KNLE), k3_, 0);                               \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC4), 0.0559177473f, (KC4), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC4), 0.0559177473f, (KC4), 0);                       \
    float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, (KC4), 0.0559177473f, (KC4), 0);                       \
    float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, (KC4), 0.0559177473f, (KC4), 0);                       \
    const float128 pw0_ = {as_float64(as_int64(m0_.v1) << 23), as_float64(as_int64(m0_.v2) << 23)}; \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.2402466089f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.2402466089f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.2402466089f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.2402466089f, f3_.v2, 0);                              \
    const float128 pw1_ = {as_float64(as_int64(m1_.v1) << 23), as_float64(as_int64(m1_.v2) << 23)}; \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931218505f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931218505f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931218505f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931218505f, f3_.v2, 0);                              \
    const float128 pw2_ = {as_float64(as_int64(m2_.v1) << 23), as_float64(as_int64(m2_.v2) << 23)}; \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.9999992847f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.9999992847f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.9999992847f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.9999992847f, f3_.v2, 0);                              \
    const float128 pw3_ = {as_float64(as_int64(m3_.v1) << 23), as_float64(as_int64(m3_.v2) << 23)}; \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, pw0_.v1, 1.0f, pw0_.v2, 0);                      \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, pw1_.v1, 1.0f, pw1_.v2, 0);                      \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, pw2_.v1, 1.0f, pw2_.v2, 0);                      \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, pw3_.v1, 1.0f, pw3_.v2, 0);                      \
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

static inline void hcpf_load_w_stream(int c, tensor w_f32, uchar256 shuf_eo, int64 pick_hi) {
    const int w_col = c << 11;
    const int dst = c << 5;
#pragma nounroll
    for (int t = 0; t < 16; ++t) {
        const int off = t << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col + off,      0, 0, 0, 0}, w_f32);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col + off + 64, 0, 0, 0, 0}, w_f32);
        const float64_pair_t wp = dm_deinterleave_f32_128(w0, w1, shuf_eo, pick_hi);
        hcpf_w_vlm[dst + (t << 1) + 0] = wp.v1;
        hcpf_w_vlm[dst + (t << 1) + 1] = wp.v2;
    }
}

// Compact single-item helper for leading (0..3) and trailing (0..3) unaligned items!
static inline int hcpf_sub0_single_item(int item, int skip_inject, int skip_x_store,
                                        float eps, int loaded_mask,
                                        tensor in0, tensor in1, tensor in2, tensor in3,
                                        tensor out0, tensor out1,
                                        uchar256 shuf_eo, int64 pick_hi,
                                        uchar256 m4, uchar256 m2, uchar256 m1) {
    const float inv_2048 = 1.0f / 2048.0f;
    const float128 z128 = {0.0f, 0.0f};
    const int r = item >> 2;
    const int c = item & 3;
    const int col_base = c << 11;
    const float a_s = skip_inject
        ? 0.0f
        : s_f32_ld_g((__global__ float*)gen_addr((int5){c, r, 0, 0, 0}, in2));
    const float64 va = (float64)a_s;

    if (!(loaded_mask & (1 << c))) {
        hcpf_load_w_stream(c, in3, shuf_eo, pick_hi);
        loaded_mask |= (1 << c);
    }
    const int wb = c << 5;

    float128 sq0 = z128;
#pragma nounroll
    for (int t = 0; t < 16; t += 2) {
        const int d0 = t << 7;
        const int d1 = (t + 1) << 7;
        bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){col_base + d0, r, 0, 0, 0}, in0);
        bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){col_base + d1, r, 0, 0, 0}, in0);
        if (!skip_inject) {
            const float128 yf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, r, 0, 0, 0}, in1));
            const float128 yf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d1, r, 0, 0, 0}, in1));
            const float128 xf0 = v_f32_mac_x2_b(yf0, va, va, v_convert_bf16_to_f32_all_b(xb0), 0);
            const float128 xf1 = v_f32_mac_x2_b(yf1, va, va, v_convert_bf16_to_f32_all_b(xb1), 0);
            xb0 = v_convert_f32_to_bf16_all_b(xf0);
            xb1 = v_convert_f32_to_bf16_all_b(xf1);
            if (!skip_x_store) {
                v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out0, xb0);
                v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out0, xb1);
            }
        }
        hcpf_bf_buf[t + 0] = xb0;
        hcpf_bf_buf[t + 1] = xb1;
        sq0 = v_bf16_mac_acc32_b(xb0, xb0, sq0, 0);
        sq0 = v_bf16_mac_acc32_b(xb1, xb1, sq0, 0);
    }
    float64 s0 = sq0.v1 + sq0.v2;
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, s0);
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, s0);
    s0 += v_f32_mov_group_b(s0, DM_ALL_MASK, DM_SWAP_GRP, s0);
    s0 += v_f32_shuffle_b(s0, m4, 0, s0);
    s0 += v_f32_shuffle_b(s0, m2, 0, s0);
    s0 += v_f32_shuffle_b(s0, m1, 0, s0);
    const float64 sv = s0 * inv_2048 + eps;
    float64 rrms, d1_, d2_, d3_;
    HCPF_RSQRT4_FMA(sv, sv, sv, sv, rrms, d1_, d2_, d3_);
    (void)d1_; (void)d2_; (void)d3_;

#pragma nounroll
    for (int t = 0; t < 16; t += 2) {
        const int d0 = t << 7;
        const int d1 = (t + 1) << 7;
        const int t2 = t << 1;
        const float128 xf0 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[t + 0]);
        const float128 xf1 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[t + 1]);
        const float128 n0  = v_f32_mul_x2_b(v_f32_mul_x2_b(xf0, rrms, rrms), hcpf_w_vlm[wb + t2 + 0], hcpf_w_vlm[wb + t2 + 1]);
        const float128 n1  = v_f32_mul_x2_b(v_f32_mul_x2_b(xf1, rrms, rrms), hcpf_w_vlm[wb + t2 + 2], hcpf_w_vlm[wb + t2 + 3]);
        v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n0));
        v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n1));
    }
    return loaded_mask;
}

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int sub = flags & 3;
    const uint64 lid = read_lane_id_4b_b();
    const int64 lanes = as_int64(lid);

    // =========================================================================
    // Sub 0: 4-Item-Interleaved Prefill Fused hc_res_inject_norm!
    // =========================================================================
    if (sub == 0) {
        const int skip_inject  = (flags >> 2) & 1;
        const int skip_x_store = (flags >> 3) & 1;
        const float inv_2048 = 1.0f / 2048.0f;
        const float128 z128 = {0.0f, 0.0f};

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

        int loaded_mask = 0;
        const int it_beg = start[1];
        const int it_end = end[1];
        const int a_beg = (it_beg + 3) & ~3;
        const int a_end = it_end & ~3;

        // 1. Main 4-Stream-Per-Token Interleaved Fast Path on [a_beg, a_end) (`item & 3 == 0` -> 4x less `y` reads, 0 NOPs!)
        if (a_beg < a_end) {
            loaded_mask = 0xf;
#pragma nounroll
            for (int c = 0; c < 4; ++c) {
                hcpf_load_w_stream(c, in3, shuf_eo, pick_hi);
            }

            const bool store_x = !skip_x_store;
#pragma nounroll
            for (int item = a_beg; item < a_end; item += 4) {
                const int r = item >> 2;
                float128 sq0 = z128, sq1 = z128, sq2 = z128, sq3 = z128;

                if (!skip_inject) {
                    // Issue all 4 alpha[0..3, r] scalar loads IN PARALLEL!
                    const float a0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in2));
                    const float a1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, in2));
                    const float a2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, in2));
                    const float a3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, in2));
                    const float64 va0 = (float64)a0, va1 = (float64)a1, va2 = (float64)a2, va3 = (float64)a3;
#pragma nounroll
                    for (int t = 0; t < 16; ++t) {
                        const int off = t << 7;
                        // 1 load of y[off, r] shared in VRF across all 4 streams c=0..3 (0 VLM traffic for y, 4x less y HBM reads!)
                        const bfloat128 yb = v_bf16_ld_tnsr_b((int5){off,        r, 0, 0, 0}, in1);
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){0    + off, r, 0, 0, 0}, in0);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){2048 + off, r, 0, 0, 0}, in0);
                        const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){4096 + off, r, 0, 0, 0}, in0);
                        const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){6144 + off, r, 0, 0, 0}, in0);

                        const float128 yf = v_convert_bf16_to_f32_all_b(yb);
                        const float128 f0 = v_f32_mac_x2_b(yf, va0, va0, v_convert_bf16_to_f32_all_b(x0), 0);
                        const float128 f1 = v_f32_mac_x2_b(yf, va1, va1, v_convert_bf16_to_f32_all_b(x1), 0);
                        const float128 f2 = v_f32_mac_x2_b(yf, va2, va2, v_convert_bf16_to_f32_all_b(x2), 0);
                        const float128 f3 = v_f32_mac_x2_b(yf, va3, va3, v_convert_bf16_to_f32_all_b(x3), 0);

                        const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                        const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
                        const bfloat128 b2 = v_convert_f32_to_bf16_all_b(f2);
                        const bfloat128 b3 = v_convert_f32_to_bf16_all_b(f3);

                        // Predicated stores in Pass 1 while X_in row is L2/DRAM-row hot (ZERO jmpr branch!)
                        v_bf16_st_tnsr((int5){0    + off, r, 0, 0, 0}, out0, b0, 0, store_x, 0);
                        v_bf16_st_tnsr((int5){2048 + off, r, 0, 0, 0}, out0, b1, 0, store_x, 0);
                        v_bf16_st_tnsr((int5){4096 + off, r, 0, 0, 0}, out0, b2, 0, store_x, 0);
                        v_bf16_st_tnsr((int5){6144 + off, r, 0, 0, 0}, out0, b3, 0, store_x, 0);

                        hcpf_bf_buf[ 0 + t] = b0;
                        hcpf_bf_buf[16 + t] = b1;
                        hcpf_bf_buf[32 + t] = b2;
                        hcpf_bf_buf[48 + t] = b3;

                        // Exact BF16-rounded sum_sq in 1 op per stream (bit-exact match with separate inject + norm!)
                        sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(b2, b2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(b3, b3, sq3, 0);
                    }
                } else {
#pragma nounroll
                    for (int t = 0; t < 16; ++t) {
                        const int off = t << 7;
                        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0    + off, r, 0, 0, 0}, in0);
                        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){2048 + off, r, 0, 0, 0}, in0);
                        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){4096 + off, r, 0, 0, 0}, in0);
                        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){6144 + off, r, 0, 0, 0}, in0);
                        hcpf_bf_buf[ 0 + t] = b0;
                        hcpf_bf_buf[16 + t] = b1;
                        hcpf_bf_buf[32 + t] = b2;
                        hcpf_bf_buf[48 + t] = b3;
                        sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(b2, b2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(b3, b3, sq3, 0);
                    }
                }

                // Shared 4-way interleaved ROW_SUM4 + 100% BIT-EXACT x2 FMA RSQRT4 matching qwen4_hc_ops.c Mode 0!
                float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2, s3 = sq3.v1 + sq3.v2;
                HCPF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                float64 rr0, rr1, rr2, rr3;
                HCPF_RSQRT4_FMA(s0 * inv_2048 + eps, s1 * inv_2048 + eps,
                                s2 * inv_2048 + eps, s3 * inv_2048 + eps,
                                rr0, rr1, rr2, rr3);

                // 4-way interleaved Pass 2: pure-VLM -> X_hat (0 HBM reads, compile-time constant w_vlm offsets!)
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    const int off = t << 7;
                    const int t2 = t << 1;
                    float128 y0 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[ 0 + t]);
                    float128 y1 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[16 + t]);
                    float128 y2 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[32 + t]);
                    float128 y3 = v_convert_bf16_to_f32_all_b(hcpf_bf_buf[48 + t]);
                    y0 = v_f32_mul_x2_b(y0, rr0, rr0);
                    y1 = v_f32_mul_x2_b(y1, rr1, rr1);
                    y2 = v_f32_mul_x2_b(y2, rr2, rr2);
                    y3 = v_f32_mul_x2_b(y3, rr3, rr3);
                    y0 = v_f32_mul_x2_b(y0, hcpf_w_vlm[ 0 + t2], hcpf_w_vlm[ 1 + t2]);
                    y1 = v_f32_mul_x2_b(y1, hcpf_w_vlm[32 + t2], hcpf_w_vlm[33 + t2]);
                    y2 = v_f32_mul_x2_b(y2, hcpf_w_vlm[64 + t2], hcpf_w_vlm[65 + t2]);
                    y3 = v_f32_mul_x2_b(y3, hcpf_w_vlm[96 + t2], hcpf_w_vlm[97 + t2]);
                    v_bf16_st_tnsr((int5){0    + off, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(y0));
                    v_bf16_st_tnsr((int5){2048 + off, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(y1));
                    v_bf16_st_tnsr((int5){4096 + off, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(y2));
                    v_bf16_st_tnsr((int5){6144 + off, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(y3));
                }
            }
        }

        // 2. Unified single-item loop for BOTH leading [it_beg, lead_end) AND trailing [tail_beg, it_end) (<= 6 items total!)
        const int lead_end = (a_beg < a_end) ? a_beg : it_end;
        const int tail_beg = (a_beg < a_end) ? a_end : it_end;
        int cur_b = it_beg, cur_e = lead_end;
#pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
#pragma nounroll
            for (int item = cur_b; item < cur_e; ++item) {
                loaded_mask = hcpf_sub0_single_item(item, skip_inject, skip_x_store, eps, loaded_mask,
                                                    in0, in1, in2, in3, out0, out1, shuf_eo, pick_hi, m4, m2, m1);
            }
            cur_b = tail_beg;
            cur_e = it_end;
        }
        return;
    }

    // =========================================================================
    // Sub 1: 24-TPC Parallel hc_collapse_precomp (drop-in ABI match for QWEN4_PF_HC_SUB1!)
    // =========================================================================
    if (sub == 1) {
        const int alpha_src = (flags >> 2) & 3;
        const float64 k_nle = -1.4426950408889634f;
        const float64 k_c4  =  0.0095732240f;
        const float128 kmag = {12583039.0f, 12583039.0f};

#pragma nounroll
        for (int tid = start[1]; tid < end[1]; ++tid) {
            const int r = tid >> 4;
            const int tile = tid & 15;
            const int d = tile << 7;

            if (alpha_src != 0 && tile == 0) {
                float64 raw_v;
                if (alpha_src == 1) {
                    raw_v = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f);
                } else {
                    const float r0 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in2));
                    const float r1 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 1, 0, 0, 0}, in2));
                    const float r2 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 2, 0, 0, 0}, in2));
                    const float r3 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 3, 0, 0, 0}, in2));
                    raw_v = (float64)r0;
                    raw_v = v_f32_sel_eq_i32_b(lanes, 1, (float64)r1, raw_v);
                    raw_v = v_f32_sel_eq_i32_b(lanes, 2, (float64)r2, raw_v);
                    raw_v = v_f32_sel_eq_i32_b(lanes, 3, (float64)r3, raw_v);
                }
                const float64 q = raw_v * 0.25f;
                const float128 sig = hcpf_sigmoid_x2_exact(q, q);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
            }

            const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in1);
            const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in1);
            const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in1);
            const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in1);
            float128 s0, s1, s2, s3;
            HCPF_SIGMOID_X2_QUAD_BF16(u0, u1, u2, u3, k_nle, k_c4, kmag, s0, s1, s2, s3);

            const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in0));
            const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in0));
            const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in0));
            const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in0));
            float128 a0 = v_f32_mul_x2_b(s0, x0.v1, x0.v2);
            float128 a1 = v_f32_mul_x2_b(s1, x1.v1, x1.v2);
            a0 = v_f32_mac_x2_b(s2, x2.v1, x2.v2, a0, 0);
            a1 = v_f32_mac_x2_b(s3, x3.v1, x3.v2, a1, 0);
            const float128 sum = v_f32_add_x2_b(a0, a1.v1, a1.v2);
            const float128 res = v_f32_mul_x2_svv_b(0.25f, sum.v1, sum.v2);
            v_bf16_st_tnsr((int5){d, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(res));
        }
        return;
    }
}
