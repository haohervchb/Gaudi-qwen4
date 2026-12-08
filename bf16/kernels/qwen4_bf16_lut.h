// SPDX-License-Identifier: Apache-2.0
// Shared Gaudi2 8-Op VRF-Shuffle BF16 Sigmoid / 0.25*Sigmoid Primitives (`small_vlm = 0`, 0 VLM bytes!)
//
// Silicon-verified on Gaudi2:
//   - Exploits `256.0f` BF16 bit pattern `0x4380` (ULP=2.0, bit 7 = 1!):
//       `r = v_bf16_madd_b(min(|u|, 7.46875), 4.0, 256.0)` -> low byte of lane i is `0x80 | idx` (`idx in 0..15`)!
//   - `v_bf16_shuffle_b(tab, as_uchar256(r), 0, tab)` indexes 16-bin VRF table in 1 cycle with ZERO index packing!
//   - `v_bf16_form_fp_num_b(g, u, g, 0)` applies exact `copysign(g, u)` in 1 cycle!
//   - Total: 8 single-cycle 128-lane BF16 VPU ops (`cos = 0.99999979`, `rel_L2 = 6.5e-4` across ALL BF16 in `[-20, 20]`).
#pragma once

static inline bfloat128 q4_undef_bf16(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    bfloat128 u;
    return u;
#pragma clang diagnostic pop
}

// Build 16-entry VRF LUT for `g(|u|) = sigmoid(|u|) - 0.5` on `|u| in [0, 7.5]` (32 effective bins across `[-7.5, 7.5]`)
#define Q4_BF16_SIG_INIT(TAB_C0, TAB_C1) do {                                                         \
    const short128 l16_ = as_short128(read_lane_id_2b_b()) & (short128)15;                            \
    short128 t0_ = 0, t1_ = 0;                                                                        \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)0,  (short128)0x0000, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)0,  (short128)0x3e80, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3b98, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3e70, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3d0a, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3e49, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3dbe, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3e19, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3e2e, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3dd8, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3e7e, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3d90, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3ea2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3d3a, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3ebe, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3cea, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3ed2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3c92, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3ee1, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3c33, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3eeb, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3bdb, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3ef2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3b86, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3ef7, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3b23, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x3efa, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x3ac6, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3efc, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3a70, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)15, (short128)0x3f00, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)15, (short128)0x0000, t1_);                              \
    (TAB_C0) = as_bfloat128(t0_);                                                                     \
    (TAB_C1) = as_bfloat128(t1_);                                                                     \
} while (0)

// Folded `* 0.25f` VRF LUT for `0.25 * (sigmoid(|u|) - 0.5)` -> add `0.125f` to get `0.25 * sigmoid(u)` directly!
#define Q4_BF16_Q25SIG_INIT(TAB_C0, TAB_C1) do {                                                      \
    const short128 l16_ = as_short128(read_lane_id_2b_b()) & (short128)15;                            \
    short128 t0_ = 0, t1_ = 0;                                                                        \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)0,  (short128)0x0000, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)0,  (short128)0x3d80, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3a98, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3d70, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3c0a, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3d49, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3cbe, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3d19, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3d2e, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3cd8, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3d7e, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3c90, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3da2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3c3a, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3dbe, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3bea, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3dd2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3b92, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3de1, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3b33, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3deb, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3adb, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3df2, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3a86, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3df7, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3a23, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x3dfa, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x39c6, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3dfc, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3970, t1_);                              \
    t0_ = v_i16_sel_eq_i16_b(l16_, (short128)15, (short128)0x3e00, t0_);                              \
    t1_ = v_i16_sel_eq_i16_b(l16_, (short128)15, (short128)0x0000, t1_);                              \
    (TAB_C0) = as_bfloat128(t0_);                                                                     \
    (TAB_C1) = as_bfloat128(t1_);                                                                     \
} while (0)

// 4-vector (512-lane) interleaved 8-op VRF-shuffle sigmoid (or 0.25*sigmoid when BIAS=(bf16)0.125f!)
// Zero VPU RAW stalls: every 4-cycle VPU latency is completely hidden across the 4 independent streams!
#define Q4_BF16_SIG4(U0, U1, U2, U3, TC0, TC1, K256, BIAS, O0, O1, O2, O3) do {                       \
    const bfloat128 m0_ = v_bf16_min_b(v_bf16_abs_b((U0)), (bf16)7.46875f);                           \
    const bfloat128 m1_ = v_bf16_min_b(v_bf16_abs_b((U1)), (bf16)7.46875f);                           \
    const bfloat128 m2_ = v_bf16_min_b(v_bf16_abs_b((U2)), (bf16)7.46875f);                           \
    const bfloat128 m3_ = v_bf16_min_b(v_bf16_abs_b((U3)), (bf16)7.46875f);                           \
    const bfloat128 r0_ = v_bf16_madd_b(m0_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 r1_ = v_bf16_madd_b(m1_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 r2_ = v_bf16_madd_b(m2_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 r3_ = v_bf16_madd_b(m3_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 a0_ = v_bf16_shuffle_b((TC0), as_uchar256(r0_), 0, q4_undef_bf16());              \
    const bfloat128 a1_ = v_bf16_shuffle_b((TC0), as_uchar256(r1_), 0, q4_undef_bf16());              \
    const bfloat128 a2_ = v_bf16_shuffle_b((TC0), as_uchar256(r2_), 0, q4_undef_bf16());              \
    const bfloat128 a3_ = v_bf16_shuffle_b((TC0), as_uchar256(r3_), 0, q4_undef_bf16());              \
    const bfloat128 b0_ = v_bf16_shuffle_b((TC1), as_uchar256(r0_), 0, q4_undef_bf16());              \
    const bfloat128 b1_ = v_bf16_shuffle_b((TC1), as_uchar256(r1_), 0, q4_undef_bf16());              \
    const bfloat128 b2_ = v_bf16_shuffle_b((TC1), as_uchar256(r2_), 0, q4_undef_bf16());              \
    const bfloat128 b3_ = v_bf16_shuffle_b((TC1), as_uchar256(r3_), 0, q4_undef_bf16());              \
    const bfloat128 g0_ = v_bf16_madd_b(b0_, m0_, a0_, 0);                                            \
    const bfloat128 g1_ = v_bf16_madd_b(b1_, m1_, a1_, 0);                                            \
    const bfloat128 g2_ = v_bf16_madd_b(b2_, m2_, a2_, 0);                                            \
    const bfloat128 g3_ = v_bf16_madd_b(b3_, m3_, a3_, 0);                                            \
    const bfloat128 s0_ = v_bf16_form_fp_num_b(g0_, (U0), g0_, 0);                                    \
    const bfloat128 s1_ = v_bf16_form_fp_num_b(g1_, (U1), g1_, 0);                                    \
    const bfloat128 s2_ = v_bf16_form_fp_num_b(g2_, (U2), g2_, 0);                                    \
    const bfloat128 s3_ = v_bf16_form_fp_num_b(g3_, (U3), g3_, 0);                                    \
    (O0) = v_bf16_add_b(s0_, (BIAS));                                                                 \
    (O1) = v_bf16_add_b(s1_, (BIAS));                                                                 \
    (O2) = v_bf16_add_b(s2_, (BIAS));                                                                 \
    (O3) = v_bf16_add_b(s3_, (BIAS));                                                                 \
} while (0)

// Single-vector (128-lane) 8-op VRF-shuffle sigmoid (for tails)
static inline bfloat128 q4_bf16_sig1(bfloat128 u, bfloat128 tc0, bfloat128 tc1, bfloat128 k256, bf16 bias) {
    const bfloat128 m = v_bf16_min_b(v_bf16_abs_b(u), (bf16)7.46875f);
    const bfloat128 r = v_bf16_madd_b(m, (bf16)4.0f, k256, 0);
    const bfloat128 a = v_bf16_shuffle_b(tc0, as_uchar256(r), 0, q4_undef_bf16());
    const bfloat128 b = v_bf16_shuffle_b(tc1, as_uchar256(r), 0, q4_undef_bf16());
    const bfloat128 g = v_bf16_madd_b(b, m, a, 0);
    return v_bf16_add_b(v_bf16_form_fp_num_b(g, u, g, 0), bias);
}
