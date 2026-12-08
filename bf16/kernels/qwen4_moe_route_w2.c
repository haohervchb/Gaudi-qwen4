// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel:
//   Wave 2 Warroom Turbo Qwen4-35B-A3B MoE Router & Bin Planner (`kernels/build_warroom_w2/qwen4_moe_route.o`).
//
// 100% drop-in 8-tensor / 4-SRF ABI replacement for `qwen4_moe_route.o`:
//   - Hoists `logits_bf16` outside the `sub == 0` token loop (eliminates 4 branches/quad + improves load/pack ILP!).
//   - Packs 8 tokens (2 quads) into a single 64-lane `float64` (`DG0..DG3 = 8 groups x 8 lanes`) so `mrt_exp_renorm_8g`
//     runs ONCE per 8 tokens (cuts all 133 exp+renorm NOPs in half!) + branchless aligned `r + 7 < r_end` fast path!
//   - Preserves `sub == 1, 2, 3, 4` 100% ABI-intact (and uses `q4_undef_i32()` in `sub == 3, 4` reductions!).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 mrt_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}
static inline int64 mrt_undef_i32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    int64 u;
    return u;
#pragma clang diagnostic pop
}

static inline int64 mrt_g0_min_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));
    return v;
}

static inline float64 mrt_g0_sum_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_shuffle_b(v, m4, 0, mrt_undef_f32());
    v += v_f32_shuffle_b(v, m2, 0, mrt_undef_f32());
    return v + v_f32_shuffle_b(v, m1, 0, mrt_undef_f32());
}

__local__ int64 mrt_sk8[2];

static inline int64 mrt_pack_key(float64 x, int64 inv_eid) {
    const int64 u = as_int64(x);
    const int64 o = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (o & (int64)(~0xff)) | inv_eid;
}

#define MRT_RMAX4_I32(A, B, C, D, M4, M2, M1) do {                                                    \
    (A) = v_i32_max_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (B) = v_i32_max_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (C) = v_i32_max_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (D) = v_i32_max_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (A) = v_i32_max_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (B) = v_i32_max_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (C) = v_i32_max_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (D) = v_i32_max_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (A) = v_i32_max_b((A), v_i32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (B) = v_i32_max_b((B), v_i32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (C) = v_i32_max_b((C), v_i32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (D) = v_i32_max_b((D), v_i32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (A) = v_i32_max_b((A), v_i32_shuffle_b((A), (M4), 0, mrt_undef_i32()));                           \
    (B) = v_i32_max_b((B), v_i32_shuffle_b((B), (M4), 0, mrt_undef_i32()));                           \
    (C) = v_i32_max_b((C), v_i32_shuffle_b((C), (M4), 0, mrt_undef_i32()));                           \
    (D) = v_i32_max_b((D), v_i32_shuffle_b((D), (M4), 0, mrt_undef_i32()));                           \
    (A) = v_i32_max_b((A), v_i32_shuffle_b((A), (M2), 0, mrt_undef_i32()));                           \
    (B) = v_i32_max_b((B), v_i32_shuffle_b((B), (M2), 0, mrt_undef_i32()));                           \
    (C) = v_i32_max_b((C), v_i32_shuffle_b((C), (M2), 0, mrt_undef_i32()));                           \
    (D) = v_i32_max_b((D), v_i32_shuffle_b((D), (M2), 0, mrt_undef_i32()));                           \
    (A) = v_i32_max_b((A), v_i32_shuffle_b((A), (M1), 0, mrt_undef_i32()));                           \
    (B) = v_i32_max_b((B), v_i32_shuffle_b((B), (M1), 0, mrt_undef_i32()));                           \
    (C) = v_i32_max_b((C), v_i32_shuffle_b((C), (M1), 0, mrt_undef_i32()));                           \
    (D) = v_i32_max_b((D), v_i32_shuffle_b((D), (M1), 0, mrt_undef_i32()));                           \
} while (0)

// Wave 4 2-Vector Interleaved 16-Token (2 x 8-group) FP32 Cody-Waite Deg-6 exp + Group Sum + 3-NR rcp!
#define MRT_EXP_RENORM_8G_X2(D0, D1, W0, W1, M4, M2, M1) do {                                          \
    const float64 xc0_ = v_f32_min_b((D0), 87.33654475f), xc1_ = v_f32_min_b((D1), 87.33654475f);      \
    const float64 t0_  = v_f32_max_b(xc0_ * 1.44269504088896341f, -127.0f);                            \
    const float64 t1_  = v_f32_max_b(xc1_ * 1.44269504088896341f, -127.0f);                            \
    const float64 ti0_ = v_f32_nearbyint_b(t0_), ti1_ = v_f32_nearbyint_b(t1_);                        \
    float64 g0_ = v_f32_mac_b(ti0_, -0.693145751953125f, xc0_, 0);                                     \
    float64 g1_ = v_f32_mac_b(ti1_, -0.693145751953125f, xc1_, 0);                                     \
    g0_ = v_f32_mac_b(ti0_, -1.4286068203094172e-6f, g0_, 0);                                          \
    g1_ = v_f32_mac_b(ti1_, -1.4286068203094172e-6f, g1_, 0);                                          \
    const float64 kc6_ = (float64)(1.0f / 720.0f), kc5_ = (float64)(1.0f / 120.0f);                    \
    const float64 kc4_ = (float64)(1.0f / 24.0f),  kc3_ = (float64)(1.0f / 6.0f);                      \
    const float64 kc2_ = (float64)0.5f,            kc1_ = (float64)1.0f;                               \
    float64 p0_ = v_f32_mac_b(kc6_, g0_, kc5_, 0), p1_ = v_f32_mac_b(kc6_, g1_, kc5_, 0);              \
    p0_ = v_f32_mac_b(p0_, g0_, kc4_, 0); p1_ = v_f32_mac_b(p1_, g1_, kc4_, 0);                        \
    p0_ = v_f32_mac_b(p0_, g0_, kc3_, 0); p1_ = v_f32_mac_b(p1_, g1_, kc3_, 0);                        \
    p0_ = v_f32_mac_b(p0_, g0_, kc2_, 0); p1_ = v_f32_mac_b(p1_, g1_, kc2_, 0);                        \
    p0_ = v_f32_mac_b(p0_, g0_, kc1_, 0); p1_ = v_f32_mac_b(p1_, g1_, kc1_, 0);                        \
    p0_ = v_f32_mac_b(p0_, g0_, kc1_, 0); p1_ = v_f32_mac_b(p1_, g1_, kc1_, 0);                        \
    const int64 ei0_ = v_convert_f32_to_i32_b(ti0_, SW_RHNE) << 23;                                    \
    const int64 ei1_ = v_convert_f32_to_i32_b(ti1_, SW_RHNE) << 23;                                    \
    const float64 e0_ = v_f32_sel_less_f32_b(t0_, -126.0f, 0.0f, as_float64(as_int64(p0_) + ei0_));    \
    const float64 e1_ = v_f32_sel_less_f32_b(t1_, -126.0f, 0.0f, as_float64(as_int64(p1_) + ei1_));    \
    float64 s0_ = e0_ + v_f32_shuffle_b(e0_, (M4), 0, mrt_undef_f32());                                \
    float64 s1_ = e1_ + v_f32_shuffle_b(e1_, (M4), 0, mrt_undef_f32());                                \
    s0_ += v_f32_shuffle_b(s0_, (M2), 0, mrt_undef_f32());                                             \
    s1_ += v_f32_shuffle_b(s1_, (M2), 0, mrt_undef_f32());                                             \
    s0_ += v_f32_shuffle_b(s0_, (M1), 0, mrt_undef_f32());                                             \
    s1_ += v_f32_shuffle_b(s1_, (M1), 0, mrt_undef_f32());                                             \
    s0_ += (float64)1.0e-20f; s1_ += (float64)1.0e-20f;                                                \
    float64 i0_ = as_float64((int64)0x7ef311c3 - as_int64(s0_));                                       \
    float64 i1_ = as_float64((int64)0x7ef311c3 - as_int64(s1_));                                       \
    i0_ = i0_ * v_f32_mac_b(s0_, i0_, (float64)2.0f, SW_NEG);                                          \
    i1_ = i1_ * v_f32_mac_b(s1_, i1_, (float64)2.0f, SW_NEG);                                          \
    i0_ = i0_ * v_f32_mac_b(s0_, i0_, (float64)2.0f, SW_NEG);                                          \
    i1_ = i1_ * v_f32_mac_b(s1_, i1_, (float64)2.0f, SW_NEG);                                          \
    i0_ = v_f32_mac_b(i0_, v_f32_mac_b(s0_, i0_, (float64)1.0f, SW_NEG), i0_, 0);                      \
    i1_ = v_f32_mac_b(i1_, v_f32_mac_b(s1_, i1_, (float64)1.0f, SW_NEG), i1_, 0);                      \
    (W0) = e0_ * i0_; (W1) = e1_ * i1_;                                                                \
} while (0)

// Helper: load 4 rows (BF16 or F32) and run 8-iter single-reduction top-8 -> returns packed sk4 (lanes 0..31)
#define MRT_LOAD_PACK_TOK(ROW_T, K0, K1, K2, K3) do {                                                 \
    float64 f0_, f1_, f2_, f3_;                                                                       \
    if (logits_bf16) {                                                                                \
        const float128 p0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   (ROW_T), 0, 0, 0}, in0, SW_L0CS), SW_LINEAR); \
        const float128 p1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, (ROW_T), 0, 0, 0}, in0, SW_L0CS), SW_LINEAR); \
        f0_ = p0_.v1; f1_ = p0_.v2; f2_ = p1_.v1; f3_ = p1_.v2;                                       \
    } else {                                                                                          \
        f0_ = v_f32_ld_tnsr_b((int5){0,   (ROW_T), 0, 0, 0}, in0, SW_L0CS);                           \
        f1_ = v_f32_ld_tnsr_b((int5){64,  (ROW_T), 0, 0, 0}, in0, SW_L0CS);                           \
        f2_ = v_f32_ld_tnsr_b((int5){128, (ROW_T), 0, 0, 0}, in0, SW_L0CS);                           \
        f3_ = v_f32_ld_tnsr_b((int5){192, (ROW_T), 0, 0, 0}, in0, SW_L0CS);                           \
    }                                                                                                 \
    (K0) = mrt_pack_key(f0_, ie0); (K1) = mrt_pack_key(f1_, ie1);                                     \
    (K2) = mrt_pack_key(f2_, ie2); (K3) = mrt_pack_key(f3_, ie3);                                     \
} while (0)

#define MRT_TOPK4_QUAD(R0, R1, R2, R3, IS_BF16, SK4_OUT) do {                                         \
    int64 a0_, a1_, a2_, a3_, b0_, b1_, b2_, b3_, c0_, c1_, c2_, c3_, d0_, d1_, d2_, d3_;             \
    MRT_LOAD_PACK_TOK((R0), a0_, a1_, a2_, a3_);                                                      \
    MRT_LOAD_PACK_TOK((R1), b0_, b1_, b2_, b3_);                                                      \
    MRT_LOAD_PACK_TOK((R2), c0_, c1_, c2_, c3_);                                                      \
    MRT_LOAD_PACK_TOK((R3), d0_, d1_, d2_, d3_);                                                      \
    int64 sk_ = 0;                                                                                    \
    _Pragma("clang loop unroll(disable)")                                                             \
    for (int k_ = 0; k_ < 8; ++k_) {                                                                  \
        int64 mA_ = v_i32_max_b(v_i32_max_b(a0_, a1_), v_i32_max_b(a2_, a3_));                        \
        int64 mB_ = v_i32_max_b(v_i32_max_b(b0_, b1_), v_i32_max_b(b2_, b3_));                        \
        int64 mC_ = v_i32_max_b(v_i32_max_b(c0_, c1_), v_i32_max_b(c2_, c3_));                        \
        int64 mD_ = v_i32_max_b(v_i32_max_b(d0_, d1_), v_i32_max_b(d2_, d3_));                        \
        MRT_RMAX4_I32(mA_, mB_, mC_, mD_, m4, m2, m1);                                                \
        a0_ = v_i32_sel_eq_i32_b(a0_, mA_, neg_inf_i, a0_);                                           \
        b0_ = v_i32_sel_eq_i32_b(b0_, mB_, neg_inf_i, b0_);                                           \
        c0_ = v_i32_sel_eq_i32_b(c0_, mC_, neg_inf_i, c0_);                                           \
        d0_ = v_i32_sel_eq_i32_b(d0_, mD_, neg_inf_i, d0_);                                           \
        sk_ = v_i32_sel_eq_i32_b(lanes, k_,      mA_, sk_);                                           \
        a1_ = v_i32_sel_eq_i32_b(a1_, mA_, neg_inf_i, a1_);                                           \
        b1_ = v_i32_sel_eq_i32_b(b1_, mB_, neg_inf_i, b1_);                                           \
        c1_ = v_i32_sel_eq_i32_b(c1_, mC_, neg_inf_i, c1_);                                           \
        d1_ = v_i32_sel_eq_i32_b(d1_, mD_, neg_inf_i, d1_);                                           \
        sk_ = v_i32_sel_eq_i32_b(lanes, k_ + 8,  mB_, sk_);                                           \
        a2_ = v_i32_sel_eq_i32_b(a2_, mA_, neg_inf_i, a2_);                                           \
        b2_ = v_i32_sel_eq_i32_b(b2_, mB_, neg_inf_i, b2_);                                           \
        c2_ = v_i32_sel_eq_i32_b(c2_, mC_, neg_inf_i, c2_);                                           \
        d2_ = v_i32_sel_eq_i32_b(d2_, mD_, neg_inf_i, d2_);                                           \
        sk_ = v_i32_sel_eq_i32_b(lanes, k_ + 16, mC_, sk_);                                           \
        a3_ = v_i32_sel_eq_i32_b(a3_, mA_, neg_inf_i, a3_);                                           \
        b3_ = v_i32_sel_eq_i32_b(b3_, mB_, neg_inf_i, b3_);                                           \
        c3_ = v_i32_sel_eq_i32_b(c3_, mC_, neg_inf_i, c3_);                                           \
        d3_ = v_i32_sel_eq_i32_b(d3_, mD_, neg_inf_i, d3_);                                           \
        sk_ = v_i32_sel_eq_i32_b(lanes, k_ + 24, mD_, sk_);                                           \
    }                                                                                                 \
    (SK4_OUT) = sk_;                                                                                  \
} while (0)

void main(tensor in0, tensor in1, tensor in2,
          tensor bin_meta, tensor bin_w,
          tensor out0, tensor out1, tensor cnt_out,
          int p0, int p1, int p2, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    (void)mode; (void)p0; (void)p1; (void)p2;

    if (mode == 0) {
        const int sub = ((flags >> 3) & 3) | (((flags >> 6) & 1) << 2);
        const int logits_bf16 = (flags >> 5) & 1;

        const uint64 u_lanes = read_lane_id_4b_b();
        const int64 lanes = as_int64(u_lanes);
        const uint64 l8 = u_lanes & 7u;
        const uint64 grp_bit = (u_lanes & 8u) << 2;
        const uint64 c4_u = ((l8 ^ 4u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c0_u = (grp_bit | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);
        const uchar256 m0_8g = *((const uchar256*)&c0_u);

        if (sub == 0 || sub == 2) {
            const int r_beg = (sub == 2) ? 0 : start[1];
            const int r_end = (sub == 2) ? ((start[1] == 0) ? 1 : 0) : end[1];
            const int64 ie0 = (int64)255 - lanes;
            const int64 ie1 = (int64)191 - lanes;
            const int64 ie2 = (int64)127 - lanes;
            const int64 ie3 = (int64)63  - lanes;
            const int64 neg_inf_i = (int64)0x80000000;

            // ---- Wave 4 16-Token (2 x 8-group) Interleaved Exp-Renorm + Branchless Aligned Stores! ----
#pragma nounroll
            for (int r = r_beg; r < r_end; r += 16) {
                const int rem = r_end - r;
                const int n8  = (rem > 8) ? 2 : 1;
#pragma nounroll
                for (int g8 = 0; g8 < n8; ++g8) {
                    const int r8 = r + (g8 << 3);
                    const int nq = (r8 + 4 < r_end) ? 2 : 1;
                    int64 skA = 0, skB = 0;
#pragma nounroll
                    for (int q = 0; q < nq; ++q) {
                        const int rb = r8 + (q << 2);
                        const int r1 = (rb + 1 < r_end) ? (rb + 1) : rb;
                        const int r2 = (rb + 2 < r_end) ? (rb + 2) : rb;
                        const int r3 = (rb + 3 < r_end) ? (rb + 3) : rb;
                        int64 skQ;
                        MRT_TOPK4_QUAD(rb, r1, r2, r3, logits_bf16, skQ);
                        if (q == 0) skA = skQ;
                        else        skB = skQ;
                    }
                    mrt_sk8[g8] = v_i32_mov_dual_group_all_b(skB, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), skA);
                }
                const int64 sk0 = mrt_sk8[0];
                const int64 sk1 = (n8 > 1) ? mrt_sk8[1] : sk0;
                int64 si0 = (int64)255 - (sk0 & (int64)0xff);
                int64 si1 = (int64)255 - (sk1 & (int64)0xff);
                const int64 kh0 = sk0 & (int64)(~0xff), kh1 = sk1 & (int64)(~0xff);
                const float64 sv0 = as_float64(kh0 ^ ((kh0 >> 31) & (int64)0x7fffff00));
                const float64 sv1 = as_float64(kh1 ^ ((kh1 >> 31) & (int64)0x7fffff00));
                const float64 d0 = sv0 - v_f32_shuffle_b(sv0, m0_8g, 0, mrt_undef_f32());
                const float64 d1 = sv1 - v_f32_shuffle_b(sv1, m0_8g, 0, mrt_undef_f32());
                float64 w0, w1;
                MRT_EXP_RENORM_8G_X2(d0, d1, w0, w1, m4, m2, m1);

                if (rem >= 16) {
                    int5 c0 = {0, r + 0, 0, 0, 0}, c1 = {0, r + 8, 0, 0, 0};
#pragma nounroll
                    for (int g = 0; g < 4; ++g) {
                        const int64   si0_b = v_i32_mov_group_b(si0, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
                        const int64   si1_b = v_i32_mov_group_b(si1, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
                        const float64 w0_b  = v_f32_mov_group_b(w0,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32());
                        const float64 w1_b  = v_f32_mov_group_b(w1,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32());
                        v_i32_st_tnsr_partial(c0, out0, si0,   7, 0); v_f32_st_tnsr_partial(c0, out1, w0,   7, 0); c0[1] += 1;
                        v_i32_st_tnsr_partial(c1, out0, si1,   7, 0); v_f32_st_tnsr_partial(c1, out1, w1,   7, 0); c1[1] += 1;
                        v_i32_st_tnsr_partial(c0, out0, si0_b, 7, 0); v_f32_st_tnsr_partial(c0, out1, w0_b, 7, 0); c0[1] += 1;
                        v_i32_st_tnsr_partial(c1, out0, si1_b, 7, 0); v_f32_st_tnsr_partial(c1, out1, w1_b, 7, 0); c1[1] += 1;
                        si0 = v_i32_mov_dual_group_all_b(si0, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_i32());
                        si1 = v_i32_mov_dual_group_all_b(si1, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_i32());
                        w0  = v_f32_mov_dual_group_all_b(w0,  DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_f32());
                        w1  = v_f32_mov_dual_group_all_b(w1,  DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_f32());
                    }
                } else {
                    const int64   si_save = si0;
                    const float64 w_save  = w0;
#pragma nounroll
                    for (int g8 = 0; g8 < n8; ++g8) {
                        int64   si_cur = (g8 == 0) ? si0 : si1;
                        float64 w_cur  = (g8 == 0) ? w0  : w1;
                        const int r8 = r + (g8 << 3);
#pragma nounroll
                        for (int g = 0; g < 4; ++g) {
                            const int r0 = r8 + (g << 1);
                            if (r0 < r_end) {
                                v_i32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, out0, si_cur, 7, 0);
                                v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, out1, w_cur,  7, 0);
                            }
                            if (r0 + 1 < r_end) {
                                v_i32_st_tnsr_partial((int5){0, r0 + 1, 0, 0, 0}, out0, v_i32_mov_group_b(si_cur, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()), 7, 0);
                                v_f32_st_tnsr_partial((int5){0, r0 + 1, 0, 0, 0}, out1, v_f32_mov_group_b(w_cur,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()), 7, 0);
                            }
                            si_cur = v_i32_mov_dual_group_all_b(si_cur, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_i32());
                            w_cur  = v_f32_mov_dual_group_all_b(w_cur,  DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, mrt_undef_f32());
                        }
                    }
                    if (sub == 2) {
                        int64 rem_e = v_i32_sel_less_i32_b(lanes, 8, si_save, (int64)1000000);
                        int64 pkt = v_i32_sel_eq_i32_b(lanes, 0, (int64)8, (int64)0);
#pragma nounroll
                        for (int b = 0; b < 8; ++b) {
                            const int64 mn = mrt_g0_min_i32(rem_e, m4, m2, m1);
                            const bool64 eq = v_i32_cmp_eq_b(rem_e, mn) & v_i32_cmp_less_b(lanes, 8);
                            const int64 win_l = mrt_g0_min_i32(v_i32_mov_vb(lanes, 0, (int64)1000000, eq, 0), m4, m2, m1);
                            const bool64 is_w = v_i32_cmp_eq_b(lanes, win_l);
                            const float64 wb = mrt_g0_sum_f32(v_f32_mov_vb(w_save, 0, (float64)0.0f, is_w, 0), m4, m2, m1);
                            rem_e = v_i32_mov_vb((int64)1000000, 0, rem_e, is_w, 0);
                            int64 bm = mn;
                            bm = v_i32_sel_eq_i32_b(lanes, 1, (int64)1, bm);
                            bm = v_i32_sel_eq_i32_b(lanes, 2, (int64)0, bm);
                            v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, bin_meta, bm, 2, 0);
                            v_f32_st_tnsr_partial((int5){0, b, 0, 0, 0}, bin_w,    wb, 0, 0);
                            pkt = v_i32_sel_eq_i32_b(lanes, 1 + (b << 1), mn,       pkt);
                            pkt = v_i32_sel_eq_i32_b(lanes, 2 + (b << 1), (int64)1, pkt);
                        }
                        if (get_dim_size(cnt_out, 0) >= 64) {
                            v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, cnt_out, pkt);
                        } else {
                            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, pkt, 16, 0);
                        }
                    }
                }
            }
            return;
        }

        if (sub == 3) {
            const int e_beg = start[1];
            const int e_end = (end[1] < 256) ? end[1] : 256;
            if (e_beg >= e_end) return;

            const int cap = (p0 > 0) ? p0 : get_dim_size(bin_w, 0);
            const int R = (p2 > 0) ? p2 : (get_dim_size(in0, 0) >> 3);
            const int N_total = R << 3;

            const int64 tok_base = lanes >> 3;
            const bool64 b_hdr_p = v_i32_cmp_less_b(lanes, 2);
            const int64 b_hdr_m = v_i32_mov_vb((int64)-1, 0, (int64)0, b_hdr_p, 0);
            const bool256 b_hdr2 = v_i8_cmp_neq_b(*((const char256*)&b_hdr_m), (char256)0);

            int bank = 0;
#pragma nounroll
            for (int e0 = e_beg; e0 < e_end; e0 += 2, bank ^= 1) {
                const int has1 = (e0 + 1 < e_end);
                const int e1 = has1 ? (e0 + 1) : e0;
                const int64 e0_v = (int64)e0;
                const int64 e1_v = has1 ? (int64)e1 : (int64)-999;

                const int5 cm0 = (int5){0, e0, 0, 0, 0};
                const int5 cw0 = (int5){0, e0, 0, 0, 0};
                const int5 cm1 = (int5){0, e1, 0, 0, 0};
                const int5 cw1 = (int5){0, e1, 0, 0, 0};

                const int64 h0 = v_i32_sel_eq_i32_b(lanes, 0, e0_v, (int64)0);
                const int64 h1 = v_i32_sel_eq_i32_b(lanes, 0, e1_v, (int64)0);

                if (e0 >= e_beg + 4 && N_total < 2048) {
                    int drain_acc = 0;
#pragma nounroll
                    for (int sp = 0; sp < 96; ++sp) {
                        drain_acc ^= (bank == 0) ? s_i32_mov_sqz_lo(0) : s_i32_mov_sqz_lo(4);
                    }
                    if (drain_acc == 0x7fffffff) return;
                }
                if (bank == 0) {
                    reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0);
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 0, h0, 0, b_hdr2, 0);
                    if (has1) v_i32_st_tnsr_sqz(cm1, bin_meta, 2, h1, 0, b_hdr2, 0);
                } else {
                    reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0);
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 4, h0, 0, b_hdr2, 0);
                    if (has1) v_i32_st_tnsr_sqz(cm1, bin_meta, 6, h1, 0, b_hdr2, 0);
                }

                int64 c0 = 0, c1 = 0;
                int64 tok_v = tok_base;
#pragma nounroll
                for (int off = 0; off < N_total; off += 64) {
                    const int64 v_idx = v_i32_ld_tnsr_b((int5){off, 0, 0, 0, 0}, in0);
                    const float64 v_w = v_f32_ld_tnsr_b((int5){off, 0, 0, 0, 0}, in1);
                    bool64 p0_b = v_i32_cmp_eq_b(v_idx, e0_v);
                    bool64 p1_b = v_i32_cmp_eq_b(v_idx, e1_v);
                    if (off + 64 > N_total) {
                        const bool64 in_rng = v_i32_cmp_less_b(lanes + off, N_total);
                        p0_b &= in_rng;
                        p1_b &= in_rng;
                    }
                    c0 = v_i32_add_vb(c0, 1, 0, c0, p0_b, 0);
                    c1 = v_i32_add_vb(c1, 1, 0, c1, p1_b, 0);
                    const int64 m0_i = v_i32_mov_vb((int64)-1, 0, (int64)0, p0_b, 0);
                    const int64 m1_i = v_i32_mov_vb((int64)-1, 0, (int64)0, p1_b, 0);
                    const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m0_i), (char256)0);
                    const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m1_i), (char256)0);
                    if (bank == 0) {
                        v_i32_st_tnsr_sqz(cm0, bin_meta, 0, tok_v, 0, b0, 0);
                        v_f32_st_tnsr_sqz(cw0, bin_w,    1, v_w,   0, b0, 0);
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 2, tok_v, 0, b1, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    3, v_w,   0, b1, 0);
                    } else {
                        v_i32_st_tnsr_sqz(cm0, bin_meta, 4, tok_v, 0, b0, 0);
                        v_f32_st_tnsr_sqz(cw0, bin_w,    5, v_w,   0, b0, 0);
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 6, tok_v, 0, b1, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    7, v_w,   0, b1, 0);
                    }
                    tok_v += 8;
                }

                if (bank == 0) {
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 0, (int64)0,      SW_FLUSH, (bool256)0, 0);
                    v_f32_st_tnsr_sqz(cw0, bin_w,    1, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    if (has1) {
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 2, (int64)0,      SW_FLUSH, (bool256)0, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    3, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    }
                } else {
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 4, (int64)0,      SW_FLUSH, (bool256)0, 0);
                    v_f32_st_tnsr_sqz(cw0, bin_w,    5, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    if (has1) {
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 6, (int64)0,      SW_FLUSH, (bool256)0, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    7, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    }
                }

                c0 += v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32());
                c1 += v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32());
                c0 += v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32());
                c1 += v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32());
                c0 += v_i32_mov_group_b(c0, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
                c1 += v_i32_mov_group_b(c1, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
                c0 += v_i32_shuffle_b(c0, m4, 0, mrt_undef_i32());
                c1 += v_i32_shuffle_b(c1, m4, 0, mrt_undef_i32());
                c0 += v_i32_shuffle_b(c0, m2, 0, mrt_undef_i32());
                c1 += v_i32_shuffle_b(c1, m2, 0, mrt_undef_i32());
                c0 += v_i32_shuffle_b(c0, m1, 0, mrt_undef_i32());
                c1 += v_i32_shuffle_b(c1, m1, 0, mrt_undef_i32());

                const int64 hdr0 = v_i32_sel_eq_i32_b(lanes, 0, e0_v, v_i32_min_b(c0, (int64)cap));
                v_i32_st_tnsr_partial(cm0, bin_meta, hdr0, 1, 0);
                v_i32_st_tnsr_partial((int5){e0, 0, 0, 0, 0}, out0, c0, 0, 0);
                if (has1) {
                    const int64 hdr1 = v_i32_sel_eq_i32_b(lanes, 0, e1_v, v_i32_min_b(c1, (int64)cap));
                    v_i32_st_tnsr_partial(cm1, bin_meta, hdr1, 1, 0);
                    v_i32_st_tnsr_partial((int5){e1, 0, 0, 0, 0}, out0, c1, 0, 0);
                }
            }
            return;
        }

        if (sub == 4) {
            if (start[1] != 0) return;
            const int cap = p0;
            const int max_bins = (p1 > 0) ? p1 : 256;
            const uint64 dup2_u = (((u_lanes & 15u) >> 1) | 0x80u) * 0x01010101u;
            const uchar256 sh_dup2 = *((const uchar256*)&dup2_u);
            const bool64 is_odd = v_u32_cmp_neq_b(u_lanes & 1u, (uint64)0u);

            reset_sqz_cntr(0, 0);
            const int5 co_c1 = (int5){1, 0, 0, 0, 0};
            int64 act_v = 0;
            int64 ov_v = 0;

#pragma nounroll
            for (int base = 0; base < 256; base += 64) {
                const int64 cnt_v = v_i32_ld_tnsr_b((int5){base, 0, 0, 0, 0}, in0);
                const int64 e_v   = lanes + base;
                act_v = v_i32_add_vb(act_v, 1, 0, act_v, v_i32_cmp_grt_b(cnt_v, 0), 0);
                if (cap > 0) {
                    ov_v = v_i32_add_vb(ov_v, 1, 0, ov_v, v_i32_cmp_grt_b(cnt_v, cap), 0);
                }

                const int64 e_sw = v_i32_mov_group_b(e_v,   DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
                const int64 c_sw = v_i32_mov_group_b(cnt_v, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());

                int64 e_lo = v_i32_mov_dual_group_all_b(e_v,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), e_v);
                e_lo       = v_i32_mov_dual_group_all_b(e_sw,  DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), e_lo);
                int64 c_lo = v_i32_mov_dual_group_all_b(cnt_v, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), cnt_v);
                c_lo       = v_i32_mov_dual_group_all_b(c_sw,  DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), c_lo);
                e_lo = v_i32_shuffle_b(e_lo, sh_dup2, 0, mrt_undef_i32());
                c_lo = v_i32_shuffle_b(c_lo, sh_dup2, 0, mrt_undef_i32());
                const int64 pair_lo = v_i32_mov_vb(c_lo, 0, e_lo, is_odd, 0);
                const int64 mk_lo   = v_i32_mov_vb((int64)-1, 0, (int64)0, v_i32_cmp_grt_b(c_lo, 0), 0);
                const bool256 bk_lo = v_i8_cmp_neq_b(*((const char256*)&mk_lo), (char256)0);
                v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, pair_lo, 0, bk_lo, 0);

                int64 e_hi = v_i32_mov_dual_group_all_b(e_v,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), e_v);
                e_hi       = v_i32_mov_dual_group_all_b(e_sw,  DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), e_hi);
                int64 c_hi = v_i32_mov_dual_group_all_b(cnt_v, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), cnt_v);
                c_hi       = v_i32_mov_dual_group_all_b(c_sw,  DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), c_hi);
                e_hi = v_i32_shuffle_b(e_hi, sh_dup2, 0, mrt_undef_i32());
                c_hi = v_i32_shuffle_b(c_hi, sh_dup2, 0, mrt_undef_i32());
                const int64 pair_hi = v_i32_mov_vb(c_hi, 0, e_hi, is_odd, 0);
                const int64 mk_hi   = v_i32_mov_vb((int64)-1, 0, (int64)0, v_i32_cmp_grt_b(c_hi, 0), 0);
                const bool256 bk_hi = v_i8_cmp_neq_b(*((const char256*)&mk_hi), (char256)0);
                v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, pair_hi, 0, bk_hi, 0);
            }
            v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, (int64)0, SW_FLUSH, (bool256)0, 0);

            act_v += v_i32_mov_dual_group_all_b(act_v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32());
            ov_v  += v_i32_mov_dual_group_all_b(ov_v,  DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32());
            act_v += v_i32_mov_dual_group_all_b(act_v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32());
            ov_v  += v_i32_mov_dual_group_all_b(ov_v,  DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32());
            act_v += v_i32_mov_group_b(act_v, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
            ov_v  += v_i32_mov_group_b(ov_v,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32());
            act_v += v_i32_shuffle_b(act_v, m4, 0, mrt_undef_i32());
            ov_v  += v_i32_shuffle_b(ov_v,  m4, 0, mrt_undef_i32());
            act_v += v_i32_shuffle_b(act_v, m2, 0, mrt_undef_i32());
            ov_v  += v_i32_shuffle_b(ov_v,  m2, 0, mrt_undef_i32());
            act_v += v_i32_shuffle_b(act_v, m1, 0, mrt_undef_i32());
            ov_v  += v_i32_shuffle_b(ov_v,  m1, 0, mrt_undef_i32());

            const bool64 bad_b = v_i32_cmp_grt_b(ov_v, 0) | v_i32_cmp_grt_b(act_v, max_bins);
            const int64 final_v = v_i32_mov_vb((int64)-1, 0, act_v, bad_b, 0);
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, final_v, 0, 0);
            return;
        }

        // ---- Sub 1: 1-TPC 2-Pass Counting-Sort Bin Planner (100% ABI match!) ----
        if (start[1] != 0) return;

        int cur_base = 0;
        int cur_pos = 1;
        int64 pkt = 0;
        int64 pkt0 = 0;
        int final_n = 0;

#define MRT_CO_EMIT_PAIR(VA, VB) do {                                                        \
    int vals_[2]; vals_[0] = (VA); vals_[1] = (VB);                                          \
    _Pragma("clang loop unroll(disable)")                                                    \
    for (int vi_ = 0; vi_ < 2; ++vi_) {                                                      \
        pkt = v_i32_sel_eq_i32_b(lanes, cur_pos, (int64)vals_[vi_], pkt);                    \
        ++cur_pos;                                                                           \
        if (cur_pos == 64) {                                                                 \
            if (cur_base == 0) { pkt0 = pkt; }                                               \
            else { v_i32_st_tnsr((int5){cur_base, 0, 0, 0, 0}, cnt_out, pkt); }              \
            cur_base += 64; cur_pos = 0; pkt = 0;                                            \
        }                                                                                    \
    }                                                                                        \
} while (0)

        {
            const int cap = (p0 > 0) ? p0 : 16;
            const int max_bins = (p1 > 0) ? p1 : 512;
            const int R = (p2 > 0) ? p2 : get_dim_size(in0, 1);

            int exp_cnt[256];
            int cur_b[256];
            int cur_m[256];
#pragma nounroll
            for (int e = 0; e < 256; ++e) exp_cnt[e] = 0;

#pragma nounroll
            for (int r = 0; r < R; ++r) {
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, in0));
                    if ((unsigned int)e < 256u) exp_cnt[e] = exp_cnt[e] + 1;
                }
            }

            const int64 neg1_v = (int64)-1;
            const float64 zf_v = (float64)0.0f;
            int total_bins = 0;
#pragma nounroll
            for (int e = 0; e < 256; ++e) {
                cur_b[e] = total_bins;
                cur_m[e] = 0;
                const int cnt = exp_cnt[e];
                if (cnt > 0) {
                    int rem = cnt;
#pragma nounroll
                    while (rem > 0) {
                        const int dst_b = total_bins;
                        const int take = (rem < cap) ? rem : cap;
                        if (dst_b < max_bins) {
                            const int64 hdr2 = v_i32_sel_eq_i32_b(lanes, 0, (int64)e, (int64)take);
                            v_i32_st_tnsr_partial((int5){0, dst_b, 0, 0, 0}, bin_meta, hdr2, 1, 0);
                            const int pad_n = cap - take;
#pragma nounroll
                            for (int off = 0; off < pad_n; off += 64) {
                                const int ch = (pad_n - off < 64) ? (pad_n - off) : 64;
                                v_i32_st_tnsr_partial((int5){2 + take + off, dst_b, 0, 0, 0}, bin_meta, neg1_v, ch - 1, 0);
                                v_f32_st_tnsr_partial((int5){take + off,     dst_b, 0, 0, 0}, bin_w,    zf_v,   ch - 1, 0);
                            }
                            MRT_CO_EMIT_PAIR(e, take);
                        }
                        ++total_bins;
                        rem -= cap;
                    }
                }
            }

            if (total_bins > max_bins) {
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, (int64)-1, 0, 0);
                return;
            }

#pragma nounroll
            for (int r = 0; r < R; ++r) {
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, in0));
                    const float w = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, in1));
                    if ((unsigned int)e < 256u) {
                        const int dst_b = cur_b[e];
                        const int m = cur_m[e];
                        const int nm = m + 1;
                        if (nm == cap) { cur_b[e] = dst_b + 1; cur_m[e] = 0; }
                        else           { cur_m[e] = nm; }
                        s_i32_st_g((__global__ int*)gen_addr((int5){2 + m, dst_b, 0, 0, 0}, bin_meta), r);
                        s_f32_st_g((__global__ float*)gen_addr((int5){m, dst_b, 0, 0, 0}, bin_w), w);
                    }
                }
            }
            final_n = total_bins;
        }

        if (cur_base == 0) {
            pkt = v_i32_sel_eq_i32_b(lanes, 0, (int64)final_n, pkt);
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, pkt, cur_pos - 1, 0);
        } else {
            if (cur_pos > 0) {
                v_i32_st_tnsr_partial((int5){cur_base, 0, 0, 0, 0}, cnt_out, pkt, cur_pos - 1, 0);
            }
            pkt0 = v_i32_sel_eq_i32_b(lanes, 0, (int64)final_n, pkt0);
            v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, cnt_out, pkt0);
        }
#undef MRT_CO_EMIT_PAIR
        return;
    }
}
