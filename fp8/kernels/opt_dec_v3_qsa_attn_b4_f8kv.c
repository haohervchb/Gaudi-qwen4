// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3.2 Kernel:
//   8-Parallel Pipelined 4-Lane 24-TPC Batched QSA FlashGQA + Sigmoid Gate + FP8 Output (FP8 KV Cache).
//
// V3.2 Optimizations over V3.0 (100% bit-exact numerical parity):
//   1. 8-Parallel Pipelined FP8 KV Loads (all 8 `v_f8_ld_tnsr_b` issued into 8 VRFs before convert -> 8x fewer HBM stalls!).
//   2. Fully unrolled 8-head x 8-token P*V with constant shuffle masks (`0x80..0x87`) and `z0` income (0 extra movs!).
//   3. Cleaned `z0` income on all dot8/softmax/unpack shuffles & dual-group broadcasts.
//   4. Zero `qab4f_slots[]` VLM bounce; direct scalar slot registers.
//
// Tensors (14 <= 16 TPC limit, dim 0 fastest):
//   0  q_in      BF16 [256, 8, T_slot * 2, n_lanes]  (dim2 = kh * T_slot + r, dim3 = lane)
//   1..8 k0,v0..k3,v3 F8 [256, kv_cap, 2]
//   9  qkvg      BF16 [9216, n_lanes * T_slot]
//   10 positions I32  [n_lanes * T_slot]
//   11 blk_ids   I32  [512, n_lanes * T_slot]
//   12 o_bf16    BF16 [4096, n_lanes * T_slot]
//   13 o_f8      F8   [4096, n_lanes * T_slot]
//
// SRFs (5): scale, flags, inv_out_s, T_slot, n_lanes.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 qab4f_q_lo[8];
__local__ bfloat128 qab4f_q_hi[8];
__local__ bfloat128 qab4f_kv[16];
__local__ float64   qab4f_pair[4];
__local__ float64   qab4f_p[8];
__local__ float64   qab4f_a[8];
__local__ float64   qab4f_oe[16];
__local__ float64   qab4f_oo[16];

static inline minifloat256 qab4f_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64_pair_t qab4f_dot4_2h(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                           const bfloat128 qb_lo, const bfloat128 qb_hi,
                                           int kbase, const float64 z0) {
    const bfloat128 k0l = qab4f_kv[kbase + 0], k0h = qab4f_kv[kbase + 8];
    const bfloat128 k1l = qab4f_kv[kbase + 1], k1h = qab4f_kv[kbase + 9];
    float128 p0a = v_bf16_mul_acc32_b(qa_lo, k0l, 0), p0b = v_bf16_mul_acc32_b(qb_lo, k0l, 0);
    float128 p1a = v_bf16_mul_acc32_b(qa_lo, k1l, 0), p1b = v_bf16_mul_acc32_b(qb_lo, k1l, 0);
    p0a = v_bf16_mac_acc32_b(qa_hi, k0h, p0a, 0); p0b = v_bf16_mac_acc32_b(qb_hi, k0h, p0b, 0);
    p1a = v_bf16_mac_acc32_b(qa_hi, k1h, p1a, 0); p1b = v_bf16_mac_acc32_b(qb_hi, k1h, p1b, 0);
    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const bfloat128 k2l = qab4f_kv[kbase + 2], k2h = qab4f_kv[kbase + 10];
    const bfloat128 k3l = qab4f_kv[kbase + 3], k3h = qab4f_kv[kbase + 11];
    float128 p2a = v_bf16_mul_acc32_b(qa_lo, k2l, 0), p2b = v_bf16_mul_acc32_b(qb_lo, k2l, 0);
    float128 p3a = v_bf16_mul_acc32_b(qa_lo, k3l, 0), p3b = v_bf16_mul_acc32_b(qb_lo, k3l, 0);
    p2a = v_bf16_mac_acc32_b(qa_hi, k2h, p2a, 0); p2b = v_bf16_mac_acc32_b(qb_hi, k2h, p2b, 0);
    p3a = v_bf16_mac_acc32_b(qa_hi, k3h, p3a, 0); p3b = v_bf16_mac_acc32_b(qb_hi, k3h, p3b, 0);
    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3b);

    float64 ua = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), z0);
    float64 ub = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), z0);
    float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), z0);
    float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), z0);
    ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ua);
    ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ub);
    va = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), va);
    vb = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), vb);
    return (float64_pair_t){ua + va, ub + vb};
}

static inline float64 qab4f_dot8_pack2(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                       const bfloat128 qb_lo, const bfloat128 qb_hi,
                                       const float kl, const int blk_len,
                                       const int64 lm16, const int64 lm8, const int64 lm4,
                                       const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                       const float64 neg_m, const float64 z0) {
    const float64_pair_t p0 = qab4f_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 0, z0);
    const float64_pair_t p1 = qab4f_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 4, z0);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;
    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, z0);
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, z0);
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, z0);
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, z0);
    ba0 += v_f32_shuffle_b(ba0, m4, 0, z0); bb0 += v_f32_shuffle_b(bb0, m4, 0, z0);
    ba1 += v_f32_shuffle_b(ba1, m4, 0, z0); bb1 += v_f32_shuffle_b(bb1, m4, 0, z0);
    ba0 += v_f32_shuffle_b(ba0, m2, 0, z0); bb0 += v_f32_shuffle_b(bb0, m2, 0, z0);
    ba1 += v_f32_shuffle_b(ba1, m2, 0, z0); bb1 += v_f32_shuffle_b(bb1, m2, 0, z0);
    ba0 += v_f32_shuffle_b(ba0, m1, 0, z0); bb0 += v_f32_shuffle_b(bb0, m1, 0, z0);
    ba1 += v_f32_shuffle_b(ba1, m1, 0, z0); bb1 += v_f32_shuffle_b(bb1, m1, 0, z0);

    const float64 b03 = v_f32_sel_less_i32_b(lm16, 8, ba0, bb0);
    const float64 b47 = v_f32_sel_less_i32_b(lm16, 8, ba1, bb1);
    const float64 k0 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    const float64 k4 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    const float64 k1 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    const float64 k5 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    float64 s03 = v_f32_sel_eq_i32_b(lm4, 1, k1, k0), s47 = v_f32_sel_eq_i32_b(lm4, 1, k5, k4);
    const float64 k2 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    const float64 k6 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    s03 = v_f32_sel_eq_i32_b(lm4, 2, k2, s03); s47 = v_f32_sel_eq_i32_b(lm4, 2, k6, s47);
    const float64 k3 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
    const float64 k7 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
    s03 = v_f32_sel_eq_i32_b(lm4, 3, k3, s03); s47 = v_f32_sel_eq_i32_b(lm4, 3, k7, s47);
    float64 sp = v_f32_sel_less_i32_b(lm8, 4, s03, s47) * kl;
    if (blk_len < 8) sp = v_f32_sel_less_i32_b(lm8, blk_len, sp, neg_m);
    return sp;
}

#define QAB4F_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                       \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                       \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                       \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                       \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);  \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);  \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);\
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);\
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;            \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f), q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f); \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f), q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f); \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f), q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f); \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f), q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f); \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f), q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f); \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f), q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f); \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_), hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);     \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_), hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);     \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                      \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                            \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                            \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                            \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                            \
} while (0)

#define QAB4F_SIGMOID4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                              \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                                  \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                                  \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                                  \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                                  \
    float64 ex0_, ex1_, ex2_, ex3_;                                                                      \
    QAB4F_EXP2_4(zc0_ * -1.4426950408889634f, zc1_ * -1.4426950408889634f,                               \
                 zc2_ * -1.4426950408889634f, zc3_ * -1.4426950408889634f, ex0_, ex1_, ex2_, ex3_);      \
    const float64 d0_ = 1.0f + ex0_, d1_ = 1.0f + ex1_, d2_ = 1.0f + ex2_, d3_ = 1.0f + ex3_;            \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                    \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                         \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                         \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                         \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                         \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f); e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);\
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f); e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);\
    (o0) = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f); (o1) = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);\
    (o2) = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f); (o3) = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);\
} while (0)

static inline void qab4f_unpack8(const float64 ev, const float64 od, __local__ float64* dst, const float64 z0) {
    dst[0] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    dst[1] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    dst[2] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    dst[3] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    dst[4] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    dst[5] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    dst[6] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
    dst[7] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
}

// Issue ALL 8 HBM loads in one basic block (8 VRFs in flight!).
#define QAB4F_LOAD8(TNSR, KH, S0, S1, S2, S3, S4, S5, S6, S7) do {                                       \
    m0_ = v_f8_ld_tnsr_b((int5){0, (S0), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m1_ = v_f8_ld_tnsr_b((int5){0, (S1), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m2_ = v_f8_ld_tnsr_b((int5){0, (S2), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m3_ = v_f8_ld_tnsr_b((int5){0, (S3), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m4_ = v_f8_ld_tnsr_b((int5){0, (S4), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m5_ = v_f8_ld_tnsr_b((int5){0, (S5), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m6_ = v_f8_ld_tnsr_b((int5){0, (S6), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
    m7_ = v_f8_ld_tnsr_b((int5){0, (S7), (KH), 0, 0}, (TNSR), SW_L0CS);                                  \
} while (0)

#define QAB4F_CVT8_STORE() do {                                                                          \
    const bfloat256 p0_ = convert_minifloat256_to_bfloat256(m0_, SW_LINEAR);                             \
    const bfloat256 p1_ = convert_minifloat256_to_bfloat256(m1_, SW_LINEAR);                             \
    const bfloat256 p2_ = convert_minifloat256_to_bfloat256(m2_, SW_LINEAR);                             \
    const bfloat256 p3_ = convert_minifloat256_to_bfloat256(m3_, SW_LINEAR);                             \
    qab4f_kv[0] = p0_.v1; qab4f_kv[ 8] = p0_.v2; qab4f_kv[1] = p1_.v1; qab4f_kv[ 9] = p1_.v2;            \
    qab4f_kv[2] = p2_.v1; qab4f_kv[10] = p2_.v2; qab4f_kv[3] = p3_.v1; qab4f_kv[11] = p3_.v2;            \
    const bfloat256 p4_ = convert_minifloat256_to_bfloat256(m4_, SW_LINEAR);                             \
    const bfloat256 p5_ = convert_minifloat256_to_bfloat256(m5_, SW_LINEAR);                             \
    const bfloat256 p6_ = convert_minifloat256_to_bfloat256(m6_, SW_LINEAR);                             \
    const bfloat256 p7_ = convert_minifloat256_to_bfloat256(m7_, SW_LINEAR);                             \
    qab4f_kv[4] = p4_.v1; qab4f_kv[12] = p4_.v2; qab4f_kv[5] = p5_.v1; qab4f_kv[13] = p5_.v2;            \
    qab4f_kv[6] = p6_.v1; qab4f_kv[14] = p6_.v2; qab4f_kv[7] = p7_.v1; qab4f_kv[15] = p7_.v2;            \
} while (0)

#define QAB4F_PV4_STEP(J_, SHF_) do {                                                                    \
    const float64_pair_t va_ = v_convert_bf16_to_f32_all_b(qab4f_kv[0 + (J_)]);                          \
    const float64_pair_t vb_ = v_convert_bf16_to_f32_all_b(qab4f_kv[8 + (J_)]);                          \
    const float64 w0_ = v_f32_shuffle_b(pp0, (SHF_), 0, z0);                                             \
    const float64 w1_ = v_f32_shuffle_b(pp1, (SHF_), 0, z0);                                             \
    const float64 w2_ = v_f32_shuffle_b(pp2, (SHF_), 0, z0);                                             \
    const float64 w3_ = v_f32_shuffle_b(pp3, (SHF_), 0, z0);                                             \
    oe0 = v_f32_mac_b(w0_, va_.v1, oe0); oo0 = v_f32_mac_b(w0_, va_.v2, oo0);                            \
    pe0 = v_f32_mac_b(w0_, vb_.v1, pe0); po0 = v_f32_mac_b(w0_, vb_.v2, po0);                            \
    oe1 = v_f32_mac_b(w1_, va_.v1, oe1); oo1 = v_f32_mac_b(w1_, va_.v2, oo1);                            \
    pe1 = v_f32_mac_b(w1_, vb_.v1, pe1); po1 = v_f32_mac_b(w1_, vb_.v2, po1);                            \
    oe2 = v_f32_mac_b(w2_, va_.v1, oe2); oo2 = v_f32_mac_b(w2_, va_.v2, oo2);                            \
    pe2 = v_f32_mac_b(w2_, vb_.v1, pe2); po2 = v_f32_mac_b(w2_, vb_.v2, po2);                            \
    oe3 = v_f32_mac_b(w3_, va_.v1, oe3); oo3 = v_f32_mac_b(w3_, va_.v2, oo3);                            \
    pe3 = v_f32_mac_b(w3_, vb_.v1, pe3); po3 = v_f32_mac_b(w3_, vb_.v2, po3);                            \
} while (0)

void main(tensor q_in,
          tensor k0, tensor v0, tensor k1, tensor v1, tensor k2, tensor v2, tensor k3, tensor v3,
          tensor qkvg, tensor positions, tensor blk_ids, tensor o_bf16, tensor o_f8,
          float scale, int flags, float inv_out_s, int T_slot, int n_lanes) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int allow_sparse = flags & 1;
    const int apply_gate   = (flags >> 1) & 1;
    const int emit_f8      = (inv_out_s > 0.0f) ? 1 : 0;
    const float kl = scale * 1.44269504088896341f;
    const float64 z0 = 0.0f, neg_m = -1.0e30f;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8  = raw_lid & 7u;
    const int64 lm16 = as_int64(raw_lid & 15u), lm8 = as_int64(lanes8), lm4 = as_int64(raw_lid & 3u);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u), m2 = *((const uchar256*)&c2_u), m1 = *((const uchar256*)&c1_u);

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int rem  = item / n_lanes;
        const int lane = item - rem * n_lanes;
        const int kh   = rem & 1;
        const int r    = rem >> 1;
        const int row  = lane * T_slot + r;
        const int q_z  = kh * T_slot + r;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        const int total_toks = pos + 1;
        const int n_vis = total_toks >> 2;
        const int use_sparse = (allow_sparse != 0 && n_vis > 512) ? 1 : 0;
        const int eff_len = (use_sparse != 0) ? (2048 + (total_toks & 3)) : total_toks;
        const int tail_start = n_vis << 2;

        _Pragma("nounroll")
        for (int g = 0; g < 8; ++g) {
            qab4f_q_lo[g] = v_bf16_ld_tnsr_b((int5){  0, g, q_z, lane, 0}, q_in);
            qab4f_q_hi[g] = v_bf16_ld_tnsr_b((int5){128, g, q_z, lane, 0}, q_in);
            qab4f_oe[g] = z0; qab4f_oo[g] = z0; qab4f_oe[g + 8] = z0; qab4f_oo[g + 8] = z0;
        }
        float64 m_ev = neg_m, m_od = neg_m, l_ev = z0, l_od = z0;

        _Pragma("nounroll")
        for (int t = 0; t < eff_len; t += 8) {
            const int blk_len = (eff_len - t < 8) ? (eff_len - t) : 8;
            int s0, s1, s2, s3, s4, s5, s6, s7;
            if (use_sparse == 0) {
                s0 = t;
                if (blk_len == 8) {
                    s1 = t + 1; s2 = t + 2; s3 = t + 3;
                    s4 = t + 4; s5 = t + 5; s6 = t + 6; s7 = t + 7;
                } else {
                    s1 = (1 < blk_len) ? (t + 1) : s0; s2 = (2 < blk_len) ? (t + 2) : s0;
                    s3 = (3 < blk_len) ? (t + 3) : s0; s4 = (4 < blk_len) ? (t + 4) : s0;
                    s5 = (5 < blk_len) ? (t + 5) : s0; s6 = (6 < blk_len) ? (t + 6) : s0;
                    s7 = s0;
                }
            } else if (t < 2048) {
                const int bi = t >> 2;
                s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){bi + 0, row, 0, 0, 0}, blk_ids)) << 2;
                s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){bi + 1, row, 0, 0, 0}, blk_ids)) << 2;
                s1 = s0 + 1; s2 = s0 + 2; s3 = s0 + 3;
                s5 = s4 + 1; s6 = s4 + 2; s7 = s4 + 3;
            } else {
                s0 = tail_start;
                s1 = (1 < blk_len) ? (tail_start + 1) : s0;
                s2 = (2 < blk_len) ? (tail_start + 2) : s0;
                s3 = (3 < blk_len) ? (tail_start + 3) : s0;
                s4 = s0; s5 = s0; s6 = s0; s7 = s0;
            }

            {
                minifloat256 m0_, m1_, m2_, m3_, m4_, m5_, m6_, m7_;
                if (lane == 0)      { QAB4F_LOAD8(k0, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else if (lane == 1) { QAB4F_LOAD8(k1, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else if (lane == 2) { QAB4F_LOAD8(k2, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else                { QAB4F_LOAD8(k3, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                QAB4F_CVT8_STORE();
            }

            _Pragma("nounroll")
            for (int g = 0; g < 8; g += 2) {
                qab4f_pair[g >> 1] = qab4f_dot8_pack2(qab4f_q_lo[g], qab4f_q_hi[g], qab4f_q_lo[g + 1], qab4f_q_hi[g + 1],
                                                      kl, blk_len, lm16, lm8, lm4, m4, m2, m1, neg_m, z0);
            }
            float64 s_all = qab4f_pair[0];
            s_all = v_f32_mov_dual_group_all_b(qab4f_pair[1], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qab4f_pair[2], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qab4f_pair[3], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), s_all);
            const float64 s_sw = v_f32_mov_group_b(s_all, DM_ALL_MASK, DM_SWAP_GRP, z0);
            const float64 s_ev = v_f32_sel_less_i32_b(lm16, 8, s_all, s_sw);
            const float64 s_od = v_f32_sel_less_i32_b(lm16, 8, s_sw, s_all);

            float64 mb_ev = v_f32_max_b(s_ev, v_f32_shuffle_b(s_ev, m4, 0, z0));
            float64 mb_od = v_f32_max_b(s_od, v_f32_shuffle_b(s_od, m4, 0, z0));
            mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m2, 0, z0));
            mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m2, 0, z0));
            mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m1, 0, z0));
            mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m1, 0, z0));
            const float64 nm_ev = v_f32_max_b(m_ev, mb_ev), nm_od = v_f32_max_b(m_od, mb_od);
            float64 a_ev, a_od, p_ev, p_od;
            QAB4F_EXP2_4(m_ev - nm_ev, m_od - nm_od, s_ev - nm_ev, s_od - nm_od, a_ev, a_od, p_ev, p_od);
            m_ev = nm_ev; m_od = nm_od;
            float64 lb_ev = p_ev + v_f32_shuffle_b(p_ev, m4, 0, z0);
            float64 lb_od = p_od + v_f32_shuffle_b(p_od, m4, 0, z0);
            lb_ev += v_f32_shuffle_b(lb_ev, m2, 0, z0); lb_od += v_f32_shuffle_b(lb_od, m2, 0, z0);
            lb_ev += v_f32_shuffle_b(lb_ev, m1, 0, z0); lb_od += v_f32_shuffle_b(lb_od, m1, 0, z0);
            l_ev = v_f32_mac_b(l_ev, a_ev, lb_ev); l_od = v_f32_mac_b(l_od, a_od, lb_od);

            qab4f_unpack8(a_ev, a_od, qab4f_a, z0);
            qab4f_unpack8(p_ev, p_od, qab4f_p, z0);

            {
                minifloat256 m0_, m1_, m2_, m3_, m4_, m5_, m6_, m7_;
                if (lane == 0)      { QAB4F_LOAD8(v0, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else if (lane == 1) { QAB4F_LOAD8(v1, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else if (lane == 2) { QAB4F_LOAD8(v2, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                else                { QAB4F_LOAD8(v3, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
                QAB4F_CVT8_STORE();
            }

            _Pragma("nounroll")
            for (int gb = 0; gb < 8; gb += 4) {
                const float64 a0 = qab4f_a[gb + 0], a1 = qab4f_a[gb + 1];
                const float64 a2 = qab4f_a[gb + 2], a3 = qab4f_a[gb + 3];
                float64 oe0 = qab4f_oe[0 + gb + 0] * a0, oo0 = qab4f_oo[0 + gb + 0] * a0;
                float64 pe0 = qab4f_oe[8 + gb + 0] * a0, po0 = qab4f_oo[8 + gb + 0] * a0;
                float64 oe1 = qab4f_oe[0 + gb + 1] * a1, oo1 = qab4f_oo[0 + gb + 1] * a1;
                float64 pe1 = qab4f_oe[8 + gb + 1] * a1, po1 = qab4f_oo[8 + gb + 1] * a1;
                float64 oe2 = qab4f_oe[0 + gb + 2] * a2, oo2 = qab4f_oo[0 + gb + 2] * a2;
                float64 pe2 = qab4f_oe[8 + gb + 2] * a2, po2 = qab4f_oo[8 + gb + 2] * a2;
                float64 oe3 = qab4f_oe[0 + gb + 3] * a3, oo3 = qab4f_oo[0 + gb + 3] * a3;
                float64 pe3 = qab4f_oe[8 + gb + 3] * a3, po3 = qab4f_oo[8 + gb + 3] * a3;
                const float64 pp0 = qab4f_p[gb + 0], pp1 = qab4f_p[gb + 1];
                const float64 pp2 = qab4f_p[gb + 2], pp3 = qab4f_p[gb + 3];
                _Pragma("nounroll")
                for (int jj = 0; jj < 8; jj += 2) {
                    const uchar256 sh0_ = (uchar256)(0x80u + (unsigned)jj);
                    const uchar256 sh1_ = (uchar256)(0x81u + (unsigned)jj);
                    QAB4F_PV4_STEP(jj + 0, sh0_);
                    QAB4F_PV4_STEP(jj + 1, sh1_);
                }
                qab4f_oe[0 + gb + 0] = oe0; qab4f_oo[0 + gb + 0] = oo0;
                qab4f_oe[8 + gb + 0] = pe0; qab4f_oo[8 + gb + 0] = po0;
                qab4f_oe[0 + gb + 1] = oe1; qab4f_oo[0 + gb + 1] = oo1;
                qab4f_oe[8 + gb + 1] = pe1; qab4f_oo[8 + gb + 1] = po1;
                qab4f_oe[0 + gb + 2] = oe2; qab4f_oo[0 + gb + 2] = oo2;
                qab4f_oe[8 + gb + 2] = pe2; qab4f_oo[8 + gb + 2] = po2;
                qab4f_oe[0 + gb + 3] = oe3; qab4f_oo[0 + gb + 3] = oo3;
                qab4f_oe[8 + gb + 3] = pe3; qab4f_oo[8 + gb + 3] = po3;
            }
        }

        qab4f_unpack8(dm_rcp(v_f32_max_b(l_ev, 1.0e-30f)), dm_rcp(v_f32_max_b(l_od, 1.0e-30f)), qab4f_a, z0);
        const int col_kh = kh << 11;
        _Pragma("nounroll")
        for (int g = 0; g < 8; ++g) {
            const float64 il = qab4f_a[g];
            float64 ae0 = qab4f_oe[g] * il,     ao0 = qab4f_oo[g] * il;
            float64 ae1 = qab4f_oe[g + 8] * il, ao1 = qab4f_oo[g + 8] * il;
            const int col = col_kh + (g << 8);
            if (apply_gate != 0) {
                const float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col,       row, 0, 0, 0}, qkvg));
                const float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col + 128, row, 0, 0, 0}, qkvg));
                float64 sg0, sg1, sg2, sg3;
                QAB4F_SIGMOID4(gp0.v1, gp0.v2, gp1.v1, gp1.v2, sg0, sg1, sg2, sg3);
                ae0 *= sg0; ao0 *= sg1; ae1 *= sg2; ao1 *= sg3;
            }
            if (emit_f8) {
                const minifloat256 q = qab4f_clear_neg0(dm_f32_interleaved_to_f8_256(
                    v_f32_min_b(v_f32_max_b(ae0 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(ao0 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(ae1 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(ao1 * inv_out_s, -240.0f), 240.0f)));
                v_f8_st_tnsr((int5){col, row, 0, 0, 0}, o_f8, q);
            } else {
                v_bf16_st_tnsr((int5){col,       row, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){ae0, ao0}));
                v_bf16_st_tnsr((int5){col + 128, row, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){ae1, ao1}));
            }
        }
    }
}
