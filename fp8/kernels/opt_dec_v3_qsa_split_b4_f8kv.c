// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3.2 Kernel:
//   8-Parallel Pipelined 4-Lane 24-TPC Batched Split-K QSA FlashGQA (FP8 KV Cache) for T_slot=1..2!
//
// V3.2 Optimizations over V3.0 (100% bit-exact numerical parity):
//   1. 8-Parallel Pipelined FP8 KV Loads (all 8 `v_f8_ld_tnsr_b` issued into 8 VRFs before convert -> 8x fewer HBM stalls!).
//   2. Zero-NOP 4-head x 256-dim unrolled 8-token P*V with constant shuffle masks (`0x80..0x87`) and `z0` income.
//   3. Cleaned `z0` income on all dot8/softmax/unpack shuffles & dual-group broadcasts.
//   4. Zero `qsb4f_slots[]` VLM bounce; direct scalar slot registers.
//
// Tensors (14 <= 16 TPC limit, dim 0 fastest):
//   0  q_in      BF16 [256, 8, T_slot * 2, n_lanes]
//   1..8 k0,v0..k3,v3 F8 [256, kv_cap, 2]
//   9  positions I32  [n_lanes * T_slot]
//   10 blk_ids   I32  [512, n_lanes * T_slot]
//   11 part_o    F32  [256, 8, n_splits, 2 * n_lanes * T_slot]
//   12 part_m    F32  [8, n_splits, 2 * n_lanes * T_slot]
//   13 part_l    F32  [8, n_splits, 2 * n_lanes * T_slot]
//
// SRFs (5): scale, n_splits, flags, T_slot, n_lanes.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 qsb4f_q_lo[8];
__local__ bfloat128 qsb4f_q_hi[8];
__local__ bfloat128 qsb4f_kv[16];
__local__ float64   qsb4f_pair[4];
__local__ float64   qsb4f_p[8];
__local__ float64   qsb4f_a[8];
__local__ float64   qsb4f_oe[16];
__local__ float64   qsb4f_oo[16];

static inline float64_pair_t qsb4f_dot4_2h(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                           const bfloat128 qb_lo, const bfloat128 qb_hi,
                                           int kbase, const float64 z0) {
    const bfloat128 k0l = qsb4f_kv[kbase + 0], k0h = qsb4f_kv[kbase + 8];
    const bfloat128 k1l = qsb4f_kv[kbase + 1], k1h = qsb4f_kv[kbase + 9];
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

    const bfloat128 k2l = qsb4f_kv[kbase + 2], k2h = qsb4f_kv[kbase + 10];
    const bfloat128 k3l = qsb4f_kv[kbase + 3], k3h = qsb4f_kv[kbase + 11];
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

static inline float64 qsb4f_dot8_pack2(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                       const bfloat128 qb_lo, const bfloat128 qb_hi,
                                       const float kl, const int blk_len,
                                       const int64 lm16, const int64 lm8, const int64 lm4,
                                       const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                       const float64 neg_m, const float64 z0) {
    const float64_pair_t p0 = qsb4f_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 0, z0);
    const float64_pair_t p1 = qsb4f_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 4, z0);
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

#define QSB4F_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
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

static inline void qsb4f_unpack8(const float64 ev, const float64 od, __local__ float64* dst, const float64 z0) {
    dst[0] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    dst[1] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, z0);
    dst[2] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    dst[3] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, z0);
    dst[4] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    dst[5] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, z0);
    dst[6] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
    dst[7] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z0);
}

#define QSB4F_LOAD8_CVT(TNSR, KH, S0, S1, S2, S3, S4, S5, S6, S7) do {                                   \
    const minifloat256 m0_ = v_f8_ld_tnsr_b((int5){0, (S0), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m1_ = v_f8_ld_tnsr_b((int5){0, (S1), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m2_ = v_f8_ld_tnsr_b((int5){0, (S2), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m3_ = v_f8_ld_tnsr_b((int5){0, (S3), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m4_ = v_f8_ld_tnsr_b((int5){0, (S4), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m5_ = v_f8_ld_tnsr_b((int5){0, (S5), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m6_ = v_f8_ld_tnsr_b((int5){0, (S6), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const minifloat256 m7_ = v_f8_ld_tnsr_b((int5){0, (S7), (KH), 0, 0}, (TNSR), SW_L0CS);               \
    const bfloat256 p0_ = convert_minifloat256_to_bfloat256(m0_, SW_LINEAR);                             \
    const bfloat256 p1_ = convert_minifloat256_to_bfloat256(m1_, SW_LINEAR);                             \
    const bfloat256 p2_ = convert_minifloat256_to_bfloat256(m2_, SW_LINEAR);                             \
    const bfloat256 p3_ = convert_minifloat256_to_bfloat256(m3_, SW_LINEAR);                             \
    qsb4f_kv[0] = p0_.v1; qsb4f_kv[ 8] = p0_.v2; qsb4f_kv[1] = p1_.v1; qsb4f_kv[ 9] = p1_.v2;            \
    qsb4f_kv[2] = p2_.v1; qsb4f_kv[10] = p2_.v2; qsb4f_kv[3] = p3_.v1; qsb4f_kv[11] = p3_.v2;            \
    const bfloat256 p4_ = convert_minifloat256_to_bfloat256(m4_, SW_LINEAR);                             \
    const bfloat256 p5_ = convert_minifloat256_to_bfloat256(m5_, SW_LINEAR);                             \
    const bfloat256 p6_ = convert_minifloat256_to_bfloat256(m6_, SW_LINEAR);                             \
    const bfloat256 p7_ = convert_minifloat256_to_bfloat256(m7_, SW_LINEAR);                             \
    qsb4f_kv[4] = p4_.v1; qsb4f_kv[12] = p4_.v2; qsb4f_kv[5] = p5_.v1; qsb4f_kv[13] = p5_.v2;            \
    qsb4f_kv[6] = p6_.v1; qsb4f_kv[14] = p6_.v2; qsb4f_kv[7] = p7_.v1; qsb4f_kv[15] = p7_.v2;            \
} while (0)

#define QSB4F_PV4_FULL_STEP(J_, SHF_) do {                                                               \
    const float64_pair_t va_ = v_convert_bf16_to_f32_all_b(qsb4f_kv[0 + (J_)]);                          \
    const float64_pair_t vb_ = v_convert_bf16_to_f32_all_b(qsb4f_kv[8 + (J_)]);                          \
    const float64 w0_ = v_f32_shuffle_b(pp0, (uchar256)(SHF_), 0, z0);                                   \
    const float64 w1_ = v_f32_shuffle_b(pp1, (uchar256)(SHF_), 0, z0);                                   \
    const float64 w2_ = v_f32_shuffle_b(pp2, (uchar256)(SHF_), 0, z0);                                   \
    const float64 w3_ = v_f32_shuffle_b(pp3, (uchar256)(SHF_), 0, z0);                                   \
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
          tensor positions, tensor blk_ids, tensor part_o, tensor part_m, tensor part_l,
          float scale, int n_splits, int flags, int T_slot, int n_lanes) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int allow_sparse = flags & 1;
    const int sp_cnt = (n_splits > 1) ? n_splits : 1;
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
        const int rk_all = item / sp_cnt;
        const int sp     = item - rk_all * sp_cnt;
        const int rem    = rk_all / n_lanes;
        const int lane   = rk_all - rem * n_lanes;
        const int kh     = rem & 1;
        const int r      = rem >> 1;
        const int row    = lane * T_slot + r;
        const int q_z    = kh * T_slot + r;
        const int rk_out = (row << 1) | kh;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, positions));
        const int total_toks = (pos >= 0) ? (pos + 1) : 0;
        const int n_vis = total_toks >> 2;
        const int use_sparse = (allow_sparse != 0 && n_vis > 512) ? 1 : 0;
        const int eff_len = (use_sparse != 0) ? (2048 + (total_toks & 3)) : total_toks;
        const int tail_start = n_vis << 2;

        const int n_blk8 = (eff_len + 7) >> 3;
        const int t_beg  = ((n_blk8 * sp) / sp_cnt) << 3;
        int t_end        = ((n_blk8 * (sp + 1)) / sp_cnt) << 3;
        if (t_end > eff_len) t_end = eff_len;

        if (t_beg >= t_end) {
            #pragma nounroll
            for (int g = 0; g < 8; ++g) {
                v_f32_st_tnsr((int5){  0, g, sp, rk_out, 0}, part_o, z0);
                v_f32_st_tnsr((int5){ 64, g, sp, rk_out, 0}, part_o, z0);
                v_f32_st_tnsr((int5){128, g, sp, rk_out, 0}, part_o, z0);
                v_f32_st_tnsr((int5){192, g, sp, rk_out, 0}, part_o, z0);
                v_f32_st_tnsr_partial((int5){g, sp, rk_out, 0, 0}, part_m, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){g, sp, rk_out, 0, 0}, part_l, z0, 0, 0);
            }
            continue;
        }

        #pragma nounroll
        for (int g = 0; g < 8; ++g) {
            qsb4f_q_lo[g] = v_bf16_ld_tnsr_b((int5){  0, g, q_z, lane, 0}, q_in);
            qsb4f_q_hi[g] = v_bf16_ld_tnsr_b((int5){128, g, q_z, lane, 0}, q_in);
            qsb4f_oe[g] = z0; qsb4f_oo[g] = z0; qsb4f_oe[g + 8] = z0; qsb4f_oo[g + 8] = z0;
        }
        float64 m_ev = neg_m, m_od = neg_m, l_ev = z0, l_od = z0;

        #pragma nounroll
        for (int t = t_beg; t < t_end; t += 8) {
            const int blk_len = (t_end - t < 8) ? (t_end - t) : 8;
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

            if (lane == 0)      { QSB4F_LOAD8_CVT(k0, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else if (lane == 1) { QSB4F_LOAD8_CVT(k1, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else if (lane == 2) { QSB4F_LOAD8_CVT(k2, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else                { QSB4F_LOAD8_CVT(k3, kh, s0, s1, s2, s3, s4, s5, s6, s7); }

            #pragma nounroll
            for (int g = 0; g < 8; g += 2) {
                qsb4f_pair[g >> 1] = qsb4f_dot8_pack2(qsb4f_q_lo[g], qsb4f_q_hi[g], qsb4f_q_lo[g + 1], qsb4f_q_hi[g + 1],
                                                      kl, blk_len, lm16, lm8, lm4, m4, m2, m1, neg_m, z0);
            }
            float64 s_all = qsb4f_pair[0];
            s_all = v_f32_mov_dual_group_all_b(qsb4f_pair[1], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qsb4f_pair[2], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qsb4f_pair[3], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), s_all);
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
            QSB4F_EXP2_4(m_ev - nm_ev, m_od - nm_od, s_ev - nm_ev, s_od - nm_od, a_ev, a_od, p_ev, p_od);
            m_ev = nm_ev; m_od = nm_od;
            float64 lb_ev = p_ev + v_f32_shuffle_b(p_ev, m4, 0, z0);
            float64 lb_od = p_od + v_f32_shuffle_b(p_od, m4, 0, z0);
            lb_ev += v_f32_shuffle_b(lb_ev, m2, 0, z0); lb_od += v_f32_shuffle_b(lb_od, m2, 0, z0);
            lb_ev += v_f32_shuffle_b(lb_ev, m1, 0, z0); lb_od += v_f32_shuffle_b(lb_od, m1, 0, z0);
            l_ev = v_f32_mac_b(l_ev, a_ev, lb_ev); l_od = v_f32_mac_b(l_od, a_od, lb_od);

            qsb4f_unpack8(a_ev, a_od, qsb4f_a, z0);
            qsb4f_unpack8(p_ev, p_od, qsb4f_p, z0);

            if (lane == 0)      { QSB4F_LOAD8_CVT(v0, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else if (lane == 1) { QSB4F_LOAD8_CVT(v1, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else if (lane == 2) { QSB4F_LOAD8_CVT(v2, kh, s0, s1, s2, s3, s4, s5, s6, s7); }
            else                { QSB4F_LOAD8_CVT(v3, kh, s0, s1, s2, s3, s4, s5, s6, s7); }

            #pragma nounroll
            for (int gb = 0; gb < 8; gb += 4) {
                const float64 a0 = qsb4f_a[gb + 0], a1 = qsb4f_a[gb + 1];
                const float64 a2 = qsb4f_a[gb + 2], a3 = qsb4f_a[gb + 3];
                float64 oe0 = qsb4f_oe[0 + gb + 0] * a0, oo0 = qsb4f_oo[0 + gb + 0] * a0;
                float64 pe0 = qsb4f_oe[8 + gb + 0] * a0, po0 = qsb4f_oo[8 + gb + 0] * a0;
                float64 oe1 = qsb4f_oe[0 + gb + 1] * a1, oo1 = qsb4f_oo[0 + gb + 1] * a1;
                float64 pe1 = qsb4f_oe[8 + gb + 1] * a1, po1 = qsb4f_oo[8 + gb + 1] * a1;
                float64 oe2 = qsb4f_oe[0 + gb + 2] * a2, oo2 = qsb4f_oo[0 + gb + 2] * a2;
                float64 pe2 = qsb4f_oe[8 + gb + 2] * a2, po2 = qsb4f_oo[8 + gb + 2] * a2;
                float64 oe3 = qsb4f_oe[0 + gb + 3] * a3, oo3 = qsb4f_oo[0 + gb + 3] * a3;
                float64 pe3 = qsb4f_oe[8 + gb + 3] * a3, po3 = qsb4f_oo[8 + gb + 3] * a3;
                const float64 pp0 = qsb4f_p[gb + 0], pp1 = qsb4f_p[gb + 1];
                const float64 pp2 = qsb4f_p[gb + 2], pp3 = qsb4f_p[gb + 3];
                QSB4F_PV4_FULL_STEP(0, 0x80u);
                QSB4F_PV4_FULL_STEP(1, 0x81u);
                QSB4F_PV4_FULL_STEP(2, 0x82u);
                QSB4F_PV4_FULL_STEP(3, 0x83u);
                QSB4F_PV4_FULL_STEP(4, 0x84u);
                QSB4F_PV4_FULL_STEP(5, 0x85u);
                QSB4F_PV4_FULL_STEP(6, 0x86u);
                QSB4F_PV4_FULL_STEP(7, 0x87u);
                qsb4f_oe[0 + gb + 0] = oe0; qsb4f_oo[0 + gb + 0] = oo0;
                qsb4f_oe[8 + gb + 0] = pe0; qsb4f_oo[8 + gb + 0] = po0;
                qsb4f_oe[0 + gb + 1] = oe1; qsb4f_oo[0 + gb + 1] = oo1;
                qsb4f_oe[8 + gb + 1] = pe1; qsb4f_oo[8 + gb + 1] = po1;
                qsb4f_oe[0 + gb + 2] = oe2; qsb4f_oo[0 + gb + 2] = oo2;
                qsb4f_oe[8 + gb + 2] = pe2; qsb4f_oo[8 + gb + 2] = po2;
                qsb4f_oe[0 + gb + 3] = oe3; qsb4f_oo[0 + gb + 3] = oo3;
                qsb4f_oe[8 + gb + 3] = pe3; qsb4f_oo[8 + gb + 3] = po3;
            }
        }

        qsb4f_unpack8(m_ev, m_od, qsb4f_a, z0);
        qsb4f_unpack8(l_ev, l_od, qsb4f_p, z0);
        #pragma nounroll
        for (int g = 0; g < 8; ++g) {
            v_f32_st_tnsr((int5){  0, g, sp, rk_out, 0}, part_o, qsb4f_oe[g]);
            v_f32_st_tnsr((int5){ 64, g, sp, rk_out, 0}, part_o, qsb4f_oo[g]);
            v_f32_st_tnsr((int5){128, g, sp, rk_out, 0}, part_o, qsb4f_oe[g + 8]);
            v_f32_st_tnsr((int5){192, g, sp, rk_out, 0}, part_o, qsb4f_oo[g + 8]);
            v_f32_st_tnsr_partial((int5){g, sp, rk_out, 0, 0}, part_m, qsb4f_a[g], 0, 0);
            v_f32_st_tnsr_partial((int5){g, sp, rk_out, 0, 0}, part_l, qsb4f_p[g], 0, 0);
        }
    }
}
