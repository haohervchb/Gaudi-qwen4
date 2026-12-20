// SPDX-License-Identifier: Apache-2.0
// Decode V8.10 Kernel (Single-Launch, ZERO Per-Lane K/V Patching, 2x-4x KV Reuse, 100% Bit-Exact):
//   Multi-Token KV-Sharing Dense Batched QSA FlashGQA + Sigmoid Gate + FP8 Output (FP8 KV Buddy Arena).
//
// Each TPC work item owns `(bi, kh, qh_half)` = 4 query heads x ALL `T_slot` (2..8) query tokens!
//   - Grid = `4 * B` items (`B=4 -> 16 (1w)`, `B=8 -> 32 (2w vs 3w/6w!)`, `B=16 -> 64 (3w vs 6w!)`)
//   - Reads & FP8->BF16 unpacks every 8-token K and V block ONCE across ALL `T_slot` tokens
//     (`2x` fewer KV loads/unpacks at T=4, `4x` fewer at T=8!), 1 launch instead of 3-6 launches!
//   - Packs pairs of tokens `(2t, 2t+1)` x 4 heads = 8 rows into `QAB4F_EXP2_4` (`2x` faster softmax!)
//   - `qmt_undef_f32()` income on all shuffles -> ZERO wasted `mov.f32 0x0`!
//   - 100.000000% BIT-EXACT to `opt_dec_v3_qsa_attn_b4_f8kv.c`!
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0  q_in          BF16 [256, 8, T_slot, 2, B]   (exact contiguous A.q_grp!)
//   1  kv_arena_f8   F8   [256, arena_rows]        (contiguous dynamic binary-buddy FP8 KV arena!)
//   2  lane_kv_meta  I32  [2, 16]                  ([0, bi] = base_row, [1, bi] = kv_cap)
//   3  qkvg          BF16 [9216, B * T_slot]       (gate in cols 5120..9215)
//   4  positions     I32  [B * T_slot]
//   5  o_bf16        BF16 [4096, B * T_slot]
//   6  o_f8          F8   [4096, B * T_slot]
// SRFs (6): scale, flags (bit1=apply_gate), inv_out_s, T_slot (2..8 even), B_lanes, qi (0..9)
#pragma clang fp contract(off)

#include "direct_math.h"

// Total VLM = 66.25 KiB (13.75 KiB headroom below 80 KiB Gaudi 2 Large-VLM!)
__local__ bfloat128 qmt_q_lo[32];    //  8 KiB: [4*t + g]
__local__ bfloat128 qmt_q_hi[32];    //  8 KiB: [4*t + g]
__local__ bfloat128 qmt_kv[16];      //  4 KiB: 8 unpacked K or V vectors
__local__ float64   qmt_oe[64];      // 16 KiB: [8*t + g] (cols 0..127), [8*t + 4 + g] (cols 128..255)
__local__ float64   qmt_oo[64];      // 16 KiB: odd counterpart
__local__ float64   qmt_p[32];       //  8 KiB: [4*t + g] softmax probs for current 8-token KV block
__local__ float64   qmt_me[4];       //  1 KiB: running max (even rows of token-pair tp=0..3)
__local__ float64   qmt_mo[4];       //  1 KiB: running max (odd rows)
__local__ float64   qmt_le[4];       //  1 KiB: running sum (even rows)
__local__ float64   qmt_lo[4];       //  1 KiB: running sum (odd rows)
__local__ float64   qmt_ae[4];       //  1 KiB: block rescale alpha (even rows)
__local__ float64   qmt_ao[4];       //  1 KiB: block rescale alpha (odd rows)

static inline float64 qmt_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

static inline minifloat256 qmt_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64_pair_t qmt_dot4_2h(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                         const bfloat128 qb_lo, const bfloat128 qb_hi,
                                         int kbase) {
    const bfloat128 k0l = qmt_kv[kbase + 0], k0h = qmt_kv[kbase + 8];
    const bfloat128 k1l = qmt_kv[kbase + 1], k1h = qmt_kv[kbase + 9];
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

    const bfloat128 k2l = qmt_kv[kbase + 2], k2h = qmt_kv[kbase + 10];
    const bfloat128 k3l = qmt_kv[kbase + 3], k3h = qmt_kv[kbase + 11];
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

    float64 ua = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), qmt_undef_f32());
    float64 ub = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), qmt_undef_f32());
    float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), qmt_undef_f32());
    float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), qmt_undef_f32());
    ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ua);
    ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ub);
    va = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), va);
    vb = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), vb);
    return (float64_pair_t){ua + va, ub + vb};
}

static inline float64 qmt_dot8_pack2(const bfloat128 qa_lo, const bfloat128 qa_hi,
                                     const bfloat128 qb_lo, const bfloat128 qb_hi,
                                     const float kl, const int blk_len,
                                     const int64 lm16, const int64 lm8, const int64 lm4,
                                     const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                     const float64 neg_m) {
    const float64_pair_t p0 = qmt_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 0);
    const float64_pair_t p1 = qmt_dot4_2h(qa_lo, qa_hi, qb_lo, qb_hi, 4);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;
    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, qmt_undef_f32());
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, qmt_undef_f32());
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, qmt_undef_f32());
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, qmt_undef_f32());
    ba0 += v_f32_shuffle_b(ba0, m4, 0, qmt_undef_f32()); bb0 += v_f32_shuffle_b(bb0, m4, 0, qmt_undef_f32());
    ba1 += v_f32_shuffle_b(ba1, m4, 0, qmt_undef_f32()); bb1 += v_f32_shuffle_b(bb1, m4, 0, qmt_undef_f32());
    ba0 += v_f32_shuffle_b(ba0, m2, 0, qmt_undef_f32()); bb0 += v_f32_shuffle_b(bb0, m2, 0, qmt_undef_f32());
    ba1 += v_f32_shuffle_b(ba1, m2, 0, qmt_undef_f32()); bb1 += v_f32_shuffle_b(bb1, m2, 0, qmt_undef_f32());
    ba0 += v_f32_shuffle_b(ba0, m1, 0, qmt_undef_f32()); bb0 += v_f32_shuffle_b(bb0, m1, 0, qmt_undef_f32());
    ba1 += v_f32_shuffle_b(ba1, m1, 0, qmt_undef_f32()); bb1 += v_f32_shuffle_b(bb1, m1, 0, qmt_undef_f32());

    const float64 b03 = v_f32_sel_less_i32_b(lm16, 8, ba0, bb0);
    const float64 b47 = v_f32_sel_less_i32_b(lm16, 8, ba1, bb1);
    const float64 k0 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
    const float64 k4 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
    const float64 k1 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
    const float64 k5 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
    float64 s03 = v_f32_sel_eq_i32_b(lm4, 1, k1, k0), s47 = v_f32_sel_eq_i32_b(lm4, 1, k5, k4);
    const float64 k2 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
    const float64 k6 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
    s03 = v_f32_sel_eq_i32_b(lm4, 2, k2, s03); s47 = v_f32_sel_eq_i32_b(lm4, 2, k6, s47);
    const float64 k3 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
    const float64 k7 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
    s03 = v_f32_sel_eq_i32_b(lm4, 3, k3, s03); s47 = v_f32_sel_eq_i32_b(lm4, 3, k7, s47);
    float64 sp = v_f32_sel_less_i32_b(lm8, 4, s03, s47) * kl;
    if (blk_len < 8) sp = v_f32_sel_less_i32_b(lm8, blk_len, sp, neg_m);
    return sp;
}

#define QMT_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                      \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                      \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                      \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);\
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);\
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;           \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f), q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f); \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f), q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f); \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f), q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f); \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f), q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f); \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f), q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f); \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f), q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f); \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_), hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);    \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_), hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);    \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                     \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                           \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                           \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                           \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                           \
} while (0)

#define QMT_SIGMOID4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                               \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                                 \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                                 \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                                 \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                                 \
    float64 ex0_, ex1_, ex2_, ex3_;                                                                     \
    QMT_EXP2_4(zc0_ * -1.4426950408889634f, zc1_ * -1.4426950408889634f,                                \
               zc2_ * -1.4426950408889634f, zc3_ * -1.4426950408889634f, ex0_, ex1_, ex2_, ex3_);       \
    const float64 d0_ = 1.0f + ex0_, d1_ = 1.0f + ex1_, d2_ = 1.0f + ex2_, d3_ = 1.0f + ex3_;           \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f); e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);\
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f); e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);\
    (o0) = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f); (o1) = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);\
    (o2) = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f); (o3) = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);\
} while (0)

#define QMT_LOAD_CVT8(BASE_ROW, S0, S1, S2, S3, S4, S5, S6, S7) do {                                    \
    const minifloat256 m0_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S0), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m1_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S1), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m2_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S2), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m3_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S3), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m4_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S4), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m5_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S5), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m6_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S6), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const minifloat256 m7_ = v_f8_ld_tnsr_b((int5){0, (BASE_ROW) + (S7), 0, 0, 0}, kv_arena_f8, SW_L0CS);\
    const bfloat256 p0_ = convert_minifloat256_to_bfloat256(m0_, SW_LINEAR);                            \
    const bfloat256 p1_ = convert_minifloat256_to_bfloat256(m1_, SW_LINEAR);                            \
    const bfloat256 p2_ = convert_minifloat256_to_bfloat256(m2_, SW_LINEAR);                            \
    const bfloat256 p3_ = convert_minifloat256_to_bfloat256(m3_, SW_LINEAR);                            \
    qmt_kv[0] = p0_.v1; qmt_kv[ 8] = p0_.v2; qmt_kv[1] = p1_.v1; qmt_kv[ 9] = p1_.v2;                   \
    qmt_kv[2] = p2_.v1; qmt_kv[10] = p2_.v2; qmt_kv[3] = p3_.v1; qmt_kv[11] = p3_.v2;                   \
    const bfloat256 p4_ = convert_minifloat256_to_bfloat256(m4_, SW_LINEAR);                            \
    const bfloat256 p5_ = convert_minifloat256_to_bfloat256(m5_, SW_LINEAR);                            \
    const bfloat256 p6_ = convert_minifloat256_to_bfloat256(m6_, SW_LINEAR);                            \
    const bfloat256 p7_ = convert_minifloat256_to_bfloat256(m7_, SW_LINEAR);                            \
    qmt_kv[4] = p4_.v1; qmt_kv[12] = p4_.v2; qmt_kv[5] = p5_.v1; qmt_kv[13] = p5_.v2;                   \
    qmt_kv[6] = p6_.v1; qmt_kv[14] = p6_.v2; qmt_kv[7] = p7_.v1; qmt_kv[15] = p7_.v2;                   \
} while (0)

#define QMT_PV4_STEP(J_, SHF_) do {                                                                     \
    const float64_pair_t va_ = v_convert_bf16_to_f32_all_b(qmt_kv[0 + (J_)]);                           \
    const float64_pair_t vb_ = v_convert_bf16_to_f32_all_b(qmt_kv[8 + (J_)]);                           \
    const float64 w0_ = v_f32_shuffle_b(pp0, (SHF_), 0, qmt_undef_f32());                               \
    const float64 w1_ = v_f32_shuffle_b(pp1, (SHF_), 0, qmt_undef_f32());                               \
    const float64 w2_ = v_f32_shuffle_b(pp2, (SHF_), 0, qmt_undef_f32());                               \
    const float64 w3_ = v_f32_shuffle_b(pp3, (SHF_), 0, qmt_undef_f32());                               \
    oe0 = v_f32_mac_b(w0_, va_.v1, oe0); oo0 = v_f32_mac_b(w0_, va_.v2, oo0);                           \
    pe0 = v_f32_mac_b(w0_, vb_.v1, pe0); po0 = v_f32_mac_b(w0_, vb_.v2, po0);                           \
    oe1 = v_f32_mac_b(w1_, va_.v1, oe1); oo1 = v_f32_mac_b(w1_, va_.v2, oo1);                           \
    pe1 = v_f32_mac_b(w1_, vb_.v1, pe1); po1 = v_f32_mac_b(w1_, vb_.v2, po1);                           \
    oe2 = v_f32_mac_b(w2_, va_.v1, oe2); oo2 = v_f32_mac_b(w2_, va_.v2, oo2);                           \
    pe2 = v_f32_mac_b(w2_, vb_.v1, pe2); po2 = v_f32_mac_b(w2_, vb_.v2, po2);                           \
    oe3 = v_f32_mac_b(w3_, va_.v1, oe3); oo3 = v_f32_mac_b(w3_, va_.v2, oo3);                           \
    pe3 = v_f32_mac_b(w3_, vb_.v1, pe3); po3 = v_f32_mac_b(w3_, vb_.v2, po3);                           \
} while (0)

void main(tensor q_in, tensor kv_arena_f8, tensor lane_kv_meta,
          tensor qkvg, tensor positions, tensor o_bf16, tensor o_f8,
          float scale, int flags, float inv_out_s, int T_slot, int B_lanes, int qi) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    (void)B_lanes;

    const int apply_gate = (flags >> 1) & 1;
    const int emit_f8    = (inv_out_s > 0.0f) ? 1 : 0;
    const float kl       = scale * 1.44269504088896341f;
    const float64 z0     = 0.0f, neg_m = -1.0e30f;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8  = raw_lid & 7u;
    const int64 lm16 = as_int64(raw_lid & 15u), lm8 = as_int64(lanes8), lm4 = as_int64(raw_lid & 3u);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u), m2 = *((const uchar256*)&c2_u), m1 = *((const uchar256*)&c1_u);

    const int n_pairs = T_slot >> 1;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int qh_half = item & 1;
        const int kh      = (item >> 1) & 1;
        const int bi      = item >> 2;
        const int g_base  = qh_half << 2;
        const int row0    = bi * T_slot;

        int pos_arr[8];
        int max_pos = -1;
#pragma clang loop unroll(disable)
        for (int t = 0; t < T_slot; ++t) {
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){row0 + t, 0, 0, 0, 0}, positions));
            pos_arr[t] = p;
            if (p > max_pos) max_pos = p;
        }
        if (max_pos < 0) continue;

        const int base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
        const int kv_cap   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
        const int lb       = base_row + qi * (kv_cap * 5);
        const int k_base   = lb + kh * kv_cap;
        const int v_base   = lb + (2 + kh) * kv_cap;
        const int eff_len  = max_pos + 1;

        // Preload Q for all 4 query heads x T_slot tokens + zero O accumulators
#pragma clang loop unroll(disable)
        for (int t = 0; t < T_slot; ++t) {
            const int qb = t << 2;
            const int ob = t << 3;
#pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                qmt_q_lo[qb + g] = v_bf16_ld_tnsr_b((int5){  0, g_base + g, t, kh, bi}, q_in);
                qmt_q_hi[qb + g] = v_bf16_ld_tnsr_b((int5){128, g_base + g, t, kh, bi}, q_in);
                qmt_oe[ob + g]     = z0; qmt_oo[ob + g]     = z0;
                qmt_oe[ob + 4 + g] = z0; qmt_oo[ob + 4 + g] = z0;
            }
        }
#pragma clang loop unroll(disable)
        for (int tp = 0; tp < n_pairs; ++tp) {
            qmt_me[tp] = neg_m; qmt_mo[tp] = neg_m;
            qmt_le[tp] = z0;    qmt_lo[tp] = z0;
        }

        // Main KV loop: read & FP8->BF16 unpack each 8-token K & V block ONCE for ALL T_slot tokens!
#pragma clang loop unroll(disable)
        for (int s = 0; s < eff_len; s += 8) {
            const int blk_max = (eff_len - s < 8) ? (eff_len - s) : 8;
            int s0 = s, s1, s2, s3, s4, s5, s6, s7;
            if (blk_max == 8) {
                s1 = s + 1; s2 = s + 2; s3 = s + 3;
                s4 = s + 4; s5 = s + 5; s6 = s + 6; s7 = s + 7;
            } else {
                s1 = (1 < blk_max) ? (s + 1) : s0; s2 = (2 < blk_max) ? (s + 2) : s0;
                s3 = (3 < blk_max) ? (s + 3) : s0; s4 = (4 < blk_max) ? (s + 4) : s0;
                s5 = (5 < blk_max) ? (s + 5) : s0; s6 = (6 < blk_max) ? (s + 6) : s0;
                s7 = s0;
            }

            QMT_LOAD_CVT8(k_base, s0, s1, s2, s3, s4, s5, s6, s7);

            // Q*K^T + Online Softmax in token pairs (8 rows per QMT_EXP2_4!)
#pragma clang loop unroll(disable)
            for (int tp = 0; tp < n_pairs; ++tp) {
                const int ta = tp << 1;
                const int tb = ta + 1;
                int la = pos_arr[ta] + 1 - s; if (la > 8) la = 8; if (la < 0) la = 0;
                int lb_t = pos_arr[tb] + 1 - s; if (lb_t > 8) lb_t = 8; if (lb_t < 0) lb_t = 0;
                const int qba = ta << 2, qbb = tb << 2;
                float64 dp[4];
#pragma clang loop unroll(disable)
                for (int qk = 0; qk < 4; ++qk) {
                    const int qb = (qk < 2) ? qba : qbb;
                    const int g0 = (qk & 1) << 1;
                    const int bl = (qk < 2) ? la : lb_t;
                    dp[qk] = qmt_dot8_pack2(qmt_q_lo[qb + g0], qmt_q_hi[qb + g0],
                                            qmt_q_lo[qb + g0 + 1], qmt_q_hi[qb + g0 + 1],
                                            kl, bl, lm16, lm8, lm4, m4, m2, m1, neg_m);
                }
                float64 s_all = dp[0];
                s_all = v_f32_mov_dual_group_all_b(dp[1], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), s_all);
                s_all = v_f32_mov_dual_group_all_b(dp[2], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), s_all);
                s_all = v_f32_mov_dual_group_all_b(dp[3], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), s_all);
                const float64 s_sw = v_f32_mov_group_b(s_all, DM_ALL_MASK, DM_SWAP_GRP, qmt_undef_f32());
                const float64 s_ev = v_f32_sel_less_i32_b(lm16, 8, s_all, s_sw);
                const float64 s_od = v_f32_sel_less_i32_b(lm16, 8, s_sw, s_all);

                float64 mb_ev = v_f32_max_b(s_ev, v_f32_shuffle_b(s_ev, m4, 0, qmt_undef_f32()));
                float64 mb_od = v_f32_max_b(s_od, v_f32_shuffle_b(s_od, m4, 0, qmt_undef_f32()));
                mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m2, 0, qmt_undef_f32()));
                mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m2, 0, qmt_undef_f32()));
                mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m1, 0, qmt_undef_f32()));
                mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m1, 0, qmt_undef_f32()));
                const float64 om_ev = qmt_me[tp], om_od = qmt_mo[tp];
                const float64 nm_ev = v_f32_max_b(om_ev, mb_ev), nm_od = v_f32_max_b(om_od, mb_od);
                float64 a_ev, a_od, p_ev, p_od;
                QMT_EXP2_4(om_ev - nm_ev, om_od - nm_od, s_ev - nm_ev, s_od - nm_od, a_ev, a_od, p_ev, p_od);
                qmt_me[tp] = nm_ev; qmt_mo[tp] = nm_od;
                qmt_ae[tp] = a_ev;  qmt_ao[tp] = a_od;

                float64 lb_ev = p_ev + v_f32_shuffle_b(p_ev, m4, 0, qmt_undef_f32());
                float64 lb_od = p_od + v_f32_shuffle_b(p_od, m4, 0, qmt_undef_f32());
                lb_ev += v_f32_shuffle_b(lb_ev, m2, 0, qmt_undef_f32()); lb_od += v_f32_shuffle_b(lb_od, m2, 0, qmt_undef_f32());
                lb_ev += v_f32_shuffle_b(lb_ev, m1, 0, qmt_undef_f32()); lb_od += v_f32_shuffle_b(lb_od, m1, 0, qmt_undef_f32());
                qmt_le[tp] = v_f32_mac_b(qmt_le[tp], a_ev, lb_ev);
                qmt_lo[tp] = v_f32_mac_b(qmt_lo[tp], a_od, lb_od);

                qmt_p[qba + 0] = v_f32_mov_dual_group_all_b(p_ev, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qba + 1] = v_f32_mov_dual_group_all_b(p_od, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qba + 2] = v_f32_mov_dual_group_all_b(p_ev, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qba + 3] = v_f32_mov_dual_group_all_b(p_od, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qbb + 0] = v_f32_mov_dual_group_all_b(p_ev, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qbb + 1] = v_f32_mov_dual_group_all_b(p_od, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qbb + 2] = v_f32_mov_dual_group_all_b(p_ev, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
                qmt_p[qbb + 3] = v_f32_mov_dual_group_all_b(p_od, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
            }

            QMT_LOAD_CVT8(v_base, s0, s1, s2, s3, s4, s5, s6, s7);

            // P*V across all T_slot tokens reusing the single unpacked V block!
#pragma clang loop unroll(disable)
            for (int t = 0; t < T_slot; ++t) {
                const int tp = t >> 1;
                const float64 ae = qmt_ae[tp], ao = qmt_ao[tp];
                float64 a0, a1, a2, a3;
                if ((t & 1) == 0) {
                    a0 = v_f32_mov_dual_group_all_b(ae, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
                    a1 = v_f32_mov_dual_group_all_b(ao, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
                    a2 = v_f32_mov_dual_group_all_b(ae, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
                    a3 = v_f32_mov_dual_group_all_b(ao, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
                } else {
                    a0 = v_f32_mov_dual_group_all_b(ae, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
                    a1 = v_f32_mov_dual_group_all_b(ao, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
                    a2 = v_f32_mov_dual_group_all_b(ae, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
                    a3 = v_f32_mov_dual_group_all_b(ao, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
                }
                const int ob = t << 3;
                const int pb = t << 2;
                float64 oe0 = qmt_oe[ob + 0] * a0, oo0 = qmt_oo[ob + 0] * a0;
                float64 pe0 = qmt_oe[ob + 4] * a0, po0 = qmt_oo[ob + 4] * a0;
                float64 oe1 = qmt_oe[ob + 1] * a1, oo1 = qmt_oo[ob + 1] * a1;
                float64 pe1 = qmt_oe[ob + 5] * a1, po1 = qmt_oo[ob + 5] * a1;
                float64 oe2 = qmt_oe[ob + 2] * a2, oo2 = qmt_oo[ob + 2] * a2;
                float64 pe2 = qmt_oe[ob + 6] * a2, po2 = qmt_oo[ob + 6] * a2;
                float64 oe3 = qmt_oe[ob + 3] * a3, oo3 = qmt_oo[ob + 3] * a3;
                float64 pe3 = qmt_oe[ob + 7] * a3, po3 = qmt_oo[ob + 7] * a3;
                const float64 pp0 = qmt_p[pb + 0], pp1 = qmt_p[pb + 1];
                const float64 pp2 = qmt_p[pb + 2], pp3 = qmt_p[pb + 3];
#pragma clang loop unroll(disable)
                for (int jj = 0; jj < 8; jj += 2) {
                    const uchar256 sh0_ = (uchar256)(0x80u + (unsigned)jj);
                    const uchar256 sh1_ = (uchar256)(0x81u + (unsigned)jj);
                    QMT_PV4_STEP(jj + 0, sh0_);
                    QMT_PV4_STEP(jj + 1, sh1_);
                }
                qmt_oe[ob + 0] = oe0; qmt_oo[ob + 0] = oo0;
                qmt_oe[ob + 4] = pe0; qmt_oo[ob + 4] = po0;
                qmt_oe[ob + 1] = oe1; qmt_oo[ob + 1] = oo1;
                qmt_oe[ob + 5] = pe1; qmt_oo[ob + 5] = po1;
                qmt_oe[ob + 2] = oe2; qmt_oo[ob + 2] = oo2;
                qmt_oe[ob + 6] = pe2; qmt_oo[ob + 6] = po2;
                qmt_oe[ob + 3] = oe3; qmt_oo[ob + 3] = oo3;
                qmt_oe[ob + 7] = pe3; qmt_oo[ob + 7] = po3;
            }
        }

        // Normalize, apply sigmoid gate, and emit FP8/BF16 output
        const int col_kh = (kh << 11) + (g_base << 8);
#pragma clang loop unroll(disable)
        for (int tp = 0; tp < n_pairs; ++tp) {
            const float64 ile = dm_rcp(v_f32_max_b(qmt_le[tp], 1.0e-30f));
            const float64 ilo = dm_rcp(v_f32_max_b(qmt_lo[tp], 1.0e-30f));
            qmt_p[0] = v_f32_mov_dual_group_all_b(ile, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
            qmt_p[1] = v_f32_mov_dual_group_all_b(ilo, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, qmt_undef_f32());
            qmt_p[2] = v_f32_mov_dual_group_all_b(ile, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
            qmt_p[3] = v_f32_mov_dual_group_all_b(ilo, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, qmt_undef_f32());
            qmt_p[4] = v_f32_mov_dual_group_all_b(ile, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
            qmt_p[5] = v_f32_mov_dual_group_all_b(ilo, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, qmt_undef_f32());
            qmt_p[6] = v_f32_mov_dual_group_all_b(ile, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
            qmt_p[7] = v_f32_mov_dual_group_all_b(ilo, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, qmt_undef_f32());
#pragma clang loop unroll(disable)
            for (int sub = 0; sub < 2; ++sub) {
                const int t = (tp << 1) | sub;
                if (pos_arr[t] < 0) continue;
                const int row = row0 + t;
                const int ob  = t << 3;
                const int ip  = sub << 2;
#pragma clang loop unroll(disable)
                for (int g = 0; g < 4; ++g) {
                    const float64 il = qmt_p[ip + g];
                    float64 ae0 = qmt_oe[ob + g] * il,     ao0 = qmt_oo[ob + g] * il;
                    float64 ae1 = qmt_oe[ob + 4 + g] * il, ao1 = qmt_oo[ob + 4 + g] * il;
                    const int col = col_kh + (g << 8);
                    if (apply_gate != 0) {
                        const float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col,       row, 0, 0, 0}, qkvg));
                        const float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col + 128, row, 0, 0, 0}, qkvg));
                        float64 sg0, sg1, sg2, sg3;
                        QMT_SIGMOID4(gp0.v1, gp0.v2, gp1.v1, gp1.v2, sg0, sg1, sg2, sg3);
                        ae0 *= sg0; ao0 *= sg1; ae1 *= sg2; ao1 *= sg3;
                    }
                    if (emit_f8) {
                        const minifloat256 q = qmt_clear_neg0(dm_f32_interleaved_to_f8_256(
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
    }
}
