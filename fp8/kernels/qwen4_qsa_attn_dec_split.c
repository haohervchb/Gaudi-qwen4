// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 Split-K Block-8 Pure-VRF FlashGQA Decode — Partial Mode (D=256, 8Q/KV, 2 KV heads).
//
// Features:
//   - Splits the KV sequence across `n_splits` (up to 12 per KV head = 24 TPCs for T=1!) on 8-token boundaries so
//     every sparse split starts on an exact 2-block-ID pair in `blk_ids[0..511, r]`.
//   - Zero-spill Block-8 Pure-VRF D=256 inner loop:
//       * `v_bf16_mul_acc32_b` (no zeroing moves!) + early head-pair pack (2x fewer DG broadcasts/selects!).
//       * Single-Vector 8-Head Packed Online Softmax (`s_all, m_all, l_all` in ONE float64 each, ~48 cycles total!).
//       * Two 128-dim PV passes using ONLY 4 P regs (`P01..P67`)!
//   - Outputs unnormalized interleaved partial sums `part_o F32 [256, 8, n_splits, 2*T]` (`[even64, odd64, even64, odd64]`)
//     plus `part_m F32 [8, n_splits, 2*T]` and `part_l F32 [8, n_splits, 2*T]` for `qwen4_qsa_attn_dec_merge`.
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 q_in      BF16 [256, 8, T, 2]
//   1 k_cache   BF16 [256, kv_cap, 2]
//   2 v_cache   BF16 [256, kv_cap, 2]
//   3 positions I32  [T]
//   4 blk_ids   I32  [512, T]
//   5 part_o    F32  [256, 8, n_splits, 2*T]
//   6 part_m    F32  [8, n_splits, 2*T]
//   7 part_l    F32  [8, n_splits, 2*T]
// Scalar SRFs (3):
//   S0 float scale    (1.0f / 16.0f = 0.0625f)
//   S1 int   n_splits (1..12)
//   S2 int   flags    (bit 0: allow_sparse)
// Index space: dim 1 = item in [0 .. 2 * T * n_splits) (`rk = item / n_splits, sp = item % n_splits, r = rk >> 1, kh = rk & 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 qs_q_lo[8];     // 2 KiB
__local__ bfloat128 qs_q_hi[8];     // 2 KiB
__local__ bfloat128 qs_kv[16];      // 4 KiB ([0..7]=lo, [8..15]=hi)
__local__ float64   qs_pair[4];     // 1 KiB (4 packed head-pairs [2g, 2g+1])
__local__ float64   qs_p[8];        // 2 KiB (8 broadcast-across-groups prob vectors for PV)
__local__ float64   qs_a[8];        // 2 KiB (8 broadcast alpha / m scalars)
__local__ float64   qs_l[8];        // 2 KiB (finalize unpack of l)
__local__ float64   qs_oe[16];      // 4 KiB ([0..7]=lo, [8..15]=hi)
__local__ float64   qs_oo[16];      // 4 KiB ([0..7]=lo, [8..15]=hi)
__local__ int       qs_slots[8];    // 32 B SLM

static inline float64_pair_t qs_dot4_2h_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi,
    int kbase)
{
    const bfloat128 k0l = qs_kv[kbase + 0], k0h = qs_kv[kbase + 8];
    const bfloat128 k1l = qs_kv[kbase + 1], k1h = qs_kv[kbase + 9];
    float128 p0a = v_bf16_mul_acc32_b(qa_lo, k0l, 0);
    float128 p0b = v_bf16_mul_acc32_b(qb_lo, k0l, 0);
    float128 p1a = v_bf16_mul_acc32_b(qa_lo, k1l, 0);
    float128 p1b = v_bf16_mul_acc32_b(qb_lo, k1l, 0);
    p0a = v_bf16_mac_acc32_b(qa_hi, k0h, p0a, 0);
    p0b = v_bf16_mac_acc32_b(qb_hi, k0h, p0b, 0);
    p1a = v_bf16_mac_acc32_b(qa_hi, k1h, p1a, 0);
    p1b = v_bf16_mac_acc32_b(qb_hi, k1h, p1b, 0);
    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const bfloat128 k2l = qs_kv[kbase + 2], k2h = qs_kv[kbase + 10];
    const bfloat128 k3l = qs_kv[kbase + 3], k3h = qs_kv[kbase + 11];
    float128 p2a = v_bf16_mul_acc32_b(qa_lo, k2l, 0);
    float128 p2b = v_bf16_mul_acc32_b(qb_lo, k2l, 0);
    float128 p3a = v_bf16_mul_acc32_b(qa_lo, k3l, 0);
    float128 p3b = v_bf16_mul_acc32_b(qb_lo, k3l, 0);
    p2a = v_bf16_mac_acc32_b(qa_hi, k2h, p2a, 0);
    p2b = v_bf16_mac_acc32_b(qb_hi, k2h, p2b, 0);
    p3a = v_bf16_mac_acc32_b(qa_hi, k3h, p3a, 0);
    p3b = v_bf16_mac_acc32_b(qb_hi, k3h, p3b, 0);
    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3b);

    float64 ua = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0a);
    float64 ub = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0b);
    float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0a);
    float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0b);
    ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ua);
    ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ub);
    va = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), va);
    vb = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), vb);
    float64_pair_t res = {ua + va, ub + vb};
    return res;
}

static inline float64 qs_dot8_pack2_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi,
    const float kl, const int blk_len,
    const int64 lane_mod16, const int64 lane_mod8, const int64 lane_mod4,
    const uchar256 m4, const uchar256 m2, const uchar256 m1,
    const float64 neg_m)
{
    const float64_pair_t p0 = qs_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, 0);
    const float64_pair_t p1 = qs_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, 4);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;

    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, ba0);
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, bb0);
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, ba1);
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, bb1);

    ba0 += v_f32_shuffle_b(ba0, m4, 0, ba0);
    bb0 += v_f32_shuffle_b(bb0, m4, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m4, 0, ba1);
    bb1 += v_f32_shuffle_b(bb1, m4, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m2, 0, ba0);
    bb0 += v_f32_shuffle_b(bb0, m2, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m2, 0, ba1);
    bb1 += v_f32_shuffle_b(bb1, m2, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m1, 0, ba0);
    bb0 += v_f32_shuffle_b(bb0, m1, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m1, 0, ba1);
    bb1 += v_f32_shuffle_b(bb1, m1, 0, bb1);

    const float64 b03 = v_f32_sel_less_i32_b(lane_mod16, 8, ba0, bb0);
    const float64 b47 = v_f32_sel_less_i32_b(lane_mod16, 8, ba1, bb1);

    const float64 k0 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b03);
    const float64 k4 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b47);
    const float64 k1 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, b03);
    const float64 k5 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, b47);
    float64 s03 = v_f32_sel_eq_i32_b(lane_mod4, 1, k1, k0);
    float64 s47 = v_f32_sel_eq_i32_b(lane_mod4, 1, k5, k4);

    const float64 k2 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b03);
    const float64 k6 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b47);
    s03 = v_f32_sel_eq_i32_b(lane_mod4, 2, k2, s03);
    s47 = v_f32_sel_eq_i32_b(lane_mod4, 2, k6, s47);

    const float64 k3 = v_f32_mov_dual_group_all_b(b03, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, b03);
    const float64 k7 = v_f32_mov_dual_group_all_b(b47, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, b47);
    s03 = v_f32_sel_eq_i32_b(lane_mod4, 3, k3, s03);
    s47 = v_f32_sel_eq_i32_b(lane_mod4, 3, k7, s47);

    float64 sp = v_f32_sel_less_i32_b(lane_mod8, 4, s03, s47) * kl;
    if (blk_len < 8) {
        sp = v_f32_sel_less_i32_b(lane_mod8, blk_len, sp, neg_m);
    }
    return sp;
}

#define QS_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                     \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                     \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                     \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                     \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                            \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                            \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                            \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                            \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                          \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                          \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                          \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                          \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;          \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                               \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                             \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                             \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                             \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                             \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                    \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                          \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                          \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                          \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                          \
} while (0)

static inline void qs_unpack8_eo(const float64 ev, const float64 od, __local__ float64* dst) {
    dst[0] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ev);
    dst[1] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, od);
    dst[2] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ev);
    dst[3] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, od);
    dst[4] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ev);
    dst[5] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, od);
    dst[6] = v_f32_mov_dual_group_all_b(ev, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ev);
    dst[7] = v_f32_mov_dual_group_all_b(od, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, od);
}

static inline void qs_fill_slots8(int r, int t, int blk_len, int use_sparse, int tail_start, tensor blk_ids) {
    if (use_sparse == 0) {
        for (int j = 0; j < 8; ++j) qs_slots[j] = (j < blk_len) ? (t + j) : -1;
    } else if (t < 2048) {
        const int bi = t >> 2;
        const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){bi + 0, r, 0, 0, 0}, blk_ids)) << 2;
        const int s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){bi + 1, r, 0, 0, 0}, blk_ids)) << 2;
        qs_slots[0] = s0 + 0; qs_slots[1] = s0 + 1; qs_slots[2] = s0 + 2; qs_slots[3] = s0 + 3;
        qs_slots[4] = s4 + 0; qs_slots[5] = s4 + 1; qs_slots[6] = s4 + 2; qs_slots[7] = s4 + 3;
    } else {
        for (int j = 0; j < 8; ++j) qs_slots[j] = (j < blk_len) ? (tail_start + j) : -1;
    }
}

static inline void qs_load_kv8(tensor kv_cache, int kh, int blk_len) {
    const bfloat128 zbf = (bfloat128)0;
    if (blk_len == 8) {
        const int s0 = qs_slots[0], s1 = qs_slots[1], s2 = qs_slots[2], s3 = qs_slots[3];
        const int s4 = qs_slots[4], s5 = qs_slots[5], s6 = qs_slots[6], s7 = qs_slots[7];
        const bfloat128 l0 = v_bf16_ld_tnsr_b((int5){  0, s0, kh, 0, 0}, kv_cache);
        const bfloat128 l1 = v_bf16_ld_tnsr_b((int5){  0, s1, kh, 0, 0}, kv_cache);
        const bfloat128 l2 = v_bf16_ld_tnsr_b((int5){  0, s2, kh, 0, 0}, kv_cache);
        const bfloat128 l3 = v_bf16_ld_tnsr_b((int5){  0, s3, kh, 0, 0}, kv_cache);
        const bfloat128 l4 = v_bf16_ld_tnsr_b((int5){  0, s4, kh, 0, 0}, kv_cache);
        const bfloat128 l5 = v_bf16_ld_tnsr_b((int5){  0, s5, kh, 0, 0}, kv_cache);
        const bfloat128 l6 = v_bf16_ld_tnsr_b((int5){  0, s6, kh, 0, 0}, kv_cache);
        const bfloat128 l7 = v_bf16_ld_tnsr_b((int5){  0, s7, kh, 0, 0}, kv_cache);
        const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){128, s0, kh, 0, 0}, kv_cache);
        const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){128, s1, kh, 0, 0}, kv_cache);
        const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){128, s2, kh, 0, 0}, kv_cache);
        const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){128, s3, kh, 0, 0}, kv_cache);
        const bfloat128 h4 = v_bf16_ld_tnsr_b((int5){128, s4, kh, 0, 0}, kv_cache);
        const bfloat128 h5 = v_bf16_ld_tnsr_b((int5){128, s5, kh, 0, 0}, kv_cache);
        const bfloat128 h6 = v_bf16_ld_tnsr_b((int5){128, s6, kh, 0, 0}, kv_cache);
        const bfloat128 h7 = v_bf16_ld_tnsr_b((int5){128, s7, kh, 0, 0}, kv_cache);
        qs_kv[ 0] = l0; qs_kv[ 1] = l1; qs_kv[ 2] = l2; qs_kv[ 3] = l3;
        qs_kv[ 4] = l4; qs_kv[ 5] = l5; qs_kv[ 6] = l6; qs_kv[ 7] = l7;
        qs_kv[ 8] = h0; qs_kv[ 9] = h1; qs_kv[10] = h2; qs_kv[11] = h3;
        qs_kv[12] = h4; qs_kv[13] = h5; qs_kv[14] = h6; qs_kv[15] = h7;
    } else {
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
            if (j < blk_len) {
                const int sl = qs_slots[j];
                qs_kv[j]     = v_bf16_ld_tnsr_b((int5){  0, sl, kh, 0, 0}, kv_cache);
                qs_kv[j + 8] = v_bf16_ld_tnsr_b((int5){128, sl, kh, 0, 0}, kv_cache);
            } else {
                qs_kv[j]     = zbf;
                qs_kv[j + 8] = zbf;
            }
        }
    }
}

void main(tensor q_in, tensor k_cache, tensor v_cache, tensor positions, tensor blk_ids,
          tensor part_o, tensor part_m, tensor part_l,
          float scale, int n_splits, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int allow_sparse = flags & 1;
    const int sp_cnt = (n_splits > 1) ? n_splits : 1;
    const float kl = scale * 1.44269504088896341f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;

    const uint64 raw_lid   = read_lane_id_4b_b();
    const uint64 lanes8    = raw_lid & 7u;
    const int64 lane_mod16 = as_int64(raw_lid & 15u);
    const int64 lane_mod8  = as_int64(lanes8);
    const int64 lane_mod4  = as_int64(raw_lid & 3u);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    for (int item = start[1]; item < end[1]; ++item) {
        const int rk = item / sp_cnt;
        const int sp = item - rk * sp_cnt;
        const int r  = rk >> 1;
        const int kh = rk & 1;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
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
                v_f32_st_tnsr((int5){  0, g, sp, rk, 0}, part_o, z0);
                v_f32_st_tnsr((int5){ 64, g, sp, rk, 0}, part_o, z0);
                v_f32_st_tnsr((int5){128, g, sp, rk, 0}, part_o, z0);
                v_f32_st_tnsr((int5){192, g, sp, rk, 0}, part_o, z0);
                v_f32_st_tnsr_partial((int5){g, sp, rk, 0, 0}, part_m, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){g, sp, rk, 0, 0}, part_l, z0, 0, 0);
            }
            continue;
        }

#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            qs_q_lo[g]   = v_bf16_ld_tnsr_b((int5){  0, g, r, kh, 0}, q_in);
            qs_q_hi[g]   = v_bf16_ld_tnsr_b((int5){128, g, r, kh, 0}, q_in);
            qs_oe[g]     = z0; qs_oo[g]     = z0;
            qs_oe[g + 8] = z0; qs_oo[g + 8] = z0;
        }
        float64 m_ev = neg_m, m_od = neg_m;
        float64 l_ev = z0,    l_od = z0;

#pragma nounroll
        for (int t = t_beg; t < t_end; t += 8) {
            const int blk_len = (t_end - t < 8) ? (t_end - t) : 8;
            qs_fill_slots8(r, t, blk_len, use_sparse, tail_start, blk_ids);
            qs_load_kv8(k_cache, kh, blk_len);

#pragma nounroll
            for (int g = 0; g < 8; g += 2) {
                qs_pair[g >> 1] = qs_dot8_pack2_d256(
                    qs_q_lo[g], qs_q_hi[g], qs_q_lo[g + 1], qs_q_hi[g + 1],
                    kl, blk_len, lane_mod16, lane_mod8, lane_mod4, m4, m2, m1, neg_m);
            }

            float64 s_all = qs_pair[0];
            s_all = v_f32_mov_dual_group_all_b(qs_pair[1], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qs_pair[2], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), s_all);
            s_all = v_f32_mov_dual_group_all_b(qs_pair[3], DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), s_all);
            const float64 s_sw = v_f32_mov_group_b(s_all, DM_ALL_MASK, DM_SWAP_GRP, s_all);
            const float64 s_ev = v_f32_sel_less_i32_b(lane_mod16, 8, s_all, s_sw);
            const float64 s_od = v_f32_sel_less_i32_b(lane_mod16, 8, s_sw, s_all);

            float64 mb_ev = v_f32_max_b(s_ev, v_f32_shuffle_b(s_ev, m4, 0, s_ev));
            float64 mb_od = v_f32_max_b(s_od, v_f32_shuffle_b(s_od, m4, 0, s_od));
            mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m2, 0, mb_ev));
            mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m2, 0, mb_od));
            mb_ev = v_f32_max_b(mb_ev, v_f32_shuffle_b(mb_ev, m1, 0, mb_ev));
            mb_od = v_f32_max_b(mb_od, v_f32_shuffle_b(mb_od, m1, 0, mb_od));

            const float64 nm_ev = v_f32_max_b(m_ev, mb_ev);
            const float64 nm_od = v_f32_max_b(m_od, mb_od);
            float64 a_ev, a_od, p_ev, p_od;
            QS_EXP2_4(m_ev - nm_ev, m_od - nm_od, s_ev - nm_ev, s_od - nm_od, a_ev, a_od, p_ev, p_od);
            m_ev = nm_ev;
            m_od = nm_od;

            float64 lb_ev = p_ev + v_f32_shuffle_b(p_ev, m4, 0, p_ev);
            float64 lb_od = p_od + v_f32_shuffle_b(p_od, m4, 0, p_od);
            lb_ev += v_f32_shuffle_b(lb_ev, m2, 0, lb_ev);
            lb_od += v_f32_shuffle_b(lb_od, m2, 0, lb_od);
            lb_ev += v_f32_shuffle_b(lb_ev, m1, 0, lb_ev);
            lb_od += v_f32_shuffle_b(lb_od, m1, 0, lb_od);
            l_ev = v_f32_mac_b(l_ev, a_ev, lb_ev);
            l_od = v_f32_mac_b(l_od, a_od, lb_od);

            qs_unpack8_eo(a_ev, a_od, qs_a);
            qs_unpack8_eo(p_ev, p_od, qs_p);

            qs_load_kv8(v_cache, kh, blk_len);

#pragma nounroll
            for (int doff = 0; doff < 16; doff += 8) {
                float64 oe0 = qs_oe[doff + 0] * qs_a[0], oo0 = qs_oo[doff + 0] * qs_a[0];
                float64 oe1 = qs_oe[doff + 1] * qs_a[1], oo1 = qs_oo[doff + 1] * qs_a[1];
                float64 oe2 = qs_oe[doff + 2] * qs_a[2], oo2 = qs_oo[doff + 2] * qs_a[2];
                float64 oe3 = qs_oe[doff + 3] * qs_a[3], oo3 = qs_oo[doff + 3] * qs_a[3];
                float64 oe4 = qs_oe[doff + 4] * qs_a[4], oo4 = qs_oo[doff + 4] * qs_a[4];
                float64 oe5 = qs_oe[doff + 5] * qs_a[5], oo5 = qs_oo[doff + 5] * qs_a[5];
                float64 oe6 = qs_oe[doff + 6] * qs_a[6], oo6 = qs_oo[doff + 6] * qs_a[6];
                float64 oe7 = qs_oe[doff + 7] * qs_a[7], oo7 = qs_oo[doff + 7] * qs_a[7];
                const float64 pp0 = qs_p[0], pp1 = qs_p[1], pp2 = qs_p[2], pp3 = qs_p[3];
                const float64 pp4 = qs_p[4], pp5 = qs_p[5], pp6 = qs_p[6], pp7 = qs_p[7];
#pragma nounroll
                for (int j = 0; j < blk_len; ++j) {
                    const float64_pair_t vv = v_convert_bf16_to_f32_all_b(qs_kv[doff + j]);
                    const uchar256 bj = (unsigned char)(0x80u | (unsigned int)j);
                    const float64 w0 = v_f32_shuffle_b(pp0, bj, 0, pp0);
                    const float64 w1 = v_f32_shuffle_b(pp1, bj, 0, pp1);
                    const float64 w2 = v_f32_shuffle_b(pp2, bj, 0, pp2);
                    const float64 w3 = v_f32_shuffle_b(pp3, bj, 0, pp3);
                    const float64 w4 = v_f32_shuffle_b(pp4, bj, 0, pp4);
                    const float64 w5 = v_f32_shuffle_b(pp5, bj, 0, pp5);
                    const float64 w6 = v_f32_shuffle_b(pp6, bj, 0, pp6);
                    const float64 w7 = v_f32_shuffle_b(pp7, bj, 0, pp7);
                    oe0 = v_f32_mac_b(w0, vv.v1, oe0); oo0 = v_f32_mac_b(w0, vv.v2, oo0);
                    oe1 = v_f32_mac_b(w1, vv.v1, oe1); oo1 = v_f32_mac_b(w1, vv.v2, oo1);
                    oe2 = v_f32_mac_b(w2, vv.v1, oe2); oo2 = v_f32_mac_b(w2, vv.v2, oo2);
                    oe3 = v_f32_mac_b(w3, vv.v1, oe3); oo3 = v_f32_mac_b(w3, vv.v2, oo3);
                    oe4 = v_f32_mac_b(w4, vv.v1, oe4); oo4 = v_f32_mac_b(w4, vv.v2, oo4);
                    oe5 = v_f32_mac_b(w5, vv.v1, oe5); oo5 = v_f32_mac_b(w5, vv.v2, oo5);
                    oe6 = v_f32_mac_b(w6, vv.v1, oe6); oo6 = v_f32_mac_b(w6, vv.v2, oo6);
                    oe7 = v_f32_mac_b(w7, vv.v1, oe7); oo7 = v_f32_mac_b(w7, vv.v2, oo7);
                }
                qs_oe[doff + 0] = oe0; qs_oo[doff + 0] = oo0; qs_oe[doff + 1] = oe1; qs_oo[doff + 1] = oo1;
                qs_oe[doff + 2] = oe2; qs_oo[doff + 2] = oo2; qs_oe[doff + 3] = oe3; qs_oo[doff + 3] = oo3;
                qs_oe[doff + 4] = oe4; qs_oo[doff + 4] = oo4; qs_oe[doff + 5] = oe5; qs_oo[doff + 5] = oo5;
                qs_oe[doff + 6] = oe6; qs_oo[doff + 6] = oo6; qs_oe[doff + 7] = oe7; qs_oo[doff + 7] = oo7;
            }
        }

        // Unpack final (m_ev, m_od) -> qs_a[0..7] and (l_ev, l_od) -> qs_l[0..7], then store partials!
        qs_unpack8_eo(m_ev, m_od, qs_a);
        qs_unpack8_eo(l_ev, l_od, qs_l);
#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            v_f32_st_tnsr((int5){  0, g, sp, rk, 0}, part_o, qs_oe[g]);
            v_f32_st_tnsr((int5){ 64, g, sp, rk, 0}, part_o, qs_oo[g]);
            v_f32_st_tnsr((int5){128, g, sp, rk, 0}, part_o, qs_oe[g + 8]);
            v_f32_st_tnsr((int5){192, g, sp, rk, 0}, part_o, qs_oo[g + 8]);
            v_f32_st_tnsr_partial((int5){g, sp, rk, 0, 0}, part_m, qs_a[g], 0, 0);
            v_f32_st_tnsr_partial((int5){g, sp, rk, 0, 0}, part_l, qs_l[g], 0, 0);
        }
    }
}
