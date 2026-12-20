// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-Dflash2 Block-8 FlashGQA (16Q / 2KV, D = 128) over SWA-2048 Ring `ctx_kv` + 8-Token Draft KV.
//   Modeled on zero-spill Pure-VRF Block-8 `ergo_flash_gqa_dec.c` (LUT-free, small_vlm=1, < 28 KiB .text per build).
//
// Compile variants via -DDF_ATTN_MODE:
//   DF_ATTN_MODE=1 (`qwen4_df_attn_direct.o`): 8 TPCs (t=0..7), loops kh=0..1, exact SWA-2048 + draft block,
//                                              writes o_bf16 [2048, 8] and/or fused full-2048 Gaudi2-safe FP8!
//   DF_ATTN_MODE=2 (`qwen4_df_attn_split.o`):  16*n_splits items (e.g. n_splits=3 -> 48 items saturating 24 TPCs!),
//                                              writes partial (part_o, part_m, part_l) into SRAM.
//   DF_ATTN_MODE=4 (`qwen4_df_attn_merge.o`):  8 TPCs (t=0..7), exact LSE merge across n_splits for BOTH kh=0 & kh=1,
//                                              writes o_bf16 [2048, 8] and/or fused full-2048 Gaudi2-safe FP8!
//
// Tensors (12 <= 16 TPC limit, dim 0 fastest):
//   0  q_blk     BF16 [128, 8, 8, 2]           ([D=128, g=0..7, t=0..7, kh=0..1])
//   1  k_ctx     BF16 [128, 2048, 2]           (this layer's SWA-2048 ring K cache in HBM)
//   2  v_ctx     BF16 [128, 2048, 2]           (this layer's SWA-2048 ring V cache in HBM)
//   3  k_blk     BF16 [128, 8, 2]              (draft block K [D=128, j=0..7, kh=0..1] in SRAM)
//   4  v_blk     BF16 [128, 8, 2]              (draft block V [D=128, j=0..7, kh=0..1] in SRAM)
//   5  meta      I32  [4]                      {ctx_len, rope_base_pos, causal, swa_window}
//   6  o_bf16    BF16 [2048, 8]
//   7  o_f8      F8   [2048, 8]
//   8  o_sx      F32  [1, 8]
//   9  part_o    F32  [128, 8, n_splits, 16]   (item = t*2 + kh in 0..15)
//   10 part_m    F32  [8, n_splits, 16]
//   11 part_l    F32  [8, n_splits, 16]
//
// Scalar SRFs:
//   S0 float scale    (1.0f / sqrt(128.0f))
//   S1 int   n_splits (1..8; default 3 in split/merge)
//   S2 int   flags    (bit 0: write_bf16; bit 1: do_fp8)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DF_ATTN_MODE
#define DF_ATTN_MODE 1
#endif

#if (DF_ATTN_MODE & 3)
__local__ bfloat128 dfa_q[8];       // 2 KiB
__local__ bfloat128 dfa_k[8];       // 2 KiB (preloaded K or V block)
__local__ float64   dfa_s[8];       // 2 KiB
__local__ float64   dfa_m[8];       // 2 KiB
#endif
__local__ float64   dfa_oe[8];      // 2 KiB
__local__ float64   dfa_oo[8];      // 2 KiB
__local__ float64   dfa_l[8];       // 2 KiB
#if (DF_ATTN_MODE & 5)
__local__ bfloat128 dfa_out[16];    // 4 KiB
#endif

#if (DF_ATTN_MODE & 5)
static inline minifloat256 dfa_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}
#endif

#define DFA_MAX8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = v_f32_max_b((V0), v_f32_shuffle_b((V0), m4, 0, (V0)));                                \
    float64 a1_ = v_f32_max_b((V1), v_f32_shuffle_b((V1), m4, 0, (V1)));                                \
    float64 a2_ = v_f32_max_b((V2), v_f32_shuffle_b((V2), m4, 0, (V2)));                                \
    float64 a3_ = v_f32_max_b((V3), v_f32_shuffle_b((V3), m4, 0, (V3)));                                \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m2, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m2, 0, a3_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m1, 0, a2_));                                          \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m1, 0, a3_));                                          \
} while (0)

#define DFA_SUM8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = (V0) + v_f32_shuffle_b((V0), m4, 0, (V0));                                            \
    float64 a1_ = (V1) + v_f32_shuffle_b((V1), m4, 0, (V1));                                            \
    float64 a2_ = (V2) + v_f32_shuffle_b((V2), m4, 0, (V2));                                            \
    float64 a3_ = (V3) + v_f32_shuffle_b((V3), m4, 0, (V3));                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m2, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m2, 0, a3_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
    (O2) = a2_ + v_f32_shuffle_b(a2_, m1, 0, a2_);                                                      \
    (O3) = a3_ + v_f32_shuffle_b(a3_, m1, 0, a3_);                                                      \
} while (0)

#define DFA_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                      \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                      \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                      \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;           \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                                \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                              \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                              \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                              \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                              \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                     \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                           \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                           \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                           \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                           \
} while (0)

#if (DF_ATTN_MODE & 3)
static inline float64_pair_t dfa_dot4_2h(const bfloat128 qa, const bfloat128 qb,
                                         const bfloat128 k0, const bfloat128 k1,
                                         const bfloat128 k2, const bfloat128 k3) {
    const float128 z128 = {0};
    const float128 p0a = v_bf16_mac_acc32_b(qa, k0, z128, 0);
    const float128 p0b = v_bf16_mac_acc32_b(qb, k0, z128, 0);
    const float128 p1a = v_bf16_mac_acc32_b(qa, k1, z128, 0);
    const float128 p1b = v_bf16_mac_acc32_b(qb, k1, z128, 0);
    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const float128 p2a = v_bf16_mac_acc32_b(qa, k2, z128, 0);
    const float128 p2b = v_bf16_mac_acc32_b(qb, k2, z128, 0);
    const float128 p3a = v_bf16_mac_acc32_b(qa, k3, z128, 0);
    const float128 p3b = v_bf16_mac_acc32_b(qb, k3, z128, 0);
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

static inline float64_pair_t dfa_dot8_pack2(const bfloat128 qa, const bfloat128 qb,
                                            const float kl, const int blk_len,
                                            const int64 lane_mod8, const int64 lane_mod4,
                                            const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                            const float64 neg_m) {
    const float64_pair_t p0 = dfa_dot4_2h(qa, qb, dfa_k[0], dfa_k[1], dfa_k[2], dfa_k[3]);
    const float64_pair_t p1 = dfa_dot4_2h(qa, qb, dfa_k[4], dfa_k[5], dfa_k[6], dfa_k[7]);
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

    const float64 a0 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba0);
    const float64 b0 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb0);
    const float64 a4 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba1);
    const float64 b4 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb1);

    const float64 a1 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba0);
    const float64 b1 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb0);
    const float64 a5 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba1);
    const float64 b5 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb1);
    float64 sa03 = v_f32_sel_eq_i32_b(lane_mod4, 1, a1, a0);
    float64 sb03 = v_f32_sel_eq_i32_b(lane_mod4, 1, b1, b0);
    float64 sa47 = v_f32_sel_eq_i32_b(lane_mod4, 1, a5, a4);
    float64 sb47 = v_f32_sel_eq_i32_b(lane_mod4, 1, b5, b4);

    const float64 a2 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba0);
    const float64 b2 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb0);
    const float64 a6 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba1);
    const float64 b6 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 2, a2, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 2, b2, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 2, a6, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 2, b6, sb47);

    const float64 a3 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba0);
    const float64 b3 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb0);
    const float64 a7 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba1);
    const float64 b7 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 3, a3, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 3, b3, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 3, a7, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 3, b7, sb47);

    float64 sa = v_f32_sel_less_i32_b(lane_mod8, 4, sa03, sa47) * kl;
    float64 sb = v_f32_sel_less_i32_b(lane_mod8, 4, sb03, sb47) * kl;
    if (blk_len < 8) {
        sa = v_f32_sel_less_i32_b(lane_mod8, blk_len, sa, neg_m);
        sb = v_f32_sel_less_i32_b(lane_mod8, blk_len, sb, neg_m);
    }
    float64_pair_t res = {sa, sb};
    return res;
}

// Run one Block-8 online-softmax + P*V step using keys in dfa_k[0..7] and loading V from v_ctx or v_blk.
static inline void dfa_step_blk8(const int blk_len, const int kh, const int v_sl, const int is_draft,
                                 const float kl, const int64 lane_mod8, const int64 lane_mod4,
                                 const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                 const float64 neg_m, tensor v_ctx, tensor v_blk) {
#pragma nounroll
    for (int h = 0; h < 8; h += 2) {
        const float64_pair_t sp = dfa_dot8_pack2(dfa_q[h], dfa_q[h + 1], kl, blk_len,
                                                 lane_mod8, lane_mod4, m4, m2, m1, neg_m);
        dfa_s[h]     = sp.v1;
        dfa_s[h + 1] = sp.v2;
    }
    const float64 s0 = dfa_s[0], s1 = dfa_s[1], s2 = dfa_s[2], s3 = dfa_s[3];
    const float64 s4 = dfa_s[4], s5 = dfa_s[5], s6 = dfa_s[6], s7 = dfa_s[7];

    float64 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
    DFA_MAX8_4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);
    DFA_MAX8_4(s4, s5, s6, s7, mb4, mb5, mb6, mb7);

    const float64 om0 = dfa_m[0], om1 = dfa_m[1], om2 = dfa_m[2], om3 = dfa_m[3];
    const float64 om4 = dfa_m[4], om5 = dfa_m[5], om6 = dfa_m[6], om7 = dfa_m[7];
    const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
    const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
    const float64 nm4 = v_f32_max_b(om4, mb4), nm5 = v_f32_max_b(om5, mb5);
    const float64 nm6 = v_f32_max_b(om6, mb6), nm7 = v_f32_max_b(om7, mb7);
    dfa_m[0] = nm0; dfa_m[1] = nm1; dfa_m[2] = nm2; dfa_m[3] = nm3;
    dfa_m[4] = nm4; dfa_m[5] = nm5; dfa_m[6] = nm6; dfa_m[7] = nm7;

    float64 a0, a1, a2, a3, a4, a5, a6, a7;
    DFA_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);
    DFA_EXP2_4(om4 - nm4, om5 - nm5, om6 - nm6, om7 - nm7, a4, a5, a6, a7);

    float64 p0, p1, p2, p3, p4, p5, p6, p7;
    DFA_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
    DFA_EXP2_4(s4 - nm4, s5 - nm5, s6 - nm6, s7 - nm7, p4, p5, p6, p7);

    float64 lb0, lb1, lb2, lb3, lb4, lb5, lb6, lb7;
    DFA_SUM8_4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
    DFA_SUM8_4(p4, p5, p6, p7, lb4, lb5, lb6, lb7);
    dfa_l[0] = v_f32_mac_b(dfa_l[0], a0, lb0); dfa_l[1] = v_f32_mac_b(dfa_l[1], a1, lb1);
    dfa_l[2] = v_f32_mac_b(dfa_l[2], a2, lb2); dfa_l[3] = v_f32_mac_b(dfa_l[3], a3, lb3);
    dfa_l[4] = v_f32_mac_b(dfa_l[4], a4, lb4); dfa_l[5] = v_f32_mac_b(dfa_l[5], a5, lb5);
    dfa_l[6] = v_f32_mac_b(dfa_l[6], a6, lb6); dfa_l[7] = v_f32_mac_b(dfa_l[7], a7, lb7);

    float64 oe0 = dfa_oe[0] * a0, oo0 = dfa_oo[0] * a0;
    float64 oe1 = dfa_oe[1] * a1, oo1 = dfa_oo[1] * a1;
    float64 oe2 = dfa_oe[2] * a2, oo2 = dfa_oo[2] * a2;
    float64 oe3 = dfa_oe[3] * a3, oo3 = dfa_oo[3] * a3;
    float64 oe4 = dfa_oe[4] * a4, oo4 = dfa_oo[4] * a4;
    float64 oe5 = dfa_oe[5] * a5, oo5 = dfa_oo[5] * a5;
    float64 oe6 = dfa_oe[6] * a6, oo6 = dfa_oo[6] * a6;
    float64 oe7 = dfa_oe[7] * a7, oo7 = dfa_oo[7] * a7;

    if (is_draft) {
#pragma nounroll
        for (int j = 0; j < blk_len; ++j) {
            dfa_k[j] = v_bf16_ld_tnsr_b((int5){0, j, kh, 0, 0}, v_blk);
        }
    } else if (blk_len == 8 && v_sl + 8 <= 2048) {
        dfa_k[0] = v_bf16_ld_tnsr_b((int5){0, v_sl + 0, kh, 0, 0}, v_ctx);
        dfa_k[1] = v_bf16_ld_tnsr_b((int5){0, v_sl + 1, kh, 0, 0}, v_ctx);
        dfa_k[2] = v_bf16_ld_tnsr_b((int5){0, v_sl + 2, kh, 0, 0}, v_ctx);
        dfa_k[3] = v_bf16_ld_tnsr_b((int5){0, v_sl + 3, kh, 0, 0}, v_ctx);
        dfa_k[4] = v_bf16_ld_tnsr_b((int5){0, v_sl + 4, kh, 0, 0}, v_ctx);
        dfa_k[5] = v_bf16_ld_tnsr_b((int5){0, v_sl + 5, kh, 0, 0}, v_ctx);
        dfa_k[6] = v_bf16_ld_tnsr_b((int5){0, v_sl + 6, kh, 0, 0}, v_ctx);
        dfa_k[7] = v_bf16_ld_tnsr_b((int5){0, v_sl + 7, kh, 0, 0}, v_ctx);
    } else {
        int sv = v_sl;
#pragma nounroll
        for (int j = 0; j < blk_len; ++j) {
            dfa_k[j] = v_bf16_ld_tnsr_b((int5){0, sv, kh, 0, 0}, v_ctx);
            sv = (sv + 1) & 2047;
        }
    }

#pragma nounroll
    for (int j = 0; j < blk_len; ++j) {
        const float64_pair_t vv = v_convert_bf16_to_f32_all_b(dfa_k[j]);
        const uchar256 bj = (unsigned char)(0x80u | (unsigned int)j);
        const float64 w0 = v_f32_shuffle_b(p0, bj, 0, p0);
        const float64 w1 = v_f32_shuffle_b(p1, bj, 0, p1);
        const float64 w2 = v_f32_shuffle_b(p2, bj, 0, p2);
        const float64 w3 = v_f32_shuffle_b(p3, bj, 0, p3);
        const float64 w4 = v_f32_shuffle_b(p4, bj, 0, p4);
        const float64 w5 = v_f32_shuffle_b(p5, bj, 0, p5);
        const float64 w6 = v_f32_shuffle_b(p6, bj, 0, p6);
        const float64 w7 = v_f32_shuffle_b(p7, bj, 0, p7);
        oe0 = v_f32_mac_b(w0, vv.v1, oe0); oo0 = v_f32_mac_b(w0, vv.v2, oo0);
        oe1 = v_f32_mac_b(w1, vv.v1, oe1); oo1 = v_f32_mac_b(w1, vv.v2, oo1);
        oe2 = v_f32_mac_b(w2, vv.v1, oe2); oo2 = v_f32_mac_b(w2, vv.v2, oo2);
        oe3 = v_f32_mac_b(w3, vv.v1, oe3); oo3 = v_f32_mac_b(w3, vv.v2, oo3);
        oe4 = v_f32_mac_b(w4, vv.v1, oe4); oo4 = v_f32_mac_b(w4, vv.v2, oo4);
        oe5 = v_f32_mac_b(w5, vv.v1, oe5); oo5 = v_f32_mac_b(w5, vv.v2, oo5);
        oe6 = v_f32_mac_b(w6, vv.v1, oe6); oo6 = v_f32_mac_b(w6, vv.v2, oo6);
        oe7 = v_f32_mac_b(w7, vv.v1, oe7); oo7 = v_f32_mac_b(w7, vv.v2, oo7);
    }
    dfa_oe[0] = oe0; dfa_oo[0] = oo0; dfa_oe[1] = oe1; dfa_oo[1] = oo1;
    dfa_oe[2] = oe2; dfa_oo[2] = oo2; dfa_oe[3] = oe3; dfa_oo[3] = oo3;
    dfa_oe[4] = oe4; dfa_oo[4] = oo4; dfa_oe[5] = oe5; dfa_oo[5] = oo5;
    dfa_oe[6] = oe6; dfa_oo[6] = oo6; dfa_oe[7] = oe7; dfa_oo[7] = oo7;
}

static inline void dfa_run_kv_range(const int q_idx, const int kh,
                                    const int ctx_start_slot, const int t_beg, const int t_end,
                                    const int do_blk, const int n_blk,
                                    const float kl, const int64 lane_mod8, const int64 lane_mod4,
                                    const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                    const float64 z0, const float64 neg_m,
                                    tensor q_blk, tensor k_ctx, tensor v_ctx, tensor k_blk, tensor v_blk) {
#pragma nounroll
    for (int h = 0; h < 8; ++h) {
        dfa_q[h]  = v_bf16_ld_tnsr_b((int5){0, h, q_idx, kh, 0}, q_blk);
        dfa_oe[h] = z0;
        dfa_oo[h] = z0;
        dfa_m[h]  = neg_m;
        dfa_l[h]  = z0;
    }
    const bfloat128 zbf = (bfloat128)0;
    const int n_ctx_rng = (t_end > t_beg) ? (t_end - t_beg) : 0;
    const int n_ctx_blks = (n_ctx_rng + 7) >> 3;
    const int total_blks = n_ctx_blks + ((do_blk && n_blk > 0) ? 1 : 0);
    int slot_blk = (ctx_start_slot + t_beg) & 2047;

    // Unified single-site Block-8 loop covering SWA-2048 ring ctx_kv + optional draft block tail -> < 26 KiB .text!
#pragma nounroll
    for (int b = 0; b < total_blks; ++b) {
        const int is_draft = (b == n_ctx_blks);
        int blk_len;
        int sl_next = slot_blk;
        if (is_draft) {
            blk_len = n_blk;
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                dfa_k[j] = (j < n_blk) ? v_bf16_ld_tnsr_b((int5){0, j, kh, 0, 0}, k_blk) : zbf;
            }
        } else {
            const int rem = n_ctx_rng - (b << 3);
            blk_len = (rem < 8) ? rem : 8;
            int sl = slot_blk;
            if (blk_len == 8 && sl + 8 <= 2048) {
                dfa_k[0] = v_bf16_ld_tnsr_b((int5){0, sl + 0, kh, 0, 0}, k_ctx);
                dfa_k[1] = v_bf16_ld_tnsr_b((int5){0, sl + 1, kh, 0, 0}, k_ctx);
                dfa_k[2] = v_bf16_ld_tnsr_b((int5){0, sl + 2, kh, 0, 0}, k_ctx);
                dfa_k[3] = v_bf16_ld_tnsr_b((int5){0, sl + 3, kh, 0, 0}, k_ctx);
                dfa_k[4] = v_bf16_ld_tnsr_b((int5){0, sl + 4, kh, 0, 0}, k_ctx);
                dfa_k[5] = v_bf16_ld_tnsr_b((int5){0, sl + 5, kh, 0, 0}, k_ctx);
                dfa_k[6] = v_bf16_ld_tnsr_b((int5){0, sl + 6, kh, 0, 0}, k_ctx);
                dfa_k[7] = v_bf16_ld_tnsr_b((int5){0, sl + 7, kh, 0, 0}, k_ctx);
                sl = (sl + 8) & 2047;
            } else {
#pragma nounroll
                for (int j = 0; j < 8; ++j) {
                    if (j < blk_len) {
                        dfa_k[j] = v_bf16_ld_tnsr_b((int5){0, sl, kh, 0, 0}, k_ctx);
                        sl = (sl + 1) & 2047;
                    } else {
                        dfa_k[j] = zbf;
                    }
                }
            }
            sl_next = sl;
        }
        dfa_step_blk8(blk_len, kh, slot_blk, is_draft, kl, lane_mod8, lane_mod4, m4, m2, m1, neg_m, v_ctx, v_blk);
        slot_blk = sl_next;
    }
}
#endif

#if (DF_ATTN_MODE & 5)
static inline float64_pair_t dfa_finalize_half(int q_idx, int kh, int write_bf16, int do_fp8,
                                               tensor o_bf16, float64 amax0, float64 amax1) {
    const int base_h = kh << 3;
#pragma nounroll
    for (int h = 0; h < 8; h += 2) {
        const float64 il0 = dm_rcp(dfa_l[h]);
        const float64 il1 = dm_rcp(dfa_l[h + 1]);
        float64_pair_t p0 = {dfa_oe[h]     * il0, dfa_oo[h]     * il0};
        float64_pair_t p1 = {dfa_oe[h + 1] * il1, dfa_oo[h + 1] * il1};
        const bfloat128 b0 = v_convert_f32_to_bf16_all_b(p0);
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b(p1);
        if (write_bf16) {
            v_bf16_st_tnsr((int5){(base_h + h)     << 7, q_idx, 0, 0, 0}, o_bf16, b0);
            v_bf16_st_tnsr((int5){(base_h + h + 1) << 7, q_idx, 0, 0, 0}, o_bf16, b1);
        }
        if (do_fp8) {
            dfa_out[base_h + h]     = b0;
            dfa_out[base_h + h + 1] = b1;
            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
            amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
            amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
        }
    }
    float64_pair_t out = {amax0, amax1};
    return out;
}

static inline void dfa_emit_fp8_row(int q_idx, float64 amax0, float64 amax1, tensor o_f8, tensor o_sx) {
    const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
    const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
    const float64 inv_s = sc_p.v2;
    v_f32_st_tnsr_partial((int5){0, q_idx, 0, 0, 0}, o_sx, sc_p.v1, 0, 0);
#pragma nounroll
    for (int t = 0; t < 16; t += 2) {
        const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfa_out[t]);
        const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfa_out[t + 1]);
        v_f8_st_tnsr((int5){t << 7, q_idx, 0, 0, 0}, o_f8, dfa_f8_safe(
            pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
    }
}
#endif

void main(tensor q_blk, tensor k_ctx, tensor v_ctx, tensor k_blk, tensor v_blk,
          tensor meta, tensor o_bf16, tensor o_f8, tensor o_sx,
          tensor part_o, tensor part_m, tensor part_l,
          float scale, int n_splits, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_bf16 = flags & 1;
    const int do_fp8     = (flags >> 1) & 1;
    const float kl       = scale * 1.44269504088896341f;
    const float64 z0     = 0.0f;
    const float64 neg_m  = -1.0e30f;
    (void)write_bf16; (void)do_fp8; (void)kl; (void)n_splits;

#if (DF_ATTN_MODE & 3)
    const int ctx_len = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, meta));
    const int causal  = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, 0, 0, 0}, meta));
    int swa_win       = s_i32_ld_g((__global__ int*)gen_addr((int5){3, 0, 0, 0, 0}, meta));
    if (swa_win <= 0 || swa_win > 2048) swa_win = 2048;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8  = raw_lid & 7u;
    const int64 lane_mod8 = as_int64(lanes8);
    const int64 lane_mod4 = as_int64(raw_lid & 3u);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);
#endif

#if (DF_ATTN_MODE == 1)
    // ---- Direct Mode: 8 TPCs (q_idx = 0..7), loops kh = 0..1 -> fused full-2048 BF16/FP8 output ----
    for (int q_idx = start[1]; q_idx < end[1]; ++q_idx) {
        const int n_blk = causal ? (q_idx + 1) : 8;
        const int max_end = causal ? (ctx_len + q_idx + 1) : (ctx_len + 8);
        int win_start = max_end - swa_win;
        if (win_start < 0) win_start = 0;
        int n_ctx = ctx_len - win_start;
        if (n_ctx < 0) n_ctx = 0;
        const int start_slot = win_start & 2047;

        float64 amax0 = 0.0f, amax1 = 0.0f;
        for (int kh = 0; kh < 2; ++kh) {
            dfa_run_kv_range(q_idx, kh, start_slot, 0, n_ctx, 1, n_blk,
                             kl, lane_mod8, lane_mod4, m4, m2, m1, z0, neg_m,
                             q_blk, k_ctx, v_ctx, k_blk, v_blk);
            const float64_pair_t am = dfa_finalize_half(q_idx, kh, write_bf16, do_fp8, o_bf16, amax0, amax1);
            amax0 = am.v1; amax1 = am.v2;
        }
        if (do_fp8) {
            dfa_emit_fp8_row(q_idx, amax0, amax1, o_f8, o_sx);
        }
    }
#endif

#if (DF_ATTN_MODE == 2)
    // ---- Split-KV Stage 1: 16 * n_splits items (e.g. 48 items on 24 TPCs) ----
    const int sp_cnt = (n_splits > 1) ? n_splits : 1;
    for (int work = start[1]; work < end[1]; ++work) {
        const int item  = work / sp_cnt;           // 0..15
        const int sp    = work - item * sp_cnt;    // 0..sp_cnt-1
        const int q_idx = item >> 1;               // 0..7
        const int kh    = item & 1;                // 0..1

        const int n_blk = causal ? (q_idx + 1) : 8;
        const int max_end = causal ? (ctx_len + q_idx + 1) : (ctx_len + 8);
        int win_start = max_end - swa_win;
        if (win_start < 0) win_start = 0;
        int n_ctx = ctx_len - win_start;
        if (n_ctx < 0) n_ctx = 0;
        const int start_slot = win_start & 2047;

        const int t_beg = (n_ctx * sp) / sp_cnt;
        const int t_end = (n_ctx * (sp + 1)) / sp_cnt;
        const int do_blk = (sp == sp_cnt - 1) ? 1 : 0;

        if (t_beg >= t_end && !do_blk) {
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                v_f32_st_tnsr((int5){0,  h, sp, item, 0}, part_o, z0);
                v_f32_st_tnsr((int5){64, h, sp, item, 0}, part_o, z0);
                v_f32_st_tnsr_partial((int5){h, sp, item, 0, 0}, part_m, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){h, sp, item, 0, 0}, part_l, z0, 0, 0);
            }
            continue;
        }

        dfa_run_kv_range(q_idx, kh, start_slot, t_beg, t_end, do_blk, n_blk,
                         kl, lane_mod8, lane_mod4, m4, m2, m1, z0, neg_m,
                         q_blk, k_ctx, v_ctx, k_blk, v_blk);
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            v_f32_st_tnsr((int5){0,  h, sp, item, 0}, part_o, dfa_oe[h]);
            v_f32_st_tnsr((int5){64, h, sp, item, 0}, part_o, dfa_oo[h]);
            v_f32_st_tnsr_partial((int5){h, sp, item, 0, 0}, part_m, dfa_m[h], 0, 0);
            v_f32_st_tnsr_partial((int5){h, sp, item, 0, 0}, part_l, dfa_l[h], 0, 0);
        }
    }
#endif

#if (DF_ATTN_MODE == 4)
    // ---- Split-KV Stage 2 Merge: 8 TPCs (q_idx = 0..7), merges kh=0 & kh=1 -> fused full-2048 BF16/FP8 ----
    const int sp_cnt = (n_splits > 1) ? n_splits : 1;
    for (int q_idx = start[1]; q_idx < end[1]; ++q_idx) {
        float64 amax0 = 0.0f, amax1 = 0.0f;
        for (int kh = 0; kh < 2; ++kh) {
            const int item = (q_idx << 1) | kh;
            float64 mv[8], lv[8];
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                mv[h] = neg_m;
                lv[h] = z0;
                dfa_oe[h] = z0;
                dfa_oo[h] = z0;
            }
#pragma nounroll
            for (int sp = 0; sp < sp_cnt; ++sp) {
                const float64 pm0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, sp, item, 0, 0}, part_m));
                const float64 pm1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){1, sp, item, 0, 0}, part_m));
                const float64 pm2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){2, sp, item, 0, 0}, part_m));
                const float64 pm3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, sp, item, 0, 0}, part_m));
                const float64 pm4 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){4, sp, item, 0, 0}, part_m));
                const float64 pm5 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){5, sp, item, 0, 0}, part_m));
                const float64 pm6 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){6, sp, item, 0, 0}, part_m));
                const float64 pm7 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){7, sp, item, 0, 0}, part_m));

                const float64 pl0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, sp, item, 0, 0}, part_l));
                const float64 pl1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){1, sp, item, 0, 0}, part_l));
                const float64 pl2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){2, sp, item, 0, 0}, part_l));
                const float64 pl3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, sp, item, 0, 0}, part_l));
                const float64 pl4 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){4, sp, item, 0, 0}, part_l));
                const float64 pl5 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){5, sp, item, 0, 0}, part_l));
                const float64 pl6 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){6, sp, item, 0, 0}, part_l));
                const float64 pl7 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){7, sp, item, 0, 0}, part_l));

                const float64 nm0 = v_f32_max_b(mv[0], pm0), nm1 = v_f32_max_b(mv[1], pm1);
                const float64 nm2 = v_f32_max_b(mv[2], pm2), nm3 = v_f32_max_b(mv[3], pm3);
                const float64 nm4 = v_f32_max_b(mv[4], pm4), nm5 = v_f32_max_b(mv[5], pm5);
                const float64 nm6 = v_f32_max_b(mv[6], pm6), nm7 = v_f32_max_b(mv[7], pm7);

                float64 a0, a1, a2, a3, b0, b1, b2, b3;
                DFA_EXP2_4(mv[0] - nm0, mv[1] - nm1, mv[2] - nm2, mv[3] - nm3, a0, a1, a2, a3);
                DFA_EXP2_4(pm0   - nm0, pm1   - nm1, pm2   - nm2, pm3   - nm3, b0, b1, b2, b3);
                float64 a4, a5, a6, a7, b4, b5, b6, b7;
                DFA_EXP2_4(mv[4] - nm4, mv[5] - nm5, mv[6] - nm6, mv[7] - nm7, a4, a5, a6, a7);
                DFA_EXP2_4(pm4   - nm4, pm5   - nm5, pm6   - nm6, pm7   - nm7, b4, b5, b6, b7);

                const float64 av[8]  = {a0, a1, a2, a3, a4, a5, a6, a7};
                const float64 bv[8]  = {b0, b1, b2, b3, b4, b5, b6, b7};
                const float64 nmv[8] = {nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7};
                const float64 plv[8] = {pl0, pl1, pl2, pl3, pl4, pl5, pl6, pl7};
#pragma nounroll
                for (int h = 0; h < 8; ++h) {
                    const float64 poe = v_f32_ld_tnsr_b((int5){0,  h, sp, item, 0}, part_o);
                    const float64 poo = v_f32_ld_tnsr_b((int5){64, h, sp, item, 0}, part_o);
                    dfa_oe[h] = v_f32_mac_b(bv[h], poe, dfa_oe[h] * av[h]);
                    dfa_oo[h] = v_f32_mac_b(bv[h], poo, dfa_oo[h] * av[h]);
                    lv[h] = v_f32_mac_b(bv[h], plv[h], lv[h] * av[h]);
                    mv[h] = nmv[h];
                }
            }
#pragma nounroll
            for (int h = 0; h < 8; ++h) dfa_l[h] = lv[h];
            const float64_pair_t am = dfa_finalize_half(q_idx, kh, write_bf16, do_fp8, o_bf16, amax0, amax1);
            amax0 = am.v1; amax1 = am.v2;
        }
        if (do_fp8) {
            dfa_emit_fp8_row(q_idx, amax0, amax1, o_f8, o_sx);
        }
    }
#endif
}
