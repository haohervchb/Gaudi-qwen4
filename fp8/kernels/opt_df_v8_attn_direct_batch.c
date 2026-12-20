// SPDX-License-Identifier: Apache-2.0
// DFlash2 V8 Single-Launch 24-TPC Batched Direct FlashGQA (`opt_df_v8_attn_direct_batch.o`).
//   Used for short context (`max_ctx <= 32`): replaces B separate `qwen4_df_attn_direct` launches and eliminates
//   per-slot address patching by indexing 5D KV cache `[128, 2048, 2, 5, max_slots]` via `slot_id = meta[4, bi]`.
//   Supports BLK=4 (`flags & 4`) and BLK=8 (`flags & 4 == 0`), B=1..16.
//   LUT-free (uses_hw_lut = 0), small_vlm = 1 (18 KiB? wait: 16 KiB VLM -> check!), < 32 KiB .text.
//
// Tensors (9 <= 16 TPC limit, dim 0 fastest):
//   0  q_blk   BF16 [128, 8, 2*BLK, B]
//   1  k_cache BF16 [128, 2048, 2, 5, max_slots]
//   2  v_cache BF16 [128, 2048, 2, 5, max_slots]
//   3  k_blk   BF16 [128, BLK, 2, B]
//   4  v_blk   BF16 [128, BLK, 2, B]
//   5  meta    I32  [64, B]    {ctx_len, rope_base_pos, causal, swa_window, slot_id}
//   6  o_bf16  BF16 [2048, B*BLK]
//   7  o_f8    F8   [2048, B*BLK]
//   8  o_sx    F32  [1, B*BLK]
//
// Scalar SRFs (3):
//   S0 float scale    (1.0f / sqrt(128.0f))
//   S1 int   layer_id (0..4)
//   S2 int   flags    (bit 0: write_bf16; bit 1: do_fp8; bit 2: is_blk4)
//
// Grid: B * BLK rows on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfab_q[8];     // 2 KiB
__local__ bfloat128 dfab_k[8];     // 2 KiB
__local__ float64   dfab_s[8];     // 2 KiB
__local__ float64   dfab_m[8];     // 2 KiB
__local__ float64   dfab_oe[8];    // 2 KiB
__local__ float64   dfab_oo[8];    // 2 KiB
__local__ float64   dfab_l[8];     // 2 KiB
__local__ bfloat128 dfab_out[16];  // 4 KiB (total 18 KiB -> Large-VLM 80 KiB, LUT-free!)

static inline minifloat256 dfab_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}

#define DFAB_MAX8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                \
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

#define DFAB_SUM8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                \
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

#define DFAB_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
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

static inline float64_pair_t dfab_dot4_2h(const bfloat128 qa, const bfloat128 qb,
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

static inline float64_pair_t dfab_dot8_pack2(const bfloat128 qa, const bfloat128 qb,
                                             const float kl, const int blk_len,
                                             const int64 lane_mod8, const int64 lane_mod4,
                                             const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                             const float64 neg_m) {
    const float64_pair_t p0 = dfab_dot4_2h(qa, qb, dfab_k[0], dfab_k[1], dfab_k[2], dfab_k[3]);
    const float64_pair_t p1 = dfab_dot4_2h(qa, qb, dfab_k[4], dfab_k[5], dfab_k[6], dfab_k[7]);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;

    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, ba0);
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, bb0);
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, ba1);
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, bb1);

    ba0 += v_f32_shuffle_b(ba0, m4, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m4, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m4, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m4, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m2, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m2, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m2, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m2, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m1, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m1, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m1, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m1, 0, bb1);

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

static inline void dfab_step_blk8(const int blk_len, const int kh, const int bi, const int layer_id, const int sid,
                                  const int v_sl, const int is_draft,
                                  const float kl, const int64 lane_mod8, const int64 lane_mod4,
                                  const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                  const float64 neg_m, tensor v_cache, tensor v_blk) {
#pragma nounroll
    for (int h = 0; h < 8; h += 2) {
        const float64_pair_t sp = dfab_dot8_pack2(dfab_q[h], dfab_q[h + 1], kl, blk_len,
                                                  lane_mod8, lane_mod4, m4, m2, m1, neg_m);
        dfab_s[h]     = sp.v1;
        dfab_s[h + 1] = sp.v2;
    }
    const float64 s0 = dfab_s[0], s1 = dfab_s[1], s2 = dfab_s[2], s3 = dfab_s[3];
    const float64 s4 = dfab_s[4], s5 = dfab_s[5], s6 = dfab_s[6], s7 = dfab_s[7];

    float64 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
    DFAB_MAX8_4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);
    DFAB_MAX8_4(s4, s5, s6, s7, mb4, mb5, mb6, mb7);

    const float64 om0 = dfab_m[0], om1 = dfab_m[1], om2 = dfab_m[2], om3 = dfab_m[3];
    const float64 om4 = dfab_m[4], om5 = dfab_m[5], om6 = dfab_m[6], om7 = dfab_m[7];
    const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
    const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
    const float64 nm4 = v_f32_max_b(om4, mb4), nm5 = v_f32_max_b(om5, mb5);
    const float64 nm6 = v_f32_max_b(om6, mb6), nm7 = v_f32_max_b(om7, mb7);
    dfab_m[0] = nm0; dfab_m[1] = nm1; dfab_m[2] = nm2; dfab_m[3] = nm3;
    dfab_m[4] = nm4; dfab_m[5] = nm5; dfab_m[6] = nm6; dfab_m[7] = nm7;

    float64 a0, a1, a2, a3, a4, a5, a6, a7;
    DFAB_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);
    DFAB_EXP2_4(om4 - nm4, om5 - nm5, om6 - nm6, om7 - nm7, a4, a5, a6, a7);

    float64 p0, p1, p2, p3, p4, p5, p6, p7;
    DFAB_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
    DFAB_EXP2_4(s4 - nm4, s5 - nm5, s6 - nm6, s7 - nm7, p4, p5, p6, p7);

    float64 lb0, lb1, lb2, lb3, lb4, lb5, lb6, lb7;
    DFAB_SUM8_4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
    DFAB_SUM8_4(p4, p5, p6, p7, lb4, lb5, lb6, lb7);
    dfab_l[0] = v_f32_mac_b(dfab_l[0], a0, lb0); dfab_l[1] = v_f32_mac_b(dfab_l[1], a1, lb1);
    dfab_l[2] = v_f32_mac_b(dfab_l[2], a2, lb2); dfab_l[3] = v_f32_mac_b(dfab_l[3], a3, lb3);
    dfab_l[4] = v_f32_mac_b(dfab_l[4], a4, lb4); dfab_l[5] = v_f32_mac_b(dfab_l[5], a5, lb5);
    dfab_l[6] = v_f32_mac_b(dfab_l[6], a6, lb6); dfab_l[7] = v_f32_mac_b(dfab_l[7], a7, lb7);

    float64 oe0 = dfab_oe[0] * a0, oo0 = dfab_oo[0] * a0;
    float64 oe1 = dfab_oe[1] * a1, oo1 = dfab_oo[1] * a1;
    float64 oe2 = dfab_oe[2] * a2, oo2 = dfab_oo[2] * a2;
    float64 oe3 = dfab_oe[3] * a3, oo3 = dfab_oo[3] * a3;
    float64 oe4 = dfab_oe[4] * a4, oo4 = dfab_oo[4] * a4;
    float64 oe5 = dfab_oe[5] * a5, oo5 = dfab_oo[5] * a5;
    float64 oe6 = dfab_oe[6] * a6, oo6 = dfab_oo[6] * a6;
    float64 oe7 = dfab_oe[7] * a7, oo7 = dfab_oo[7] * a7;

    if (is_draft) {
#pragma nounroll
        for (int j = 0; j < blk_len; ++j) {
            dfab_k[j] = v_bf16_ld_tnsr_b((int5){0, j, kh, bi, 0}, v_blk);
        }
    } else {
        int sv = v_sl;
#pragma nounroll
        for (int j = 0; j < blk_len; ++j) {
            dfab_k[j] = v_bf16_ld_tnsr_b((int5){0, sv, kh, layer_id, sid}, v_cache);
            sv = (sv + 1) & 2047;
        }
    }

#pragma nounroll
    for (int j = 0; j < blk_len; ++j) {
        const float64_pair_t vv = v_convert_bf16_to_f32_all_b(dfab_k[j]);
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
    dfab_oe[0] = oe0; dfab_oo[0] = oo0; dfab_oe[1] = oe1; dfab_oo[1] = oo1;
    dfab_oe[2] = oe2; dfab_oo[2] = oo2; dfab_oe[3] = oe3; dfab_oo[3] = oo3;
    dfab_oe[4] = oe4; dfab_oo[4] = oo4; dfab_oe[5] = oe5; dfab_oo[5] = oo5;
    dfab_oe[6] = oe6; dfab_oo[6] = oo6; dfab_oe[7] = oe7; dfab_oo[7] = oo7;
}

void main(tensor q_blk, tensor k_cache, tensor v_cache, tensor k_blk, tensor v_blk,
          tensor meta, tensor o_bf16, tensor o_f8, tensor o_sx,
          float scale, int layer_id, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_bf16 = flags & 1;
    const int do_fp8     = (flags >> 1) & 1;
    const int is_blk4    = (flags >> 2) & 1;
    const int blk_sz     = is_blk4 ? 4 : 8;
    const float kl       = scale * 1.44269504088896341f;
    const float64 z0     = 0.0f;
    const float64 neg_m  = -1.0e30f;
    const bfloat128 zbf  = (bfloat128)0;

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

    int cached_bi = -1;
    int ctx_len = 0, causal = 1, swa_win = 2048, sid = 0;

#pragma nounroll
    for (int row = start[1]; row < end[1]; ++row) {
        const int bi    = is_blk4 ? (row >> 2) : (row >> 3);
        const int q_idx = is_blk4 ? (row & 3)  : (row & 7);

        if (bi != cached_bi) {
            cached_bi = bi;
            ctx_len = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, meta));
            causal  = s_i32_ld_g((__global__ int*)gen_addr((int5){2, bi, 0, 0, 0}, meta));
            swa_win = s_i32_ld_g((__global__ int*)gen_addr((int5){3, bi, 0, 0, 0}, meta));
            sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){4, bi, 0, 0, 0}, meta));
            if (ctx_len < 0) ctx_len = 0;
            if (swa_win <= 0 || swa_win > 2048) swa_win = 2048;
        }

        const int n_blk   = causal ? (q_idx + 1) : blk_sz;
        const int max_end = causal ? (ctx_len + q_idx + 1) : (ctx_len + blk_sz);
        int win_start = max_end - swa_win;
        if (win_start < 0) win_start = 0;
        int n_ctx = ctx_len - win_start;
        if (n_ctx < 0) n_ctx = 0;
        const int start_slot = win_start & 2047;
        const int n_ctx_blks = (n_ctx + 7) >> 3;
        const int total_blks = n_ctx_blks + 1;

        float64 amax0 = 0.0f, amax1 = 0.0f;
#pragma nounroll
        for (int kh = 0; kh < 2; ++kh) {
            const int qt = is_blk4 ? ((kh << 2) + q_idx) : ((kh << 3) + q_idx);
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                dfab_q[h]  = v_bf16_ld_tnsr_b((int5){0, h, qt, bi, 0}, q_blk);
                dfab_oe[h] = z0;
                dfab_oo[h] = z0;
                dfab_m[h]  = neg_m;
                dfab_l[h]  = z0;
            }
            int slot_blk = start_slot;
#pragma nounroll
            for (int b = 0; b < total_blks; ++b) {
                const int is_draft = (b == n_ctx_blks);
                int blk_len;
                int sl_next = slot_blk;
                if (is_draft) {
                    blk_len = n_blk;
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        dfab_k[j] = (j < n_blk) ? v_bf16_ld_tnsr_b((int5){0, j, kh, bi, 0}, k_blk) : zbf;
                    }
                } else {
                    const int rem = n_ctx - (b << 3);
                    blk_len = (rem < 8) ? rem : 8;
                    int sl = slot_blk;
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < blk_len) {
                            dfab_k[j] = v_bf16_ld_tnsr_b((int5){0, sl, kh, layer_id, sid}, k_cache);
                            sl = (sl + 1) & 2047;
                        } else {
                            dfab_k[j] = zbf;
                        }
                    }
                    sl_next = sl;
                }
                dfab_step_blk8(blk_len, kh, bi, layer_id, sid, slot_blk, is_draft,
                               kl, lane_mod8, lane_mod4, m4, m2, m1, neg_m, v_cache, v_blk);
                slot_blk = sl_next;
            }

            const int base_h = kh << 3;
#pragma nounroll
            for (int h = 0; h < 8; h += 2) {
                const float64 il0 = dm_rcp(dfab_l[h]);
                const float64 il1 = dm_rcp(dfab_l[h + 1]);
                float64_pair_t p0 = {dfab_oe[h]     * il0, dfab_oo[h]     * il0};
                float64_pair_t p1 = {dfab_oe[h + 1] * il1, dfab_oo[h + 1] * il1};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(p0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(p1);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){(base_h + h)     << 7, row, 0, 0, 0}, o_bf16, b0);
                    v_bf16_st_tnsr((int5){(base_h + h + 1) << 7, row, 0, 0, 0}, o_bf16, b1);
                }
                if (do_fp8) {
                    dfab_out[base_h + h]     = b0;
                    dfab_out[base_h + h + 1] = b1;
                    const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                    amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                    amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                }
            }
        }
        if (do_fp8) {
            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, row, 0, 0, 0}, o_sx, sc_p.v1, 0, 0);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfab_out[t]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfab_out[t + 1]);
                v_f8_st_tnsr((int5){t << 7, row, 0, 0, 0}, o_f8, dfab_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
}
