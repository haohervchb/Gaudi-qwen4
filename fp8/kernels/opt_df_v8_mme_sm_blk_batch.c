// SPDX-License-Identifier: Apache-2.0
// DFlash2 V8 Single-Launch 24-TPC Batched 3D-BGEMM SWA Joint Softmax + In-VRF Draft-Block Attention
// (`opt_df_v8_mme_sm_blk_batch.o`).
//   Replaces B separate `opt_df_mme_sm_blk` launches with ONE 24-TPC launch across all `G = 2*B` groups!
//   Uses 1-pass VLM score caching (16 KiB for 2 rows x W <= 2048) -> halves memory read traffic on scores_ctx!
//   Works on linearly unwrapped `k_g/v_g` from `opt_df_v8_swa_gather`: valid range is exact `[s_lo, s_hi)`.
//   Supports BLK=4 (`flags & 1 == 1`, Q=32) and BLK=8 (`flags & 1 == 0`, Q=64), B=1..16.
//   LUT-free (uses_hw_lut = 0, small_vlm = 0 -> 80 KiB VLM), < 32 KiB .text.
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0  scores_ctx F32  [W, Q, G]         MME 3D bgemm QK output (Q = 8*BLK, G = 2*B, W in {256,512,1024,2048})
//   1  q_blk      BF16 [128, 8, 2*BLK, B]
//   2  k_blk      BF16 [128, BLK, 2, B]
//   3  v_blk      BF16 [128, BLK, 2, B]
//   4  meta       I32  [64, B]           {ctx_len, rope_base_pos, causal, swa_window, slot_id}
//   5  probs_ctx  BF16 [W, Q, G]         unnormalized BF16 context attention weights exp2(s - m) for MME bgemm PV
//   6  o_blk      F32  [128, Q, G]       unnormalized linear FP32 draft-block attention output
//   7  invl_out   F32  [Q, G]            1/l_total per row (consumed by opt_dec_v4_df_o_quant_batch w/ use_bgemm=1)
//
// Scalar SRFs (2):
//   S0 float scale (1.0f / sqrt(128.0f))
//   S1 int   flags (bit 0: is_blk4)
//
// Grid: G * (Q / 2) = 2*B * (4*BLK) items on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfmb_kb[8];    // 2 KiB
__local__ float64   dfmb_vl[8];    // 2 KiB linear V_blk[j][0..63]
__local__ float64   dfmb_vh[8];    // 2 KiB linear V_blk[j][64..127]
__local__ float64   dfmb_s0[32];   // 8 KiB cached scores_ctx for row r0 (up to W=2048)
__local__ float64   dfmb_s1[32];   // 8 KiB cached scores_ctx for row r1 (up to W=2048)

static inline float64 dfmb_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

#define DFMB_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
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

#define DFMB_MAX2(V0, V1, C4, C2, C1) do {                                                              \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0)));\
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1)));\
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0)));\
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1)));\
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0)));                  \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1)));                  \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C4), 0, (V0)));                                     \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C4), 0, (V1)));                                     \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C2), 0, (V0)));                                     \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C2), 0, (V1)));                                     \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C1), 0, (V0)));                                     \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C1), 0, (V1)));                                     \
} while (0)

#define DFMB_SUM2(V0, V1, C4, C2, C1) do {                                                              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                    \
    (V0) += v_f32_shuffle_b((V0), (C4), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (C4), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (C2), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (C2), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (C1), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (C1), 0, (V1));                                                       \
} while (0)

static inline float64 dfmb_exp2_1(float64 x) {
    const float64 t = v_f32_max_b(x + (float64)127.0f, 0.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    const float64 f2 = f * f;
    const float64 q0 = v_f32_mac_b(f, 0.693147182f, (float64)1.0f);
    const float64 q1 = v_f32_mac_b(f, 0.0555036739f, (float64)0.240224212f);
    const float64 q2 = v_f32_mac_b(f, 0.00133856502f, (float64)0.00966100488f);
    return v_f32_mac_b(v_f32_mac_b(q2, f2, q1), f2, q0) * as_float64(n << 23);
}

static inline float64_pair_t dfmb_blk_dots2(bfloat128 qa, bfloat128 qb, int n_blk, float kl,
                                            int64 lane_mod8, uchar256 c4, uchar256 c2, uchar256 c1, float64 neg_inf) {
    const float128 z128 = {0};
    float64 sa = neg_inf;
    float64 sb = neg_inf;
#pragma nounroll
    for (int j = 0; j < n_blk; ++j) {
        const bfloat128 kj = dfmb_kb[j];
        const float128 pa = v_bf16_mac_acc32_b(qa, kj, z128, 0);
        const float128 pb = v_bf16_mac_acc32_b(qb, kj, z128, 0);
        float64 da = pa.v1 + pa.v2;
        float64 db = pb.v1 + pb.v2;
        DFMB_SUM2(da, db, c4, c2, c1);
        sa = v_f32_sel_eq_i32_b(lane_mod8, (int64)j, da * kl, sa);
        sb = v_f32_sel_eq_i32_b(lane_mod8, (int64)j, db * kl, sb);
    }
    float64_pair_t out = {sa, sb};
    return out;
}

void main(tensor scores_ctx, tensor q_blk, tensor k_blk, tensor v_blk,
          tensor meta, tensor probs_ctx, tensor o_blk, tensor invl_out,
          float scale, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_blk4       = flags & 1;
    const int blk_sz        = is_blk4 ? 4 : 8;
    const int pairs_per_grp = is_blk4 ? 16 : 32;  // 4*BLK
    const int W             = get_dim_size(scores_ctx, 0);
    const int n_c128        = W >> 7;

    const float kl = scale * 1.44269504088896341f;
    const float64 kl_v = kl;
    const float64 neg_inf = -1.0e30f;
    const float64 z0 = 0.0f;
    const bfloat128 zbf = (bfloat128)0;
    const int64 mask2047 = (int64)2047;

    const uint64 lid = read_lane_id_4b_b();
    const int64 lane_i = as_int64(lid);
    const int64 lane_mod8 = as_int64(lid & 7u);
    const uint64 lanes8 = lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    int loaded_grp = -1;
    int cached_bi  = -1;
    int ctx_len = 0, causal = 1, swa_win = 2048, base_pos = 0, n_copy = 0;

#pragma nounroll
    for (int pair_idx = start[1]; pair_idx < end[1]; ++pair_idx) {
        const int grp = is_blk4 ? (pair_idx >> 4) : (pair_idx >> 5);
        const int lp  = is_blk4 ? (pair_idx & 15) : (pair_idx & 31);
        const int bi  = grp >> 1;
        const int kh  = grp & 1;
        const int q_idx = lp >> 2;         // 0..BLK-1
        const int g0    = (lp & 3) << 1;   // 0, 2, 4, 6
        const int r0    = lp << 1;         // 0..Q-2
        const int r1    = r0 + 1;
        (void)pairs_per_grp;

        if (bi != cached_bi) {
            cached_bi = bi;
            ctx_len = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, meta));
            causal  = s_i32_ld_g((__global__ int*)gen_addr((int5){2, bi, 0, 0, 0}, meta));
            swa_win = s_i32_ld_g((__global__ int*)gen_addr((int5){3, bi, 0, 0, 0}, meta));
            if (ctx_len < 0) ctx_len = 0;
            if (swa_win <= 0 || swa_win > 2048) swa_win = 2048;
            if (W == 2048) {
                base_pos = 0;
                n_copy   = (ctx_len < 2048) ? ctx_len : 2048;
            } else {
                base_pos = (ctx_len > W) ? (ctx_len - W) : 0;
                n_copy   = ctx_len - base_pos;
                if (n_copy > W) n_copy = W;
            }
        }

        if (grp != loaded_grp) {
            loaded_grp = grp;
#pragma nounroll
            for (int j = 0; j < blk_sz; ++j) {
                dfmb_kb[j] = v_bf16_ld_tnsr_b((int5){0, j, kh, bi, 0}, k_blk);
                dfmb_vl[j] = dfmb_ld_bf16_lin64((int5){0,  j, kh, bi, 0}, v_blk);
                dfmb_vh[j] = dfmb_ld_bf16_lin64((int5){64, j, kh, bi, 0}, v_blk);
            }
        }

        const int n_blk   = causal ? (q_idx + 1) : blk_sz;
        const int max_end = causal ? (ctx_len + q_idx + 1) : (ctx_len + blk_sz);
        int win_start = max_end - swa_win;
        if (win_start < 0) win_start = 0;
        int s_lo, n_valid;
        if (W == 2048) {
            s_lo    = win_start & 2047;
            n_valid = ctx_len - win_start;
            if (n_valid < 0) n_valid = 0;
            if (n_valid > 2048) n_valid = 2048;
        } else {
            s_lo = win_start - base_pos;
            if (s_lo < 0) s_lo = 0;
            n_valid = n_copy - s_lo;
            if (n_valid < 0) n_valid = 0;
        }

        // 1. Draft-block scores in log2 domain
        const int qt = is_blk4 ? ((kh << 2) + q_idx) : ((kh << 3) + q_idx);
        const bfloat128 qa = v_bf16_ld_tnsr_b((int5){0, g0,     qt, bi, 0}, q_blk);
        const bfloat128 qb = v_bf16_ld_tnsr_b((int5){0, g0 + 1, qt, bi, 0}, q_blk);
        const float64_pair_t blk_s = dfmb_blk_dots2(qa, qb, n_blk, kl, lane_mod8, c4, c2, c1, neg_inf);

        float64 m0_blk = v_f32_max_b(blk_s.v1, v_f32_shuffle_b(blk_s.v1, c4, 0, blk_s.v1));
        float64 m1_blk = v_f32_max_b(blk_s.v2, v_f32_shuffle_b(blk_s.v2, c4, 0, blk_s.v2));
        m0_blk = v_f32_max_b(m0_blk, v_f32_shuffle_b(m0_blk, c2, 0, m0_blk));
        m1_blk = v_f32_max_b(m1_blk, v_f32_shuffle_b(m1_blk, c2, 0, m1_blk));
        m0_blk = v_f32_max_b(m0_blk, v_f32_shuffle_b(m0_blk, c1, 0, m0_blk));
        m1_blk = v_f32_max_b(m1_blk, v_f32_shuffle_b(m1_blk, c1, 0, m1_blk));

        // 2. Pass 1: Load scores_ctx ONCE into VLM dfmb_s0/s1 and find row max over valid [s_lo, s_lo + n_valid)
        const int64 s_lo_v = (int64)s_lo;
        const int64 n_val_v = (int64)n_valid;
        float64 m0_ctx = neg_inf, m1_ctx = neg_inf;
        if (n_valid > 0) {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c  = c128 << 7;
                const int v0 = c128 << 1;
                const float64 a0 = v_f32_ld_tnsr_b((int5){c,      r0, grp, 0, 0}, scores_ctx);
                const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r0, grp, 0, 0}, scores_ctx);
                const float64 b0 = v_f32_ld_tnsr_b((int5){c,      r1, grp, 0, 0}, scores_ctx);
                const float64 b1 = v_f32_ld_tnsr_b((int5){c + 64, r1, grp, 0, 0}, scores_ctx);
                dfmb_s0[v0]     = a0;
                dfmb_s0[v0 + 1] = a1;
                dfmb_s1[v0]     = b0;
                dfmb_s1[v0 + 1] = b1;
                const int64 off_lo = ((lane_i + (int64)c        - s_lo_v) & mask2047);
                const int64 off_hi = ((lane_i + (int64)(c + 64) - s_lo_v) & mask2047);
                const float64 v0_lo = v_f32_sel_less_i32_b(off_lo, n_val_v, a0, neg_inf);
                const float64 v0_hi = v_f32_sel_less_i32_b(off_hi, n_val_v, a1, neg_inf);
                const float64 v1_lo = v_f32_sel_less_i32_b(off_lo, n_val_v, b0, neg_inf);
                const float64 v1_hi = v_f32_sel_less_i32_b(off_hi, n_val_v, b1, neg_inf);
                m0_ctx = v_f32_max_b(m0_ctx, v_f32_max_b(v0_lo, v0_hi));
                m1_ctx = v_f32_max_b(m1_ctx, v_f32_max_b(v1_lo, v1_hi));
            }
            DFMB_MAX2(m0_ctx, m1_ctx, c4, c2, c1);
            m0_ctx *= kl_v;
            m1_ctx *= kl_v;
        }
        const float64 m0  = v_f32_max_b(m0_blk, m0_ctx);
        const float64 m1  = v_f32_max_b(m1_blk, m1_ctx);
        const float64 nm0 = -m0;
        const float64 nm1 = -m1;

        // 3. Draft-block unnormalized probs & sum_blk
        const int64 n_blk_v = (int64)n_blk;
        const float64 pb0 = v_f32_sel_less_i32_b(lane_mod8, n_blk_v, dfmb_exp2_1(blk_s.v1 + nm0), z0);
        const float64 pb1 = v_f32_sel_less_i32_b(lane_mod8, n_blk_v, dfmb_exp2_1(blk_s.v2 + nm1), z0);
        float64 sb0 = pb0 + v_f32_shuffle_b(pb0, c4, 0, pb0);
        float64 sb1 = pb1 + v_f32_shuffle_b(pb1, c4, 0, pb1);
        sb0 += v_f32_shuffle_b(sb0, c2, 0, sb0);
        sb1 += v_f32_shuffle_b(sb1, c2, 0, sb1);
        sb0 += v_f32_shuffle_b(sb0, c1, 0, sb0);
        sb1 += v_f32_shuffle_b(sb1, c1, 0, sb1);

        // 4. Pass 2 from VLM cache -> exp2 + sum_ctx + store BF16 probs_ctx (0 memory reloads!)
        float64 sum0 = z0, sum1 = z0;
        if (n_valid > 0) {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c  = c128 << 7;
                const int v0 = c128 << 1;
                const int64 off_lo = ((lane_i + (int64)c        - s_lo_v) & mask2047);
                const int64 off_hi = ((lane_i + (int64)(c + 64) - s_lo_v) & mask2047);

                const float64 s0_lo = v_f32_mac_b(dfmb_s0[v0],     kl_v, nm0);
                const float64 s0_hi = v_f32_mac_b(dfmb_s0[v0 + 1], kl_v, nm0);
                const float64 s1_lo = v_f32_mac_b(dfmb_s1[v0],     kl_v, nm1);
                const float64 s1_hi = v_f32_mac_b(dfmb_s1[v0 + 1], kl_v, nm1);

                float64 p0_lo, p0_hi, p1_lo, p1_hi;
                DFMB_EXP2_4(s0_lo, s0_hi, s1_lo, s1_hi, p0_lo, p0_hi, p1_lo, p1_hi);
                p0_lo = v_f32_sel_less_i32_b(off_lo, n_val_v, p0_lo, z0);
                p0_hi = v_f32_sel_less_i32_b(off_hi, n_val_v, p0_hi, z0);
                p1_lo = v_f32_sel_less_i32_b(off_lo, n_val_v, p1_lo, z0);
                p1_hi = v_f32_sel_less_i32_b(off_hi, n_val_v, p1_hi, z0);
                sum0 += p0_lo + p0_hi;
                sum1 += p1_lo + p1_hi;

                v_bf16_st_tnsr((int5){c, r0, grp, 0, 0}, probs_ctx, dm_f32_pair_to_bf16_linear(p0_lo, p0_hi));
                v_bf16_st_tnsr((int5){c, r1, grp, 0, 0}, probs_ctx, dm_f32_pair_to_bf16_linear(p1_lo, p1_hi));
            }
            DFMB_SUM2(sum0, sum1, c4, c2, c1);
        } else {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                v_bf16_st_tnsr((int5){c, r0, grp, 0, 0}, probs_ctx, zbf);
                v_bf16_st_tnsr((int5){c, r1, grp, 0, 0}, probs_ctx, zbf);
            }
        }

        const float64 l0 = sum0 + sb0;
        const float64 l1 = sum1 + sb1;
        const float64 l01 = v_f32_sel_eq_i32_b(lane_i, (int64)1, l1, l0);
        const float64 invl01 = dm_rcp(v_f32_max_b(l01, 1.0e-30f));
        v_f32_st_tnsr_partial((int5){r0, grp, 0, 0, 0}, invl_out, invl01, 1, 0);

        float64 o0_lo = z0, o0_hi = z0, o1_lo = z0, o1_hi = z0;
#pragma nounroll
        for (int j = 0; j < n_blk; ++j) {
            const uchar256 bj = (unsigned char)(0x80u | (unsigned int)j);
            const float64 w0 = v_f32_shuffle_b(pb0, bj, 0, pb0);
            const float64 w1 = v_f32_shuffle_b(pb1, bj, 0, pb1);
            const float64 vl = dfmb_vl[j];
            const float64 vh = dfmb_vh[j];
            o0_lo = v_f32_mac_b(w0, vl, o0_lo);
            o0_hi = v_f32_mac_b(w0, vh, o0_hi);
            o1_lo = v_f32_mac_b(w1, vl, o1_lo);
            o1_hi = v_f32_mac_b(w1, vh, o1_hi);
        }
        v_f32_st_tnsr((int5){ 0, r0, grp, 0, 0}, o_blk, o0_lo);
        v_f32_st_tnsr((int5){64, r0, grp, 0, 0}, o_blk, o0_hi);
        v_f32_st_tnsr((int5){ 0, r1, grp, 0, 0}, o_blk, o1_lo);
        v_f32_st_tnsr((int5){64, r1, grp, 0, 0}, o_blk, o1_hi);
    }
}
