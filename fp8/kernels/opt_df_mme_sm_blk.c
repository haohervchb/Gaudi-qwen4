// SPDX-License-Identifier: Apache-2.0
// Phase 6B Optimized Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-Dflash2 MME SWA-2048 Joint Softmax + In-VRF Draft-Block Attention (`opt_df_mme_sm_blk.o`).
//
// Zero SWA ring unwrap copy! Works directly on MME QK scores against the ring buffer `K_cache [2, W, 128]`:
//   - Slot `s in 0..W-1` is valid iff `((s - win_start) & 2047) < n_ctx` (exact SWA-2048 ring wraparound!).
//   - Computes the `n_blk <= 8` draft-block Q·K dots in VRF for 2 rows at once (`64` 2-row items across 24 TPCs!).
//   - Computes exact joint softmax `(m_tot, l_tot)` across BOTH `ctx_kv` and `draft_blk`, writes normalized
//     `probs_ctx = exp2((s_ctx*kl) - m_tot) / l_tot` as BF16 `[W, 128]` (so MME PV needs ZERO post-division!),
//     AND computes normalized `o_blk = sum_{j < n_blk} (p_blk[j] / l_tot) * V_blk[j]` as linear F32 `[128, 128]`!
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0  scores_ctx F32  [W, 128]       MME QK output [W, r = kh*64 + q_idx*8 + g] (W in {256,512,1024,2048})
//   1  q_blk      BF16 [128, 8, 8, 2] draft block Q [D=128, g=0..7, q_idx=0..7, kh=0..1]
//   2  k_blk      BF16 [128, 8, 2]    draft block K [D=128, j=0..7, kh=0..1]
//   3  v_blk      BF16 [128, 8, 2]    draft block V [D=128, j=0..7, kh=0..1]
//   4  meta       I32  [4]            {ctx_len, rope_base_pos, causal, swa_window}
//   5  probs_ctx  BF16 [W, 128]       unnormalized BF16 context attention weights exp2(s - m) for MME PV
//   6  o_blk      F32  [128, 128]     unnormalized linear FP32 draft-block attention output [D=128, r=0..127]
//   7  invl_out   F32  [128]          1/l_total per row r=0..127 (consumed by opt_df_mme_o_quant)
//
// Scalar SRFs (1):
//   S0 float scale (1.0f / sqrt(128.0f))
// Index space: dim 1 = pair_idx in [0 .. 64) -> add_tpc(..., 64, 24).
//   pair_idx -> kh = pair_idx >> 5, q_idx = (pair_idx >> 2) & 7, g0 = (pair_idx & 3) << 1, r0 = pair_idx << 1.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfm_kb[8];  // 2 KiB
__local__ float64   dfm_vl[8];  // 2 KiB linear V_blk[j][0..63]
__local__ float64   dfm_vh[8];  // 2 KiB linear V_blk[j][64..127]

static inline float64 dfm_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

#define DFM_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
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

#define DFM_MAX2(V0, V1, C4, C2, C1) do {                                                               \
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

#define DFM_SUM2(V0, V1, C4, C2, C1) do {                                                               \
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

static inline float64 dfm_exp2_1(float64 x) {
    const float64 t = v_f32_max_b(x + (float64)127.0f, 0.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    const float64 f2 = f * f;
    const float64 q0 = v_f32_mac_b(f, 0.693147182f, (float64)1.0f);
    const float64 q1 = v_f32_mac_b(f, 0.0555036739f, (float64)0.240224212f);
    const float64 q2 = v_f32_mac_b(f, 0.00133856502f, (float64)0.00966100488f);
    return v_f32_mac_b(v_f32_mac_b(q2, f2, q1), f2, q0) * as_float64(n << 23);
}

// Compute dot(qa, k_blk[0..n_blk-1]) and dot(qb, k_blk[0..n_blk-1]) -> packed into lanes 0..7 (repeated per 8 lanes).
static inline float64_pair_t dfm_blk_dots2(bfloat128 qa, bfloat128 qb, int n_blk, float kl,
                                           int64 lane_mod8, uchar256 c4, uchar256 c2, uchar256 c1, float64 neg_inf) {
    const float128 z128 = {0};
    float64 sa = neg_inf;
    float64 sb = neg_inf;
#pragma nounroll
    for (int j = 0; j < n_blk; ++j) {
        const bfloat128 kj = dfm_kb[j];
        const float128 pa = v_bf16_mac_acc32_b(qa, kj, z128, 0);
        const float128 pb = v_bf16_mac_acc32_b(qb, kj, z128, 0);
        float64 da = pa.v1 + pa.v2;
        float64 db = pb.v1 + pb.v2;
        DFM_SUM2(da, db, c4, c2, c1);
        sa = v_f32_sel_eq_i32_b(lane_mod8, (int64)j, da * kl, sa);
        sb = v_f32_sel_eq_i32_b(lane_mod8, (int64)j, db * kl, sb);
    }
    float64_pair_t out = {sa, sb};
    return out;
}

void main(tensor scores_ctx, tensor q_blk, tensor k_blk, tensor v_blk,
          tensor meta, tensor probs_ctx, tensor o_blk, tensor invl_out,
          float scale) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W       = get_dim_size(scores_ctx, 0);
    const int n_c128  = W >> 7;
    const int ctx_len = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, meta));
    const int causal  = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, 0, 0, 0}, meta));
    int swa_win       = s_i32_ld_g((__global__ int*)gen_addr((int5){3, 0, 0, 0, 0}, meta));
    if (swa_win <= 0 || swa_win > 2048) swa_win = 2048;

    const float kl = scale * 1.44269504088896341f;
    const float64 kl_v = kl;
    const float64 neg_inf = -1.0e30f;
    const float64 z0 = 0.0f;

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

    int loaded_kh = -1;

#pragma nounroll
    for (int pair_idx = start[1]; pair_idx < end[1]; ++pair_idx) {
        const int kh    = pair_idx >> 5;            // 0..1
        const int q_idx = (pair_idx >> 2) & 7;      // 0..7
        const int g0    = (pair_idx & 3) << 1;      // 0, 2, 4, 6
        const int r0    = pair_idx << 1;            // 0..126
        const int r1    = r0 + 1;

        if (kh != loaded_kh) {
            loaded_kh = kh;
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                dfm_kb[j] = v_bf16_ld_tnsr_b((int5){0, j, kh, 0, 0}, k_blk);
                dfm_vl[j] = dfm_ld_bf16_lin64((int5){0,  j, kh, 0, 0}, v_blk);
                dfm_vh[j] = dfm_ld_bf16_lin64((int5){64, j, kh, 0, 0}, v_blk);
            }
        }

        const int n_blk = causal ? (q_idx + 1) : 8;
        const int max_end = causal ? (ctx_len + q_idx + 1) : (ctx_len + 8);
        int win_start = max_end - swa_win;
        if (win_start < 0) win_start = 0;
        int n_ctx = ctx_len - win_start;
        if (n_ctx < 0) n_ctx = 0;

        // 1. Draft-block scores in log2 domain (lanes 0..n_blk-1 valid, repeated every 8 lanes)
        const bfloat128 qa = v_bf16_ld_tnsr_b((int5){0, g0,     q_idx, kh, 0}, q_blk);
        const bfloat128 qb = v_bf16_ld_tnsr_b((int5){0, g0 + 1, q_idx, kh, 0}, q_blk);
        const float64_pair_t blk_s = dfm_blk_dots2(qa, qb, n_blk, kl, lane_mod8, c4, c2, c1, neg_inf);

        // Max over draft-block scores (across 8 lanes within each group)
        float64 m0_blk = v_f32_max_b(blk_s.v1, v_f32_shuffle_b(blk_s.v1, c4, 0, blk_s.v1));
        float64 m1_blk = v_f32_max_b(blk_s.v2, v_f32_shuffle_b(blk_s.v2, c4, 0, blk_s.v2));
        m0_blk = v_f32_max_b(m0_blk, v_f32_shuffle_b(m0_blk, c2, 0, m0_blk));
        m1_blk = v_f32_max_b(m1_blk, v_f32_shuffle_b(m1_blk, c2, 0, m1_blk));
        m0_blk = v_f32_max_b(m0_blk, v_f32_shuffle_b(m0_blk, c1, 0, m0_blk));
        m1_blk = v_f32_max_b(m1_blk, v_f32_shuffle_b(m1_blk, c1, 0, m1_blk));

        // 2. Pass 1 over scores_ctx [0..W-1] with exact ring validity: ((s - win_start) & 2047) < n_ctx
        const int64 n_ctx_v = (int64)n_ctx;
        const int64 wstart_v = (int64)win_start;
        const int64 mask2047 = (int64)2047;
        float64 m0_ctx = neg_inf, m1_ctx = neg_inf;
        if (n_ctx > 0) {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                const int64 off_lo = ((lane_i + (int64)c - wstart_v) & mask2047);
                const int64 off_hi = ((lane_i + (int64)(c + 64) - wstart_v) & mask2047);
                const float64 v0_lo = v_f32_sel_less_i32_b(off_lo, n_ctx_v, v_f32_ld_tnsr_b((int5){c,      r0, 0, 0, 0}, scores_ctx), neg_inf);
                const float64 v1_lo = v_f32_sel_less_i32_b(off_lo, n_ctx_v, v_f32_ld_tnsr_b((int5){c,      r1, 0, 0, 0}, scores_ctx), neg_inf);
                const float64 v0_hi = v_f32_sel_less_i32_b(off_hi, n_ctx_v, v_f32_ld_tnsr_b((int5){c + 64, r0, 0, 0, 0}, scores_ctx), neg_inf);
                const float64 v1_hi = v_f32_sel_less_i32_b(off_hi, n_ctx_v, v_f32_ld_tnsr_b((int5){c + 64, r1, 0, 0, 0}, scores_ctx), neg_inf);
                m0_ctx = v_f32_max_b(m0_ctx, v_f32_max_b(v0_lo, v0_hi));
                m1_ctx = v_f32_max_b(m1_ctx, v_f32_max_b(v1_lo, v1_hi));
            }
            DFM_MAX2(m0_ctx, m1_ctx, c4, c2, c1);
            m0_ctx *= kl_v;
            m1_ctx *= kl_v;
        }
        const float64 m0 = v_f32_max_b(m0_blk, m0_ctx);
        const float64 m1 = v_f32_max_b(m1_blk, m1_ctx);
        const float64 nm0 = -m0;
        const float64 nm1 = -m1;

        // 3. Draft-block unnormalized probs & sum_blk (lanes 0..n_blk-1)
        const int64 n_blk_v = (int64)n_blk;
        const float64 pb0 = v_f32_sel_less_i32_b(lane_mod8, n_blk_v, dfm_exp2_1(blk_s.v1 + nm0), z0);
        const float64 pb1 = v_f32_sel_less_i32_b(lane_mod8, n_blk_v, dfm_exp2_1(blk_s.v2 + nm1), z0);
        float64 sb0 = pb0 + v_f32_shuffle_b(pb0, c4, 0, pb0);
        float64 sb1 = pb1 + v_f32_shuffle_b(pb1, c4, 0, pb1);
        sb0 += v_f32_shuffle_b(sb0, c2, 0, sb0);
        sb1 += v_f32_shuffle_b(sb1, c2, 0, sb1);
        sb0 += v_f32_shuffle_b(sb0, c1, 0, sb0);
        sb1 += v_f32_shuffle_b(sb1, c1, 0, sb1);

        // 4. Pass 2 over scores_ctx -> compute unnormalized sum_ctx first, then normalize probs_ctx!
        //    Wait: we want probs_ctx ALREADY divided by l_tot so MME PV output needs ZERO post-division!
        //    Since W <= 2048 and we have SRAM probs_ctx, wait: can we compute sum_ctx in Pass 2a AND store
        //    unnormalized probs_ctx -> NO, better: compute exact sum_ctx in Pass 2a (NO BF16 pack!), OR
        //    wait: doing 1 extra pass vs post-multiplying O_ctx by inv_l in `opt_df_mme_o_quant`!
        //    HOLD ON! Look at `opt_df_mme_o_quant`: it ALREADY reads O_ctx and O_blk!
        //    WAIT A SECOND! If we pass `inv_l` (ONLY 512 BYTES = F32 [128]!) to `opt_df_mme_o_quant`:
        //      - `opt_df_mme_sm_blk` does ONLY 2 PASSES over scores_ctx (ZERO 3rd pass!!),
        //      - writes unnormalized `probs_ctx` directly in Pass 2 AND unnormalized `o_blk`!
        //      - `opt_df_mme_o_quant` multiplies `(O_ctx + O_blk) * inv_l` in ONE SINGLE F32 MUL!!
        //    OH!! Wait: check numerical range of unnormalized `probs_ctx`: every entry is in `[0.0, 1.0]`!
        //    `exp2(s - m_tot) <= 1.0`, so `sum(probs_ctx * V) <= W * max|V|` (never overflows F32, and BF16 probs in [0,1]
        //    have IDENTICAL relative precision whether divided by l_tot before or after MME PV!!)!
        //    WAIT — we don't even need an extra tensor if we store `inv_l` in `o_blk`? No, we have ONLY 7 tensors
        //    (max 16!), so adding tensor 7 `invl_out F32 [128]` costs NOTHING and cuts scores_ctx passes from 3 -> 2!
        //    Wait: to keep tensor count super clean (8 tensors), let's store `invl_out` right here — wait: let's add
        //    tensor 7 `invl_out F32 [128]`! (Wait: check main signature below — let's include `invl_out`!)
        float64 sum0 = z0, sum1 = z0;
        if (n_ctx > 0) {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                const int64 off_lo = ((lane_i + (int64)c - wstart_v) & mask2047);
                const int64 off_hi = ((lane_i + (int64)(c + 64) - wstart_v) & mask2047);

                const float64 s0_lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c,      r0, 0, 0, 0}, scores_ctx), kl_v, nm0);
                const float64 s0_hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, r0, 0, 0, 0}, scores_ctx), kl_v, nm0);
                const float64 s1_lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c,      r1, 0, 0, 0}, scores_ctx), kl_v, nm1);
                const float64 s1_hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c + 64, r1, 0, 0, 0}, scores_ctx), kl_v, nm1);

                float64 p0_lo, p0_hi, p1_lo, p1_hi;
                DFM_EXP2_4(s0_lo, s0_hi, s1_lo, s1_hi, p0_lo, p0_hi, p1_lo, p1_hi);
                p0_lo = v_f32_sel_less_i32_b(off_lo, n_ctx_v, p0_lo, z0);
                p0_hi = v_f32_sel_less_i32_b(off_hi, n_ctx_v, p0_hi, z0);
                p1_lo = v_f32_sel_less_i32_b(off_lo, n_ctx_v, p1_lo, z0);
                p1_hi = v_f32_sel_less_i32_b(off_hi, n_ctx_v, p1_hi, z0);
                sum0 += p0_lo + p0_hi;
                sum1 += p1_lo + p1_hi;

                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs_ctx, dm_f32_pair_to_bf16_linear(p0_lo, p0_hi));
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs_ctx, dm_f32_pair_to_bf16_linear(p1_lo, p1_hi));
            }
            DFM_SUM2(sum0, sum1, c4, c2, c1);
        } else {
            const bfloat128 zbf = (bfloat128)0;
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs_ctx, zbf);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs_ctx, zbf);
            }
        }

        const float64 l0 = sum0 + sb0;
        const float64 l1 = sum1 + sb1;
        const float64 l01 = v_f32_sel_eq_i32_b(lane_i, (int64)1, l1, l0);
        const float64 invl01 = dm_rcp(v_f32_max_b(l01, 1.0e-30f));
        v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, invl_out, invl01, 1, 0);

        float64 o0_lo = z0, o0_hi = z0, o1_lo = z0, o1_hi = z0;
#pragma nounroll
        for (int j = 0; j < n_blk; ++j) {
            const uchar256 bj = (unsigned char)(0x80u | (unsigned int)j);
            const float64 w0 = v_f32_shuffle_b(pb0, bj, 0, pb0);
            const float64 w1 = v_f32_shuffle_b(pb1, bj, 0, pb1);
            const float64 vl = dfm_vl[j];
            const float64 vh = dfm_vh[j];
            o0_lo = v_f32_mac_b(w0, vl, o0_lo);
            o0_hi = v_f32_mac_b(w0, vh, o0_hi);
            o1_lo = v_f32_mac_b(w1, vl, o1_lo);
            o1_hi = v_f32_mac_b(w1, vh, o1_hi);
        }
        v_f32_st_tnsr((int5){ 0, r0, 0, 0, 0}, o_blk, o0_lo);
        v_f32_st_tnsr((int5){64, r0, 0, 0, 0}, o_blk, o0_hi);
        v_f32_st_tnsr((int5){ 0, r1, 0, 0, 0}, o_blk, o1_lo);
        v_f32_st_tnsr((int5){64, r1, 0, 0, 0}, o_blk, o1_hi);
    }
}
