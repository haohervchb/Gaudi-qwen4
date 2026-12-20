// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Exact-BF16-Max 128-Wide Pure-BF16 Dense Causal Prefill Online Softmax (`opt_pf_qsa_sm_bf16.o`).
//
// Drops dense QSA softmax time ~2.2x AND supports in-place `probs == scores` (`BF16 [Bk, Q_rows]`)!
// 100% ABI-compatible with `opt_qsa_pf_pv.o` (keeps 1D [Q_rows] alpha_out/invl_out).
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0  scores    BF16 [Bk, Q_rows]      MME BF16 QK scores in SRAM bank b (Bk multiple of 128!)
//   1  pos       I32  [T]               token positions (unread when is_causal == 0)
//   2  probs     BF16 [Bk, Q_rows]      output BF16 probs in SRAM bank b (may alias scores!)
//   3  m_state   F32  [64, Q_rows / 4]  256B-aligned per-group raw BF16 running max (lanes 0..3 = r0..r3)
//   4  l_state   F32  [64, Q_rows / 4]  256B-aligned per-group running sum_exp (lanes 0..3 = r0..r3)
//   5  alpha_out F32  [Q_rows]          1D contiguous rescale factor exp2((m_old - m_new) * kl)
//   6  invl_out  F32  [Q_rows]          1D contiguous 1/l_new snapshot (written on is_last)
//
// Scalar SRFs (5):
//   S0 float scale       (1/sqrt(256) = 0.0625f)
//   S1 int   col_start   global K-tile start column
//   S2 int   tok_base    global Q-tile start token
//   S3 int   rows_per_kv (Q_rows for B=1, Q_rows/2 for B=2)
//   S4 int   flags       (bit 0: is_first; bit 1: is_last; bit 2: is_causal)
// Index space: dim 1 = g in [0 .. Q_rows / 4) -> add_tpc(..., Q_rows / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define PFSM_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                        \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0))); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1))); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2))); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3))); \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0)));                    \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1)));                    \
    (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2)));                    \
    (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3)));                    \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C4), 0, (V0)));                                       \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C4), 0, (V1)));                                       \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C4), 0, (V2)));                                       \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C4), 0, (V3)));                                       \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C2), 0, (V0)));                                       \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C2), 0, (V1)));                                       \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C2), 0, (V2)));                                       \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C2), 0, (V3)));                                       \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C1), 0, (V0)));                                       \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C1), 0, (V1)));                                       \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C1), 0, (V2)));                                       \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C1), 0, (V3)));                                       \
} while (0)

#define PFSM_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                        \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                   \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                   \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                   \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                   \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                   \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                   \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                   \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                   \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                      \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                      \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                      \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                      \
    (V0) += v_f32_shuffle_b((V0), (C4), 0, (V0));                                                         \
    (V1) += v_f32_shuffle_b((V1), (C4), 0, (V1));                                                         \
    (V2) += v_f32_shuffle_b((V2), (C4), 0, (V2));                                                         \
    (V3) += v_f32_shuffle_b((V3), (C4), 0, (V3));                                                         \
    (V0) += v_f32_shuffle_b((V0), (C2), 0, (V0));                                                         \
    (V1) += v_f32_shuffle_b((V1), (C2), 0, (V1));                                                         \
    (V2) += v_f32_shuffle_b((V2), (C2), 0, (V2));                                                         \
    (V3) += v_f32_shuffle_b((V3), (C2), 0, (V3));                                                         \
    (V0) += v_f32_shuffle_b((V0), (C1), 0, (V0));                                                         \
    (V1) += v_f32_shuffle_b((V1), (C1), 0, (V1));                                                         \
    (V2) += v_f32_shuffle_b((V2), (C1), 0, (V2));                                                         \
    (V3) += v_f32_shuffle_b((V3), (C1), 0, (V3));                                                         \
} while (0)

#define PFSM_EXP2_BF16_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                             \
    const bfloat128 _z0 = v_bf16_max_b((X0), (bf16)(-10240.0f));                                          \
    const bfloat128 _z1 = v_bf16_max_b((X1), (bf16)(-10240.0f));                                          \
    const bfloat128 _z2 = v_bf16_max_b((X2), (bf16)(-10240.0f));                                          \
    const bfloat128 _z3 = v_bf16_max_b((X3), (bf16)(-10240.0f));                                          \
    const short128 _e0 = v_convert_bf16_to_i16_b(_z0, SW_RHNE) + (short128)0x3f7b;                        \
    const short128 _e1 = v_convert_bf16_to_i16_b(_z1, SW_RHNE) + (short128)0x3f7b;                        \
    const short128 _e2 = v_convert_bf16_to_i16_b(_z2, SW_RHNE) + (short128)0x3f7b;                        \
    const short128 _e3 = v_convert_bf16_to_i16_b(_z3, SW_RHNE) + (short128)0x3f7b;                        \
    (O0) = *((const bfloat128*)&_e0); (O1) = *((const bfloat128*)&_e1);                                   \
    (O2) = *((const bfloat128*)&_e2); (O3) = *((const bfloat128*)&_e3);                                   \
} while (0)

static inline float64 pfsm_pack4_rep(float64 v0, float64 v1, float64 v2, float64 v3, int64 lane_mod4) {
    float64 r = v_f32_sel_eq_i32_b(lane_mod4, (int64)1, v1, v0);
    r = v_f32_sel_eq_i32_b(lane_mod4, (int64)2, v2, r);
    return v_f32_sel_eq_i32_b(lane_mod4, (int64)3, v3, r);
}

static inline float64 pfsm_exp2_vec(float64 x) {
    const float64 t_a = v_f32_max_b(x + (float64)127.0f, 0.0f);
    const int64 n_a = v_convert_f32_to_i32_b(t_a, SW_RHNE);
    const float64 f_a = t_a - v_convert_i32_to_f32_b(n_a, 0);
    const float64 f2_a = f_a * f_a;
    const float64 q0_a = v_f32_mac_b(f_a, 0.693147182f, (float64)1.0f);
    const float64 q1_a = v_f32_mac_b(f_a, 0.0555041086f, (float64)0.240226507f);
    return v_f32_mac_b(v_f32_mac_b(f2_a, 0.0096181291f, q1_a), f2_a, q0_a) * as_float64(n_a << 23);
}

static inline bfloat128 pfsm_f32_to_bf16_bcast(float64 v) {
    return convert_float128_to_bfloat128((float128){v, v}, SW_RHNE);
}

static inline void pfsm_finalize_4rows(
    int g, int r0, int is_first, int is_last,
    float64 sm0, float64 sm1, float64 sm2, float64 sm3,
    bfloat128 sum0, bfloat128 sum1, bfloat128 sum2, bfloat128 sum3,
    float64 l_old4, float64 al4,
    uchar256 c4, uchar256 c2, uchar256 c1, int64 lane_mod4,
    tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out)
{
    const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sum0);
    const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sum1);
    const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(sum2);
    const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(sum3);
    float64 s0 = sp0.v1 + sp0.v2;
    float64 s1 = sp1.v1 + sp1.v2;
    float64 s2 = sp2.v1 + sp2.v2;
    float64 s3 = sp3.v1 + sp3.v2;
    PFSM_SUM4(s0, s1, s2, s3, c4, c2, c1);
    const float64 sm_new4 = pfsm_pack4_rep(sm0, sm1, sm2, sm3, lane_mod4);
    const float64 s_new4  = pfsm_pack4_rep(s0, s1, s2, s3, lane_mod4);
    float64 l_new4;
    if (is_first) {
        l_new4 = s_new4;
    } else {
        l_new4 = v_f32_mac_b(l_old4, al4, s_new4);
        v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, alpha_out, al4, 3, 0);
    }
    if (!is_last) {
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_state, sm_new4);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_state, l_new4);
    } else {
        const float64 invl4 = dm_rcp(v_f32_max_b(l_new4, 1.0e-30f));
        v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, invl_out, invl4, 3, 0);
    }
}

void main(tensor scores, tensor pos, tensor probs,
          tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out,
          float scale, int col_start, int tok_base, int rows_per_kv, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Bk        = get_dim_size(scores, 0);
    const int n_c128    = Bk >> 7;
    const int is_first  = flags & 1;
    const int is_last   = (flags >> 1) & 1;
    const int is_causal = (flags >> 2) & 1;

    const float kl        = scale * 1.44269504088896341f;
    const float64 kl_v    = kl;
    const bf16 kl_s       = (bf16)(kl * 128.0f);
    const float64 neg_inf = -1.0e30f;
    const bfloat128 neg_inf_bf = (bfloat128)(-1.0e30f);
    const float64 z0      = 0.0f;
    const float64 one     = 1.0f;
    const bfloat128 zbf   = (bfloat128)0;

    const uint64 lid32     = read_lane_id_4b_b();
    const int64  lane_mod4 = as_int64(lid32 & 3u);
    const uint64 lanes8    = lid32 & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    const uchar256 b_l0 = (unsigned char)0x80u;
    const uchar256 b_l1 = (unsigned char)0x81u;
    const uchar256 b_l2 = (unsigned char)0x82u;
    const uchar256 b_l3 = (unsigned char)0x83u;

    const ushort128 lid16 = read_lane_id_2b_b();

    if (!is_causal) {
#pragma nounroll
        for (int g = start[1]; g < end[1]; ++g) {
            const int r0 = g << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
            bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf, mb2 = neg_inf_bf, mb3 = neg_inf_bf;
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                mb0 = v_bf16_max_b(mb0, v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores));
                mb1 = v_bf16_max_b(mb1, v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores));
                mb2 = v_bf16_max_b(mb2, v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores));
                mb3 = v_bf16_max_b(mb3, v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores));
            }
            const float64_pair_t fp0 = v_convert_bf16_to_f32_all_b(mb0);
            const float64_pair_t fp1 = v_convert_bf16_to_f32_all_b(mb1);
            const float64_pair_t fp2 = v_convert_bf16_to_f32_all_b(mb2);
            const float64_pair_t fp3 = v_convert_bf16_to_f32_all_b(mb3);
            float64 sm0 = v_f32_max_b(fp0.v1, fp0.v2);
            float64 sm1 = v_f32_max_b(fp1.v1, fp1.v2);
            float64 sm2 = v_f32_max_b(fp2.v1, fp2.v2);
            float64 sm3 = v_f32_max_b(fp3.v1, fp3.v2);
            PFSM_MAX4(sm0, sm1, sm2, sm3, c4, c2, c1);

            float64 l_old4 = z0, al4 = z0;
            if (!is_first) {
                const float64 sm_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_state);
                l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
                sm0 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l0, 0, sm_old4), sm0);
                sm1 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l1, 0, sm_old4), sm1);
                sm2 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l2, 0, sm_old4), sm2);
                sm3 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l3, 0, sm_old4), sm3);
                const float64 sm_new4 = pfsm_pack4_rep(sm0, sm1, sm2, sm3, lane_mod4);
                al4 = pfsm_exp2_vec((sm_old4 - sm_new4) * kl_v);
            }

            const bfloat128 sr0 = pfsm_f32_to_bf16_bcast(sm0);
            const bfloat128 sr1 = pfsm_f32_to_bf16_bcast(sm1);
            const bfloat128 sr2 = pfsm_f32_to_bf16_bcast(sm2);
            const bfloat128 sr3 = pfsm_f32_to_bf16_bcast(sm3);
            bfloat128 sum0 = zbf, sum1 = zbf, sum2 = zbf, sum3 = zbf;
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                const bfloat128 x0 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores), sr0), kl_s);
                const bfloat128 x1 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores), sr1), kl_s);
                const bfloat128 x2 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores), sr2), kl_s);
                const bfloat128 x3 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores), sr3), kl_s);
                bfloat128 p0, p1, p2, p3;
                PFSM_EXP2_BF16_4(x0, x1, x2, x3, p0, p1, p2, p3);
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, p0);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, p1);
                v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, p2);
                v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, p3);
                sum0 = v_bf16_add_b(sum0, p0);
                sum1 = v_bf16_add_b(sum1, p1);
                sum2 = v_bf16_add_b(sum2, p2);
                sum3 = v_bf16_add_b(sum3, p3);
            }
            pfsm_finalize_4rows(g, r0, is_first, is_last, sm0, sm1, sm2, sm3,
                                sum0, sum1, sum2, sum3, l_old4, al4,
                                c4, c2, c1, lane_mod4, m_state, l_state, alpha_out, invl_out);
        }
        return;
    }

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        const int r_in_kv = (r0 >= rows_per_kv) ? (r0 - rows_per_kv) : r0;
        const int tok = tok_base + (r_in_kv >> 3);
        const int lim = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));

        int valid_cols = lim - col_start + 1;
        if (valid_cols < 0) valid_cols = 0;
        if (valid_cols > Bk) valid_cols = Bk;

        if (valid_cols == 0) {
#pragma nounroll
            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int c = c128 << 7;
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, zbf);
            }
            if (is_first) {
                if (!is_last) {
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_state, neg_inf);
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_state, z0);
                } else {
                    v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, invl_out, z0, 3, 0);
                }
            } else {
                v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, alpha_out, one, 3, 0);
                if (is_last) {
                    const float64 l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
                    const float64 invl4 = dm_rcp(v_f32_max_b(l_old4, 1.0e-30f));
                    v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, invl_out, invl4, 3, 0);
                }
            }
            continue;
        }

        const int n_full128 = valid_cols >> 7;
        const int rem128    = valid_cols & 127;

        bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf, mb2 = neg_inf_bf, mb3 = neg_inf_bf;
#pragma nounroll
        for (int c128 = 0; c128 < n_full128; ++c128) {
            const int c = c128 << 7;
            mb0 = v_bf16_max_b(mb0, v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores));
            mb1 = v_bf16_max_b(mb1, v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores));
            mb2 = v_bf16_max_b(mb2, v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores));
            mb3 = v_bf16_max_b(mb3, v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores));
        }
        if (rem128 > 0) {
            const int c = n_full128 << 7;
            const bool128 bok = v_u16_cmp_less_b(lid16, (unsigned short)rem128);
            mb0 = v_bf16_max_b(mb0, v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores), 0, neg_inf_bf, bok, 0));
            mb1 = v_bf16_max_b(mb1, v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores), 0, neg_inf_bf, bok, 0));
            mb2 = v_bf16_max_b(mb2, v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores), 0, neg_inf_bf, bok, 0));
            mb3 = v_bf16_max_b(mb3, v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores), 0, neg_inf_bf, bok, 0));
        }
        const float64_pair_t fp0 = v_convert_bf16_to_f32_all_b(mb0);
        const float64_pair_t fp1 = v_convert_bf16_to_f32_all_b(mb1);
        const float64_pair_t fp2 = v_convert_bf16_to_f32_all_b(mb2);
        const float64_pair_t fp3 = v_convert_bf16_to_f32_all_b(mb3);
        float64 sm0 = v_f32_max_b(fp0.v1, fp0.v2);
        float64 sm1 = v_f32_max_b(fp1.v1, fp1.v2);
        float64 sm2 = v_f32_max_b(fp2.v1, fp2.v2);
        float64 sm3 = v_f32_max_b(fp3.v1, fp3.v2);
        PFSM_MAX4(sm0, sm1, sm2, sm3, c4, c2, c1);

        float64 l_old4 = z0, al4 = z0;
        if (!is_first) {
            const float64 sm_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_state);
            l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
            sm0 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l0, 0, sm_old4), sm0);
            sm1 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l1, 0, sm_old4), sm1);
            sm2 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l2, 0, sm_old4), sm2);
            sm3 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l3, 0, sm_old4), sm3);
            const float64 sm_new4 = pfsm_pack4_rep(sm0, sm1, sm2, sm3, lane_mod4);
            al4 = pfsm_exp2_vec((sm_old4 - sm_new4) * kl_v);
        }

        const bfloat128 sr0 = pfsm_f32_to_bf16_bcast(sm0);
        const bfloat128 sr1 = pfsm_f32_to_bf16_bcast(sm1);
        const bfloat128 sr2 = pfsm_f32_to_bf16_bcast(sm2);
        const bfloat128 sr3 = pfsm_f32_to_bf16_bcast(sm3);
        bfloat128 sum0 = zbf, sum1 = zbf, sum2 = zbf, sum3 = zbf;

#pragma nounroll
        for (int c128 = 0; c128 < n_full128; ++c128) {
            const int c = c128 << 7;
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores), sr0), kl_s);
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores), sr1), kl_s);
            const bfloat128 x2 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores), sr2), kl_s);
            const bfloat128 x3 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores), sr3), kl_s);
            bfloat128 p0, p1, p2, p3;
            PFSM_EXP2_BF16_4(x0, x1, x2, x3, p0, p1, p2, p3);
            v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, p0);
            v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, p1);
            v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, p2);
            v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, p3);
            sum0 = v_bf16_add_b(sum0, p0);
            sum1 = v_bf16_add_b(sum1, p1);
            sum2 = v_bf16_add_b(sum2, p2);
            sum3 = v_bf16_add_b(sum3, p3);
        }

        int c128_z = n_full128;
        if (rem128 > 0) {
            const int c = n_full128 << 7;
            const bool128 bok = v_u16_cmp_less_b(lid16, (unsigned short)rem128);
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores), sr0), kl_s);
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores), sr1), kl_s);
            const bfloat128 x2 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores), sr2), kl_s);
            const bfloat128 x3 = v_bf16_mul_b(v_bf16_sub_b(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores), sr3), kl_s);
            bfloat128 p0, p1, p2, p3;
            PFSM_EXP2_BF16_4(x0, x1, x2, x3, p0, p1, p2, p3);
            p0 = v_bf16_mov_vb(p0, 0, zbf, bok, 0);
            p1 = v_bf16_mov_vb(p1, 0, zbf, bok, 0);
            p2 = v_bf16_mov_vb(p2, 0, zbf, bok, 0);
            p3 = v_bf16_mov_vb(p3, 0, zbf, bok, 0);
            v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, p0);
            v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, p1);
            v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, p2);
            v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, p3);
            sum0 = v_bf16_add_b(sum0, p0);
            sum1 = v_bf16_add_b(sum1, p1);
            sum2 = v_bf16_add_b(sum2, p2);
            sum3 = v_bf16_add_b(sum3, p3);
            c128_z = n_full128 + 1;
        }

#pragma nounroll
        for (int c128 = c128_z; c128 < n_c128; ++c128) {
            const int c = c128 << 7;
            v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zbf);
            v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zbf);
            v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, zbf);
            v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, zbf);
        }

        pfsm_finalize_4rows(g, r0, is_first, is_last, sm0, sm1, sm2, sm3,
                            sum0, sum1, sum2, sum3, l_old4, al4,
                            c4, c2, c1, lane_mod4, m_state, l_state, alpha_out, invl_out);
    }
}
