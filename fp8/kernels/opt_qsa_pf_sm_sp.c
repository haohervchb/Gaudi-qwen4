// SPDX-License-Identifier: Apache-2.0
// Phase 6B Optimized Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B Sparse Bitmask + Causal Online FlashGQA Softmax (2-Bank Safe, Zero-Load Empty-Block Skip!).
//
// Designed for intermediate & long sparse prefill (`L_kv = 4K .. 64K`, `T_chunk = 2048`) paired with
// 2-bank MME `Q2048xK1024` / `Q4096xK512` + `opt_qsa_blk_mask.o` + `opt_qsa_pf_pv.o`:
//   - Consumes `blk_mask I32 [mask_words, T]` (1 bit per 4-token block -> 16 bits per 64-col vector).
//   - Skips 100% of empty 64-col vectors (`m16 == 0`) with ZERO `scores` loads and ZERO `exp2` ops!
//   - Fast empty-tile path (`!any_active`): zeros `probs` directly, sets `alpha=1.0` (preserving `m_state/l_state`),
//     handles `is_first` empty tile (`m=-1e30, l=0`) and `is_last` empty tile (`invl=1/l_old`) cleanly!
//   - Pure-VPU 256B-aligned `m_state/l_state [64, Q/4]` (ZERO `ST_TNSR -> LD_G` hazard!).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0  scores    F32  [Bk, Q_rows]      MME QK scores in SRAM bank b (Bk in {512, 1024}, multiple of 128)
//   1  pos       I32  [T]               token positions
//   2  blk_mask  I32  [mask_words, T]   1-bit/block bitmask from `opt_qsa_blk_mask.o`
//   3  probs     BF16 [Bk, Q_rows]      output BF16 probs in SRAM bank b
//   4  m_state   F32  [64, Q_rows / 4]  256B-aligned per-group running max (lanes 0..3 = r0..r3)
//   5  l_state   F32  [64, Q_rows / 4]  256B-aligned per-group running sum_exp (lanes 0..3 = r0..r3)
//   6  alpha_out F32  [Q_rows]          1D contiguous rescale factor exp2(m_old - m_new) (bank i&3)
//   7  invl_out  F32  [Q_rows]          1D contiguous 1/l_new snapshot (written on is_last, bank i&3)
//
// Scalar SRFs (5):
//   S0 float scale       (0.0625f)
//   S1 int   col_start   global K-tile start column (multiple of 128!)
//   S2 int   tok_base    global Q-tile start token
//   S3 int   rows_per_kv (Q_rows for B=1)
//   S4 int   flags       (bit 0: is_first; bit 1: is_last)
// Index space: dim 1 = g in [0 .. Q_rows / 4) -> add_tpc(..., Q_rows / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ unsigned int osp_m16[16];  // up to Bk=1024 (16 x 64-col vectors = 64 B SLM)

#define OSP_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                        \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0)));\
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1)));\
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2)));\
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3)));\
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0)));\
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1)));\
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2)));\
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3)));\
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0)));                   \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1)));                   \
    (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2)));                   \
    (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3)));                   \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C4), 0, (V0)));                                      \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C4), 0, (V1)));                                      \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C4), 0, (V2)));                                      \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C4), 0, (V3)));                                      \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C2), 0, (V0)));                                      \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C2), 0, (V1)));                                      \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C2), 0, (V2)));                                      \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C2), 0, (V3)));                                      \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C1), 0, (V0)));                                      \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C1), 0, (V1)));                                      \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C1), 0, (V2)));                                      \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C1), 0, (V3)));                                      \
} while (0)

#define OSP_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                        \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                  \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                  \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                  \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                  \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                  \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                  \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                  \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                  \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                     \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                     \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                     \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                     \
    (V0) += v_f32_shuffle_b((V0), (C4), 0, (V0));                                                        \
    (V1) += v_f32_shuffle_b((V1), (C4), 0, (V1));                                                        \
    (V2) += v_f32_shuffle_b((V2), (C4), 0, (V2));                                                        \
    (V3) += v_f32_shuffle_b((V3), (C4), 0, (V3));                                                        \
    (V0) += v_f32_shuffle_b((V0), (C2), 0, (V0));                                                        \
    (V1) += v_f32_shuffle_b((V1), (C2), 0, (V1));                                                        \
    (V2) += v_f32_shuffle_b((V2), (C2), 0, (V2));                                                        \
    (V3) += v_f32_shuffle_b((V3), (C2), 0, (V3));                                                        \
    (V0) += v_f32_shuffle_b((V0), (C1), 0, (V0));                                                        \
    (V1) += v_f32_shuffle_b((V1), (C1), 0, (V1));                                                        \
    (V2) += v_f32_shuffle_b((V2), (C1), 0, (V2));                                                        \
    (V3) += v_f32_shuffle_b((V3), (C1), 0, (V3));                                                        \
} while (0)

#define OSP_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                  \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                       \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                       \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                       \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                       \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                              \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                              \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                              \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                              \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                            \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                            \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                            \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                            \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;            \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                 \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                 \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                                 \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                                 \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                        \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                        \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                        \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                        \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                     \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                     \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                     \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                     \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                               \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                               \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                               \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                               \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                      \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                            \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                            \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                            \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                            \
} while (0)

static inline float64 osp_pack4_rep(float64 v0, float64 v1, float64 v2, float64 v3, int64 lane_mod4) {
    float64 r = v_f32_sel_eq_i32_b(lane_mod4, (int64)1, v1, v0);
    r = v_f32_sel_eq_i32_b(lane_mod4, (int64)2, v2, r);
    r = v_f32_sel_eq_i32_b(lane_mod4, (int64)3, v3, r);
    return r;
}

static inline float64 osp_exp2_vec(float64 d_al) {
    const float64 t_a = v_f32_max_b(d_al + (float64)127.0f, 0.0f);
    const int64 n_a = v_convert_f32_to_i32_b(t_a, SW_RHNE);
    const float64 f_a = t_a - v_convert_i32_to_f32_b(n_a, 0);
    const float64 f2_a = f_a * f_a;
    const float64 q0_a = v_f32_mac_b(f_a, 0.693147182f, (float64)1.0f);
    const float64 q1_a = v_f32_mac_b(f_a, 0.0555036739f, (float64)0.240224212f);
    const float64 q2_a = v_f32_mac_b(f_a, 0.00133856502f, (float64)0.00966100488f);
    return v_f32_mac_b(v_f32_mac_b(q2_a, f2_a, q1_a), f2_a, q0_a) * as_float64(n_a << 23);
}

void main(tensor scores, tensor pos, tensor blk_mask, tensor probs,
          tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out,
          float scale, int col_start, int tok_base, int rows_per_kv, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Bk         = get_dim_size(scores, 0);
    const int mask_words = get_dim_size(blk_mask, 0);
    const int n_v64      = Bk >> 6;
    const int n_v128     = Bk >> 7;
    const int w_tile     = col_start >> 7;
    const int is_first   = flags & 1;
    const int is_last    = (flags >> 1) & 1;

    const float kl = scale * 1.44269504088896341f;
    const float64 kl_v = kl;
    const float64 neg_inf = -1.0e30f;
    const float64 z0 = 0.0f;
    const float64 one = 1.0f;
    const bfloat128 zbf = (bfloat128)0;

    const uint64 lid = read_lane_id_4b_b();
    const int64 lane_i = as_int64(lid);
    const int64 lane_div4 = as_int64(lid >> 2);
    const int64 lane_mod4 = as_int64(lid & 3u);
    const uint64 lanes8 = lid & 7u;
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

    int last_tok = -1;
    int cached_valid_cols = 0;
    int cached_any = 0;

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        const int r1 = r0 + 1;
        const int r2 = r0 + 2;
        const int r3 = r0 + 3;
        const int r_in_kv = (r0 >= rows_per_kv) ? (r0 - rows_per_kv) : r0;
        const int tok = tok_base + (r_in_kv >> 3);

        if (tok != last_tok) {
            last_tok = tok;
            const int lim = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
            int vc = lim - col_start + 1;
            if (vc < 0) vc = 0;
            if (vc > Bk) vc = Bk;
            cached_valid_cols = vc;
            int any = 0;
            if ((w_tile + n_v128) <= mask_words && vc >= Bk) {
#pragma nounroll
                for (int p = 0; p < n_v128; p += 4) {
                    const unsigned int mw0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_tile + p + 0, tok, 0, 0, 0}, blk_mask));
                    const unsigned int mw1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_tile + p + 1, tok, 0, 0, 0}, blk_mask));
                    const unsigned int mw2 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_tile + p + 2, tok, 0, 0, 0}, blk_mask));
                    const unsigned int mw3 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_tile + p + 3, tok, 0, 0, 0}, blk_mask));
                    osp_m16[(p + 0) << 1]       = mw0 & 0xffffu;
                    osp_m16[((p + 0) << 1) + 1] = mw0 >> 16;
                    osp_m16[(p + 1) << 1]       = mw1 & 0xffffu;
                    osp_m16[((p + 1) << 1) + 1] = mw1 >> 16;
                    osp_m16[(p + 2) << 1]       = mw2 & 0xffffu;
                    osp_m16[((p + 2) << 1) + 1] = mw2 >> 16;
                    osp_m16[(p + 3) << 1]       = mw3 & 0xffffu;
                    osp_m16[((p + 3) << 1) + 1] = mw3 >> 16;
                    any |= (int)(mw0 | mw1 | mw2 | mw3);
                }
            } else {
#pragma nounroll
                for (int p = 0; p < n_v128; ++p) {
                    const int c = p << 7;
                    unsigned int mw = 0u;
                    if (c < vc && (w_tile + p) < mask_words) {
                        mw = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_tile + p, tok, 0, 0, 0}, blk_mask));
                    }
                    const unsigned int lo16 = (c < vc) ? (mw & 0xffffu) : 0u;
                    const unsigned int hi16 = (c + 64 < vc) ? (mw >> 16) : 0u;
                    osp_m16[p << 1]       = lo16;
                    osp_m16[(p << 1) + 1] = hi16;
                    any |= (int)(lo16 | hi16);
                }
            }
            cached_any = any;
        }
        const int valid_cols = cached_valid_cols;
        const int any_active = cached_any;

        // Fast empty-tile path (0 selected blocks in this entire K-tile!)
        if (!any_active) {
#pragma nounroll
            for (int p = 0; p < n_v128; ++p) {
                const int c = p << 7;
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

        // Pass 1: Load ONLY non-empty 64-col vectors -> 4-way row max!
        float64 m0 = neg_inf, m1 = neg_inf, m2 = neg_inf, m3 = neg_inf;
#pragma nounroll
        for (int v = 0; v < n_v64; ++v) {
            const unsigned int m16 = osp_m16[v];
            if (m16 == 0u) continue;
            const int c = v << 6;
            float64 x0 = v_f32_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores);
            float64 x1 = v_f32_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores);
            float64 x2 = v_f32_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores);
            float64 x3 = v_f32_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores);
            if (m16 != 0xffffu) {
                const bool64 bok = v_u32_cmp_neq_b(v_u32_shr_b((uint64)m16, lane_div4) & 1u, 0u);
                x0 = v_f32_mov_vb(x0, 0, neg_inf, bok, 0);
                x1 = v_f32_mov_vb(x1, 0, neg_inf, bok, 0);
                x2 = v_f32_mov_vb(x2, 0, neg_inf, bok, 0);
                x3 = v_f32_mov_vb(x3, 0, neg_inf, bok, 0);
            }
            if (c + 64 > valid_cols) {
                const int64 rem = (int64)(valid_cols - c);
                x0 = v_f32_sel_less_i32_b(lane_i, rem, x0, neg_inf);
                x1 = v_f32_sel_less_i32_b(lane_i, rem, x1, neg_inf);
                x2 = v_f32_sel_less_i32_b(lane_i, rem, x2, neg_inf);
                x3 = v_f32_sel_less_i32_b(lane_i, rem, x3, neg_inf);
            }
            m0 = v_f32_max_b(m0, x0);
            m1 = v_f32_max_b(m1, x1);
            m2 = v_f32_max_b(m2, x2);
            m3 = v_f32_max_b(m3, x3);
        }

        OSP_MAX4(m0, m1, m2, m3, c4, c2, c1);
        m0 *= kl_v; m1 *= kl_v; m2 *= kl_v; m3 *= kl_v;

        float64 l_old4 = z0, al4 = z0;
        if (!is_first) {
            const float64 m_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_state);
            l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
            m0 = v_f32_max_b(v_f32_shuffle_b(m_old4, b_l0, 0, m_old4), m0);
            m1 = v_f32_max_b(v_f32_shuffle_b(m_old4, b_l1, 0, m_old4), m1);
            m2 = v_f32_max_b(v_f32_shuffle_b(m_old4, b_l2, 0, m_old4), m2);
            m3 = v_f32_max_b(v_f32_shuffle_b(m_old4, b_l3, 0, m_old4), m3);
            const float64 m_new4 = osp_pack4_rep(m0, m1, m2, m3, lane_mod4);
            al4 = osp_exp2_vec(m_old4 - m_new4);
        }

        const float64 nm0 = -m0, nm1 = -m1, nm2 = -m2, nm3 = -m3;
        float64 sum0 = z0, sum1 = z0, sum2 = z0, sum3 = z0;

#pragma nounroll
        for (int p = 0; p < n_v128; ++p) {
            const int v0 = p << 1;
            const int v1 = v0 + 1;
            const unsigned int ma = osp_m16[v0];
            const unsigned int mb = osp_m16[v1];
            const int c = p << 7;
            if (ma == 0u && mb == 0u) {
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, zbf);
                continue;
            }
            float64 p0_lo = z0, p1_lo = z0, p2_lo = z0, p3_lo = z0;
            if (ma != 0u) {
                const float64 s0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, r0, 0, 0, 0}, scores), kl_v, nm0);
                const float64 s1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, r1, 0, 0, 0}, scores), kl_v, nm1);
                const float64 s2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, r2, 0, 0, 0}, scores), kl_v, nm2);
                const float64 s3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c, r3, 0, 0, 0}, scores), kl_v, nm3);
                OSP_EXP2_4(s0, s1, s2, s3, p0_lo, p1_lo, p2_lo, p3_lo);
                if (ma != 0xffffu) {
                    const bool64 bok = v_u32_cmp_neq_b(v_u32_shr_b((uint64)ma, lane_div4) & 1u, 0u);
                    p0_lo = v_f32_mov_vb(p0_lo, 0, z0, bok, 0);
                    p1_lo = v_f32_mov_vb(p1_lo, 0, z0, bok, 0);
                    p2_lo = v_f32_mov_vb(p2_lo, 0, z0, bok, 0);
                    p3_lo = v_f32_mov_vb(p3_lo, 0, z0, bok, 0);
                }
                if (c + 64 > valid_cols) {
                    const int64 rem = (int64)(valid_cols - c);
                    p0_lo = v_f32_sel_less_i32_b(lane_i, rem, p0_lo, z0);
                    p1_lo = v_f32_sel_less_i32_b(lane_i, rem, p1_lo, z0);
                    p2_lo = v_f32_sel_less_i32_b(lane_i, rem, p2_lo, z0);
                    p3_lo = v_f32_sel_less_i32_b(lane_i, rem, p3_lo, z0);
                }
                sum0 += p0_lo; sum1 += p1_lo; sum2 += p2_lo; sum3 += p3_lo;
            }
            float64 p0_hi = z0, p1_hi = z0, p2_hi = z0, p3_hi = z0;
            if (mb != 0u) {
                const int ch = c + 64;
                const float64 s0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ch, r0, 0, 0, 0}, scores), kl_v, nm0);
                const float64 s1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ch, r1, 0, 0, 0}, scores), kl_v, nm1);
                const float64 s2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ch, r2, 0, 0, 0}, scores), kl_v, nm2);
                const float64 s3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ch, r3, 0, 0, 0}, scores), kl_v, nm3);
                OSP_EXP2_4(s0, s1, s2, s3, p0_hi, p1_hi, p2_hi, p3_hi);
                if (mb != 0xffffu) {
                    const bool64 bok = v_u32_cmp_neq_b(v_u32_shr_b((uint64)mb, lane_div4) & 1u, 0u);
                    p0_hi = v_f32_mov_vb(p0_hi, 0, z0, bok, 0);
                    p1_hi = v_f32_mov_vb(p1_hi, 0, z0, bok, 0);
                    p2_hi = v_f32_mov_vb(p2_hi, 0, z0, bok, 0);
                    p3_hi = v_f32_mov_vb(p3_hi, 0, z0, bok, 0);
                }
                if (ch + 64 > valid_cols) {
                    const int64 rem = (int64)(valid_cols - ch);
                    p0_hi = v_f32_sel_less_i32_b(lane_i, rem, p0_hi, z0);
                    p1_hi = v_f32_sel_less_i32_b(lane_i, rem, p1_hi, z0);
                    p2_hi = v_f32_sel_less_i32_b(lane_i, rem, p2_hi, z0);
                    p3_hi = v_f32_sel_less_i32_b(lane_i, rem, p3_hi, z0);
                }
                sum0 += p0_hi; sum1 += p1_hi; sum2 += p2_hi; sum3 += p3_hi;
            }
            bfloat128 b0, b1, b2, b3;
            DM_F32_QUAD_TO_BF16_LINEAR(p0_lo, p0_hi, p1_lo, p1_hi, p2_lo, p2_hi, p3_lo, p3_hi, b0, b1, b2, b3);
            v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, b0);
            v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, b1);
            v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, b2);
            v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, b3);
        }

        OSP_SUM4(sum0, sum1, sum2, sum3, c4, c2, c1);
        const float64 m_new4 = osp_pack4_rep(m0, m1, m2, m3, lane_mod4);
        const float64 s_new4 = osp_pack4_rep(sum0, sum1, sum2, sum3, lane_mod4);
        float64 l_new4;
        if (is_first) {
            l_new4 = s_new4;
        } else {
            l_new4 = v_f32_mac_b(l_old4, al4, s_new4);
            v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, alpha_out, al4, 3, 0);
        }
        if (!is_last) {
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_state, m_new4);
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_state, l_new4);
        } else {
            const float64 invl4 = dm_rcp(v_f32_max_b(l_new4, 1.0e-30f));
            v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, invl_out, invl4, 3, 0);
        }
    }
}
