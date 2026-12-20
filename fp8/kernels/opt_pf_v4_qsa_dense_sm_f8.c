// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   Unified VLM-Cached 8-Vector Interleaved BF16-Score -> FP8/BF16 Online FlashGQA Softmax
//   for Dense Full, Dense Causal, AND Exact Sparse Bitm2B (`opt_pf_v4_qsa_dense_sm_f8.o`).
//
// Features:
//   - Supports Bk up to 4096 (n_v128 <= 32): 8 KiB m16 + 32 KiB masked scores = 40 KiB VLM -> ZERO SRAM score reads in Pass 2!
//   - FP8 Probs mode (`out_bf16 == 0`): Schraudolph bias `0x42fb` computes `128.0 * exp2((s-m)*kl)` in 1 op
//     (exact 128x scaling cancels identically in O/l across all tiles, keeps P in normal FP8 down to ~1e-4,
//      zero -0.0 possible -> 0 scrub ops!) + `DM_BF16_QUAD_TO_F8_256` packs 256 cols/row into 1 full 256B FP8 store!
//   - Hybrid BF16 Probs mode (`out_bf16 == 1`): `0x3f7b` -> BF16 probs (may alias scores) for FP8-QK + BF16-PV A/B!
//   - Sparse Bitm2B auto-dense shortcut: when `is_sparse == 1` and `(pos[tok] + 1) >> 2 <= 512` (pos <= 2050),
//     automatically runs dense causal with ZERO `blk_mask` reads (enables skipping indexer on pos <= 2050!).
//   - Writes packed [64, Q_rows/4] `alpha_out`/`invl_out` matching `opt_pf_v4_qsa_dense_pv.o` (ZERO cache_inv!).
//
// Tensors (8, dim 0 fastest):
//   0 scores    BF16 [Bk, Q_rows]       MME BF16 QK scores in SRAM bank b (Bk multiple of 256, <= 4096!)
//   1 pos       I32  [T]                token positions (unread when is_causal == 0 && is_sparse == 0)
//   2 blk_mask  I32  [mask_words, T]    sparse block bitmask (unread when is_sparse == 0)
//   3 probs     F8   [Bk, Q_rows]       output FP8 probs (out_bf16==0) OR BF16 [Bk, Q_rows] (out_bf16==1)
//   4 m_state   F32  [64, Q_rows / 4]   per-group running max
//   5 l_state   F32  [64, Q_rows / 4]   per-group running sum_exp
//   6 alpha_out F32  [64, Q_rows / 4]   packed 4-row repeated lanes [r0,r1,r2,r3,...]
//   7 invl_out  F32  [64, Q_rows / 4]   packed 4-row repeated lanes [r0,r1,r2,r3,...]
// Scalar SRFs (5):
//   S0 float scale       (1/sqrt(256) = 0.0625f)
//   S1 int   col_start   global K-tile start column (multiple of 256)
//   S2 int   tok_base    global Q-tile start token
//   S3 int   rows_per_kv (Q_rows for B=1)
//   S4 int   flags       (bit 0: is_first; bit 1: is_last; bit 2: is_causal; bit 3: is_sparse; bit 4: out_bf16)
// Index space: dim 1 = g in [0 .. Q_rows / 4) -> add_tpc(..., Q_rows / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ ushort128 dsm_m16[32];   //  8 KiB VLM: 0xFFFF active / 0x0000 masked (Bk <= 4096)
__local__ bfloat128 dsm_s[128];    // 32 KiB VLM: masked scores [p * 4 + row] (ZERO SRAM reads in Pass 2!)

#define DSM_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                             \
    float64 _t0, _t1, _t2, _t3;                                                                               \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                         \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    _t2 = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    _t3 = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C4), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C4), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C2), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C2), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C1), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C1), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
} while (0)

#define DSM_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                             \
    float64 _t0, _t1, _t2, _t3;                                                                               \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                         \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    _t2 = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    _t3 = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C4), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C4), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C2), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C2), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C1), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C1), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
} while (0)

static inline float64 dsm_pack4_rep(float64 v0, float64 v1, float64 v2, float64 v3,
                                    bool64 p_odd, bool64 p_hi) {
    const float64 a = v_f32_mov_vb(v1, 0, v0, p_odd, 0);
    const float64 b = v_f32_mov_vb(v3, 0, v2, p_odd, 0);
    return v_f32_mov_vb(b, 0, a, p_hi, 0);
}

static inline bfloat128 dsm_f32_to_bf16_bcast(float64 v) {
    return convert_float128_to_bfloat128((float128){v, v}, SW_RHNE);
}

void main(tensor scores, tensor pos, tensor blk_mask, tensor probs,
          tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out,
          float scale, int col_start, int tok_base, int rows_per_kv, int flags) {
    const int is_first  = flags & 1;
    const int is_last   = (flags >> 1) & 1;
    const int is_causal = (flags >> 2) & 1;
    const int is_sparse = (flags >> 3) & 1;
    const int out_bf16  = (flags >> 4) & 1;
    const int do_inv_d  = (flags >> 5) & 1;
    if (do_inv_d) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Bk     = get_dim_size(scores, 0);
    const int n_v128 = Bk >> 7;
    const int n_v256 = Bk >> 8;
    const int w_base = col_start >> 7;
    const int mask_w = is_sparse ? get_dim_size(blk_mask, 0) : 0;

    const float kl             = scale * 1.44269504088896341f;
    const float64 kl_v         = kl;
    const bf16 kl_s            = (bf16)(kl * 128.0f);
    const bf16 nkl_s           = (bf16)(-kl * 128.0f);
    const float64 neg_inf      = -1.0e30f;
    const bfloat128 neg_inf_bf = (bfloat128)(-1.0e20f);
    const float64 z0           = 0.0f;
    const float64 one          = 1.0f;
    const bfloat128 zbf        = (bfloat128)0;
    const minifloat256 zf8     = (minifloat256)0;
    const ushort128 z16        = (ushort128)0u;
    const ushort128 all16      = (ushort128)0xffffu;
    // 0x42fb = 128.0 * exp2(...) for FP8 probs; 0x3f7b = 1.0 * exp2(...) for BF16 probs
    const short128 c_bias      = out_bf16 ? (short128)0x3f7b : (short128)0x42fb;
    const short128 z_i16       = (short128)0;

    const uint64 lid32   = read_lane_id_4b_b();
    const bool64 p_odd   = v_u32_cmp_neq_b(lid32 & 1u, 0u);
    const bool64 p_hi    = v_u32_cmp_neq_b(lid32 & 2u, 0u);
    const uint64 lanes8  = lid32 & 7u;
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

    const ushort128 lid16   = read_lane_id_2b_b();
    const bool128   is_hi64 = v_u16_cmp_geq_b(lid16, (unsigned short)64u);
    const ushort128 bit_m16 = (ushort128)1u << ((lid16 & (ushort128)63u) >> 2);

    int last_tok   = -1;
    int tok_mode   = 2; // 0 = all-zero, 1 = dense causal (0 < vc < Bk), 2 = dense full (vc == Bk), 3 = sparse
    int n_full_128 = n_v128;
    int n_act_128  = n_v128;

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;

        if (is_sparse || is_causal) {
            const int r_in_kv = (r0 >= rows_per_kv) ? (r0 - rows_per_kv) : r0;
            const int tok = tok_base + (r_in_kv >> 3);
            if (tok != last_tok) {
                last_tok = tok;
                const int lim = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
                int vc = lim - col_start + 1;
                if (vc < 0) vc = 0;
                if (vc > Bk) vc = Bk;
                const int tok_is_dense = (!is_sparse) || (((lim + 1) >> 2) <= 512);
                if (vc == 0) {
                    tok_mode   = 0;
                    n_full_128 = 0;
                    n_act_128  = 0;
                } else if (tok_is_dense && vc >= Bk) {
                    tok_mode   = 2;
                    n_full_128 = n_v128;
                    n_act_128  = n_v128;
                } else if (tok_is_dense) {
                    tok_mode = 1;
                    n_full_128 = (vc >> 8) << 1;
                    const int rem256 = vc & 255;
                    n_act_128 = n_full_128 + ((rem256 > 0) ? 2 : 0);
                    if (rem256 > 0) {
                        if (rem256 >= 128) {
                            dsm_m16[n_full_128] = all16;
                            const bool128 bok = v_u16_cmp_less_b(lid16, (unsigned short)(rem256 - 128));
                            dsm_m16[n_full_128 + 1] = v_u16_mov_vb(all16, 0, z16, bok, 0);
                        } else {
                            const bool128 bok = v_u16_cmp_less_b(lid16, (unsigned short)rem256);
                            dsm_m16[n_full_128] = v_u16_mov_vb(all16, 0, z16, bok, 0);
                            dsm_m16[n_full_128 + 1] = z16;
                        }
                    }
                } else {
                    tok_mode   = 3;
                    n_full_128 = 0;
                    n_act_128  = ((vc + 255) >> 8) << 1;
                    if (n_act_128 > n_v128) n_act_128 = n_v128;
                    const int w_lim = mask_w - w_base;
                    const int p_vc_full = vc >> 7;
                    const int p_fast = (p_vc_full < w_lim) ? p_vc_full : w_lim;
                    const int p_fast_lim = (p_fast < n_act_128) ? p_fast : n_act_128;
                    unsigned int any_mw = 0u;
                    // Pure branchless hardware-LOOP mask build for full words [0 .. p_fast_lim)
                    #pragma clang loop unroll(disable)
                    for (int p = 0; p < p_fast_lim; ++p) {
                        const unsigned int mw = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_base + p, tok, 0, 0, 0}, blk_mask));
                        any_mw |= mw;
                        const ushort128 vw = v_u16_mov_vb((ushort128)(unsigned short)(mw >> 16), 0, (ushort128)(unsigned short)(mw & 0xffffu), is_hi64, 0);
                        const bool128 bw = v_u16_cmp_neq_b(vw & bit_m16, (unsigned short)0u);
                        dsm_m16[p] = v_u16_mov_vb(all16, 0, z16, bw, 0);
                    }
                    // At most 1-2 boundary words [p_fast_lim .. n_act_128)
                    #pragma clang loop unroll(disable)
                    for (int p = p_fast_lim; p < n_act_128; ++p) {
                        const int c = p << 7;
                        if (c >= vc || (w_base + p) >= mask_w) {
                            dsm_m16[p] = z16;
                        } else {
                            unsigned int mw = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_base + p, tok, 0, 0, 0}, blk_mask));
                            if (c + 128 > vc) {
                                const int rb = (vc - c + 3) >> 2;
                                if (rb < 32) mw &= (1u << rb) - 1u;
                            }
                            any_mw |= mw;
                            const ushort128 vw = v_u16_mov_vb((ushort128)(unsigned short)(mw >> 16), 0, (ushort128)(unsigned short)(mw & 0xffffu), is_hi64, 0);
                            const bool128 bw = v_u16_cmp_neq_b(vw & bit_m16, (unsigned short)0u);
                            ushort128 m0 = v_u16_mov_vb(all16, 0, z16, bw, 0);
                            if (c + 128 > vc) {
                                const bool128 bl0 = v_u16_cmp_less_b(lid16, (unsigned short)(vc - c));
                                m0 = v_u16_mov_vb(m0, 0, z16, bl0, 0);
                            }
                            dsm_m16[p] = m0;
                        }
                    }
                    if (any_mw == 0u) {
                        tok_mode  = 0;
                        n_act_128 = 0;
                    }
                }
            }
        }

        if (tok_mode == 0) {
            if (!out_bf16) {
                #pragma clang loop unroll(disable)
                for (int p = 0; p < n_v256; ++p) {
                    const int c = p << 8;
                    v_f8_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zf8);
                    v_f8_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zf8);
                    v_f8_st_tnsr((int5){c, r2, 0, 0, 0}, probs, zf8);
                    v_f8_st_tnsr((int5){c, r3, 0, 0, 0}, probs, zf8);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int p = 0; p < n_v128; ++p) {
                    const int c = p << 7;
                    v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zbf);
                    v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zbf);
                    v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, probs, zbf);
                    v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, probs, zbf);
                }
            }
            if (is_first) {
                if (!is_last) {
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_state, neg_inf);
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_state, z0);
                } else {
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, z0);
                }
            } else {
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, alpha_out, one);
                if (is_last) {
                    const float64 l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, dm_rcp(v_f32_max_b(l_old4, 1.0e-30f)));
                }
            }
            continue;
        }

        // ---- Pass 1: Pure Branchless Hardware-LOOP Max + VLM Score Cache on [0 .. n_act_128) ----
        bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf, mb2 = neg_inf_bf, mb3 = neg_inf_bf;
        if (tok_mode != 3) {
            // Dense full (tok_mode==2: n_full_128==n_act_128==n_v128) OR Dense causal (tok_mode==1)
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_full_128; p += 2) {
                const int c0 = p << 7, c1p = c0 + 128, b = p << 2;
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){c0,  r0, 0, 0, 0}, scores);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){c0,  r1, 0, 0, 0}, scores);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){c0,  r2, 0, 0, 0}, scores);
                const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){c0,  r3, 0, 0, 0}, scores);
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c1p, r0, 0, 0, 0}, scores);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1p, r1, 0, 0, 0}, scores);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c1p, r2, 0, 0, 0}, scores);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c1p, r3, 0, 0, 0}, scores);
                dsm_s[b + 0] = a0; dsm_s[b + 1] = a1; dsm_s[b + 2] = a2; dsm_s[b + 3] = a3;
                dsm_s[b + 4] = b0; dsm_s[b + 5] = b1; dsm_s[b + 6] = b2; dsm_s[b + 7] = b3;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(a0, b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(a1, b1));
                mb2 = v_bf16_max_b(mb2, v_bf16_max_b(a2, b2));
                mb3 = v_bf16_max_b(mb3, v_bf16_max_b(a3, b3));
            }
            if (n_full_128 < n_act_128) {
                const int p = n_full_128;
                const int c0 = p << 7, c1p = c0 + 128, b = p << 2;
                const bool128 boka = v_u16_cmp_neq_b(dsm_m16[p + 0], (unsigned short)0u);
                const bool128 bokb = v_u16_cmp_neq_b(dsm_m16[p + 1], (unsigned short)0u);
                const bfloat128 a0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r0, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r1, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a2 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r2, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a3 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r3, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 b0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r0, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r1, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b2 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r2, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b3 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r3, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                dsm_s[b + 0] = a0; dsm_s[b + 1] = a1; dsm_s[b + 2] = a2; dsm_s[b + 3] = a3;
                dsm_s[b + 4] = b0; dsm_s[b + 5] = b1; dsm_s[b + 6] = b2; dsm_s[b + 7] = b3;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(a0, b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(a1, b1));
                mb2 = v_bf16_max_b(mb2, v_bf16_max_b(a2, b2));
                mb3 = v_bf16_max_b(mb3, v_bf16_max_b(a3, b3));
            }
        } else {
            // Sparse: pure branchless hardware-LOOP over [0 .. n_act_128), skipping all causal tail >= n_act_128!
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_act_128; p += 2) {
                const int c0 = p << 7, c1p = c0 + 128, b = p << 2;
                const bool128 boka = v_u16_cmp_neq_b(dsm_m16[p + 0], (unsigned short)0u);
                const bool128 bokb = v_u16_cmp_neq_b(dsm_m16[p + 1], (unsigned short)0u);
                const bfloat128 a0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r0, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r1, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a2 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r2, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 a3 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r3, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
                const bfloat128 b0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r0, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r1, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b2 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r2, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                const bfloat128 b3 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r3, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
                dsm_s[b + 0] = a0; dsm_s[b + 1] = a1; dsm_s[b + 2] = a2; dsm_s[b + 3] = a3;
                dsm_s[b + 4] = b0; dsm_s[b + 5] = b1; dsm_s[b + 6] = b2; dsm_s[b + 7] = b3;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(a0, b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(a1, b1));
                mb2 = v_bf16_max_b(mb2, v_bf16_max_b(a2, b2));
                mb3 = v_bf16_max_b(mb3, v_bf16_max_b(a3, b3));
            }
        }

        // Reduce raw BF16 max in F32
        const float64_pair_t fp0 = v_convert_bf16_to_f32_all_b(mb0);
        const float64_pair_t fp1 = v_convert_bf16_to_f32_all_b(mb1);
        const float64_pair_t fp2 = v_convert_bf16_to_f32_all_b(mb2);
        const float64_pair_t fp3 = v_convert_bf16_to_f32_all_b(mb3);
        float64 sm0 = v_f32_max_b(fp0.v1, fp0.v2);
        float64 sm1 = v_f32_max_b(fp1.v1, fp1.v2);
        float64 sm2 = v_f32_max_b(fp2.v1, fp2.v2);
        float64 sm3 = v_f32_max_b(fp3.v1, fp3.v2);
        DSM_MAX4(sm0, sm1, sm2, sm3, c4, c2, c1);

        float64 l_old4 = z0, al4 = z0, sm_new4 = z0;
        bfloat128 sr0, sr1, sr2, sr3;
        if (!is_first) {
            const float64 sm_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_state);
            l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
            sm0 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l0, 0, sm_old4), sm0);
            sm1 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l1, 0, sm_old4), sm1);
            sm2 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l2, 0, sm_old4), sm2);
            sm3 = v_f32_max_b(v_f32_shuffle_b(sm_old4, b_l3, 0, sm_old4), sm3);
            sm_new4 = dsm_pack4_rep(sm0, sm1, sm2, sm3, p_odd, p_hi);
            const float64 x_a = (sm_old4 - sm_new4) * kl_v;
            sr0 = dsm_f32_to_bf16_bcast(sm0);
            const float64 t_a = v_f32_max_b(x_a + (float64)127.0f, 0.0f);
            sr1 = dsm_f32_to_bf16_bcast(sm1);
            const int64 n_a = v_convert_f32_to_i32_b(t_a, SW_RHNE);
            sr2 = dsm_f32_to_bf16_bcast(sm2);
            const float64 f_a = t_a - v_convert_i32_to_f32_b(n_a, 0);
            sr3 = dsm_f32_to_bf16_bcast(sm3);
            const float64 f2_a = f_a * f_a;
            const float64 q0_a = v_f32_mac_b(f_a, 0.693147182f, (float64)1.0f);
            const float64 q1_a = v_f32_mac_b(f_a, 0.0555041086f, (float64)0.240226507f);
            al4 = v_f32_mac_b(v_f32_mac_b(f2_a, 0.0096181291f, q1_a), f2_a, q0_a) * as_float64(n_a << 23);
        } else {
            sm_new4 = dsm_pack4_rep(sm0, sm1, sm2, sm3, p_odd, p_hi);
            sr0 = dsm_f32_to_bf16_bcast(sm0);
            sr1 = dsm_f32_to_bf16_bcast(sm1);
            sr2 = dsm_f32_to_bf16_bcast(sm2);
            sr3 = dsm_f32_to_bf16_bcast(sm3);
        }

        // ---- Pass 2: Pure Branchless Hardware-LOOP Exp2 on [0 .. n_act_128) + Fast Zero-Tail [n_act_128 .. n_v128) ----
        const bfloat128 bs0 = v_bf16_mul_b(sr0, nkl_s);
        const bfloat128 bs1 = v_bf16_mul_b(sr1, nkl_s);
        const bfloat128 bs2 = v_bf16_mul_b(sr2, nkl_s);
        const bfloat128 bs3 = v_bf16_mul_b(sr3, nkl_s);
        bfloat128 sum0 = zbf, sum1 = zbf, sum2 = zbf, sum3 = zbf;
        if (!out_bf16) {
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_act_128; p += 2) {
                const int b = p << 2;
                const bfloat128 x0 = v_bf16_mac_b(dsm_s[b + 0], kl_s, bs0);
                const bfloat128 x1 = v_bf16_mac_b(dsm_s[b + 1], kl_s, bs1);
                const bfloat128 x2 = v_bf16_mac_b(dsm_s[b + 2], kl_s, bs2);
                const bfloat128 x3 = v_bf16_mac_b(dsm_s[b + 3], kl_s, bs3);
                const bfloat128 x4 = v_bf16_mac_b(dsm_s[b + 4], kl_s, bs0);
                const bfloat128 x5 = v_bf16_mac_b(dsm_s[b + 5], kl_s, bs1);
                const bfloat128 x6 = v_bf16_mac_b(dsm_s[b + 6], kl_s, bs2);
                const bfloat128 x7 = v_bf16_mac_b(dsm_s[b + 7], kl_s, bs3);

                const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
                const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
                const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
                const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
                const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
                const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
                const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
                const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

                const bfloat128 p0 = *((const bfloat128*)&e0), p1 = *((const bfloat128*)&e1);
                const bfloat128 p2 = *((const bfloat128*)&e2), p3 = *((const bfloat128*)&e3);
                const bfloat128 p4 = *((const bfloat128*)&e4), p5 = *((const bfloat128*)&e5);
                const bfloat128 p6 = *((const bfloat128*)&e6), p7 = *((const bfloat128*)&e7);

                minifloat256 f0, f1, f2, f3;
                DM_BF16_QUAD_TO_F8_256(p0, p4, p1, p5, f0, f1);
                DM_BF16_QUAD_TO_F8_256(p2, p6, p3, p7, f2, f3);
                const int cp0 = p << 7;
                v_f8_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, f0);
                v_f8_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, f1);
                v_f8_st_tnsr((int5){cp0, r2, 0, 0, 0}, probs, f2);
                v_f8_st_tnsr((int5){cp0, r3, 0, 0, 0}, probs, f3);

                sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
                sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
                sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
                sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
            }
            #pragma clang loop unroll(disable)
            for (int p = n_act_128; p < n_v128; p += 2) {
                const int cp0 = p << 7;
                v_f8_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, zf8);
                v_f8_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, zf8);
                v_f8_st_tnsr((int5){cp0, r2, 0, 0, 0}, probs, zf8);
                v_f8_st_tnsr((int5){cp0, r3, 0, 0, 0}, probs, zf8);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_act_128; p += 2) {
                const int b = p << 2;
                const bfloat128 x0 = v_bf16_mac_b(dsm_s[b + 0], kl_s, bs0);
                const bfloat128 x1 = v_bf16_mac_b(dsm_s[b + 1], kl_s, bs1);
                const bfloat128 x2 = v_bf16_mac_b(dsm_s[b + 2], kl_s, bs2);
                const bfloat128 x3 = v_bf16_mac_b(dsm_s[b + 3], kl_s, bs3);
                const bfloat128 x4 = v_bf16_mac_b(dsm_s[b + 4], kl_s, bs0);
                const bfloat128 x5 = v_bf16_mac_b(dsm_s[b + 5], kl_s, bs1);
                const bfloat128 x6 = v_bf16_mac_b(dsm_s[b + 6], kl_s, bs2);
                const bfloat128 x7 = v_bf16_mac_b(dsm_s[b + 7], kl_s, bs3);

                const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
                const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
                const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
                const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
                const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
                const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
                const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
                const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

                const bfloat128 p0 = *((const bfloat128*)&e0), p1 = *((const bfloat128*)&e1);
                const bfloat128 p2 = *((const bfloat128*)&e2), p3 = *((const bfloat128*)&e3);
                const bfloat128 p4 = *((const bfloat128*)&e4), p5 = *((const bfloat128*)&e5);
                const bfloat128 p6 = *((const bfloat128*)&e6), p7 = *((const bfloat128*)&e7);

                const bfloat128 ps0 = v_bf16_add_b(p0, p4);
                const bfloat128 ps1 = v_bf16_add_b(p1, p5);
                const bfloat128 ps2 = v_bf16_add_b(p2, p6);
                const bfloat128 ps3 = v_bf16_add_b(p3, p7);

                const int cp0 = p << 7, cp1 = cp0 + 128;
                v_bf16_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, p0);
                v_bf16_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, p1);
                v_bf16_st_tnsr((int5){cp0, r2, 0, 0, 0}, probs, p2);
                v_bf16_st_tnsr((int5){cp0, r3, 0, 0, 0}, probs, p3);
                v_bf16_st_tnsr((int5){cp1, r0, 0, 0, 0}, probs, p4);
                v_bf16_st_tnsr((int5){cp1, r1, 0, 0, 0}, probs, p5);
                v_bf16_st_tnsr((int5){cp1, r2, 0, 0, 0}, probs, p6);
                v_bf16_st_tnsr((int5){cp1, r3, 0, 0, 0}, probs, p7);

                sum0 = v_bf16_add_b(sum0, ps0);
                sum1 = v_bf16_add_b(sum1, ps1);
                sum2 = v_bf16_add_b(sum2, ps2);
                sum3 = v_bf16_add_b(sum3, ps3);
            }
            #pragma clang loop unroll(disable)
            for (int p = n_act_128; p < n_v128; ++p) {
                const int cp = p << 7;
                v_bf16_st_tnsr((int5){cp, r0, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){cp, r1, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){cp, r2, 0, 0, 0}, probs, zbf);
                v_bf16_st_tnsr((int5){cp, r3, 0, 0, 0}, probs, zbf);
            }
        }

        const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sum0);
        const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sum1);
        const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(sum2);
        const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(sum3);
        float64 s0 = sp0.v1 + sp0.v2, s1 = sp1.v1 + sp1.v2;
        float64 s2 = sp2.v1 + sp2.v2, s3 = sp3.v1 + sp3.v2;
        DSM_SUM4(s0, s1, s2, s3, c4, c2, c1);
        const float64 s_new4 = dsm_pack4_rep(s0, s1, s2, s3, p_odd, p_hi);
        float64 l_new4;
        if (is_first) {
            l_new4 = s_new4;
        } else {
            l_new4 = v_f32_mac_b(l_old4, al4, s_new4);
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, alpha_out, al4);
        }
        if (!is_last) {
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_state, sm_new4);
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_state, l_new4);
        } else {
            const float64 invl4 = dm_rcp(v_f32_max_b(l_new4, 1.0e-30f));
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, invl4);
        }
    }
}
