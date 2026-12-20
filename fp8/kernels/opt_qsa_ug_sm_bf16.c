// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   VLM-Cached 8-Vector Interleaved 4-Row Pure-BF16 Online FlashGQA Softmax (`opt_qsa_ug_sm_bf16.o`).
//   - Pass 1 caches masked scores in 16 KiB VLM `ougb_s[64]` (FREE store slot -> ZERO SRAM score reads in Pass 2!)
//   - Pass 2 interleaves 2×4 = 8 vectors per iteration from VLM with 6-op branchless
//     `max_i16(cvt_i16((s - sr) * kl_s) + 0x3f7b, 0)` (kills `max(-10240)`, `and(m16)`, AND all mul/ld_l_v stalls!)
//   - Interleaves `exp2(alpha)` directly into Pass 2 (ZERO latency NOPs!)
//   - 100% ABI-compatible `[r0, r1, r2, r3, ...]` alpha/invl layout with `opt_qsa_ug_pv_v2.o`!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ ushort128 ougb_m16[16];  //  4 KiB VLM: 0xFFFF active / 0x0000 masked (K_t <= 2048 = 16 * 128 cols)
__local__ bfloat128 ougb_s[64];    // 16 KiB VLM: masked scores [p * 4 + row] (0 SRAM score reads in Pass 2!)

#define OUGB_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                            \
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

#define OUGB_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                            \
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

static inline float64 ougb_pack4_rep(float64 v0, float64 v1, float64 v2, float64 v3,
                                     bool64 p_odd, bool64 p_hi) {
    const float64 a = v_f32_mov_vb(v1, 0, v0, p_odd, 0);
    const float64 b = v_f32_mov_vb(v3, 0, v2, p_odd, 0);
    return v_f32_mov_vb(b, 0, a, p_hi, 0);
}

static inline bfloat128 ougb_f32_to_bf16_bcast(float64 v) {
    return convert_float128_to_bfloat128((float128){v, v}, SW_RHNE);
}

void main(tensor work_meta, tensor scores, tensor local_bits, tensor valid_lim,
          tensor probs, tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out,
          float scale, int w_idx, int M) {
    if (w_idx == 0) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int K_t     = get_dim_size(scores, 0);
    const int U_words = get_dim_size(local_bits, 0);
    const int n_v128  = K_t >> 7;
    const int M_mask  = M - 1;
    const int M_shift = (M == 64) ? 6 : ((M == 128) ? 7 : 8);

    const float kl             = scale * 1.44269504088896341f;
    const float64 kl_v         = kl;
    const bf16 kl_s            = (bf16)(kl * 128.0f);
    const float64 neg_inf      = -1.0e30f;
    // -1.0e20f * kl_s ≈ -1.15e21f (strictly finite BF16!) -> cvt_i16 = -32768 -> +0x3f7b = -16517 -> max(0) = exact 0.0!
    const bfloat128 neg_inf_bf = (bfloat128)(-1.0e20f);
    const float64 z0           = 0.0f;
    const float64 one          = 1.0f;
    const bfloat128 zbf        = (bfloat128)0;
    const ushort128 z16        = (ushort128)0u;
    const ushort128 all16      = (ushort128)0xffffu;
    const short128 c_3f7b      = (short128)0x3f7b;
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

    int last_s = -1, last_key = -1;
    int gid = 0, blk_start = 0, blk_cnt = 0, is_first = 0, is_last = 0;
    unsigned int nz_or = 0u;

    // Prefetch work_meta for all super-tiles touched by this TPC!
    {
        const int s_first = (start[1] << 2) >> (M_shift + 1);
        const int s_last  = ((end[1] - 1) << 2) >> (M_shift + 1);
#pragma nounroll
        for (int s = s_first; s <= s_last; ++s) {
            prefetch((__global__ void*)gen_addr((int5){s << 2, w_idx, 0, 0, 0}, work_meta));
        }
    }

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        const int r1 = r0 + 1;
        const int r2 = r0 + 2;
        const int r3 = r0 + 3;
        const int bi = r0 >> M_shift;
        const int r_local = r0 & M_mask;
        const int s = bi >> 1;
        const int t_local = r_local >> 3;

        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid       = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            blk_start = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 1, w_idx, 0, 0, 0}, work_meta));
            blk_cnt   = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 2, w_idx, 0, 0, 0}, work_meta));
            const int sf = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta));
            is_first  = sf & 1;
            is_last   = (sf >> 1) & 1;
            const int g_end_s = ((s + 1) << (M_shift + 1)) >> 2;
            const int g_hi    = (end[1] < g_end_s) ? end[1] : g_end_s;
            const int G_tok   = M >> 3;
            const int t_lo    = ((g_hi - g) >= (M >> 2)) ? 0 : t_local;
            const int t_hi    = ((g_hi - g) >= (M >> 2)) ? G_tok : (((((g_hi - 1) << 2) & M_mask) >> 3) + 1);
            const int w_tile  = blk_start >> 5;
            prefetch((__global__ void*)gen_addr((int5){t_lo, gid, 0, 0, 0}, valid_lim));
            if (t_hi > t_lo + 16) prefetch((__global__ void*)gen_addr((int5){t_lo + 16, gid, 0, 0, 0}, valid_lim));
            if (w_tile < U_words) {
#pragma nounroll
                for (int t = t_lo; t < t_hi; ++t) {
                    prefetch((__global__ void*)gen_addr((int5){w_tile, t, gid, 0, 0}, local_bits));
                }
            }
        }

        const int tok_key = (s << 6) | t_local;
        if (tok_key != last_key) {
            last_key = tok_key;
            const int vlim_all = s_i32_ld_g((__global__ int*)gen_addr((int5){t_local, gid, 0, 0, 0}, valid_lim));
            int vc = vlim_all - (blk_start << 2);
            const int max_c = blk_cnt << 2;
            if (vc < 0) vc = 0;
            if (vc > max_c) vc = max_c;

            const int w_tile = blk_start >> 5;
            unsigned int nzo = 0u;
            if (vc >= K_t && (w_tile + n_v128) <= U_words) {
#pragma nounroll
                for (int p = 0; p < n_v128; p += 4) {
                    const unsigned int mw0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_tile + p + 0, t_local, gid, 0, 0}, local_bits));
                    const unsigned int mw1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_tile + p + 1, t_local, gid, 0, 0}, local_bits));
                    const unsigned int mw2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_tile + p + 2, t_local, gid, 0, 0}, local_bits));
                    const unsigned int mw3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_tile + p + 3, t_local, gid, 0, 0}, local_bits));
                    nzo |= mw0 | mw1 | mw2 | mw3;
                    const ushort128 v0 = v_u16_mov_vb((ushort128)(unsigned short)(mw0 >> 16), 0, (ushort128)(unsigned short)(mw0 & 0xffffu), is_hi64, 0);
                    const ushort128 v1 = v_u16_mov_vb((ushort128)(unsigned short)(mw1 >> 16), 0, (ushort128)(unsigned short)(mw1 & 0xffffu), is_hi64, 0);
                    const ushort128 v2 = v_u16_mov_vb((ushort128)(unsigned short)(mw2 >> 16), 0, (ushort128)(unsigned short)(mw2 & 0xffffu), is_hi64, 0);
                    const ushort128 v3 = v_u16_mov_vb((ushort128)(unsigned short)(mw3 >> 16), 0, (ushort128)(unsigned short)(mw3 & 0xffffu), is_hi64, 0);
                    const bool128 b0 = v_u16_cmp_neq_b(v0 & bit_m16, (unsigned short)0u);
                    const bool128 b1 = v_u16_cmp_neq_b(v1 & bit_m16, (unsigned short)0u);
                    const bool128 b2 = v_u16_cmp_neq_b(v2 & bit_m16, (unsigned short)0u);
                    const bool128 b3 = v_u16_cmp_neq_b(v3 & bit_m16, (unsigned short)0u);
                    ougb_m16[p + 0] = v_u16_mov_vb(all16, 0, z16, b0, 0);
                    ougb_m16[p + 1] = v_u16_mov_vb(all16, 0, z16, b1, 0);
                    ougb_m16[p + 2] = v_u16_mov_vb(all16, 0, z16, b2, 0);
                    ougb_m16[p + 3] = v_u16_mov_vb(all16, 0, z16, b3, 0);
                }
            } else if (vc > 0) {
#pragma nounroll
                for (int p = 0; p < n_v128; ++p) {
                    const int c = p << 7;
                    ushort128 mp = z16;
                    if (c < vc && (w_tile + p) < U_words) {
                        unsigned int mw = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_tile + p, t_local, gid, 0, 0}, local_bits));
                        if (c + 128 > vc) {
                            const int rb = (vc - c + 3) >> 2;
                            if (rb < 32) mw &= (1u << rb) - 1u;
                        }
                        if (mw != 0u) {
                            nzo |= mw;
                            const ushort128 v0 = v_u16_mov_vb((ushort128)(unsigned short)(mw >> 16), 0, (ushort128)(unsigned short)(mw & 0xffffu), is_hi64, 0);
                            bool128 b0 = v_u16_cmp_neq_b(v0 & bit_m16, (unsigned short)0u);
                            if (c + 128 > vc) b0 &= v_u16_cmp_less_b(lid16, (unsigned short)(vc - c));
                            mp = v_u16_mov_vb(all16, 0, z16, b0, 0);
                        }
                    }
                    ougb_m16[p] = mp;
                }
            }
            nz_or = nzo;
        }

        if (nz_or == 0u) {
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
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, z0);
                }
            } else {
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, alpha_out, one);
                if (is_last) {
                    const float64 l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
                    const float64 invl4 = dm_rcp(v_f32_max_b(l_old4, 1.0e-30f));
                    v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, invl4);
                }
            }
            continue;
        }

        // ---- Pass 1: 2-Way Ping-Pong Exact Mask Max + VLM Cache (FREE store slot!) ----
        bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf, mb2 = neg_inf_bf, mb3 = neg_inf_bf;
        {
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0, 0, 0, 0}, scores);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r1, 0, 0, 0}, scores);
            bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r2, 0, 0, 0}, scores);
            bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r3, 0, 0, 0}, scores);
            ushort128 ma = ougb_m16[0];
#pragma nounroll
            for (int p = 0; p < n_v128 - 2; p += 2) {
                const int c1p = (p + 1) << 7;
                const int c2p = (p + 2) << 7;
                const int b0p = p << 2;
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c1p, r0, 0, 0, 0}, scores);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1p, r1, 0, 0, 0}, scores);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c1p, r2, 0, 0, 0}, scores);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c1p, r3, 0, 0, 0}, scores);
                const ushort128 mb = ougb_m16[p + 1];
                const bool128 boka = v_u16_cmp_neq_b(ma, (unsigned short)0u);
                const bfloat128 ca0 = v_bf16_mov_vb(a0, 0, neg_inf_bf, boka, 0);
                const bfloat128 ca1 = v_bf16_mov_vb(a1, 0, neg_inf_bf, boka, 0);
                const bfloat128 ca2 = v_bf16_mov_vb(a2, 0, neg_inf_bf, boka, 0);
                const bfloat128 ca3 = v_bf16_mov_vb(a3, 0, neg_inf_bf, boka, 0);
                ougb_s[b0p + 0] = ca0; ougb_s[b0p + 1] = ca1;
                ougb_s[b0p + 2] = ca2; ougb_s[b0p + 3] = ca3;
                mb0 = v_bf16_max_b(mb0, ca0); mb1 = v_bf16_max_b(mb1, ca1);
                mb2 = v_bf16_max_b(mb2, ca2); mb3 = v_bf16_max_b(mb3, ca3);

                a0 = v_bf16_ld_tnsr_b((int5){c2p, r0, 0, 0, 0}, scores);
                a1 = v_bf16_ld_tnsr_b((int5){c2p, r1, 0, 0, 0}, scores);
                a2 = v_bf16_ld_tnsr_b((int5){c2p, r2, 0, 0, 0}, scores);
                a3 = v_bf16_ld_tnsr_b((int5){c2p, r3, 0, 0, 0}, scores);
                ma = ougb_m16[p + 2];
                const bool128 bokb = v_u16_cmp_neq_b(mb, (unsigned short)0u);
                const bfloat128 cb0 = v_bf16_mov_vb(b0, 0, neg_inf_bf, bokb, 0);
                const bfloat128 cb1 = v_bf16_mov_vb(b1, 0, neg_inf_bf, bokb, 0);
                const bfloat128 cb2 = v_bf16_mov_vb(b2, 0, neg_inf_bf, bokb, 0);
                const bfloat128 cb3 = v_bf16_mov_vb(b3, 0, neg_inf_bf, bokb, 0);
                ougb_s[b0p + 4] = cb0; ougb_s[b0p + 5] = cb1;
                ougb_s[b0p + 6] = cb2; ougb_s[b0p + 7] = cb3;
                mb0 = v_bf16_max_b(mb0, cb0); mb1 = v_bf16_max_b(mb1, cb1);
                mb2 = v_bf16_max_b(mb2, cb2); mb3 = v_bf16_max_b(mb3, cb3);
            }
            const int cl = (n_v128 - 1) << 7;
            const int bl = (n_v128 - 2) << 2;
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){cl, r0, 0, 0, 0}, scores);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){cl, r1, 0, 0, 0}, scores);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){cl, r2, 0, 0, 0}, scores);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){cl, r3, 0, 0, 0}, scores);
            const ushort128 mb = ougb_m16[n_v128 - 1];
            const bool128 boka = v_u16_cmp_neq_b(ma, (unsigned short)0u);
            const bfloat128 ca0 = v_bf16_mov_vb(a0, 0, neg_inf_bf, boka, 0);
            const bfloat128 ca1 = v_bf16_mov_vb(a1, 0, neg_inf_bf, boka, 0);
            const bfloat128 ca2 = v_bf16_mov_vb(a2, 0, neg_inf_bf, boka, 0);
            const bfloat128 ca3 = v_bf16_mov_vb(a3, 0, neg_inf_bf, boka, 0);
            ougb_s[bl + 0] = ca0; ougb_s[bl + 1] = ca1;
            ougb_s[bl + 2] = ca2; ougb_s[bl + 3] = ca3;
            mb0 = v_bf16_max_b(mb0, ca0); mb1 = v_bf16_max_b(mb1, ca1);
            mb2 = v_bf16_max_b(mb2, ca2); mb3 = v_bf16_max_b(mb3, ca3);
            const bool128 bokb = v_u16_cmp_neq_b(mb, (unsigned short)0u);
            const bfloat128 cb0 = v_bf16_mov_vb(b0, 0, neg_inf_bf, bokb, 0);
            const bfloat128 cb1 = v_bf16_mov_vb(b1, 0, neg_inf_bf, bokb, 0);
            const bfloat128 cb2 = v_bf16_mov_vb(b2, 0, neg_inf_bf, bokb, 0);
            const bfloat128 cb3 = v_bf16_mov_vb(b3, 0, neg_inf_bf, bokb, 0);
            ougb_s[bl + 4] = cb0; ougb_s[bl + 5] = cb1;
            ougb_s[bl + 6] = cb2; ougb_s[bl + 7] = cb3;
            mb0 = v_bf16_max_b(mb0, cb0); mb1 = v_bf16_max_b(mb1, cb1);
            mb2 = v_bf16_max_b(mb2, cb2); mb3 = v_bf16_max_b(mb3, cb3);
        }

        // Reduce raw BF16 max in F32 (4-way ILP = ZERO reduction NOPs!)
        const float64_pair_t fp0 = v_convert_bf16_to_f32_all_b(mb0);
        const float64_pair_t fp1 = v_convert_bf16_to_f32_all_b(mb1);
        const float64_pair_t fp2 = v_convert_bf16_to_f32_all_b(mb2);
        const float64_pair_t fp3 = v_convert_bf16_to_f32_all_b(mb3);
        float64 sm0 = v_f32_max_b(fp0.v1, fp0.v2);
        float64 sm1 = v_f32_max_b(fp1.v1, fp1.v2);
        float64 sm2 = v_f32_max_b(fp2.v1, fp2.v2);
        float64 sm3 = v_f32_max_b(fp3.v1, fp3.v2);
        OUGB_MAX4(sm0, sm1, sm2, sm3, c4, c2, c1);

        float64 l_old4 = z0, al4 = z0, sm_new4 = z0;
        bfloat128 sr0, sr1, sr2, sr3;
        if (!is_first) {
            const float64 sm_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_state);
            l_old4 = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_state);
            const float64 o0 = v_f32_shuffle_b(sm_old4, b_l0, 0, sm_old4);
            const float64 o1 = v_f32_shuffle_b(sm_old4, b_l1, 0, sm_old4);
            const float64 o2 = v_f32_shuffle_b(sm_old4, b_l2, 0, sm_old4);
            const float64 o3 = v_f32_shuffle_b(sm_old4, b_l3, 0, sm_old4);
            sm0 = v_f32_max_b(o0, sm0);
            sm1 = v_f32_max_b(o1, sm1);
            sm2 = v_f32_max_b(o2, sm2);
            sm3 = v_f32_max_b(o3, sm3);
            sm_new4 = ougb_pack4_rep(sm0, sm1, sm2, sm3, p_odd, p_hi);
            const float64 x_a = (sm_old4 - sm_new4) * kl_v;
            sr0 = ougb_f32_to_bf16_bcast(sm0);
            const float64 t_a = v_f32_max_b(x_a + (float64)127.0f, 0.0f);
            sr1 = ougb_f32_to_bf16_bcast(sm1);
            const int64 n_a = v_convert_f32_to_i32_b(t_a, SW_RHNE);
            sr2 = ougb_f32_to_bf16_bcast(sm2);
            const float64 f_a = t_a - v_convert_i32_to_f32_b(n_a, 0);
            sr3 = ougb_f32_to_bf16_bcast(sm3);
            const float64 f2_a = f_a * f_a;
            const float64 q0_a = v_f32_mac_b(f_a, 0.693147182f, (float64)1.0f);
            const float64 q1_a = v_f32_mac_b(f_a, 0.0555041086f, (float64)0.240226507f);
            al4 = v_f32_mac_b(v_f32_mac_b(f2_a, 0.0096181291f, q1_a), f2_a, q0_a) * as_float64(n_a << 23);
        } else {
            sm_new4 = ougb_pack4_rep(sm0, sm1, sm2, sm3, p_odd, p_hi);
            sr0 = ougb_f32_to_bf16_bcast(sm0);
            sr1 = ougb_f32_to_bf16_bcast(sm1);
            sr2 = ougb_f32_to_bf16_bcast(sm2);
            sr3 = ougb_f32_to_bf16_bcast(sm3);
        }

        // ---- Pass 2: 8-Vector Interleaved Pure-VLM 6-Op Branchless Exp2 + Sum (ZERO NOPs, ZERO SRAM reads!) ----
        bfloat128 sum0 = zbf, sum1 = zbf, sum2 = zbf, sum3 = zbf;
#pragma nounroll
        for (int p = 0; p < n_v128; p += 2) {
            const int b = p << 2;
            const int cp0 = p << 7;
            const int cp1 = cp0 + 128;
            // Issue all 8 VLM loads first (fully hidden before sub/mul/cvt!)
            const bfloat128 a0 = ougb_s[b + 0], a1 = ougb_s[b + 1], a2 = ougb_s[b + 2], a3 = ougb_s[b + 3];
            const bfloat128 b0 = ougb_s[b + 4], b1 = ougb_s[b + 5], b2 = ougb_s[b + 6], b3 = ougb_s[b + 7];
            // 8-way interleaved sub -> mul -> cvt -> add -> max(0) -> st_tnsr + sum (ZERO latency stalls!)
            const bfloat128 d0 = v_bf16_sub_b(a0, sr0), d1 = v_bf16_sub_b(a1, sr1);
            const bfloat128 d2 = v_bf16_sub_b(a2, sr2), d3 = v_bf16_sub_b(a3, sr3);
            const bfloat128 d4 = v_bf16_sub_b(b0, sr0), d5 = v_bf16_sub_b(b1, sr1);
            const bfloat128 d6 = v_bf16_sub_b(b2, sr2), d7 = v_bf16_sub_b(b3, sr3);

            const bfloat128 x0 = v_bf16_mul_b(d0, kl_s), x1 = v_bf16_mul_b(d1, kl_s);
            const bfloat128 x2 = v_bf16_mul_b(d2, kl_s), x3 = v_bf16_mul_b(d3, kl_s);
            const bfloat128 x4 = v_bf16_mul_b(d4, kl_s), x5 = v_bf16_mul_b(d5, kl_s);
            const bfloat128 x6 = v_bf16_mul_b(d6, kl_s), x7 = v_bf16_mul_b(d7, kl_s);

            const short128 c0 = v_convert_bf16_to_i16_b(x0, SW_RHNE), c1v = v_convert_bf16_to_i16_b(x1, SW_RHNE);
            const short128 c2v = v_convert_bf16_to_i16_b(x2, SW_RHNE), c3 = v_convert_bf16_to_i16_b(x3, SW_RHNE);
            const short128 c4v = v_convert_bf16_to_i16_b(x4, SW_RHNE), c5 = v_convert_bf16_to_i16_b(x5, SW_RHNE);
            const short128 c6 = v_convert_bf16_to_i16_b(x6, SW_RHNE), c7 = v_convert_bf16_to_i16_b(x7, SW_RHNE);

            const short128 e0 = v_i16_max_b(c0 + c_3f7b, z_i16), e1 = v_i16_max_b(c1v + c_3f7b, z_i16);
            const short128 e2 = v_i16_max_b(c2v + c_3f7b, z_i16), e3 = v_i16_max_b(c3 + c_3f7b, z_i16);
            const short128 e4 = v_i16_max_b(c4v + c_3f7b, z_i16), e5 = v_i16_max_b(c5 + c_3f7b, z_i16);
            const short128 e6 = v_i16_max_b(c6 + c_3f7b, z_i16), e7 = v_i16_max_b(c7 + c_3f7b, z_i16);

            const bfloat128 p0 = *((const bfloat128*)&e0), p1 = *((const bfloat128*)&e1);
            const bfloat128 p2 = *((const bfloat128*)&e2), p3 = *((const bfloat128*)&e3);
            const bfloat128 p4 = *((const bfloat128*)&e4), p5 = *((const bfloat128*)&e5);
            const bfloat128 p6 = *((const bfloat128*)&e6), p7 = *((const bfloat128*)&e7);

            v_bf16_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, p0);
            v_bf16_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, p1);
            v_bf16_st_tnsr((int5){cp0, r2, 0, 0, 0}, probs, p2);
            v_bf16_st_tnsr((int5){cp0, r3, 0, 0, 0}, probs, p3);
            v_bf16_st_tnsr((int5){cp1, r0, 0, 0, 0}, probs, p4);
            v_bf16_st_tnsr((int5){cp1, r1, 0, 0, 0}, probs, p5);
            v_bf16_st_tnsr((int5){cp1, r2, 0, 0, 0}, probs, p6);
            v_bf16_st_tnsr((int5){cp1, r3, 0, 0, 0}, probs, p7);

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
            sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
            sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
        }

        const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sum0);
        const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sum1);
        const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(sum2);
        const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(sum3);
        float64 s0 = sp0.v1 + sp0.v2;
        float64 s1 = sp1.v1 + sp1.v2;
        float64 s2 = sp2.v1 + sp2.v2;
        float64 s3 = sp3.v1 + sp3.v2;
        OUGB_SUM4(s0, s1, s2, s3, c4, c2, c1);
        const float64 s_new4  = ougb_pack4_rep(s0, s1, s2, s3, p_odd, p_hi);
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
