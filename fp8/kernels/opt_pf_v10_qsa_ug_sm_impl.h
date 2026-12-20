// SPDX-License-Identifier: Apache-2.0
// Prefill v10 Direct-SCAL Gaudi2 TPC-C Kernel Implementation:
//   Single-Tile Vector-Mask-Expanded 2-Stage SW-Pipelined VLM-Cached 4-Row FlashGQA Softmax
//   (compile-time split: V10SM_OUT_BF16=1 -> opt_pf_v10_qsa_ug_sm_bf16.o,
//                        V10SM_OUT_BF16=0 -> opt_pf_v10_qsa_ug_sm_f8.o).
//
// Optimizations vs V9:
//   1. Mask build: 1 vector load `v_u32_ld_tnsr_partial_b` of all 24/32 words of `local_bits`
//      + 4-way interleaved 64B-DG `v_u8_shuffle_b` branchless expansion (eliminates 16x scalar ld_g + act_c/zero_c).
//   2. Pass 1: inverted-predicate `v_bf16_mov_vb(neg_inf_bf, 0, a0, boka, 1)` (kills 8x mov 0xe0ad/iter)
//      + persistent auto-incrementing `%I` coords + SW-pipelined `v9sm_m16` loads.
//   3. Pure-BF16 4-row horizontal `MAX4` directly on `mb0..mb3` (100% IEEE bit-exact, 0 BF16<->F32 converts!).
//   4. Pass 2: 2-stage SW-pipelined VLM `ld_l_v` + persistent `%I` coords + compile-time bf16/f8 split.
//   5. `dm_rcp_2nr` + skip dead `m_state/l_state/alpha_out` + hoist `work_meta` when `B_grp == 1`.
//   6. FP8 exact-peak bias fix: `c_bias = 0x4300` (128.0 exact in BF16 & FP8 E4M3 -> 0.00% peak gain bias!).
//
// Tensors (9, dim 0 fastest — identical ABI to opt_pf_v9_qsa_ug_sm):
//   0 work_meta  I32  [stride, n_work]
//   1 scores     BF16 [K_t, rows_tot]
//   2 local_bits I32  [U_words, G, n_groups]
//   3 valid_lim  I32  [G, n_groups]
//   4 probs      BF16 [K_t, rows_tot] (V10SM_OUT_BF16=1) OR F8 [K_t, rows_tot] (V10SM_OUT_BF16=0)
//   5 m_state    F32  [64, rows_tot/4]  (unused on single_tile)
//   6 l_state    F32  [64, rows_tot/4]  (unused on single_tile)
//   7 alpha_out  F32  [64, rows_tot/4]  (unused on single_tile)
//   8 invl_out   F32  [64, rows_tot/4]
// Scalar SRFs (4):
//   S0 float scale
//   S1 int   w_idx
//   S2 int   M      (256, 512, or 1024)
//   S3 int   flags  (bit 0: out_bf16; bit 2: split_kh; bit 3: single_tile; bit 4: single_grp [B_grp==1])
// Grid: dim 1 = g in [0 .. rows_tot / 4) -> add_tpc(..., rows_tot / 4, 24u).
#pragma once
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ ushort128 v10sm_m16[32];  //  8 KiB VLM: nonzero active / 0 masked (K_t <= 4096)
__local__ bfloat128 v10sm_s[128];   // 32 KiB VLM: masked scores [idx * 8 + k]

#define V10SM_DG_BF16(V, D0, D1, D2, D3) \
    as_bfloat128(v_u32_mov_dual_group_all_b(as_uint64(V), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, as_uint64(V)))

#define V10SM_GRP_BF16(V) \
    as_bfloat128(v_u32_mov_group_b(as_uint64(V), DM_ALL_MASK, DM_SWAP_GRP, as_uint64(V)))

#define V10SM_SHUF_BF16(V, MAP) \
    as_bfloat128(v_u8_shuffle_b(as_uchar256(V), (MAP), 0, z8))

// Pure-BF16 4-row 128-lane horizontal max (100% IEEE bit-exact with F32 max, 0 BF16<->F32 converts!)
#define V10SM_MAX4_BF16(V0, V1, V2, V3, S8, S4, S2, S1) do {                                     \
    bfloat128 _t0, _t1, _t2, _t3;                                                                \
    _t0 = V10SM_DG_BF16((V0), 1, 0, 3, 2); _t1 = V10SM_DG_BF16((V1), 1, 0, 3, 2);                \
    _t2 = V10SM_DG_BF16((V2), 1, 0, 3, 2); _t3 = V10SM_DG_BF16((V3), 1, 0, 3, 2);                \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_DG_BF16((V0), 2, 3, 0, 1); _t1 = V10SM_DG_BF16((V1), 2, 3, 0, 1);                \
    _t2 = V10SM_DG_BF16((V2), 2, 3, 0, 1); _t3 = V10SM_DG_BF16((V3), 2, 3, 0, 1);                \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_GRP_BF16(V0); _t1 = V10SM_GRP_BF16(V1);                                          \
    _t2 = V10SM_GRP_BF16(V2); _t3 = V10SM_GRP_BF16(V3);                                          \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_SHUF_BF16((V0), (S8)); _t1 = V10SM_SHUF_BF16((V1), (S8));                        \
    _t2 = V10SM_SHUF_BF16((V2), (S8)); _t3 = V10SM_SHUF_BF16((V3), (S8));                        \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_SHUF_BF16((V0), (S4)); _t1 = V10SM_SHUF_BF16((V1), (S4));                        \
    _t2 = V10SM_SHUF_BF16((V2), (S4)); _t3 = V10SM_SHUF_BF16((V3), (S4));                        \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_SHUF_BF16((V0), (S2)); _t1 = V10SM_SHUF_BF16((V1), (S2));                        \
    _t2 = V10SM_SHUF_BF16((V2), (S2)); _t3 = V10SM_SHUF_BF16((V3), (S2));                        \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
    _t0 = V10SM_SHUF_BF16((V0), (S1)); _t1 = V10SM_SHUF_BF16((V1), (S1));                        \
    _t2 = V10SM_SHUF_BF16((V2), (S1)); _t3 = V10SM_SHUF_BF16((V3), (S1));                        \
    (V0) = v_bf16_max_b((V0), _t0); (V1) = v_bf16_max_b((V1), _t1);                              \
    (V2) = v_bf16_max_b((V2), _t2); (V3) = v_bf16_max_b((V3), _t3);                              \
} while (0)

#define V10SM_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                              \
    float64 _t0, _t1, _t2, _t3;                                                                  \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));            \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));            \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));            \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));            \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));            \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));            \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));            \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));            \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                               \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                               \
    _t2 = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                               \
    _t3 = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                               \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, z0); _t1 = v_f32_shuffle_b((V1), (C4), 0, z0);      \
    _t2 = v_f32_shuffle_b((V2), (C4), 0, z0); _t3 = v_f32_shuffle_b((V3), (C4), 0, z0);      \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, z0); _t1 = v_f32_shuffle_b((V1), (C2), 0, z0);      \
    _t2 = v_f32_shuffle_b((V2), (C2), 0, z0); _t3 = v_f32_shuffle_b((V3), (C2), 0, z0);      \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, z0); _t1 = v_f32_shuffle_b((V1), (C1), 0, z0);      \
    _t2 = v_f32_shuffle_b((V2), (C1), 0, z0); _t3 = v_f32_shuffle_b((V3), (C1), 0, z0);      \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                          \
} while (0)

static inline float64 v10sm_pack4_rep(float64 v0, float64 v1, float64 v2, float64 v3,
                                      bool64 p_odd, bool64 p_hi) {
    const float64 a = v_f32_mov_vb(v1, 0, v0, p_odd, 0);
    const float64 b = v_f32_mov_vb(v3, 0, v2, p_odd, 0);
    return v_f32_mov_vb(b, 0, a, p_hi, 0);
}

static inline int v10sm_m_shift(int M) {
    int sh = 10;
    if (M <= 512) sh = 9;
    if (M <= 256) sh = 8;
    if (M <= 128) sh = 7;
    if (M <= 64)  sh = 6;
    return sh;
}

void main(tensor work_meta, tensor scores, tensor local_bits, tensor valid_lim,
          tensor probs, tensor m_state, tensor l_state, tensor alpha_out, tensor invl_out,
          float scale, int w_idx, int M, int flags) {
    cache_invalidate(SW_D);
    (void)m_state;
    (void)l_state;
    (void)alpha_out;

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int split_kh   = (flags >> 2) & 1;
    const int single_grp = ((flags >> 4) & 1) | split_kh;
    const int skip_lbits = (flags >> 5) & 1;
    const int K_t        = get_dim_size(scores, 0);
    const int U_words    = get_dim_size(local_bits, 0);
    const int n_v256     = K_t >> 8;
    const int n_words_t  = (K_t >> 7);
    const int n_words    = (U_words < n_words_t) ? U_words : n_words_t;
    const int M_mask     = M - 1;
    const int M_shift    = v10sm_m_shift(M);

    const float kl             = scale * 1.44269504088896341f;
    const bf16 kl_s            = (bf16)(kl * 128.0f);
    const bf16 nkl_s           = (bf16)(-kl * 128.0f);
    const bfloat128 neg_inf_bf = (bfloat128)(-1.0e20f);
    const float64 z0           = 0.0f;
    const bfloat128 zbf        = (bfloat128)0;
#if !V10SM_OUT_BF16
    const minifloat256 zf8     = (minifloat256)0;
    const short128 c_bias      = (short128)0x4300;  // 128.0 exact in BF16 & FP8 E4M3 -> 0.00% peak bias!
#else
    const short128 c_bias      = (short128)0x3f7b;
#endif
    const ushort128 z16        = (ushort128)0u;
    const short128 z_i16       = (short128)0;
    const uint64 z32           = (uint64)0u;
    const uchar256 z8          = (uchar256)0u;

    const uint64 lid32   = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lid32);
    const bool64 p_odd   = v_u32_cmp_neq_b(lid32 & 1u, 0u);
    const bool64 p_hi    = v_u32_cmp_neq_b(lid32 & 2u, 0u);
    const uint64 lanes8  = lid32 & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    const uchar256 lid8    = read_lane_id_1b_b();
    const uchar256 in_dg8  = lid8 & (unsigned char)63u;
    const uchar256 bf_sh8  = (in_dg8 ^ (unsigned char)16u) | (unsigned char)0x80u;
    const uchar256 bf_sh4  = (in_dg8 ^ (unsigned char)8u)  | (unsigned char)0x80u;
    const uchar256 bf_sh2  = (in_dg8 ^ (unsigned char)4u)  | (unsigned char)0x80u;
    const uchar256 bf_sh1  = (in_dg8 ^ (unsigned char)2u)  | (unsigned char)0x80u;

    const uchar256  shuf_dg = (lid8 >> 6) | (unsigned char)0x80u;
    const ushort128 lid16   = read_lane_id_2b_b();
    const ushort128 bit_m16 = (ushort128)1u << ((lid16 & (ushort128)31u) >> 2);

    int last_s = -1, last_key = -1;
    int gid = 0, blk_cnt = 0;
    int np_lim = 0, vc_cur = 0;

    if (single_grp) {
        last_s  = 0;
        gid     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, w_idx, 0, 0, 0}, work_meta));
        blk_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){2, w_idx, 0, 0, 0}, work_meta));
    }

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        const int r_local = r0 & M_mask;
        const int t_local = r_local >> 3;
        int s = 0;
        if (!single_grp) {
            const int bi = r0 >> M_shift;
            s = bi >> 1;
            if (s != last_s) {
                last_s = s;
                const int m0 = s << 2;
                gid     = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
                blk_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 2, w_idx, 0, 0, 0}, work_meta));
            }
        }

        const int tok_key = (s << 7) | t_local;
        if (tok_key != last_key) {
            last_key = tok_key;
            const int vlim_all = s_i32_ld_g((__global__ int*)gen_addr((int5){t_local, gid, 0, 0, 0}, valid_lim));
            int vc = vlim_all;
            const int max_c = blk_cnt << 2;
            if (vc < 0) vc = 0;
            if (vc > max_c) vc = max_c;

            if (vc <= 0) {
                np_lim = 0;
                vc_cur = 0;
            } else {
                const int na_pairs = (vc + 255) >> 8;
                np_lim = (na_pairs < n_v256) ? na_pairs : n_v256;
                vc_cur = (vc < K_t) ? vc : K_t;
                if (!skip_lbits) {
                    const int w_last = (vc - 1) >> 7;
                    const uint64 mw_raw = v_u32_ld_tnsr_partial_b(
                        (int5){0, t_local, gid, 0, 0}, local_bits, n_words - 1, 0, 0, z32);
                    const uint64 mw_v = v_u32_mov_vb(z32, 0, mw_raw, v_i32_cmp_leq_b(lane_i, (int64)w_last), 1);

                    const uchar256 dg0_b = as_uchar256(
                        v_u32_mov_dual_group_all_b(mw_v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, mw_v));
                    const int n_w_act = np_lim << 1;
                    const int n_lo = (n_w_act < 16) ? n_w_act : 16;

                    uchar256 sm0 = shuf_dg;
                    uchar256 sm1 = shuf_dg + (unsigned char)4u;
                    uchar256 sm2 = shuf_dg + (unsigned char)8u;
                    uchar256 sm3 = shuf_dg + (unsigned char)12u;
                    #pragma clang loop unroll(disable)
                    for (int w = 0; w < n_lo; w += 4) {
                        const ushort128 e0 = as_ushort128(v_u8_shuffle_b(dg0_b, sm0, 0, z8)); sm0 += (unsigned char)16u;
                        const ushort128 e1 = as_ushort128(v_u8_shuffle_b(dg0_b, sm1, 0, z8)); sm1 += (unsigned char)16u;
                        const ushort128 e2 = as_ushort128(v_u8_shuffle_b(dg0_b, sm2, 0, z8)); sm2 += (unsigned char)16u;
                        const ushort128 e3 = as_ushort128(v_u8_shuffle_b(dg0_b, sm3, 0, z8)); sm3 += (unsigned char)16u;
                        v10sm_m16[w + 0] = e0 & bit_m16;
                        v10sm_m16[w + 1] = e1 & bit_m16;
                        v10sm_m16[w + 2] = e2 & bit_m16;
                        v10sm_m16[w + 3] = e3 & bit_m16;
                    }
                    if (n_w_act > 16) {
                        const uchar256 dg1_b = as_uchar256(
                            v_u32_mov_dual_group_all_b(mw_v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, mw_v));
                        uchar256 sn0 = shuf_dg;
                        uchar256 sn1 = shuf_dg + (unsigned char)4u;
                        uchar256 sn2 = shuf_dg + (unsigned char)8u;
                        uchar256 sn3 = shuf_dg + (unsigned char)12u;
                        #pragma clang loop unroll(disable)
                        for (int w = 16; w < n_w_act; w += 4) {
                            const ushort128 e0 = as_ushort128(v_u8_shuffle_b(dg1_b, sn0, 0, z8)); sn0 += (unsigned char)16u;
                            const ushort128 e1 = as_ushort128(v_u8_shuffle_b(dg1_b, sn1, 0, z8)); sn1 += (unsigned char)16u;
                            const ushort128 e2 = as_ushort128(v_u8_shuffle_b(dg1_b, sn2, 0, z8)); sn2 += (unsigned char)16u;
                            const ushort128 e3 = as_ushort128(v_u8_shuffle_b(dg1_b, sn3, 0, z8)); sn3 += (unsigned char)16u;
                            v10sm_m16[w + 0] = e0 & bit_m16;
                            v10sm_m16[w + 1] = e1 & bit_m16;
                            v10sm_m16[w + 2] = e2 & bit_m16;
                            v10sm_m16[w + 3] = e3 & bit_m16;
                        }
                    }
                    const int rem_last = vc - (w_last << 7);
                    if (rem_last < 128) {
                        const bool128 plim = v_u16_cmp_less_b(lid16, (unsigned short)rem_last);
                        v10sm_m16[w_last] = v_u16_mov_vb(z16, 0, v10sm_m16[w_last], plim, 1);
                    }
                }
            }
        }

        if (np_lim == 0) {
#if !V10SM_OUT_BF16
            int5 p0 = (int5){0, r0, 0, 0, 0}, p1 = (int5){0, r1, 0, 0, 0};
            int5 p2 = (int5){0, r2, 0, 0, 0}, p3 = (int5){0, r3, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_v256; ++p) {
                v_f8_st_tnsr(p0, probs, zf8); p0[0] += 256;
                v_f8_st_tnsr(p1, probs, zf8); p1[0] += 256;
                v_f8_st_tnsr(p2, probs, zf8); p2[0] += 256;
                v_f8_st_tnsr(p3, probs, zf8); p3[0] += 256;
            }
#else
            int5 pa0 = (int5){0,   r0, 0, 0, 0}, pa1 = (int5){0,   r1, 0, 0, 0};
            int5 pa2 = (int5){0,   r2, 0, 0, 0}, pa3 = (int5){0,   r3, 0, 0, 0};
            int5 pb0 = (int5){128, r0, 0, 0, 0}, pb1 = (int5){128, r1, 0, 0, 0};
            int5 pb2 = (int5){128, r2, 0, 0, 0}, pb3 = (int5){128, r3, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_v256; ++p) {
                v_bf16_st_tnsr(pa0, probs, zbf); pa0[0] += 256;
                v_bf16_st_tnsr(pa1, probs, zbf); pa1[0] += 256;
                v_bf16_st_tnsr(pa2, probs, zbf); pa2[0] += 256;
                v_bf16_st_tnsr(pa3, probs, zbf); pa3[0] += 256;
                v_bf16_st_tnsr(pb0, probs, zbf); pb0[0] += 256;
                v_bf16_st_tnsr(pb1, probs, zbf); pb1[0] += 256;
                v_bf16_st_tnsr(pb2, probs, zbf); pb2[0] += 256;
                v_bf16_st_tnsr(pb3, probs, zbf); pb3[0] += 256;
            }
#endif
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, z0);
            continue;
        }

        // ---- Pass 1: 2-Stage SW-Pipelined Max + VLM Score Cache (inverted predicate, persistent %I) ----
        bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf, mb2 = neg_inf_bf, mb3 = neg_inf_bf;
        {
            int5 ca0 = (int5){0,   r0, 0, 0, 0}, ca1 = (int5){0,   r1, 0, 0, 0};
            int5 ca2 = (int5){0,   r2, 0, 0, 0}, ca3 = (int5){0,   r3, 0, 0, 0};
            int5 cb0 = (int5){128, r0, 0, 0, 0}, cb1 = (int5){128, r1, 0, 0, 0};
            int5 cb2 = (int5){128, r2, 0, 0, 0}, cb3 = (int5){128, r3, 0, 0, 0};

            bfloat128 a0 = v_bf16_ld_tnsr_b(ca0, scores); ca0[0] += 256;
            bfloat128 a1 = v_bf16_ld_tnsr_b(ca1, scores); ca1[0] += 256;
            bfloat128 a2 = v_bf16_ld_tnsr_b(ca2, scores); ca2[0] += 256;
            bfloat128 a3 = v_bf16_ld_tnsr_b(ca3, scores); ca3[0] += 256;
            bfloat128 b0 = v_bf16_ld_tnsr_b(cb0, scores); cb0[0] += 256;
            bfloat128 b1 = v_bf16_ld_tnsr_b(cb1, scores); cb1[0] += 256;
            bfloat128 b2 = v_bf16_ld_tnsr_b(cb2, scores); cb2[0] += 256;
            bfloat128 b3 = v_bf16_ld_tnsr_b(cb3, scores); cb3[0] += 256;
            const int n_m = np_lim - 1;
            if (skip_lbits) {
                #pragma clang loop unroll(disable)
                for (int i = 0; i < n_m; ++i) {
                    const int b = i << 3;
                    v10sm_s[b + 0] = a0; mb0 = v_bf16_max_b(mb0, a0); a0 = v_bf16_ld_tnsr_b(ca0, scores); ca0[0] += 256;
                    v10sm_s[b + 1] = a1; mb1 = v_bf16_max_b(mb1, a1); a1 = v_bf16_ld_tnsr_b(ca1, scores); ca1[0] += 256;
                    v10sm_s[b + 2] = a2; mb2 = v_bf16_max_b(mb2, a2); a2 = v_bf16_ld_tnsr_b(ca2, scores); ca2[0] += 256;
                    v10sm_s[b + 3] = a3; mb3 = v_bf16_max_b(mb3, a3); a3 = v_bf16_ld_tnsr_b(ca3, scores); ca3[0] += 256;
                    v10sm_s[b + 4] = b0; mb0 = v_bf16_max_b(mb0, b0); b0 = v_bf16_ld_tnsr_b(cb0, scores); cb0[0] += 256;
                    v10sm_s[b + 5] = b1; mb1 = v_bf16_max_b(mb1, b1); b1 = v_bf16_ld_tnsr_b(cb1, scores); cb1[0] += 256;
                    v10sm_s[b + 6] = b2; mb2 = v_bf16_max_b(mb2, b2); b2 = v_bf16_ld_tnsr_b(cb2, scores); cb2[0] += 256;
                    v10sm_s[b + 7] = b3; mb3 = v_bf16_max_b(mb3, b3); b3 = v_bf16_ld_tnsr_b(cb3, scores); cb3[0] += 256;
                }
                const int bl   = n_m << 3;
                const int remp = vc_cur - (n_m << 8);
                const int rema = (remp < 128) ? remp : 128;
                const int remb = (remp > 128) ? (remp - 128) : 0;
                const bool128 boka = v_u16_cmp_less_b(lid16, (unsigned short)rema);
                const bool128 bokb = v_u16_cmp_less_b(lid16, (unsigned short)remb);
                const bfloat128 pa0 = v_bf16_mov_vb(neg_inf_bf, 0, a0, boka, 1);
                const bfloat128 pa1 = v_bf16_mov_vb(neg_inf_bf, 0, a1, boka, 1);
                const bfloat128 pa2 = v_bf16_mov_vb(neg_inf_bf, 0, a2, boka, 1);
                const bfloat128 pa3 = v_bf16_mov_vb(neg_inf_bf, 0, a3, boka, 1);
                const bfloat128 pb0 = v_bf16_mov_vb(neg_inf_bf, 0, b0, bokb, 1);
                const bfloat128 pb1 = v_bf16_mov_vb(neg_inf_bf, 0, b1, bokb, 1);
                const bfloat128 pb2 = v_bf16_mov_vb(neg_inf_bf, 0, b2, bokb, 1);
                const bfloat128 pb3 = v_bf16_mov_vb(neg_inf_bf, 0, b3, bokb, 1);
                v10sm_s[bl + 0] = pa0; v10sm_s[bl + 1] = pa1; v10sm_s[bl + 2] = pa2; v10sm_s[bl + 3] = pa3;
                v10sm_s[bl + 4] = pb0; v10sm_s[bl + 5] = pb1; v10sm_s[bl + 6] = pb2; v10sm_s[bl + 7] = pb3;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(pa0, pb0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(pa1, pb1));
                mb2 = v_bf16_max_b(mb2, v_bf16_max_b(pa2, pb2));
                mb3 = v_bf16_max_b(mb3, v_bf16_max_b(pa3, pb3));
            } else {
                ushort128 ma = v10sm_m16[0];
                ushort128 mb = v10sm_m16[1];
                #pragma clang loop unroll(disable)
                for (int i = 0; i < n_m; ++i) {
                    const int b = i << 3;
                    const bool128 boka = v_u16_cmp_neq_b(ma, (unsigned short)0u);
                    const bool128 bokb = v_u16_cmp_neq_b(mb, (unsigned short)0u);
                    ma = v10sm_m16[(i << 1) + 2];
                    mb = v10sm_m16[(i << 1) + 3];
                    const bfloat128 pa0 = v_bf16_mov_vb(neg_inf_bf, 0, a0, boka, 1); a0 = v_bf16_ld_tnsr_b(ca0, scores); ca0[0] += 256;
                    const bfloat128 pa1 = v_bf16_mov_vb(neg_inf_bf, 0, a1, boka, 1); a1 = v_bf16_ld_tnsr_b(ca1, scores); ca1[0] += 256;
                    const bfloat128 pa2 = v_bf16_mov_vb(neg_inf_bf, 0, a2, boka, 1); a2 = v_bf16_ld_tnsr_b(ca2, scores); ca2[0] += 256;
                    const bfloat128 pa3 = v_bf16_mov_vb(neg_inf_bf, 0, a3, boka, 1); a3 = v_bf16_ld_tnsr_b(ca3, scores); ca3[0] += 256;
                    const bfloat128 pb0 = v_bf16_mov_vb(neg_inf_bf, 0, b0, bokb, 1); b0 = v_bf16_ld_tnsr_b(cb0, scores); cb0[0] += 256;
                    const bfloat128 pb1 = v_bf16_mov_vb(neg_inf_bf, 0, b1, bokb, 1); b1 = v_bf16_ld_tnsr_b(cb1, scores); cb1[0] += 256;
                    const bfloat128 pb2 = v_bf16_mov_vb(neg_inf_bf, 0, b2, bokb, 1); b2 = v_bf16_ld_tnsr_b(cb2, scores); cb2[0] += 256;
                    const bfloat128 pb3 = v_bf16_mov_vb(neg_inf_bf, 0, b3, bokb, 1); b3 = v_bf16_ld_tnsr_b(cb3, scores); cb3[0] += 256;
                    v10sm_s[b + 0] = pa0; v10sm_s[b + 1] = pa1; v10sm_s[b + 2] = pa2; v10sm_s[b + 3] = pa3;
                    v10sm_s[b + 4] = pb0; v10sm_s[b + 5] = pb1; v10sm_s[b + 6] = pb2; v10sm_s[b + 7] = pb3;
                    mb0 = v_bf16_max_b(mb0, v_bf16_max_b(pa0, pb0));
                    mb1 = v_bf16_max_b(mb1, v_bf16_max_b(pa1, pb1));
                    mb2 = v_bf16_max_b(mb2, v_bf16_max_b(pa2, pb2));
                    mb3 = v_bf16_max_b(mb3, v_bf16_max_b(pa3, pb3));
                }
                const int bl = n_m << 3;
                const bool128 boka = v_u16_cmp_neq_b(ma, (unsigned short)0u);
                const bool128 bokb = v_u16_cmp_neq_b(mb, (unsigned short)0u);
                const bfloat128 pa0 = v_bf16_mov_vb(neg_inf_bf, 0, a0, boka, 1);
                const bfloat128 pa1 = v_bf16_mov_vb(neg_inf_bf, 0, a1, boka, 1);
                const bfloat128 pa2 = v_bf16_mov_vb(neg_inf_bf, 0, a2, boka, 1);
                const bfloat128 pa3 = v_bf16_mov_vb(neg_inf_bf, 0, a3, boka, 1);
                const bfloat128 pb0 = v_bf16_mov_vb(neg_inf_bf, 0, b0, bokb, 1);
                const bfloat128 pb1 = v_bf16_mov_vb(neg_inf_bf, 0, b1, bokb, 1);
                const bfloat128 pb2 = v_bf16_mov_vb(neg_inf_bf, 0, b2, bokb, 1);
                const bfloat128 pb3 = v_bf16_mov_vb(neg_inf_bf, 0, b3, bokb, 1);
                v10sm_s[bl + 0] = pa0; v10sm_s[bl + 1] = pa1; v10sm_s[bl + 2] = pa2; v10sm_s[bl + 3] = pa3;
                v10sm_s[bl + 4] = pb0; v10sm_s[bl + 5] = pb1; v10sm_s[bl + 6] = pb2; v10sm_s[bl + 7] = pb3;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(pa0, pb0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(pa1, pb1));
                mb2 = v_bf16_max_b(mb2, v_bf16_max_b(pa2, pb2));
                mb3 = v_bf16_max_b(mb3, v_bf16_max_b(pa3, pb3));
            }
        }

        // Pure-BF16 4-row horizontal max (0 BF16<->F32 converts!)
        V10SM_MAX4_BF16(mb0, mb1, mb2, mb3, bf_sh8, bf_sh4, bf_sh2, bf_sh1);
        const bfloat128 bs0 = v_bf16_mul_b(mb0, nkl_s);
        const bfloat128 bs1 = v_bf16_mul_b(mb1, nkl_s);
        const bfloat128 bs2 = v_bf16_mul_b(mb2, nkl_s);
        const bfloat128 bs3 = v_bf16_mul_b(mb3, nkl_s);

        // ---- Pass 2: 2-Stage SW-Pipelined VLM ld_l_v + Persistent %I Coords ----
        bfloat128 sum0 = zbf, sum1 = zbf, sum2 = zbf, sum3 = zbf;
        bfloat128 s0 = v10sm_s[0], s1 = v10sm_s[1], s2 = v10sm_s[2], s3 = v10sm_s[3];
        bfloat128 s4 = v10sm_s[4], s5 = v10sm_s[5], s6 = v10sm_s[6], s7 = v10sm_s[7];
        const int n_m2 = np_lim - 1;

#if !V10SM_OUT_BF16
        int5 po0 = (int5){0, r0, 0, 0, 0}, po1 = (int5){0, r1, 0, 0, 0};
        int5 po2 = (int5){0, r2, 0, 0, 0}, po3 = (int5){0, r3, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int idx = 0; idx < n_m2; ++idx) {
            const int bn = (idx + 1) << 3;
            const bfloat128 x0 = v_bf16_mac_b(s0, kl_s, bs0); s0 = v10sm_s[bn + 0];
            const bfloat128 x1 = v_bf16_mac_b(s1, kl_s, bs1); s1 = v10sm_s[bn + 1];
            const bfloat128 x2 = v_bf16_mac_b(s2, kl_s, bs2); s2 = v10sm_s[bn + 2];
            const bfloat128 x3 = v_bf16_mac_b(s3, kl_s, bs3); s3 = v10sm_s[bn + 3];
            const bfloat128 x4 = v_bf16_mac_b(s4, kl_s, bs0); s4 = v10sm_s[bn + 4];
            const bfloat128 x5 = v_bf16_mac_b(s5, kl_s, bs1); s5 = v10sm_s[bn + 5];
            const bfloat128 x6 = v_bf16_mac_b(s6, kl_s, bs2); s6 = v10sm_s[bn + 6];
            const bfloat128 x7 = v_bf16_mac_b(s7, kl_s, bs3); s7 = v10sm_s[bn + 7];

            const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
            const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
            const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
            const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
            const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
            const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
            const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
            const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

            const bfloat128 p0 = as_bfloat128(e0), p1 = as_bfloat128(e1);
            const bfloat128 p2 = as_bfloat128(e2), p3 = as_bfloat128(e3);
            const bfloat128 p4 = as_bfloat128(e4), p5 = as_bfloat128(e5);
            const bfloat128 p6 = as_bfloat128(e6), p7 = as_bfloat128(e7);

            v_f8_st_tnsr(po0, probs, convert_bfloat256_to_minifloat256((bfloat256){p0, p4}, SW_LINEAR | SW_CLIP_FP)); po0[0] += 256;
            v_f8_st_tnsr(po1, probs, convert_bfloat256_to_minifloat256((bfloat256){p1, p5}, SW_LINEAR | SW_CLIP_FP)); po1[0] += 256;
            v_f8_st_tnsr(po2, probs, convert_bfloat256_to_minifloat256((bfloat256){p2, p6}, SW_LINEAR | SW_CLIP_FP)); po2[0] += 256;
            v_f8_st_tnsr(po3, probs, convert_bfloat256_to_minifloat256((bfloat256){p3, p7}, SW_LINEAR | SW_CLIP_FP)); po3[0] += 256;

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
            sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
            sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
        }
        {
            const bfloat128 x0 = v_bf16_mac_b(s0, kl_s, bs0);
            const bfloat128 x1 = v_bf16_mac_b(s1, kl_s, bs1);
            const bfloat128 x2 = v_bf16_mac_b(s2, kl_s, bs2);
            const bfloat128 x3 = v_bf16_mac_b(s3, kl_s, bs3);
            const bfloat128 x4 = v_bf16_mac_b(s4, kl_s, bs0);
            const bfloat128 x5 = v_bf16_mac_b(s5, kl_s, bs1);
            const bfloat128 x6 = v_bf16_mac_b(s6, kl_s, bs2);
            const bfloat128 x7 = v_bf16_mac_b(s7, kl_s, bs3);

            const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
            const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
            const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
            const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
            const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
            const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
            const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
            const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

            const bfloat128 p0 = as_bfloat128(e0), p1 = as_bfloat128(e1);
            const bfloat128 p2 = as_bfloat128(e2), p3 = as_bfloat128(e3);
            const bfloat128 p4 = as_bfloat128(e4), p5 = as_bfloat128(e5);
            const bfloat128 p6 = as_bfloat128(e6), p7 = as_bfloat128(e7);

            v_f8_st_tnsr(po0, probs, convert_bfloat256_to_minifloat256((bfloat256){p0, p4}, SW_LINEAR | SW_CLIP_FP)); po0[0] += 256;
            v_f8_st_tnsr(po1, probs, convert_bfloat256_to_minifloat256((bfloat256){p1, p5}, SW_LINEAR | SW_CLIP_FP)); po1[0] += 256;
            v_f8_st_tnsr(po2, probs, convert_bfloat256_to_minifloat256((bfloat256){p2, p6}, SW_LINEAR | SW_CLIP_FP)); po2[0] += 256;
            v_f8_st_tnsr(po3, probs, convert_bfloat256_to_minifloat256((bfloat256){p3, p7}, SW_LINEAR | SW_CLIP_FP)); po3[0] += 256;

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
            sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
            sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
        }
        #pragma clang loop unroll(disable)
        for (int idx = np_lim; idx < n_v256; ++idx) {
            v_f8_st_tnsr(po0, probs, zf8); po0[0] += 256;
            v_f8_st_tnsr(po1, probs, zf8); po1[0] += 256;
            v_f8_st_tnsr(po2, probs, zf8); po2[0] += 256;
            v_f8_st_tnsr(po3, probs, zf8); po3[0] += 256;
        }
#else
        int5 pa0 = (int5){0,   r0, 0, 0, 0}, pa1 = (int5){0,   r1, 0, 0, 0};
        int5 pa2 = (int5){0,   r2, 0, 0, 0}, pa3 = (int5){0,   r3, 0, 0, 0};
        int5 pb0 = (int5){128, r0, 0, 0, 0}, pb1 = (int5){128, r1, 0, 0, 0};
        int5 pb2 = (int5){128, r2, 0, 0, 0}, pb3 = (int5){128, r3, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int idx = 0; idx < n_m2; ++idx) {
            const int bn = (idx + 1) << 3;
            const bfloat128 x0 = v_bf16_mac_b(s0, kl_s, bs0); s0 = v10sm_s[bn + 0];
            const bfloat128 x1 = v_bf16_mac_b(s1, kl_s, bs1); s1 = v10sm_s[bn + 1];
            const bfloat128 x2 = v_bf16_mac_b(s2, kl_s, bs2); s2 = v10sm_s[bn + 2];
            const bfloat128 x3 = v_bf16_mac_b(s3, kl_s, bs3); s3 = v10sm_s[bn + 3];
            const bfloat128 x4 = v_bf16_mac_b(s4, kl_s, bs0); s4 = v10sm_s[bn + 4];
            const bfloat128 x5 = v_bf16_mac_b(s5, kl_s, bs1); s5 = v10sm_s[bn + 5];
            const bfloat128 x6 = v_bf16_mac_b(s6, kl_s, bs2); s6 = v10sm_s[bn + 6];
            const bfloat128 x7 = v_bf16_mac_b(s7, kl_s, bs3); s7 = v10sm_s[bn + 7];

            const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
            const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
            const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
            const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
            const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
            const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
            const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
            const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

            const bfloat128 p0 = as_bfloat128(e0), p1 = as_bfloat128(e1);
            const bfloat128 p2 = as_bfloat128(e2), p3 = as_bfloat128(e3);
            const bfloat128 p4 = as_bfloat128(e4), p5 = as_bfloat128(e5);
            const bfloat128 p6 = as_bfloat128(e6), p7 = as_bfloat128(e7);

            v_bf16_st_tnsr(pa0, probs, p0); pa0[0] += 256;
            v_bf16_st_tnsr(pa1, probs, p1); pa1[0] += 256;
            v_bf16_st_tnsr(pa2, probs, p2); pa2[0] += 256;
            v_bf16_st_tnsr(pa3, probs, p3); pa3[0] += 256;
            v_bf16_st_tnsr(pb0, probs, p4); pb0[0] += 256;
            v_bf16_st_tnsr(pb1, probs, p5); pb1[0] += 256;
            v_bf16_st_tnsr(pb2, probs, p6); pb2[0] += 256;
            v_bf16_st_tnsr(pb3, probs, p7); pb3[0] += 256;

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
            sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
            sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
        }
        {
            const bfloat128 x0 = v_bf16_mac_b(s0, kl_s, bs0);
            const bfloat128 x1 = v_bf16_mac_b(s1, kl_s, bs1);
            const bfloat128 x2 = v_bf16_mac_b(s2, kl_s, bs2);
            const bfloat128 x3 = v_bf16_mac_b(s3, kl_s, bs3);
            const bfloat128 x4 = v_bf16_mac_b(s4, kl_s, bs0);
            const bfloat128 x5 = v_bf16_mac_b(s5, kl_s, bs1);
            const bfloat128 x6 = v_bf16_mac_b(s6, kl_s, bs2);
            const bfloat128 x7 = v_bf16_mac_b(s7, kl_s, bs3);

            const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
            const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
            const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
            const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);
            const short128 e4 = v_i16_max_b(v_convert_bf16_to_i16_b(x4, SW_RHNE) + c_bias, z_i16);
            const short128 e5 = v_i16_max_b(v_convert_bf16_to_i16_b(x5, SW_RHNE) + c_bias, z_i16);
            const short128 e6 = v_i16_max_b(v_convert_bf16_to_i16_b(x6, SW_RHNE) + c_bias, z_i16);
            const short128 e7 = v_i16_max_b(v_convert_bf16_to_i16_b(x7, SW_RHNE) + c_bias, z_i16);

            const bfloat128 p0 = as_bfloat128(e0), p1 = as_bfloat128(e1);
            const bfloat128 p2 = as_bfloat128(e2), p3 = as_bfloat128(e3);
            const bfloat128 p4 = as_bfloat128(e4), p5 = as_bfloat128(e5);
            const bfloat128 p6 = as_bfloat128(e6), p7 = as_bfloat128(e7);

            v_bf16_st_tnsr(pa0, probs, p0); pa0[0] += 256;
            v_bf16_st_tnsr(pa1, probs, p1); pa1[0] += 256;
            v_bf16_st_tnsr(pa2, probs, p2); pa2[0] += 256;
            v_bf16_st_tnsr(pa3, probs, p3); pa3[0] += 256;
            v_bf16_st_tnsr(pb0, probs, p4); pb0[0] += 256;
            v_bf16_st_tnsr(pb1, probs, p5); pb1[0] += 256;
            v_bf16_st_tnsr(pb2, probs, p6); pb2[0] += 256;
            v_bf16_st_tnsr(pb3, probs, p7); pb3[0] += 256;

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p4));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p5));
            sum2 = v_bf16_add_b(sum2, v_bf16_add_b(p2, p6));
            sum3 = v_bf16_add_b(sum3, v_bf16_add_b(p3, p7));
        }
        #pragma clang loop unroll(disable)
        for (int idx = np_lim; idx < n_v256; ++idx) {
            v_bf16_st_tnsr(pa0, probs, zbf); pa0[0] += 256;
            v_bf16_st_tnsr(pa1, probs, zbf); pa1[0] += 256;
            v_bf16_st_tnsr(pa2, probs, zbf); pa2[0] += 256;
            v_bf16_st_tnsr(pa3, probs, zbf); pa3[0] += 256;
            v_bf16_st_tnsr(pb0, probs, zbf); pb0[0] += 256;
            v_bf16_st_tnsr(pb1, probs, zbf); pb1[0] += 256;
            v_bf16_st_tnsr(pb2, probs, zbf); pb2[0] += 256;
            v_bf16_st_tnsr(pb3, probs, zbf); pb3[0] += 256;
        }
#endif

        const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sum0);
        const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sum1);
        const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(sum2);
        const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(sum3);
        float64 rs0 = sp0.v1 + sp0.v2, rs1 = sp1.v1 + sp1.v2;
        float64 rs2 = sp2.v1 + sp2.v2, rs3 = sp3.v1 + sp3.v2;
        V10SM_SUM4(rs0, rs1, rs2, rs3, c4, c2, c1);
        const float64 l_new4 = v10sm_pack4_rep(rs0, rs1, rs2, rs3, p_odd, p_hi);
        const float64 invl4  = dm_rcp(v_f32_max_b(l_new4, 1.0e-30f));
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, invl_out, invl4);
    }
}
