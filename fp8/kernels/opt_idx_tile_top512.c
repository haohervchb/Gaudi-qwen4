// SPDX-License-Identifier: Apache-2.0
// Unlimited-Context (up to 1M tokens!) QSA Indexer Kernel 1:
//   Per-Tile (W <= 16,384 blocks = 64K tokens/tile) Exact Top-512 Emitter (`opt_idx_tile_top512.o`).
//
// Modelled directly on `opt_idx_single_topk.c`:
//   - Pass 0: 2-tile unrolled pure-BF16 ReLU-4H-Sum -> 32 KiB VLM + 7-threshold top-3-bit bracket.
//   - Pass 1: 6x 4-tile-unrolled dual-acc exact 15-bit Radix-4 (`shift=10..0`) with FREE `hi_cnt` (0 gt_count pass).
//   - Pass 2: Exact-Take + Hardware `v_i32_st_tnsr_sqz` (`cand_ids`) + 100% Pure-VRF 7-Step Blelloch Compaction
//             & Cyclic-Rotate Append into 4x 256B `v_u16_st_tnsr` (`cand_ord`) -> ZERO V->S, ZERO cache hazards!
//   - Emits EXACTLY 512 matching (ord_u16, b0 + local_blk) pairs in strictly ascending block ID order!
//   LUT-free (uses_hw_lut = 0), < 32 KiB .text.
//
// Tensors (4, dim 0 fastest):
//   0 dots_bf16 BF16 [W, 4, Bq]      raw MME BF16 dot products (W <= 16384, multiple of 512)
//   1 positions I32  [Bq]            logical query positions (< 0 => pad all 512 with 0x0000 / -1)
//   2 cand_ord  U16  [n_cand, Bq]    order-preserving u16 ((u & 0x8000) ? ~u : (u ^ 0x8000)); padding = 0x0000
//   3 cand_ids  I32  [n_cand, Bq]    strictly ascending global block IDs (b0 + local_blk); padding = -1
// SRFs (3):
//   S0 float scale  (1.0f / sqrt(128.0f); ABI-reserved for homogeneous positive BF16 scores)
//   S1 int   b0     (starting compressed block index of this tile = tl * 16384)
//   S2 int   k_off  (output column offset = tl * 512)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OTT_MAX_TILES 128  // 128 * 128 = 16,384 blocks (32 KiB VLM)
#define OTT_K_BLK     512

__local__ ushort128 ott_sc[OTT_MAX_TILES];  // 32 KiB VLM (non-negative BF16 raw bits 0x0000..0x7F80)

#define OTT_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define OTT_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                 \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                 \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                 \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                 \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                 \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                 \
    (V0) += v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                    \
    (V1) += v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                    \
    (V2) += v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                    \
    (V0) += v_i32_shuffle_b((V0), (SH4), 0, 0);                                                      \
    (V1) += v_i32_shuffle_b((V1), (SH4), 0, 0);                                                      \
    (V2) += v_i32_shuffle_b((V2), (SH4), 0, 0);                                                      \
    (V0) += v_i32_shuffle_b((V0), (SH2), 0, 0);                                                      \
    (V1) += v_i32_shuffle_b((V1), (SH2), 0, 0);                                                      \
    (V2) += v_i32_shuffle_b((V2), (SH2), 0, 0);                                                      \
    (V0) += v_i32_shuffle_b((V0), (SH1), 0, 0);                                                      \
    (V1) += v_i32_shuffle_b((V1), (SH1), 0, 0);                                                      \
    (V2) += v_i32_shuffle_b((V2), (SH1), 0, 0);                                                      \
} while (0)

#define OTT_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define OTT_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

// 128-lane inclusive prefix sum of a 0/1 ushort128 vector `c_in`: returns exclusive prefix in `exc_out`, total in `tot_out`.
#define OTT_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                   \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, OTT_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                            \
    ps__ = v_u16_add_vb(ps__, OTT_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                            \
    ps__ = v_u16_add_vb(ps__, OTT_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                            \
    ps__ = v_u16_add_vb(ps__, OTT_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                            \
    const ushort128 gtot__ = OTT_SHUF_U16(ps__, sh_b15);                                             \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += OTT_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                  \
    dgt__ += OTT_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                  \
    ps__ += OTT_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                   \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = OTT_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                               \
} while (0)

// Zero-branch cyclic left-rotate primitives for 128-lane ushort128: out[l] = x[(l + K) & 127].
static inline ushort128 ott_rol16(ushort128 x, bool128 is_g0, ushort128 z16) {
    const ushort128 sw = v_u16_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, 0);
    const ushort128 sw_nx = OTT_DG_U16(sw, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), z16);
    return v_u16_mov_vb(sw, 0, sw_nx, is_g0, 0);
}

static inline ushort128 ott_rol_small(ushort128 x, uchar256 map_k, bool128 lt_lim, bool128 is_g0, ushort128 z16) {
    const ushort128 x16 = ott_rol16(x, is_g0, z16);
    const ushort128 a = OTT_SHUF_U16(x,   map_k);
    const ushort128 b = OTT_SHUF_U16(x16, map_k);
    return v_u16_mov_vb(a, 0, b, lt_lim, 0);
}

// Single zero-branch Blelloch compaction step (active encoded as val != 0; updates val & optionally shf).
#define OTT_CMP_STEP(VAL, SHF, VAL_R, SHF_R, KBIT, UPD_SHF) do {                                     \
    const ushort128 vr__ = (VAL_R);                                                                  \
    const ushort128 sr__ = (SHF_R);                                                                  \
    const bool128 stay__ = v_u16_cmp_neq_b((VAL), (unsigned short)0u)                                \
                         & v_u16_cmp_eq_b((SHF) & (unsigned short)(KBIT), (unsigned short)0u);       \
    const bool128 pull__ = v_u16_cmp_neq_b(vr__, (unsigned short)0u)                                 \
                         & v_u16_cmp_neq_b(sr__ & (unsigned short)(KBIT), (unsigned short)0u);       \
    (VAL) = v_u16_mov_vb(vr__, 0, v_u16_mov_vb((VAL), 0, z16, stay__, 0), pull__, 0);                \
    if (UPD_SHF) (SHF) = v_u16_mov_vb(sr__, 0, (SHF), pull__, 0);                                    \
} while (0)

static inline void ott_pad_all_512(tensor cand_ord, tensor cand_ids, int k_off, int r) {
    const ushort128 z16 = (ushort128)0u;
    const int64 neg1 = (int64)-1;
    v_u16_st_tnsr((int5){k_off +   0, r, 0, 0, 0}, cand_ord, z16);
    v_u16_st_tnsr((int5){k_off + 128, r, 0, 0, 0}, cand_ord, z16);
    v_u16_st_tnsr((int5){k_off + 256, r, 0, 0, 0}, cand_ord, z16);
    v_u16_st_tnsr((int5){k_off + 384, r, 0, 0, 0}, cand_ord, z16);
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 512; k += 64) {
        v_i32_st_tnsr((int5){k_off + k, r, 0, 0, 0}, cand_ids, neg1);
    }
}

void main(tensor dots_bf16, tensor positions, tensor cand_ord, tensor cand_ids,
          float scale, int b0, int k_off) {
    (void)scale;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W = get_dim_size(dots_bf16, 0);
    const int64 lane_i = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    const uchar256 lane_1b = read_lane_id_1b_b();
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128 ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128 ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128 ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128 ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256 sr2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256 sr4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 sr8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 sr16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh_b15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));

    // Byte shuffle maps & lane limits for cyclic left-rotate by 1, 2, 4, 8 u16 lanes (2, 4, 8, 16 bytes)!
    const uchar256 rl1 = grp_b | ((lane_1b + (unsigned char)2u)  & (unsigned char)31u);
    const uchar256 rl2 = grp_b | ((lane_1b + (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 rl4 = grp_b | ((lane_1b + (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 rl8 = grp_b | ((lane_1b + (unsigned char)16u) & (unsigned char)31u);
    const bool128 lt15 = v_u16_cmp_less_b(lane16_u16, (unsigned short)15u);
    const bool128 lt14 = v_u16_cmp_less_b(lane16_u16, (unsigned short)14u);
    const bool128 lt12 = v_u16_cmp_less_b(lane16_u16, (unsigned short)12u);
    const bool128 lt8  = v_u16_cmp_less_b(lane16_u16, (unsigned short)8u);

    const ushort128 z16 = (ushort128)0u;
    const ushort128 sgn_bit = (ushort128)0x8000u;
    const bfloat128 zbf = (bfloat128)0.0f;
    const int64 target_v = (int64)OTT_K_BLK;

    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            ott_pad_all_512(cand_ord, cand_ids, k_off, r);
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        int n_tile_vis = n_vis - b0;
        if (n_tile_vis <= 0) {
            ott_pad_all_512(cand_ord, cand_ids, k_off, r);
            continue;
        }
        if (n_tile_vis > W) n_tile_vis = W;

        // ---- Fast Small-Tile Path: 0 < n_tile_vis <= 512 ----
        if (n_tile_vis <= OTT_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 4; ++t) {
                const int c0 = t << 7;
                const int left = n_tile_vis - c0;
                ushort128 ord_v = z16;
                if (left > 0) {
                    const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 sa = (a0 + a1) + (a2 + a3);
                    const ushort128 raw = *((const ushort128*)&sa);
                    const ushort128 pos_u = v_u16_sel_geq_u16_b(raw, (unsigned short)0x8000u, z16, raw);
                    ord_v = pos_u | sgn_bit;
                    if (left < 128) {
                        ord_v = v_u16_sel_less_u16_b(lane_u16, (unsigned short)left, ord_v, z16);
                    }
                }
                v_u16_st_tnsr((int5){k_off + c0, r, 0, 0, 0}, cand_ord, ord_v);

                const int64 loc_lo = lane_i + c0;
                const int64 loc_hi = loc_lo + 64;
                v_i32_st_tnsr((int5){k_off + c0,      r, 0, 0, 0}, cand_ids,
                              v_i32_sel_less_i32_b(loc_lo, n_tile_vis, loc_lo + b0, (int64)-1));
                v_i32_st_tnsr((int5){k_off + c0 + 64, r, 0, 0, 0}, cand_ids,
                              v_i32_sel_less_i32_b(loc_hi, n_tile_vis, loc_hi + b0, (int64)-1));
            }
            continue;
        }

        // ---- General Sparse Path: 512 < n_tile_vis <= 16,384 ----
        const int n_tiles = (n_tile_vis + 127) >> 7;
        const int full_tiles = n_tile_vis >> 7;
        const int rem = n_tile_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // Pass 0: 2-Tile Pure-BF16 ReLU-4H-Sum -> 32 KiB VLM + 7-Threshold Top-3-Bit Bracket
        short128 b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        int t = 0;
        #pragma clang loop unroll(disable)
        for (; t + 1 < full_tiles; t += 2) {
            const int c0 = t << 7, c1 = c0 + 128;
            const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 f0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 0, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 f1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 1, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 f2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 2, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 f3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 3, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 sa = (a0 + a1) + (a2 + a3);
            const bfloat128 sb = (f0 + f1) + (f2 + f3);
            const ushort128 ra = *((const ushort128*)&sa);
            const ushort128 rb = *((const ushort128*)&sb);
            const ushort128 ua = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
            const ushort128 ub = v_u16_sel_geq_u16_b(rb, (unsigned short)0x8000u, z16, rb);
            ott_sc[t + 0] = ua;
            ott_sc[t + 1] = ub;
            b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(ua, (unsigned short)0x1000u), 0);
            b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(ua, (unsigned short)0x2000u), 0);
            b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(ua, (unsigned short)0x3000u), 0);
            b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(ua, (unsigned short)0x4000u), 0);
            b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(ua, (unsigned short)0x5000u), 0);
            b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(ua, (unsigned short)0x6000u), 0);
            b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(ua, (unsigned short)0x7000u), 0);
            b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(ub, (unsigned short)0x1000u), 0);
            b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(ub, (unsigned short)0x2000u), 0);
            b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(ub, (unsigned short)0x3000u), 0);
            b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(ub, (unsigned short)0x4000u), 0);
            b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(ub, (unsigned short)0x5000u), 0);
            b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(ub, (unsigned short)0x6000u), 0);
            b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(ub, (unsigned short)0x7000u), 0);
        }
        #pragma clang loop unroll(disable)
        for (; t < n_tiles; ++t) {
            const int c0 = t << 7;
            const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 sa = (a0 + a1) + (a2 + a3);
            const ushort128 ra = *((const ushort128*)&sa);
            const ushort128 ua = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
            ott_sc[t] = ua;
            bool128 p1 = v_u16_cmp_geq_b(ua, (unsigned short)0x1000u);
            bool128 p2 = v_u16_cmp_geq_b(ua, (unsigned short)0x2000u);
            bool128 p3 = v_u16_cmp_geq_b(ua, (unsigned short)0x3000u);
            bool128 p4 = v_u16_cmp_geq_b(ua, (unsigned short)0x4000u);
            bool128 p5 = v_u16_cmp_geq_b(ua, (unsigned short)0x5000u);
            bool128 p6 = v_u16_cmp_geq_b(ua, (unsigned short)0x6000u);
            bool128 p7 = v_u16_cmp_geq_b(ua, (unsigned short)0x7000u);
            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; p4 &= rem_ok; p5 &= rem_ok; p6 &= rem_ok; p7 &= rem_ok; }
            b1 = v_i16_add_vb(b1, 1, 0, b1, p1, 0); b2 = v_i16_add_vb(b2, 1, 0, b2, p2, 0);
            b3 = v_i16_add_vb(b3, 1, 0, b3, p3, 0); b4 = v_i16_add_vb(b4, 1, 0, b4, p4, 0);
            b5 = v_i16_add_vb(b5, 1, 0, b5, p5, 0); b6 = v_i16_add_vb(b6, 1, 0, b6, p6, 0);
            b7 = v_i16_add_vb(b7, 1, 0, b7, p7, 0);
        }

        const int128 w1 = convert_short128_to_int128(b1, 0), w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0), w4 = convert_short128_to_int128(b4, 0);
        const int128 w5 = convert_short128_to_int128(b5, 0), w6 = convert_short128_to_int128(b6, 0);
        const int128 w7 = convert_short128_to_int128(b7, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        int64 s4 = w4.v1 + w4.v2, s5 = w5.v1 + w5.v2, s6 = w6.v1 + w6.v2;
        int64 s7 = w7.v1 + w7.v2;
        OTT_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        OTT_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
        OTT_SUM_BCAST1(s7, sh4, sh2, sh1);

        uint64 th_u = 0u;
        int64 hi_cnt = s1;
        {
            const bool64 g1 = v_i32_cmp_geq_b(s1, target_v);
            th_u = v_u32_mov_vb((uint64)0x1000u, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(s2,       0, hi_cnt, g1, 0);
            const bool64 g2 = v_i32_cmp_geq_b(s2, target_v);
            th_u = v_u32_mov_vb((uint64)0x2000u, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(s3,       0, hi_cnt, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(s3, target_v);
            th_u = v_u32_mov_vb((uint64)0x3000u, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(s4,       0, hi_cnt, g3, 0);
            const bool64 g4 = v_i32_cmp_geq_b(s4, target_v);
            th_u = v_u32_mov_vb((uint64)0x4000u, 0, th_u, g4, 0); hi_cnt = v_i32_mov_vb(s5,       0, hi_cnt, g4, 0);
            const bool64 g5 = v_i32_cmp_geq_b(s5, target_v);
            th_u = v_u32_mov_vb((uint64)0x5000u, 0, th_u, g5, 0); hi_cnt = v_i32_mov_vb(s6,       0, hi_cnt, g5, 0);
            const bool64 g6 = v_i32_cmp_geq_b(s6, target_v);
            th_u = v_u32_mov_vb((uint64)0x6000u, 0, th_u, g6, 0); hi_cnt = v_i32_mov_vb(s7,       0, hi_cnt, g6, 0);
            const bool64 g7 = v_i32_cmp_geq_b(s7, target_v);
            th_u = v_u32_mov_vb((uint64)0x7000u, 0, th_u, g7, 0); hi_cnt = v_i32_mov_vb((int64)0, 0, hi_cnt, g7, 0);
        }

        // Pass 1: 6x 4-Tile-Unrolled Dual-Acc Exact Radix-4 (`shift=10..0`) with FREE `hi_cnt`!
        #pragma clang loop unroll(disable)
        for (int shift = 10; shift >= 0; shift -= 2) {
            const uint64 t1_32 = th_u | ((uint64)1u << shift);
            const uint64 t2_32 = th_u | ((uint64)2u << shift);
            const uint64 t3_32 = th_u | ((uint64)3u << shift);
            const uint64 t1_d = t1_32 | (t1_32 << 16);
            const uint64 t2_d = t2_32 | (t2_32 << 16);
            const uint64 t3_d = t3_32 | (t3_32 << 16);
            const ushort128 tr1 = *((const ushort128*)&t1_d);
            const ushort128 tr2 = *((const ushort128*)&t2_d);
            const ushort128 tr3 = *((const ushort128*)&t3_d);

            short128 c1a = 0, c2a = 0, c3a = 0;
            short128 c1b = 0, c2b = 0, c3b = 0;
            int tile = 0;
            #pragma clang loop unroll(disable)
            for (; tile + 3 < full_tiles; tile += 4) {
                const ushort128 k0 = ott_sc[tile + 0], k1 = ott_sc[tile + 1];
                const ushort128 k2 = ott_sc[tile + 2], k3 = ott_sc[tile + 3];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k1, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k1, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k1, tr3), 0);
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k2, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k2, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k2, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k3, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k3, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k3, tr3), 0);
            }
            #pragma clang loop unroll(disable)
            for (; tile < full_tiles; ++tile) {
                const ushort128 k = ott_sc[tile];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            if (rem) {
                const ushort128 k = ott_sc[full_tiles];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1) & rem_ok, 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2) & rem_ok, 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3) & rem_ok, 0);
            }
            const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
            const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
            const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
            int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
            OTT_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

            const int64 prev_hi = hi_cnt;
            hi_cnt = rs1;
            const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
            th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
            const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
            th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
            th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
        }

        const uint64 th_d = th_u | (th_u << 16);
        const ushort128 th16 = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

        // Pass 2: Exact-Take + Hardware Squeeze `cand_ids` + Pure-VRF 7-Step Compaction & Append `cand_ord`!
        const int sid = sqz_id++ & 3;
        const int5 dst_ids = (int5){k_off, r, 0, 0, 0};
        if (sid == 0)      reset_sqz_cntr(0, 0);
        else if (sid == 1) reset_sqz_cntr(1, 0);
        else if (sid == 2) reset_sqz_cntr(2, 0);
        else               reset_sqz_cntr(3, 0);

        ushort128 out0 = z16, out1 = z16, out2 = z16, out3 = z16;
        ushort128 out_cnt = z16;

        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const ushort128 u = ott_sc[ti];
            bool128 igt = v_u16_cmp_grt_b(u, th16);
            bool128 ieq = v_u16_cmp_eq_b(u, th16);
            if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }

            const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
            ushort128 ps_eq, tot_eq;
            OTT_PREFIX128(eqc, ps_eq, tot_eq);
            const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps_eq, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, tot_eq, rem_eq_v - tot_eq, z16);

            // 1. Hardware squeeze-store exact surviving global block IDs `b0 + local` -> `cand_ids`!
            const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
            const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
            const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
            const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
            const int64 g_lo = lane_i + (b0 + (ti << 7));
            const int64 g_hi = g_lo + 64;
            if (sid == 0) {
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 0, g_lo, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 0, g_hi, 0, bhi, 0);
            } else if (sid == 1) {
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 1, g_lo, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 1, g_hi, 0, bhi, 0);
            } else if (sid == 2) {
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 2, g_lo, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 2, g_hi, 0, bhi, 0);
            } else {
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 3, g_lo, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst_ids, cand_ids, 3, g_hi, 0, bhi, 0);
            }

            // 2. Zero-branch pure-VRF 7-step collision-free Blelloch compaction of `ord = u | 0x8000u` under `tk`!
            // Active status is encoded directly in `val != 0` (since valid ord >= 0x8000u > 0u)!
            const ushort128 tkc = v_u16_mov_vb((ushort128)1u, 0, z16, tk, 0);
            ushort128 ps_tk, tot_tk;
            OTT_PREFIX128(tkc, ps_tk, tot_tk);

            ushort128 val = v_u16_mov_vb(u | sgn_bit, 0, z16, tk, 0);
            ushort128 shf = lane_u16 - ps_tk;

            OTT_CMP_STEP(val, shf, ott_rol_small(val, rl1, lt15, is_g0, z16), ott_rol_small(shf, rl1, lt15, is_g0, z16),  1u, 1);
            OTT_CMP_STEP(val, shf, ott_rol_small(val, rl2, lt14, is_g0, z16), ott_rol_small(shf, rl2, lt14, is_g0, z16),  2u, 1);
            OTT_CMP_STEP(val, shf, ott_rol_small(val, rl4, lt12, is_g0, z16), ott_rol_small(shf, rl4, lt12, is_g0, z16),  4u, 1);
            OTT_CMP_STEP(val, shf, ott_rol_small(val, rl8, lt8,  is_g0, z16), ott_rol_small(shf, rl8, lt8,  is_g0, z16),  8u, 1);
            OTT_CMP_STEP(val, shf, ott_rol16(val, is_g0, z16),                ott_rol16(shf, is_g0, z16),                16u, 1);
            OTT_CMP_STEP(val, shf, OTT_DG_U16(val, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), z16),
                                   OTT_DG_U16(shf, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), z16),                                  32u, 1);
            OTT_CMP_STEP(val, shf, OTT_DG_U16(val, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), z16),
                                   OTT_DG_U16(shf, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), z16),                                  64u, 0);

            // 3. Zero-branch cyclic right-rotate compacted `val` by `cur_pos = out_cnt & 127`!
            const ushort128 cur_pos = out_cnt & (unsigned short)127u;
            const ushort128 r_amt   = ((unsigned short)128u - cur_pos) & (unsigned short)127u;
            ushort128 rvec = val;
            rvec = v_u16_mov_vb(ott_rol_small(rvec, rl1, lt15, is_g0, z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)1u,  (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(ott_rol_small(rvec, rl2, lt14, is_g0, z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)2u,  (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(ott_rol_small(rvec, rl4, lt12, is_g0, z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)4u,  (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(ott_rol_small(rvec, rl8, lt8,  is_g0, z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)8u,  (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(ott_rol16(rvec, is_g0, z16),                0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)16u, (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(OTT_DG_U16(rvec, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)32u, (unsigned short)0u), 0);
            rvec = v_u16_mov_vb(OTT_DG_U16(rvec, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), z16), 0, rvec, v_u16_cmp_neq_b(r_amt & (unsigned short)64u, (unsigned short)0u), 0);

            // 4. Merge rotated lanes into 4 VRF buckets `out0..out3` (zero branches, zero V->S!)
            const ushort128 end_pos = cur_pos + tot_tk;
            const bool128 in_b0 = v_u16_cmp_geq_b(lane_u16, cur_pos) & v_u16_cmp_less_b(lane_u16, end_pos);
            const bool128 in_b1 = v_u16_cmp_less_b(lane_u16 + (unsigned short)128u, end_pos);
            const ushort128 b0_idx = out_cnt >> 7;
            const ushort128 b1_idx = b0_idx + (unsigned short)1u;
            out0 = v_u16_mov_vb(rvec, 0, out0, (in_b0 & v_u16_cmp_eq_b(b0_idx, (unsigned short)0u))
                                             | (in_b1 & v_u16_cmp_eq_b(b1_idx, (unsigned short)0u)), 0);
            out1 = v_u16_mov_vb(rvec, 0, out1, (in_b0 & v_u16_cmp_eq_b(b0_idx, (unsigned short)1u))
                                             | (in_b1 & v_u16_cmp_eq_b(b1_idx, (unsigned short)1u)), 0);
            out2 = v_u16_mov_vb(rvec, 0, out2, (in_b0 & v_u16_cmp_eq_b(b0_idx, (unsigned short)2u))
                                             | (in_b1 & v_u16_cmp_eq_b(b1_idx, (unsigned short)2u)), 0);
            out3 = v_u16_mov_vb(rvec, 0, out3, (in_b0 & v_u16_cmp_eq_b(b0_idx, (unsigned short)3u))
                                             | (in_b1 & v_u16_cmp_eq_b(b1_idx, (unsigned short)3u)), 0);
            out_cnt += tot_tk;
        }

        if (sid == 0)      v_i32_st_tnsr_sqz(dst_ids, cand_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
        else if (sid == 1) v_i32_st_tnsr_sqz(dst_ids, cand_ids, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        else if (sid == 2) v_i32_st_tnsr_sqz(dst_ids, cand_ids, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
        else               v_i32_st_tnsr_sqz(dst_ids, cand_ids, 3, (int64)0, SW_FLUSH, (bool256)0, 0);

        v_u16_st_tnsr((int5){k_off +   0, r, 0, 0, 0}, cand_ord, out0);
        v_u16_st_tnsr((int5){k_off + 128, r, 0, 0, 0}, cand_ord, out1);
        v_u16_st_tnsr((int5){k_off + 256, r, 0, 0, 0}, cand_ord, out2);
        v_u16_st_tnsr((int5){k_off + 384, r, 0, 0, 0}, cand_ord, out3);
    }
}
