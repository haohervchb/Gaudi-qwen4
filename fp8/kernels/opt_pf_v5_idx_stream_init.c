// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Zero-d_ord Streaming FP8 Indexer — Tile-0 Init & Single-Tile Direct Emitter (`opt_pf_v5_idx_stream_init.o`).
//
// Modes:
//   - Single-Tile mode (`flags & 1`, for L <= 4*W, e.g. 4K/16K/32K):
//       Computes exact ReLU-4H-sum -> 6-pass Radix-4 Top-512 in VLM -> emits strictly ascending `blk_ids[512, Bq]`
//       directly via hardware squeeze-store (`v_i32_st_tnsr_sqz`, 8 rotating counters) with ZERO `d_ord` and ZERO `blk_mask`!
//   - Multi-Tile Streaming Init mode (`!(flags & 1)`, for L up to 512K):
//       - If `n_vis <= 512` (when `b0 == 0`): emits final `blk_ids[512, Bq]` directly and sets `s_meta = {-1, 0, n_vis}`!
//       - If `n_tile_vis <= 512`: packs all valid `(score_u16 << 17) | (0x1FFFFu - blk_id)` -> `s_surv[0..n_tile_vis-1]`,
//         sets `s_meta = {n_tile_vis, 0, n_vis}` (supports arbitrary tile order including recency-first!).
//       - If `n_tile_vis > 512`: exact 6-pass Radix-4 Top-512 in VLM -> packs exact 512 winners into `s_surv[0..511, Bq]`
//         using zero-SW_LINEAR native `convert_ushort128_to_uint128(u, 0)` + 8 rotating squeeze counters,
//         sets `s_meta = {512, tau_u16, n_vis}`!
//
// Lossless 32-bit packing (up to 524,288 tokens = 131,072 blocks):
//   `packed = ((u32)score_u16 << 17) | (0x1FFFFu - blk_id)`
//   Higher `packed` <=> strictly better score, or equal score with strictly smaller `blk_id`!
//
// Tensors (5, dim 0 fastest):
//   0 dots_bf16 BF16 [W, 4, Bq]      MME FP8->BF16 dot products in SRAM (W <= 16384, multiple of 256)
//   1 positions I32  [Bq]            logical query positions (< 0 => invalid padding row)
//   2 s_surv    U32  [S_cap, Bq]     SRAM survivor bag (unused when flags & 1)
//   3 s_meta    I32  [64, Bq]        SRAM per-row state: [0]=cnt (-1=done), [1]=tau_u16, [2]=n_vis
//   4 blk_ids   I32  [512, Bq]       output block IDs (written iff (flags & 1) OR (b0 == 0 && n_vis <= 512))
// SRFs (2):
//   S0 int b0    (starting block index of this tile)
//   S1 int flags (bit 0: is_single_tile; bit 1: skip_inv_d)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5I_MAX_TILES 128  // 128 * 128 = 16,384 blocks (32 KiB VLM)
#define V5I_K_BLK     512

__local__ ushort128 v5i_sc[V5I_MAX_TILES];  // 32 KiB VLM (non-negative BF16 bits 0x0000..0x7F80)

#define V5I_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5I_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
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

#define V5I_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V5I_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V5I_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                   \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V5I_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5I_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5I_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5I_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                            \
    const ushort128 gtot__ = V5I_SHUF_U16(ps__, sh_b15);                                             \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V5I_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                  \
    dgt__ += V5I_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                  \
    ps__ += V5I_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                   \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V5I_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                               \
} while (0)

#define V5I_SQZ_RESET(SID) do { \
    if ((SID) == 0) reset_sqz_cntr(0, 0); \
    else if ((SID) == 1) reset_sqz_cntr(1, 0); \
    else if ((SID) == 2) reset_sqz_cntr(2, 0); \
    else reset_sqz_cntr(3, 0); \
} while (0)

#define V5I_SQZ_PAIR(SID, DST, TNSR, V0, B0, V1, B1) do { \
    if ((SID) == 0) { v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V1), 0, (B1), 0); } \
    else if ((SID) == 1) { v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V1), 0, (B1), 0); } \
    else if ((SID) == 2) { v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V1), 0, (B1), 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V1), 0, (B1), 0); } \
} while (0)

#define V5I_SQZ_FLUSH(SID, DST, TNSR) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)

static inline void v5i_write_meta(tensor s_meta, int r, int64 lane_i, int cnt, int64 tau_v, int n_vis) {
    int64 mv = tau_v;
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, (int64)cnt, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
    v_i32_st_tnsr((int5){0, r, 0, 0, 0}, s_meta, mv);
}

void main(tensor dots_bf16, tensor positions, tensor s_surv, tensor s_meta, tensor blk_ids,
          int b0, int flags) {
    if (!(flags & 2)) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_single = flags & 1;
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

    const ushort128 z16 = (ushort128)0u;
    const bfloat128 zbf = (bfloat128)0.0f;
    const int64 target_v = (int64)V5I_K_BLK;
    const uint64 lane_2x = lanes_u << 1;
    const uint64 max_id_u = (uint64)0x1FFFFu;

    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            if (is_single) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, (int64)-1);
            } else {
                v5i_write_meta(s_meta, r, lane_i, -1, (int64)0, 0);
            }
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= V5I_K_BLK) {
            // Fast Dense-Prefix shortcut (pos <= 2050): emit [0..n_vis-1] padded with -1 directly!
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const int64 idx = lane_i + k;
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1));
            }
            if (!is_single) {
                v5i_write_meta(s_meta, r, lane_i, -1, (int64)0, n_vis);
            }
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis <= 0) {
            if (!is_single) v5i_write_meta(s_meta, r, lane_i, 0, (int64)0, n_vis);
            continue;
        }
        if (n_tile_vis > W) n_tile_vis = W;

        // Multi-tile partial tile shortcut (e.g., Recency-First when last tile has <= 512 blocks)
        if (!is_single && n_tile_vis <= V5I_K_BLK) {
            const int n_t = (n_tile_vis + 127) >> 7;
            const int sid = sqz_id++ & 3;
            const int5 dst_s = (int5){0, r, 0, 0, 0};
            V5I_SQZ_RESET(sid);
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_t; ++t) {
                const int c0 = t << 7;
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 sa = (a0 + a1) + (a2 + a3);
                const ushort128 raw = *((const ushort128*)&sa);
                const ushort128 ua = v_u16_sel_geq_u16_b(raw, (unsigned short)0x8000u, z16, raw);
                const uint128 u32 = convert_ushort128_to_uint128(ua, 0);
                const uint64 loc_ev = lane_2x + (unsigned int)c0;
                const uint64 loc_od = loc_ev + 1u;
                const int64 pk_ev = as_int64((u32.v1 << 17) | (max_id_u - ((unsigned int)b0 + loc_ev)));
                const int64 pk_od = as_int64((u32.v2 << 17) | (max_id_u - ((unsigned int)b0 + loc_od)));
                const bool256 bev = v_i8_cmp_neq_b(as_char256(v_i32_sel_less_i32_b(as_int64(loc_ev), n_tile_vis, -1, 0)), (char256)0);
                const bool256 bod = v_i8_cmp_neq_b(as_char256(v_i32_sel_less_i32_b(as_int64(loc_od), n_tile_vis, -1, 0)), (char256)0);
                V5I_SQZ_PAIR(sid, dst_s, s_surv, pk_ev, bev, pk_od, bod);
            }
            V5I_SQZ_FLUSH(sid, dst_s, s_surv);
            v5i_write_meta(s_meta, r, lane_i, n_tile_vis, (int64)0, n_vis);
            continue;
        }

        // ---- General Exact Top-512 Path (512 < n_tile_vis <= 16,384) ----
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
            v5i_sc[t + 0] = ua;
            v5i_sc[t + 1] = ub;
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
            v5i_sc[t] = ua;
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
        V5I_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        V5I_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
        V5I_SUM_BCAST1(s7, sh4, sh2, sh1);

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

        // Pass 1: 6x 4-Tile-Unrolled Dual-Acc Exact Radix-4 (`shift=10..0`)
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
                const ushort128 k0 = v5i_sc[tile + 0], k1 = v5i_sc[tile + 1];
                const ushort128 k2 = v5i_sc[tile + 2], k3 = v5i_sc[tile + 3];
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
                const ushort128 k = v5i_sc[tile];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            if (rem) {
                const ushort128 k = v5i_sc[full_tiles];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1) & rem_ok, 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2) & rem_ok, 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3) & rem_ok, 0);
            }
            const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
            const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
            const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
            int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
            V5I_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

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

        // Pass 2: Hardware Squeeze Emit (either strictly-ascending `blk_ids` OR zero-SW_LINEAR packed `s_surv`)
        const int sid = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};
        V5I_SQZ_RESET(sid);

        if (is_single) {
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const ushort128 u = v5i_sc[ti];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                ushort128 ps_eq, tot_eq;
                V5I_PREFIX128(eqc, ps_eq, tot_eq);
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps_eq, rem_eq_v));
                rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, tot_eq, rem_eq_v - tot_eq, z16);

                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const int64 g_lo = lane_i + (b0 + (ti << 7));
                const int64 g_hi = g_lo + 64;
                V5I_SQZ_PAIR(sid, dst_r, blk_ids, g_lo, blo, g_hi, bhi);
            }
            V5I_SQZ_FLUSH(sid, dst_r, blk_ids);
        } else {
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const ushort128 u = v5i_sc[ti];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                ushort128 ps_eq, tot_eq;
                V5I_PREFIX128(eqc, ps_eq, tot_eq);
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps_eq, rem_eq_v));
                rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, tot_eq, rem_eq_v - tot_eq, z16);

                // Native 1-cycle widening (NO SW_LINEAR!): .v1 = even lanes, .v2 = odd lanes!
                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, 0);
                const uint128 u32 = convert_ushort128_to_uint128(u, 0);
                const bool256 bev = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 bod = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const uint64 g_ev = lane_2x + (unsigned int)(b0 + (ti << 7));
                const uint64 g_od = g_ev + 1u;
                const int64 pk_ev = as_int64((u32.v1 << 17) | (max_id_u - g_ev));
                const int64 pk_od = as_int64((u32.v2 << 17) | (max_id_u - g_od));
                V5I_SQZ_PAIR(sid, dst_r, s_surv, pk_ev, bev, pk_od, bod);
            }
            V5I_SQZ_FLUSH(sid, dst_r, s_surv);
            v5i_write_meta(s_meta, r, lane_i, V5I_K_BLK, as_int64(th_u), n_vis);
        }
    }
}
