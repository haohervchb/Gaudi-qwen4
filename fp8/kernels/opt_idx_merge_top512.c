// SPDX-License-Identifier: Apache-2.0
// Unlimited-Context (up to 1,048,576 = 1M tokens!) QSA Indexer Kernel 2:
//   Global Top-512 Merge across n_wtiles <= 16 tiles (n_cand <= 8,192) (`opt_idx_merge_top512.o`).
//
// 100% Pure-VPU Architecture (ZERO scalar global reads on cand_ord/cand_ids, ZERO scalar stores on blk_mask!):
//   - Unified Pure-VPU Radix-4 (`om_sc[64]` = 16 KiB VLM, shift=14..0, free `hi_cnt`) -> exact `(th16, rem_eq_v)`.
//   - Decode / IDs-only (`!write_mask && write_ids`): Hardware `v_i32_st_tnsr_sqz` straight into `blk_ids` (~15-21 us @ 256K-1M!).
//   - Prefill / Mask (`write_mask`, optional `write_ids`):
//       1) Pure-VRF 6-step Blelloch compaction + cyclic-ror append -> 8 VLM vectors of 512 ascending block IDs
//          (written straight to `blk_ids` via 8x 256B `v_i32_st_tnsr` iff `write_ids`).
//       2) 5-step segmented Hillis-Steele equal-word OR-coalesce (`d=1..16`) ONCE per vector -> strictly ascending words.
//       3) Per 64-word chunk `wb`: interleaved zero-branch 6-step left-compact + 6-step MSB->LSB scatter -> 256B `v_u32_st_tnsr`!
//   LUT-free (uses_hw_lut = 0), < 32 KiB .text, 20 KiB VLM (<= 80 KiB Large VLM), 0 B SLM.
//
// Tensors (6, dim 0 fastest):
//   0 cand_ord  U16 [n_cand, Bq]      order-preserving u16 scores (multiple of 512, <= 8192; 0x0000 = padding)
//   1 cand_ids  I32 [n_cand, Bq]      strictly ascending global block IDs (-1 = padding)
//   2 positions I32 [Bq]              logical query positions
//   3 blk_ids   I32 [512, Bq]         selected compressed block IDs (written iff flags & 2)
//   4 sel_lens  I32 [Bq]              valid selected token count per row (<= 2051)
//   5 blk_mask  I32 [mask_words, Bq]  1-bit/block bitmask + tail bit (written iff flags & 1)
// SRFs (1):
//   S0 int flags  (bit 0: write_mask, bit 1: write_ids)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OM_MAX_TILES 64   // 64 * 128 = 8,192 candidates = 16 tiles = 1,048,576 tokens!
#define OM_K_BLK     512

__local__ ushort128 om_sc[OM_MAX_TILES];  // 16 KiB VLM (candidate ord_u16 cache)
__local__ int64     om_w[8];              //  2 KiB VLM (coalesced strictly ascending word indices, -1 = inactive)
__local__ uint64    om_b[8];              //  2 KiB VLM (coalesced 32-bit word bitmasks, 0 = inactive)

#define OM_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                \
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

#define OM_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                        \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define OM_SHUF_U16(X, MAP)                                                                          \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))
#define OM_SHUF_U32(X, MAP)                                                                          \
    (*((const uint64*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

// Interleaved pair cyclic left-rotate (`K in {1, 2, 4, 8, 16, 32}`) & right-rotate: hides 4-cycle VPU RAW latency!
#define OM_ROL8_PAIR(A, B, OA, OB) do {                                                              \
    const uint64 sa__ = v_u32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 sb__ = v_u32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 na__ = v_u32_mov_dual_group_all_b(sa__, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);     \
    const uint64 nb__ = v_u32_mov_dual_group_all_b(sb__, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);     \
    (OA) = v_u32_mov_vb(sa__, 0, na__, is_g0_32, 0);                                                 \
    (OB) = v_u32_mov_vb(sb__, 0, nb__, is_g0_32, 0);                                                 \
} while (0)

#define OM_ROL_SM_PAIR(A, B, MAP, LIM, OA, OB) do {                                                  \
    uint64 a8__, b8__;                                                                               \
    OM_ROL8_PAIR((A), (B), a8__, b8__);                                                              \
    const uint64 fa0__ = OM_SHUF_U32((A),  (MAP));                                                   \
    const uint64 fb0__ = OM_SHUF_U32((B),  (MAP));                                                   \
    const uint64 fa1__ = OM_SHUF_U32(a8__, (MAP));                                                   \
    const uint64 fb1__ = OM_SHUF_U32(b8__, (MAP));                                                   \
    (OA) = v_u32_mov_vb(fa0__, 0, fa1__, (LIM), 0);                                                  \
    (OB) = v_u32_mov_vb(fb0__, 0, fb1__, (LIM), 0);                                                  \
} while (0)

#define OM_ROR8_PAIR(A, B, OA, OB) do {                                                              \
    const uint64 sa__ = v_u32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 sb__ = v_u32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 pa__ = v_u32_mov_dual_group_all_b(sa__, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);     \
    const uint64 pb__ = v_u32_mov_dual_group_all_b(sb__, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);     \
    (OA) = v_u32_mov_vb(pa__, 0, sa__, is_g0_32, 0);                                                 \
    (OB) = v_u32_mov_vb(pb__, 0, sb__, is_g0_32, 0);                                                 \
} while (0)

#define OM_ROR_SM_PAIR(A, B, MAP, LIM, OA, OB) do {                                                  \
    uint64 a8__, b8__;                                                                               \
    OM_ROR8_PAIR((A), (B), a8__, b8__);                                                              \
    const uint64 fa0__ = OM_SHUF_U32((A),  (MAP));                                                   \
    const uint64 fb0__ = OM_SHUF_U32((B),  (MAP));                                                   \
    const uint64 fa1__ = OM_SHUF_U32(a8__, (MAP));                                                   \
    const uint64 fb1__ = OM_SHUF_U32(b8__, (MAP));                                                   \
    (OA) = v_u32_mov_vb(fa0__, 0, fa1__, (LIM), 0);                                                  \
    (OB) = v_u32_mov_vb(fb0__, 0, fb1__, (LIM), 0);                                                  \
} while (0)

// Single-vector cyclic right-rotate by step `st in 0..5` (used in Step B1 append + Step B2 head detect).
static inline uint64 om_ror8_1(uint64 x, bool64 is_g0) {
    const uint64 sw = v_u32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, 0);
    const uint64 pv = v_u32_mov_dual_group_all_b(sw, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
    return v_u32_mov_vb(pv, 0, sw, is_g0, 0);
}
static inline uint64 om_ror_sm_1(uint64 x, uchar256 rr_k, bool64 ge_lim, bool64 is_g0) {
    const uint64 x8 = om_ror8_1(x, is_g0);
    return v_u32_mov_vb(OM_SHUF_U32(x, rr_k), 0, OM_SHUF_U32(x8, rr_k), ge_lim, 0);
}

// 64-lane inclusive->exclusive prefix sum of a 0/1 uint64 vector.
#define OM_PREFIX64(C_IN, EXC_OUT, TOT_OUT) do {                                                     \
    uint64 ps__ = (C_IN);                                                                            \
    ps__ = v_u32_add_vb(ps__, OM_SHUF_U32(ps__, rr1_32), 0, ps__, ge1_32, 0);                        \
    ps__ = v_u32_add_vb(ps__, OM_SHUF_U32(ps__, rr2_32), 0, ps__, ge2_32, 0);                        \
    ps__ = v_u32_add_vb(ps__, OM_SHUF_U32(ps__, rr4_32), 0, ps__, ge4_32, 0);                        \
    const uint64 gtot__ = OM_SHUF_U32(ps__, sh_b7_32);                                               \
    const uint64 gsw__  = v_u32_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                    \
    ps__ = v_u32_add_vb(ps__, gsw__, 0, ps__, is_g0_32, 1);                                          \
    uint64 dgt__ = gtot__ + gsw__;                                                                   \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z32);     \
    ps__  += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z32);          \
} while (0)

// Interleaved 64-lane left-compaction step (active encoded as VAL != 0u).
#define OM_CMP64_UPD(VAL, SHF, VR, SR, KBIT, UPD_SHF) do {                                           \
    const bool64 stay__ = v_u32_cmp_neq_b((VAL), 0u) & v_u32_cmp_eq_b((SHF) & (KBIT), 0u);           \
    const bool64 pull__ = v_u32_cmp_neq_b((VR),  0u) & v_u32_cmp_neq_b((SR) & (KBIT), 0u);           \
    (VAL) = v_u32_mov_vb((VR), 0, v_u32_mov_vb((VAL), 0, z32, stay__, 0), pull__, 0);                \
    if (UPD_SHF) (SHF) = v_u32_mov_vb((SR), 0, (SHF), pull__, 0);                                    \
} while (0)

// Interleaved 64-lane MSB->LSB right-expansion step (active encoded as VAL != 0u).
#define OM_EXP64_UPD(VAL, RSHF, VL, SL, KBIT, UPD_SHF) do {                                          \
    const bool64 stay__ = v_u32_cmp_neq_b((VAL), 0u) & v_u32_cmp_eq_b((RSHF) & (KBIT), 0u);          \
    const bool64 pull__ = v_u32_cmp_neq_b((VL),  0u) & v_u32_cmp_neq_b((SL)  & (KBIT), 0u);          \
    (VAL) = v_u32_mov_vb((VL), 0, v_u32_mov_vb((VAL), 0, z32, stay__, 0), pull__, 0);                \
    if (UPD_SHF) (RSHF) = v_u32_mov_vb((SL), 0, (RSHF), pull__, 0);                                  \
} while (0)

static inline void om_st_mask64(tensor blk_mask, int r, int w_base, int mask_words, uint64 v) {
    const int left = mask_words - w_base;
    if (left <= 0) return;
    if (left >= 64) {
        v_u32_st_tnsr((int5){w_base, r, 0, 0, 0}, blk_mask, v);
    } else {
        v_u32_st_tnsr_partial((int5){w_base, r, 0, 0, 0}, blk_mask, v, left - 1, 0);
    }
}

void main(tensor cand_ord, tensor cand_ids, tensor positions,
          tensor blk_ids, tensor sel_lens, tensor blk_mask,
          int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_mask = flags & 1;
    const int write_ids  = (flags >> 1) & 1;
    const int n_cand     = get_dim_size(cand_ord, 0);
    const int n_t        = ((n_cand >> 7) <= OM_MAX_TILES) ? (n_cand >> 7) : OM_MAX_TILES;  // mult of 4!
    const int mask_words = write_mask ? get_dim_size(blk_mask, 0) : 0;

    const int64 lane_i = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u = lanes_u & 7u;
    const uint64 z32 = (uint64)0u;
    const ushort128 z16 = (ushort128)0u;
    const int64 target_v = (int64)OM_K_BLK;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), 0);
            if (write_ids) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) {
                    v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, (int64)-1);
                }
            }
            if (write_mask) {
                #pragma clang loop unroll(disable)
                for (int wb = 0; wb < mask_words; wb += 64) {
                    om_st_mask64(blk_mask, r, wb, mask_words, z32);
                }
            }
            continue;
        }

        const int total_toks = pos + 1;
        const int n_vis = total_toks >> 2;
        const int tail_cnt = total_toks & 3;
        const int sel_len = (n_vis <= OM_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // ---- Fast Dense Path: n_vis <= 512 ----
        if (n_vis <= OM_K_BLK) {
            if (write_ids) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) {
                    const int64 bv = lane_i + k;
                    v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(bv, n_vis, bv, (int64)-1));
                }
            }
            if (write_mask) {
                const int active_blks = n_vis + (tail_cnt > 0 ? 1 : 0);
                #pragma clang loop unroll(disable)
                for (int wb = 0; wb < mask_words; wb += 64) {
                    const int64 rem_b = active_blks - ((lane_i + wb) << 5);
                    const uint64 sh_m = ((uint64)1u << (uint64)v_i32_min_b(v_i32_max_b(rem_b, (int64)0), (int64)31)) - 1u;
                    uint64 bits = v_u32_sel_grt_i32_b(rem_b, (int64)0, sh_m, z32);
                    bits = v_u32_sel_geq_i32_b(rem_b, (int64)32, (uint64)0xffffffffu, bits);
                    om_st_mask64(blk_mask, r, wb, mask_words, bits);
                }
            }
            continue;
        }

        if (!write_mask && !write_ids) continue;

        // ---- Unified Pure-VPU Radix-4 Threshold Finder (shift=14..0 in ONE loop, free `hi_cnt`!) ----
        uint64 th_u = 0u;
        int64 hi_cnt = 0;
        {
            const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 sh4 = *((const uchar256*)&sh4_u);
            const uchar256 sh2 = *((const uchar256*)&sh2_u);
            const uchar256 sh1 = *((const uchar256*)&sh1_u);

            #pragma clang loop unroll(disable)
            for (int shift = 14; shift >= 0; shift -= 2) {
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
                #pragma clang loop unroll(disable)
                for (int t = 0; t < n_t; t += 2) {
                    ushort128 k0, k1;
                    if (shift == 14) {
                        k0 = v_u16_ld_tnsr_b((int5){(t + 0) << 7, r, 0, 0, 0}, cand_ord);
                        k1 = v_u16_ld_tnsr_b((int5){(t + 1) << 7, r, 0, 0, 0}, cand_ord);
                        om_sc[t + 0] = k0; om_sc[t + 1] = k1;
                    } else {
                        k0 = om_sc[t + 0]; k1 = om_sc[t + 1];
                    }
                    c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                    c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                    c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                    c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k1, tr1), 0);
                    c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k1, tr2), 0);
                    c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k1, tr3), 0);
                }
                const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
                const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
                const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
                int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
                OM_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

                const int64 prev_hi = hi_cnt;
                hi_cnt = rs1;
                const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
                th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
                const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
                th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
                const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
                th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
            }
        }

        const uint64 th_d = th_u | (th_u << 16);
        const ushort128 th16 = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

        const uchar256 lane_1b = read_lane_id_1b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const uchar256 rr1_32 = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 rr2_32 = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 rr4_32 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 rl1_32 = grp_b | ((lane_1b + (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 rl2_32 = grp_b | ((lane_1b + (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 rl4_32 = grp_b | ((lane_1b + (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_b7_32 = grp_b | ((unsigned char)28u + (lane_1b & (unsigned char)3u));
        const bool64 is_g0_32 = v_u32_cmp_eq_b(lanes_u & 8u, 0u);
        const bool64 ge1_32 = v_u32_cmp_geq_b(l8_u, 1u);
        const bool64 ge2_32 = v_u32_cmp_geq_b(l8_u, 2u);
        const bool64 ge4_32 = v_u32_cmp_geq_b(l8_u, 4u);
        const bool64 lt7_32 = v_u32_cmp_less_b(l8_u, 7u);
        const bool64 lt6_32 = v_u32_cmp_less_b(l8_u, 6u);
        const bool64 lt4_32 = v_u32_cmp_less_b(l8_u, 4u);

        // ---- Pass 2: Single Unified `EXACT_TAKE` Loop (Decode sqz OR Prefill VRF Compact!) ----
        {
            const ushort128 lane_u16 = read_lane_id_2b_b();
            const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
            const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
            const bool128 ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
            const bool128 ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
            const bool128 ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
            const bool128 ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
            const uchar256 sr2 = grp_b | ((lane_1b - (unsigned char)2u) & (unsigned char)31u);
            const uchar256 sh_b15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));

            const int5 dst_blk = (int5){0, r, 0, 0, 0};
            uint64 out_cnt = z32;
            if (!write_mask) {
                reset_sqz_cntr(0, 0);
            } else {
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 8; ++j) om_w[j] = (int64)0;
            }

            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_t; ++t) {
                const ushort128 u = om_sc[t];
                const bool128 igt = v_u16_cmp_grt_b(u, th16);
                const bool128 ieq = v_u16_cmp_eq_b(u, th16);
                const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                ushort128 ps = eqc;
                ps = v_u16_add_vb(ps, OM_SHUF_U16(ps, sr2),    0, ps, ge1, 0);
                ps = v_u16_add_vb(ps, OM_SHUF_U16(ps, rr1_32), 0, ps, ge2, 0);
                ps = v_u16_add_vb(ps, OM_SHUF_U16(ps, rr2_32), 0, ps, ge4, 0);
                ps = v_u16_add_vb(ps, OM_SHUF_U16(ps, rr4_32), 0, ps, ge8, 0);
                const ushort128 gtot = OM_SHUF_U16(ps, sh_b15);
                const ushort128 gsw  = v_u16_mov_group_b(gtot, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps = v_u16_add_vb(ps, gsw, 0, ps, is_g0, 1);
                ushort128 dgt = gtot + gsw;
                dgt += OM_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                dgt += OM_DG_U16(dgt, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps = (ps + OM_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - eqc;
                const ushort128 toteq = OM_DG_U16(dgt, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps, rem_eq_v));
                rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq, rem_eq_v - toteq, z16);

                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const int base = t << 7;

                if (!write_mask) {
                    const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                    const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                    const int64 id_lo = v_i32_ld_tnsr_b((int5){base,      r, 0, 0, 0}, cand_ids);
                    const int64 id_hi = v_i32_ld_tnsr_b((int5){base + 64, r, 0, 0, 0}, cand_ids);
                    v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, id_lo, 0, blo, 0);
                    v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, id_hi, 0, bhi, 0);
                } else {
                    #pragma clang loop unroll(disable)
                    for (int h = 0; h < 2; ++h) {
                        const int64 ids = v_i32_ld_tnsr_b((int5){base + (h << 6), r, 0, 0, 0}, cand_ids);
                        const int64 mh = (h == 0) ? m32.v1 : m32.v2;
                        const bool64 act = v_i32_cmp_neq_b(mh, 0) & v_i32_cmp_geq_b(ids, 0);
                        const uint64 act_c = v_u32_mov_vb((uint64)1u, 0, z32, act, 0);
                        uint64 ps64, tot64;
                        OM_PREFIX64(act_c, ps64, tot64);

                        uint64 val = v_u32_mov_vb((uint64)(ids + 1), 0, z32, act, 0);
                        uint64 shf = lanes_u - ps64;
                        #pragma clang loop unroll(disable)
                        for (int st = 0; st < 6; ++st) {
                            uint64 vr, sr;
                            if (st < 3) {
                                const uchar256 mp = (st == 0) ? rl1_32 : ((st == 1) ? rl2_32 : rl4_32);
                                const bool64   lm = (st == 0) ? lt7_32 : ((st == 1) ? lt6_32 : lt4_32);
                                OM_ROL_SM_PAIR(val, shf, mp, lm, vr, sr);
                            } else if (st == 3) {
                                OM_ROL8_PAIR(val, shf, vr, sr);
                            } else if (st == 4) {
                                vr = v_u32_mov_dual_group_all_b(val, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                                sr = v_u32_mov_dual_group_all_b(shf, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                            } else {
                                vr = v_u32_mov_dual_group_all_b(val, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                                sr = v_u32_mov_dual_group_all_b(shf, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                            }
                            const unsigned int kbit = 1u << (unsigned int)st;
                            OM_CMP64_UPD(val, shf, vr, sr, kbit, 1);
                        }

                        const uint64 cur_pos = out_cnt & 63u;
                        uint64 rvec = val;
                        #pragma clang loop unroll(disable)
                        for (int st = 0; st < 6; ++st) {
                            uint64 rr;
                            if (st < 3) {
                                const uchar256 mp = (st == 0) ? rr1_32 : ((st == 1) ? rr2_32 : rr4_32);
                                const bool64   lm = (st == 0) ? ge1_32 : ((st == 1) ? ge2_32 : ge4_32);
                                rr = om_ror_sm_1(rvec, mp, lm, is_g0_32);
                            } else if (st == 3) {
                                rr = om_ror8_1(rvec, is_g0_32);
                            } else if (st == 4) {
                                rr = v_u32_mov_dual_group_all_b(rvec, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
                            } else {
                                rr = v_u32_mov_dual_group_all_b(rvec, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                            }
                            rvec = v_u32_mov_vb(rr, 0, rvec, v_u32_cmp_neq_b(cur_pos & (1u << (unsigned int)st), 0u), 0);
                        }

                        const uint64 end_pos = cur_pos + tot64;
                        const bool64 in_b0 = v_u32_cmp_geq_b(lanes_u, cur_pos) & v_u32_cmp_less_b(lanes_u, end_pos);
                        const bool64 in_b1 = v_u32_cmp_less_b(lanes_u + 64u, end_pos);
                        const uint64 b0i = out_cnt >> 6;
                        const uint64 b1i = b0i + 1u;
                        #pragma clang loop unroll(disable)
                        for (int j = 0; j < 8; ++j) {
                            const bool64 hit = (in_b0 & v_u32_cmp_eq_b(b0i, (unsigned int)j))
                                             | (in_b1 & v_u32_cmp_eq_b(b1i, (unsigned int)j));
                            om_w[j] = (int64)v_u32_mov_vb(rvec, 0, (uint64)om_w[j], hit, 0);
                        }
                        out_cnt += tot64;
                    }
                }
            }
            if (!write_mask) {
                v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
                continue;
            }
        }

        // Step B2: Convert `om_w` -> real IDs (write `blk_ids` iff `write_ids`) + 5-step equal-word OR-coalesce!
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
            const int64 bid = om_w[j] - 1;
            if (write_ids) {
                v_i32_st_tnsr((int5){j << 6, r, 0, 0, 0}, blk_ids, bid);
            }
            const bool64 ok = v_i32_cmp_geq_b(bid, 0);
            uint64 wv = (uint64)v_i32_mov_vb(bid >> 5, 0, (int64)-1, ok, 0);
            uint64 bv = v_u32_mov_vb((uint64)1u << (uint64)(bid & 31), 0, z32, ok, 0);
            #pragma clang loop unroll(disable)
            for (int st = 0; st < 5; ++st) {
                uint64 wr, br;
                if (st < 3) {
                    const uchar256 mp = (st == 0) ? rl1_32 : ((st == 1) ? rl2_32 : rl4_32);
                    const bool64   lm = (st == 0) ? lt7_32 : ((st == 1) ? lt6_32 : lt4_32);
                    OM_ROL_SM_PAIR(wv, bv, mp, lm, wr, br);
                } else if (st == 3) {
                    OM_ROL8_PAIR(wv, bv, wr, br);
                } else {
                    wr = v_u32_mov_dual_group_all_b(wv, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                    br = v_u32_mov_dual_group_all_b(bv, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                }
                const bool64 same = v_i32_cmp_less_b(lane_i, 64 - (1 << st))
                                  & v_i32_cmp_geq_b((int64)wv, 0) & v_i32_cmp_eq_b((int64)wv, (int64)wr);
                bv = v_u32_or_vb(bv, br, 0, bv, same, 0);
            }
            const int64 w_prev = (int64)om_ror_sm_1(wv, rr1_32, ge1_32, is_g0_32);
            const bool64 is_head = v_i32_cmp_geq_b((int64)wv, 0)
                                 & (v_i32_cmp_eq_b(lane_i, 0) | v_i32_cmp_neq_b((int64)wv, w_prev));
            om_w[j] = v_i32_mov_vb((int64)wv, 0, (int64)-1, is_head, 0);
            om_b[j] = v_u32_mov_vb(bv,        0, z32,       is_head, 0);
        }

        // Step B3: Per 64-word (256B) chunk `wb`: interleaved zero-branch 6-step compact + 6-step scatter -> `v_u32_st_tnsr`!
        const int tail_w = n_vis >> 5;
        const unsigned int tail_bit = 1u << (unsigned int)(n_vis & 31);
        #pragma clang loop unroll(disable)
        for (int wb = 0; wb < mask_words; wb += 64) {
            uint64 mv = z32;
            if (tail_cnt > 0 && tail_w >= wb && tail_w < wb + 64) {
                mv = v_u32_sel_eq_u32_b(lanes_u, (unsigned int)(tail_w - wb), (uint64)tail_bit, mv);
            }
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 8; ++j) {
                const int64 wv = om_w[j];
                const bool64 in_c = v_i32_cmp_geq_b(wv, wb) & v_i32_cmp_less_b(wv, wb + 64);
                const uint64 in_u = v_u32_mov_vb((uint64)1u, 0, z32, in_c, 0);
                uint64 ps64, tot64;
                OM_PREFIX64(in_u, ps64, tot64);
                (void)tot64;

                uint64 bv  = v_u32_mov_vb(om_b[j], 0, z32, in_c, 0);
                uint64 pck = ((uint64)(wv - wb) << 6) | (lanes_u - ps64);
                uint64 vr, sr;

                OM_ROL_SM_PAIR(bv, pck, rl1_32, lt7_32, vr, sr); OM_CMP64_UPD(bv, pck, vr, sr,  1u, 1);
                OM_ROL_SM_PAIR(bv, pck, rl2_32, lt6_32, vr, sr); OM_CMP64_UPD(bv, pck, vr, sr,  2u, 1);
                OM_ROL_SM_PAIR(bv, pck, rl4_32, lt4_32, vr, sr); OM_CMP64_UPD(bv, pck, vr, sr,  4u, 1);
                OM_ROL8_PAIR(bv, pck, vr, sr);                   OM_CMP64_UPD(bv, pck, vr, sr,  8u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,  DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(pck, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                OM_CMP64_UPD(bv, pck, vr, sr, 16u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,  DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(pck, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                OM_CMP64_UPD(bv, pck, vr, sr, 32u, 1);

                uint64 rshf = (pck >> 6) - lanes_u;
                vr = v_u32_mov_dual_group_all_b(bv,   DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(rshf, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                OM_EXP64_UPD(bv, rshf, vr, sr, 32u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,   DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(rshf, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
                OM_EXP64_UPD(bv, rshf, vr, sr, 16u, 1);
                OM_ROR8_PAIR(bv, rshf, vr, sr);                    OM_EXP64_UPD(bv, rshf, vr, sr, 8u, 1);
                OM_ROR_SM_PAIR(bv, rshf, rr4_32, ge4_32, vr, sr);  OM_EXP64_UPD(bv, rshf, vr, sr, 4u, 1);
                OM_ROR_SM_PAIR(bv, rshf, rr2_32, ge2_32, vr, sr);  OM_EXP64_UPD(bv, rshf, vr, sr, 2u, 1);
                OM_ROR_SM_PAIR(bv, rshf, rr1_32, ge1_32, vr, sr);  OM_EXP64_UPD(bv, rshf, vr, sr, 1u, 0);

                mv |= bv;
            }
            om_st_mask64(blk_mask, r, wb, mask_words, mv);
        }
    }
}
