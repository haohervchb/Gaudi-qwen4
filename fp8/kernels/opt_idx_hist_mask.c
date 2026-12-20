// SPDX-License-Identifier: Apache-2.0
// Prefill v5 100% Pure-VPU 1M-Capable Ascending-Window Block Bitmask Builder (`opt_idx_hist_mask.o`):
//   Converts strictly ascending `blk_ids [512, Bq]` + `positions [Bq]` -> exact `blk_mask [mask_words, Bq]`
//   for arbitrary `mask_words` up to 8,192 (1,048,576 tokens!).
//   - ZERO scalar `s_i32_ld_g` on `blk_ids` for `mask_words <= 256` (4K..32K): 8 coalesced 256B `v_i32_ld_tnsr_b`
//     loads + 5-step equal-word OR-coalesce + per-64-word zero-branch 6-step compact + 6-step scatter -> 256B `v_u32_st_tnsr`!
//   - For `mask_words > 256` (64K..1M fallback): 16 endpoint scalar hints skip empty 2,048-block windows & out-of-range
//     64-element blocks while keeping the full body 100% Pure-VPU!
//   - LUT-free (uses_hw_lut = 0), < 32 KiB .text, 4 KiB VLM.
//
// Tensors (3, dim 0 fastest):
//   0 blk_ids   I32 [512, Bq]         strictly ascending top-512 selected block IDs
//   1 positions I32 [Bq]              logical query positions
//   2 blk_mask  I32 [mask_words, Bq]  output exact 1-bit/block bitmask + partial tail block bit
// SRFs (0): none.
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int64  ohm_w[8];   // 2 KiB VLM: coalesced strictly ascending word indices (-1 = inactive)
__local__ uint64 ohm_b[8];   // 2 KiB VLM: coalesced 32-bit word bitmasks (0 = inactive)

#define OHM_SHUF_U32(X, MAP)                                                                         \
    (*((const uint64*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define OHM_ROL8_PAIR(A, B, OA, OB) do {                                                             \
    const uint64 sa__ = v_u32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 sb__ = v_u32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 na__ = v_u32_mov_dual_group_all_b(sa__, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);     \
    const uint64 nb__ = v_u32_mov_dual_group_all_b(sb__, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);     \
    (OA) = v_u32_mov_vb(sa__, 0, na__, is_g0_32, 0);                                                 \
    (OB) = v_u32_mov_vb(sb__, 0, nb__, is_g0_32, 0);                                                 \
} while (0)

#define OHM_ROL_SM_PAIR(A, B, MAP, LIM, OA, OB) do {                                                 \
    uint64 a8__, b8__;                                                                               \
    OHM_ROL8_PAIR((A), (B), a8__, b8__);                                                             \
    const uint64 fa0__ = OHM_SHUF_U32((A),  (MAP));                                                  \
    const uint64 fb0__ = OHM_SHUF_U32((B),  (MAP));                                                  \
    const uint64 fa1__ = OHM_SHUF_U32(a8__, (MAP));                                                  \
    const uint64 fb1__ = OHM_SHUF_U32(b8__, (MAP));                                                  \
    (OA) = v_u32_mov_vb(fa0__, 0, fa1__, (LIM), 0);                                                  \
    (OB) = v_u32_mov_vb(fb0__, 0, fb1__, (LIM), 0);                                                  \
} while (0)

#define OHM_ROR8_PAIR(A, B, OA, OB) do {                                                             \
    const uint64 sa__ = v_u32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 sb__ = v_u32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const uint64 pa__ = v_u32_mov_dual_group_all_b(sa__, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);     \
    const uint64 pb__ = v_u32_mov_dual_group_all_b(sb__, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);     \
    (OA) = v_u32_mov_vb(pa__, 0, sa__, is_g0_32, 0);                                                 \
    (OB) = v_u32_mov_vb(pb__, 0, sb__, is_g0_32, 0);                                                 \
} while (0)

#define OHM_ROR_SM_PAIR(A, B, MAP, LIM, OA, OB) do {                                                 \
    uint64 a8__, b8__;                                                                               \
    OHM_ROR8_PAIR((A), (B), a8__, b8__);                                                             \
    const uint64 fa0__ = OHM_SHUF_U32((A),  (MAP));                                                  \
    const uint64 fb0__ = OHM_SHUF_U32((B),  (MAP));                                                  \
    const uint64 fa1__ = OHM_SHUF_U32(a8__, (MAP));                                                  \
    const uint64 fb1__ = OHM_SHUF_U32(b8__, (MAP));                                                  \
    (OA) = v_u32_mov_vb(fa0__, 0, fa1__, (LIM), 0);                                                  \
    (OB) = v_u32_mov_vb(fb0__, 0, fb1__, (LIM), 0);                                                  \
} while (0)

static inline uint64 ohm_ror_1(uint64 x, uchar256 rr1, bool64 ge1, bool64 is_g0) {
    const uint64 sw = v_u32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, 0);
    const uint64 pv = v_u32_mov_dual_group_all_b(sw, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
    const uint64 x8 = v_u32_mov_vb(pv, 0, sw, is_g0, 0);
    return v_u32_mov_vb(OHM_SHUF_U32(x, rr1), 0, OHM_SHUF_U32(x8, rr1), ge1, 0);
}

#define OHM_PREFIX64(C_IN, EXC_OUT, TOT_OUT) do {                                                    \
    uint64 ps__ = (C_IN);                                                                            \
    ps__ = v_u32_add_vb(ps__, OHM_SHUF_U32(ps__, rr1_32), 0, ps__, ge1_32, 0);                       \
    ps__ = v_u32_add_vb(ps__, OHM_SHUF_U32(ps__, rr2_32), 0, ps__, ge2_32, 0);                       \
    ps__ = v_u32_add_vb(ps__, OHM_SHUF_U32(ps__, rr4_32), 0, ps__, ge4_32, 0);                       \
    const uint64 gtot__ = OHM_SHUF_U32(ps__, sh_b7_32);                                              \
    const uint64 gsw__  = v_u32_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                    \
    ps__ = v_u32_add_vb(ps__, gsw__, 0, ps__, is_g0_32, 1);                                          \
    uint64 dgt__ = gtot__ + gsw__;                                                                   \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z32);     \
    ps__  += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z32);          \
} while (0)

#define OHM_CMP64_UPD(VAL, SHF, VR, SR, KBIT, UPD_SHF) do {                                          \
    const bool64 stay__ = v_u32_cmp_neq_b((VAL), 0u) & v_u32_cmp_eq_b((SHF) & (KBIT), 0u);           \
    const bool64 pull__ = v_u32_cmp_neq_b((VR),  0u) & v_u32_cmp_neq_b((SR) & (KBIT), 0u);           \
    (VAL) = v_u32_mov_vb((VR), 0, v_u32_mov_vb((VAL), 0, z32, stay__, 0), pull__, 0);                \
    if (UPD_SHF) (SHF) = v_u32_mov_vb((SR), 0, (SHF), pull__, 0);                                    \
} while (0)

#define OHM_EXP64_UPD(VAL, RSHF, VL, SL, KBIT, UPD_SHF) do {                                         \
    const bool64 stay__ = v_u32_cmp_neq_b((VAL), 0u) & v_u32_cmp_eq_b((RSHF) & (KBIT), 0u);          \
    const bool64 pull__ = v_u32_cmp_neq_b((VL),  0u) & v_u32_cmp_neq_b((SL)  & (KBIT), 0u);          \
    (VAL) = v_u32_mov_vb((VL), 0, v_u32_mov_vb((VAL), 0, z32, stay__, 0), pull__, 0);                \
    if (UPD_SHF) (RSHF) = v_u32_mov_vb((SL), 0, (RSHF), pull__, 0);                                  \
} while (0)

static inline void ohm_st_mask64(tensor blk_mask, int r, int w0, int mask_words, uint64 v) {
    const int left = mask_words - w0;
    if (left <= 0) return;
    if (left >= 64) v_u32_st_tnsr((int5){w0, r, 0, 0, 0}, blk_mask, v);
    else            v_u32_st_tnsr_partial((int5){w0, r, 0, 0, 0}, blk_mask, v, left - 1, 0);
}

void main(tensor blk_ids, tensor positions, tensor blk_mask) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mask_words = get_dim_size(blk_mask, 0);
    const int max_blk    = mask_words << 5;
    const int use_bounds = (mask_words > 256) ? 1 : 0;

    const int64   lane_i   = (int64)V_LANE_ID_32;
    const uint64  lanes_u  = (uint64)lane_i;
    const uint64  l8_u     = lanes_u & 7u;
    const uint64  z32      = (uint64)0u;
    const uchar256 lane_1b = read_lane_id_1b_b();
    const uchar256 grp_b   = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 rr1_32  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 rr2_32  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 rr4_32  = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 rl1_32  = grp_b | ((lane_1b + (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 rl2_32  = grp_b | ((lane_1b + (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 rl4_32  = grp_b | ((lane_1b + (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh_b7_32 = grp_b | ((unsigned char)28u + (lane_1b & (unsigned char)3u));
    const bool64 is_g0_32  = v_u32_cmp_eq_b(lanes_u & 8u, 0u);
    const bool64 ge1_32    = v_u32_cmp_geq_b(l8_u, 1u);
    const bool64 ge2_32    = v_u32_cmp_geq_b(l8_u, 2u);
    const bool64 ge4_32    = v_u32_cmp_geq_b(l8_u, 4u);
    const bool64 lt7_32    = v_u32_cmp_less_b(l8_u, 7u);
    const bool64 lt6_32    = v_u32_cmp_less_b(l8_u, 6u);
    const bool64 lt4_32    = v_u32_cmp_less_b(l8_u, 4u);

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            #pragma clang loop unroll(disable)
            for (int w0 = 0; w0 < mask_words; w0 += 64) {
                ohm_st_mask64(blk_mask, r, w0, mask_words, z32);
            }
            continue;
        }
        const int total_toks = pos + 1;
        const int n_vis      = total_toks >> 2;
        const int tail_cnt   = total_toks & 3;

        if (n_vis <= 512) {
            const int active_blks = n_vis + (tail_cnt > 0 ? 1 : 0);
            #pragma clang loop unroll(disable)
            for (int w0 = 0; w0 < mask_words; w0 += 64) {
                const int64 rem_b = active_blks - ((lane_i + w0) << 5);
                const uint64 sh_m = ((uint64)1u << (uint64)v_i32_min_b(v_i32_max_b(rem_b, (int64)0), (int64)31)) - 1u;
                uint64 bits = v_u32_sel_grt_i32_b(rem_b, (int64)0, sh_m, z32);
                bits = v_u32_sel_geq_i32_b(rem_b, (int64)32, (uint64)0xffffffffu, bits);
                ohm_st_mask64(blk_mask, r, w0, mask_words, bits);
            }
            continue;
        }

        // Step 1: 8 coalesced 256B vector loads + 5-step equal-word OR-coalesce (ZERO scalar reads for <=32K!)
        int j_lo[8], j_hi[8];
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
            const int64 bid = v_i32_ld_tnsr_b((int5){j << 6, r, 0, 0, 0}, blk_ids);
            if (use_bounds) {
                const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){(j << 6),      r, 0, 0, 0}, blk_ids));
                const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){(j << 6) + 63, r, 0, 0, 0}, blk_ids));
                j_lo[j] = (b0 >= 0) ? (b0 >> 5) : mask_words;
                j_hi[j] = (b1 >= 0) ? (b1 >> 5) : -1;
            }
            const bool64 ok = v_i32_cmp_geq_b(bid, 0) & v_i32_cmp_less_b(bid, max_blk);
            uint64 wv = (uint64)v_i32_mov_vb(bid >> 5, 0, (int64)-1, ok, 0);
            uint64 bv = v_u32_mov_vb((uint64)1u << (uint64)(bid & 31), 0, z32, ok, 0);
            #pragma clang loop unroll(disable)
            for (int st = 0; st < 5; ++st) {
                uint64 wr, br;
                if (st < 3) {
                    const uchar256 mp = (st == 0) ? rl1_32 : ((st == 1) ? rl2_32 : rl4_32);
                    const bool64   lm = (st == 0) ? lt7_32 : ((st == 1) ? lt6_32 : lt4_32);
                    OHM_ROL_SM_PAIR(wv, bv, mp, lm, wr, br);
                } else if (st == 3) {
                    OHM_ROL8_PAIR(wv, bv, wr, br);
                } else {
                    wr = v_u32_mov_dual_group_all_b(wv, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                    br = v_u32_mov_dual_group_all_b(bv, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                }
                const bool64 same = v_i32_cmp_less_b(lane_i, 64 - (1 << st))
                                  & v_i32_cmp_geq_b((int64)wv, 0) & v_i32_cmp_eq_b((int64)wv, (int64)wr);
                bv = v_u32_or_vb(bv, br, 0, bv, same, 0);
            }
            const int64 w_prev = (int64)ohm_ror_1(wv, rr1_32, ge1_32, is_g0_32);
            const bool64 is_head = v_i32_cmp_geq_b((int64)wv, 0)
                                 & (v_i32_cmp_eq_b(lane_i, 0) | v_i32_cmp_neq_b((int64)wv, w_prev));
            ohm_w[j] = v_i32_mov_vb((int64)wv, 0, (int64)-1, is_head, 0);
            ohm_b[j] = v_u32_mov_vb(bv,        0, z32,       is_head, 0);
        }

        // Step 2: Per 64-word (256B) chunk `wb`: interleaved zero-branch 6-step compact + 6-step scatter -> `v_u32_st_tnsr`!
        const int tail_w = n_vis >> 5;
        const unsigned int tail_bit = 1u << (unsigned int)(n_vis & 31);
        #pragma clang loop unroll(disable)
        for (int wb = 0; wb < mask_words; wb += 64) {
            uint64 mv = z32;
            if (tail_cnt > 0 && tail_w >= wb && tail_w < wb + 64 && tail_w < mask_words) {
                mv = v_u32_sel_eq_u32_b(lanes_u, (unsigned int)(tail_w - wb), (uint64)tail_bit, mv);
            }
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 8; ++j) {
                if (use_bounds && (j_hi[j] < wb || j_lo[j] >= wb + 64)) continue;
                const int64 wv = ohm_w[j];
                const bool64 in_c = v_i32_cmp_geq_b(wv, wb) & v_i32_cmp_less_b(wv, wb + 64);
                const uint64 in_u = v_u32_mov_vb((uint64)1u, 0, z32, in_c, 0);
                uint64 ps64, tot64;
                OHM_PREFIX64(in_u, ps64, tot64);
                (void)tot64;

                uint64 bv  = v_u32_mov_vb(ohm_b[j], 0, z32, in_c, 0);
                uint64 pck = ((uint64)(wv - wb) << 6) | (lanes_u - ps64);
                uint64 vr, sr;

                OHM_ROL_SM_PAIR(bv, pck, rl1_32, lt7_32, vr, sr); OHM_CMP64_UPD(bv, pck, vr, sr,  1u, 1);
                OHM_ROL_SM_PAIR(bv, pck, rl2_32, lt6_32, vr, sr); OHM_CMP64_UPD(bv, pck, vr, sr,  2u, 1);
                OHM_ROL_SM_PAIR(bv, pck, rl4_32, lt4_32, vr, sr); OHM_CMP64_UPD(bv, pck, vr, sr,  4u, 1);
                OHM_ROL8_PAIR(bv, pck, vr, sr);                   OHM_CMP64_UPD(bv, pck, vr, sr,  8u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,  DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(pck, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
                OHM_CMP64_UPD(bv, pck, vr, sr, 16u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,  DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(pck, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                OHM_CMP64_UPD(bv, pck, vr, sr, 32u, 1);

                uint64 rshf = (pck >> 6) - lanes_u;
                vr = v_u32_mov_dual_group_all_b(bv,   DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(rshf, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
                OHM_EXP64_UPD(bv, rshf, vr, sr, 32u, 1);
                vr = v_u32_mov_dual_group_all_b(bv,   DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
                sr = v_u32_mov_dual_group_all_b(rshf, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, 0);
                OHM_EXP64_UPD(bv, rshf, vr, sr, 16u, 1);
                OHM_ROR8_PAIR(bv, rshf, vr, sr);                   OHM_EXP64_UPD(bv, rshf, vr, sr, 8u, 1);
                OHM_ROR_SM_PAIR(bv, rshf, rr4_32, ge4_32, vr, sr); OHM_EXP64_UPD(bv, rshf, vr, sr, 4u, 1);
                OHM_ROR_SM_PAIR(bv, rshf, rr2_32, ge2_32, vr, sr); OHM_EXP64_UPD(bv, rshf, vr, sr, 2u, 1);
                OHM_ROR_SM_PAIR(bv, rshf, rr1_32, ge1_32, vr, sr); OHM_EXP64_UPD(bv, rshf, vr, sr, 1u, 0);

                mv |= bv;
            }
            ohm_st_mask64(blk_mask, r, wb, mask_words, mv);
        }
    }
}
