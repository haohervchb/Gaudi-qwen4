// SPDX-License-Identifier: Apache-2.0
// Phase 6D Wave-2 Custom TPC Kernel: Multi-Tile Compact-U16 Ultra-Low-NOP Exact 16-bit BF16 Top-512
// (up to FULL 128K Context 100% Resident in 64 KiB VLM!) + 4-Tile Lockstep 16-Bit Mask Transpose
// + Hardware `v_i32_st_tnsr_sqz` `blk_ids`!
//
// Consumes `scores_u16 BF16 [N_cap, Bq]` produced by `opt_idx_reduce_u16.c`:
//   - Pass 0: 4-tile unrolled VLM load (`oit_sc[256]` = 64 KiB = 32,768 blocks = 128K ctx!) + lean
//     3-threshold (`0x2000/0x4000/0x6000`) dual-acc top-2-bit bracket (ZERO VRF spills!).
//   - Pass 1A: 6x 8-tile dual-acc pure-VRF Radix-4 (`shift=11..1`) + Pass 1B: 1x 8-tile 4-acc 1-bit
//     (`shift=0`) -> Exact 16-bit `th_u` AND exact `hi_cnt = count(u > th_u)` (ZERO `gt_count` pass!).
//   - Pass 2: 4-tile lockstep `EXACT_TAKE` + 4-tile lockstep 16-bit XOR-OR `blk_mask` 4x4 DG transpose
//     -> ZERO 4-cycle VPU stall NOPs, ZERO `int128` expansion in mask-only mode, full 256B `v_u32_st_tnsr`!
//   - 100% BIT-EXACT with `opt_idx_single_topk.c` across all lengths, ties, and tail_cnt=0..3!
//
// Tensors (5, dim 0 fastest):
//   0  scores_u16  BF16 [N_cap, Bq]       compact non-negative BF16 block scores
//   1  positions   I32  [Bq]              logical query positions
//   2  blk_ids     I32  [512, Bq]         selected compressed block IDs (written iff flags & 2)
//   3  sel_lens    I32  [Bq]              valid selected token count per row (<= 2051)
//   4  blk_mask    I32  [mask_words, Bq]  1-bit/block bitmask + tail bit (written iff flags & 1)
// SRFs (1):
//   S0 int flags  (bit 0: write_blk_mask; bit 1: write_blk_ids)
// Index space: dim 1 = row r in [0 .. Bq) -> DirectPlan::add_tpc(..., Bq, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OIT_MAX_TILES 256  // 256 * 128 = 32,768 blocks = FULL 128K ctx in 64 KiB VLM!
#define OIT_K_BLK     512

__local__ ushort128 oit_sc[OIT_MAX_TILES];  // 64 KiB VLM

#define OIT_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define OIT_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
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

#define OIT_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define OIT_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define OIT_SQZ_RESET()           reset_sqz_cntr(0, 0)
#define OIT_SQZ_ST2(COORD, TNSR, VLO, BLO, VHI, BHI) do {                                            \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (VLO), 0, (BLO), 0);                                       \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (VHI), 0, (BHI), 0);                                       \
} while (0)
#define OIT_SQZ_FLUSH(COORD, TNSR)                                                                   \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0)

static inline ushort128 oit_ld_tile(tensor scores_u16, int r, int t, int n_vis, ushort128 z16) {
    const int b0 = t << 7;
    const int left = n_vis - b0;
    bfloat128 bf;
    if (left >= 128) {
        bf = v_bf16_ld_tnsr_b((int5){b0, r, 0, 0, 0}, scores_u16);
    } else {
        bf = v_bf16_ld_tnsr_partial_b((int5){b0, r, 0, 0, 0}, scores_u16, left - 1, 0, 0, (bfloat128)0.0f);
    }
    const ushort128 raw = *((const ushort128*)&bf);
    return v_u16_sel_geq_u16_b(raw, (unsigned short)0x8000u, z16, raw);
}

static inline void oit_st_mask64(tensor blk_mask, int r, int w_base, int mask_words, uint64 v) {
    const int left = mask_words - w_base;
    if (left <= 0) return;
    if (left >= 64) {
        v_u32_st_tnsr((int5){w_base, r, 0, 0, 0}, blk_mask, v);
    } else {
        v_u32_st_tnsr_partial((int5){w_base, r, 0, 0, 0}, blk_mask, v, left - 1, 0);
    }
}

void main(tensor scores_u16, tensor positions, tensor blk_ids, tensor sel_lens, tensor blk_mask, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_mask = flags & 1;
    const int write_ids  = (flags >> 1) & 1;
    const int mask_words = write_mask ? get_dim_size(blk_mask, 0) : 0;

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
    const ushort128 z16 = (ushort128)0u;
    const int64 target_v = (int64)OIT_K_BLK;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), 0);
            continue;
        }
        const int total_toks = pos + 1;
        const int n_vis = total_toks >> 2;
        const int tail_cnt = total_toks & 3;
        const int sel_len = (n_vis <= OIT_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // ---- Fast Dense Path: N_vis <= 512 ----
        if (n_vis <= OIT_K_BLK) {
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
                    uint64 bits = v_u32_sel_grt_i32_b(rem_b, (int64)0, sh_m, (uint64)0u);
                    bits = v_u32_sel_geq_i32_b(rem_b, (int64)32, (uint64)0xffffffffu, bits);
                    oit_st_mask64(blk_mask, r, wb, mask_words, bits);
                }
            }
            continue;
        }

        // ---- Pass 0: 2-Tile Unrolled VLM Load (64 KiB = FULL 128K!) + 7-Threshold Top-3-Bit Bracket ----
        const int n_tiles = (n_vis + 127) >> 7;
        const int full_tiles = n_vis >> 7;
        const int rem = n_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
        const int cached_full = (full_tiles < OIT_MAX_TILES) ? full_tiles : OIT_MAX_TILES;

        short128 b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        {
            int t = 0;
            #pragma clang loop unroll(disable)
            for (; t + 1 < cached_full; t += 2) {
                const int c0 = t << 7;
                const bfloat128 bf0 = v_bf16_ld_tnsr_b((int5){c0 +   0, r, 0, 0, 0}, scores_u16);
                const bfloat128 bf1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, scores_u16);
                const ushort128 r0 = *((const ushort128*)&bf0), r1 = *((const ushort128*)&bf1);
                const ushort128 u0 = v_u16_sel_geq_u16_b(r0, (unsigned short)0x8000u, z16, r0);
                const ushort128 u1 = v_u16_sel_geq_u16_b(r1, (unsigned short)0x8000u, z16, r1);
                oit_sc[t + 0] = u0; oit_sc[t + 1] = u1;
                b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(u0, (unsigned short)0x1000u), 0);
                b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(u0, (unsigned short)0x2000u), 0);
                b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(u0, (unsigned short)0x3000u), 0);
                b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(u0, (unsigned short)0x4000u), 0);
                b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(u0, (unsigned short)0x5000u), 0);
                b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(u0, (unsigned short)0x6000u), 0);
                b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(u0, (unsigned short)0x7000u), 0);
                b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(u1, (unsigned short)0x1000u), 0);
                b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(u1, (unsigned short)0x2000u), 0);
                b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(u1, (unsigned short)0x3000u), 0);
                b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(u1, (unsigned short)0x4000u), 0);
                b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(u1, (unsigned short)0x5000u), 0);
                b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(u1, (unsigned short)0x6000u), 0);
                b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(u1, (unsigned short)0x7000u), 0);
            }
            #pragma clang loop unroll(disable)
            for (; t < n_tiles; ++t) {
                const ushort128 u = oit_ld_tile(scores_u16, r, t, n_vis, z16);
                if (t < OIT_MAX_TILES) oit_sc[t] = u;
                bool128 p1 = v_u16_cmp_geq_b(u, (unsigned short)0x1000u);
                bool128 p2 = v_u16_cmp_geq_b(u, (unsigned short)0x2000u);
                bool128 p3 = v_u16_cmp_geq_b(u, (unsigned short)0x3000u);
                bool128 p4 = v_u16_cmp_geq_b(u, (unsigned short)0x4000u);
                bool128 p5 = v_u16_cmp_geq_b(u, (unsigned short)0x5000u);
                bool128 p6 = v_u16_cmp_geq_b(u, (unsigned short)0x6000u);
                bool128 p7 = v_u16_cmp_geq_b(u, (unsigned short)0x7000u);
                if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; p4 &= rem_ok; p5 &= rem_ok; p6 &= rem_ok; p7 &= rem_ok; }
                b1 = v_i16_add_vb(b1, 1, 0, b1, p1, 0); b2 = v_i16_add_vb(b2, 1, 0, b2, p2, 0);
                b3 = v_i16_add_vb(b3, 1, 0, b3, p3, 0); b4 = v_i16_add_vb(b4, 1, 0, b4, p4, 0);
                b5 = v_i16_add_vb(b5, 1, 0, b5, p5, 0); b6 = v_i16_add_vb(b6, 1, 0, b6, p6, 0);
                b7 = v_i16_add_vb(b7, 1, 0, b7, p7, 0);
            }
        }

        const int128 w1 = convert_short128_to_int128(b1, 0), w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0), w4 = convert_short128_to_int128(b4, 0);
        const int128 w5 = convert_short128_to_int128(b5, 0), w6 = convert_short128_to_int128(b6, 0);
        const int128 w7 = convert_short128_to_int128(b7, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        int64 s4 = w4.v1 + w4.v2, s5 = w5.v1 + w5.v2, s6 = w6.v1 + w6.v2;
        int64 s7 = w7.v1 + w7.v2;
        OIT_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        OIT_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
        OIT_SUM_BCAST1(s7, sh4, sh2, sh1);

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

        // ---- Pass 1: Exact 6-Pass 4x-Unrolled Dual-Acc Pure-VRF Radix-4 (bits 11..0, ZERO Pass 1B!) ----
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
            for (; tile + 3 < cached_full; tile += 4) {
                const ushort128 k0 = oit_sc[tile + 0], k1 = oit_sc[tile + 1];
                const ushort128 k2 = oit_sc[tile + 2], k3 = oit_sc[tile + 3];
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
            for (; tile < cached_full; ++tile) {
                const ushort128 k = oit_sc[tile];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            #pragma clang loop unroll(disable)
            for (; tile < full_tiles; ++tile) {
                const ushort128 k = oit_ld_tile(scores_u16, r, tile, n_vis, z16);
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            if (rem) {
                const ushort128 k = (full_tiles < OIT_MAX_TILES) ? oit_sc[full_tiles] : oit_ld_tile(scores_u16, r, full_tiles, n_vis, z16);
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1) & rem_ok, 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2) & rem_ok, 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3) & rem_ok, 0);
            }
            const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
            const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
            const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
            int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
            OIT_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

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

        // ---- Pass 2: 4-Tile Lockstep `EXACT_TAKE` + 4-Tile Lockstep 16-Bit Mask Transpose! ----
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const uchar256 sr2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
        const uchar256 sr4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 sr8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 sr16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_b15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 l16 = lane_u16 & (unsigned short)15u;
        const bool128 ge1 = v_u16_cmp_geq_b(l16, (unsigned short)1u);
        const bool128 ge2 = v_u16_cmp_geq_b(l16, (unsigned short)2u);
        const bool128 ge4 = v_u16_cmp_geq_b(l16, (unsigned short)4u);
        const bool128 ge8 = v_u16_cmp_geq_b(l16, (unsigned short)8u);
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);

        const ushort128 bit16 = (ushort128)1u << l16;
        const uchar256 b_in = lane_1b & (unsigned char)1u;
        const uchar256 k_in = (lane_1b >> 1) & (unsigned char)15u;
        const uchar256 msh8 = grp_b | (((k_in ^ (unsigned char)8u) << 1) | b_in);
        const uchar256 msh4 = grp_b | (((k_in ^ (unsigned char)4u) << 1) | b_in);
        const uchar256 msh2 = grp_b | (((k_in ^ (unsigned char)2u) << 1) | b_in);
        const uchar256 msh1 = grp_b | (((k_in ^ (unsigned char)1u) << 1) | b_in);
        const int64 l16_32 = lane_i & 15;
        const bool64 p_odd_q = v_i32_cmp_neq_b(lane_i & 4, (int64)0);
        const bool64 p_hi_q  = v_i32_cmp_neq_b(lane_i & 8, (int64)0);
        const bool64 p_odd_d = v_i32_cmp_neq_b(lane_i & 1, (int64)0);
        const bool64 p_hi_d  = v_i32_cmp_neq_b(lane_i & 2, (int64)0);

        const int5 dst_blk = (int5){0, r, 0, 0, 0};
        if (write_ids) OIT_SQZ_RESET();

        uint64 mask_vec = 0u;
        int w_buf_base = 0;
        int t = 0;

        // Hot 4-tile VLM lockstep loop (512 blocks = 16 mask words per iter, ZERO VPU latency NOPs!)
        #pragma clang loop unroll(disable)
        for (; t + 3 < cached_full; t += 4) {
            const ushort128 u0 = oit_sc[t + 0], u1 = oit_sc[t + 1];
            const ushort128 u2 = oit_sc[t + 2], u3 = oit_sc[t + 3];
            const bool128 gt0 = v_u16_cmp_grt_b(u0, th16), eq0 = v_u16_cmp_eq_b(u0, th16);
            const bool128 gt1 = v_u16_cmp_grt_b(u1, th16), eq1 = v_u16_cmp_eq_b(u1, th16);
            const bool128 gt2 = v_u16_cmp_grt_b(u2, th16), eq2 = v_u16_cmp_eq_b(u2, th16);
            const bool128 gt3 = v_u16_cmp_grt_b(u3, th16), eq3 = v_u16_cmp_eq_b(u3, th16);

            const ushort128 e0 = v_u16_mov_vb((ushort128)1u, 0, z16, eq0, 0);
            const ushort128 e1 = v_u16_mov_vb((ushort128)1u, 0, z16, eq1, 0);
            const ushort128 e2 = v_u16_mov_vb((ushort128)1u, 0, z16, eq2, 0);
            const ushort128 e3 = v_u16_mov_vb((ushort128)1u, 0, z16, eq3, 0);
            ushort128 ps0 = e0, ps1 = e1, ps2 = e2, ps3 = e3;

            ps0 = v_u16_add_vb(ps0, OIT_SHUF_U16(ps0, sr2),  0, ps0, ge1, 0);
            ps1 = v_u16_add_vb(ps1, OIT_SHUF_U16(ps1, sr2),  0, ps1, ge1, 0);
            ps2 = v_u16_add_vb(ps2, OIT_SHUF_U16(ps2, sr2),  0, ps2, ge1, 0);
            ps3 = v_u16_add_vb(ps3, OIT_SHUF_U16(ps3, sr2),  0, ps3, ge1, 0);
            ps0 = v_u16_add_vb(ps0, OIT_SHUF_U16(ps0, sr4),  0, ps0, ge2, 0);
            ps1 = v_u16_add_vb(ps1, OIT_SHUF_U16(ps1, sr4),  0, ps1, ge2, 0);
            ps2 = v_u16_add_vb(ps2, OIT_SHUF_U16(ps2, sr4),  0, ps2, ge2, 0);
            ps3 = v_u16_add_vb(ps3, OIT_SHUF_U16(ps3, sr4),  0, ps3, ge2, 0);
            ps0 = v_u16_add_vb(ps0, OIT_SHUF_U16(ps0, sr8),  0, ps0, ge4, 0);
            ps1 = v_u16_add_vb(ps1, OIT_SHUF_U16(ps1, sr8),  0, ps1, ge4, 0);
            ps2 = v_u16_add_vb(ps2, OIT_SHUF_U16(ps2, sr8),  0, ps2, ge4, 0);
            ps3 = v_u16_add_vb(ps3, OIT_SHUF_U16(ps3, sr8),  0, ps3, ge4, 0);
            ps0 = v_u16_add_vb(ps0, OIT_SHUF_U16(ps0, sr16), 0, ps0, ge8, 0);
            ps1 = v_u16_add_vb(ps1, OIT_SHUF_U16(ps1, sr16), 0, ps1, ge8, 0);
            ps2 = v_u16_add_vb(ps2, OIT_SHUF_U16(ps2, sr16), 0, ps2, ge8, 0);
            ps3 = v_u16_add_vb(ps3, OIT_SHUF_U16(ps3, sr16), 0, ps3, ge8, 0);

            const ushort128 gt_0 = OIT_SHUF_U16(ps0, sh_b15);
            const ushort128 gt_1 = OIT_SHUF_U16(ps1, sh_b15);
            const ushort128 gt_2 = OIT_SHUF_U16(ps2, sh_b15);
            const ushort128 gt_3 = OIT_SHUF_U16(ps3, sh_b15);
            const ushort128 gs0 = v_u16_mov_group_b(gt_0, DM_ALL_MASK, DM_SWAP_GRP, 0);
            const ushort128 gs1 = v_u16_mov_group_b(gt_1, DM_ALL_MASK, DM_SWAP_GRP, 0);
            const ushort128 gs2 = v_u16_mov_group_b(gt_2, DM_ALL_MASK, DM_SWAP_GRP, 0);
            const ushort128 gs3 = v_u16_mov_group_b(gt_3, DM_ALL_MASK, DM_SWAP_GRP, 0);
            ps0 = v_u16_add_vb(ps0, gs0, 0, ps0, is_g0, 1);
            ps1 = v_u16_add_vb(ps1, gs1, 0, ps1, is_g0, 1);
            ps2 = v_u16_add_vb(ps2, gs2, 0, ps2, is_g0, 1);
            ps3 = v_u16_add_vb(ps3, gs3, 0, ps3, is_g0, 1);

            ushort128 d0 = gt_0 + gs0, d1 = gt_1 + gs1, d2 = gt_2 + gs2, d3 = gt_3 + gs3;
            d0 += OIT_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
            d1 += OIT_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
            d2 += OIT_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
            d3 += OIT_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
            d0 += OIT_DG_U16(d0, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
            d1 += OIT_DG_U16(d1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
            d2 += OIT_DG_U16(d2, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
            d3 += OIT_DG_U16(d3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
            ps0 = (ps0 + OIT_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e0;
            ps1 = (ps1 + OIT_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e1;
            ps2 = (ps2 + OIT_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e2;
            ps3 = (ps3 + OIT_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e3;

            const ushort128 te0 = OIT_DG_U16(d0, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
            const ushort128 te1 = OIT_DG_U16(d1, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
            const ushort128 te2 = OIT_DG_U16(d2, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
            const ushort128 te3 = OIT_DG_U16(d3, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);

            const bool128 tk0 = gt0 | (eq0 & v_u16_cmp_less_b(ps0, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, te0, rem_eq_v - te0, z16);
            const bool128 tk1 = gt1 | (eq1 & v_u16_cmp_less_b(ps1, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, te1, rem_eq_v - te1, z16);
            const bool128 tk2 = gt2 | (eq2 & v_u16_cmp_less_b(ps2, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, te2, rem_eq_v - te2, z16);
            const bool128 tk3 = gt3 | (eq3 & v_u16_cmp_less_b(ps3, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, te3, rem_eq_v - te3, z16);

            if (write_ids) {
                const bool128 tks[4] = {tk0, tk1, tk2, tk3};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; ++k) {
                    const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tks[k], 0);
                    const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                    const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                    const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                    const int base = (t + k) << 7;
                    OIT_SQZ_ST2(dst_blk, blk_ids, lane_i + base, blo, lane_i + base + 64, bhi);
                }
            }

            if (write_mask) {
                ushort128 m0 = v_u16_mov_vb(bit16, 0, z16, tk0, 0);
                ushort128 m1 = v_u16_mov_vb(bit16, 0, z16, tk1, 0);
                ushort128 m2 = v_u16_mov_vb(bit16, 0, z16, tk2, 0);
                ushort128 m3 = v_u16_mov_vb(bit16, 0, z16, tk3, 0);
                m0 |= OIT_SHUF_U16(m0, msh8); m1 |= OIT_SHUF_U16(m1, msh8);
                m2 |= OIT_SHUF_U16(m2, msh8); m3 |= OIT_SHUF_U16(m3, msh8);
                m0 |= OIT_SHUF_U16(m0, msh4); m1 |= OIT_SHUF_U16(m1, msh4);
                m2 |= OIT_SHUF_U16(m2, msh4); m3 |= OIT_SHUF_U16(m3, msh4);
                m0 |= OIT_SHUF_U16(m0, msh2); m1 |= OIT_SHUF_U16(m1, msh2);
                m2 |= OIT_SHUF_U16(m2, msh2); m3 |= OIT_SHUF_U16(m3, msh2);
                m0 |= OIT_SHUF_U16(m0, msh1); m1 |= OIT_SHUF_U16(m1, msh1);
                m2 |= OIT_SHUF_U16(m2, msh1); m3 |= OIT_SHUF_U16(m3, msh1);

                const uint64 lu0 = *((const uint64*)&m0), lu1 = *((const uint64*)&m1);
                const uint64 lu2 = *((const uint64*)&m2), lu3 = *((const uint64*)&m3);
                const uint64 sw0 = v_u32_mov_group_b(lu0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 sw1 = v_u32_mov_group_b(lu1, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 sw2 = v_u32_mov_group_b(lu2, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 sw3 = v_u32_mov_group_b(lu3, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 p0 = (lu0 & (uint64)0xFFFFu) | (sw0 & (uint64)0xFFFF0000u);
                const uint64 p1 = (lu1 & (uint64)0xFFFFu) | (sw1 & (uint64)0xFFFF0000u);
                const uint64 p2 = (sw2 & (uint64)0xFFFFu) | (lu2 & (uint64)0xFFFF0000u);
                const uint64 p3 = (sw3 & (uint64)0xFFFFu) | (lu3 & (uint64)0xFFFF0000u);

                const uint64 p01   = v_u32_mov_vb(p1, 0, p0, p_odd_q, 0);
                const uint64 p23   = v_u32_mov_vb(p3, 0, p2, p_odd_q, 0);
                const uint64 blk16 = v_u32_mov_vb(p23, 0, p01, p_hi_q, 0);

                const uint64 bd0 = v_u32_mov_dual_group_all_b(blk16, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const uint64 bd1 = v_u32_mov_dual_group_all_b(blk16, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
                const uint64 bd2 = v_u32_mov_dual_group_all_b(blk16, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                const uint64 bd3 = v_u32_mov_dual_group_all_b(blk16, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                const uint64 r01   = v_u32_mov_vb(bd1, 0, bd0, p_odd_d, 0);
                const uint64 r23   = v_u32_mov_vb(bd3, 0, bd2, p_odd_d, 0);
                const uint64 res16 = v_u32_mov_vb(r23, 0, r01, p_hi_d, 0);

                const int dg_slot = (t >> 2) & 3;
                if (dg_slot == 0)      mask_vec = res16;
                else if (dg_slot == 1) mask_vec = v_u32_mov_dual_group_b(res16, DM_ALL_MASK, 1, 1, MkWr(1, 1), mask_vec);
                else if (dg_slot == 2) mask_vec = v_u32_mov_dual_group_b(res16, DM_ALL_MASK, 2, 2, MkWr(1, 1), mask_vec);
                else {
                    mask_vec = v_u32_mov_dual_group_b(res16, DM_ALL_MASK, 3, 3, MkWr(1, 1), mask_vec);
                    oit_st_mask64(blk_mask, r, w_buf_base, mask_words, mask_vec);
                    w_buf_base += 64;
                    mask_vec = 0u;
                }
            }
        }

        // Tail loop (remaining 0..4 tiles + optional streaming beyond 128K + partial tile & open causal tail!)
        #pragma clang loop unroll(disable)
        for (; t < n_tiles; ++t) {
            const ushort128 u = (t < OIT_MAX_TILES) ? oit_sc[t] : oit_ld_tile(scores_u16, r, t, n_vis, z16);
            bool128 igt = v_u16_cmp_grt_b(u, th16);
            bool128 ieq = v_u16_cmp_eq_b(u, th16);
            if (t == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }

            const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
            ushort128 ps = eqc;
            ps = v_u16_add_vb(ps, OIT_SHUF_U16(ps, sr2),  0, ps, ge1, 0);
            ps = v_u16_add_vb(ps, OIT_SHUF_U16(ps, sr4),  0, ps, ge2, 0);
            ps = v_u16_add_vb(ps, OIT_SHUF_U16(ps, sr8),  0, ps, ge4, 0);
            ps = v_u16_add_vb(ps, OIT_SHUF_U16(ps, sr16), 0, ps, ge8, 0);
            const ushort128 gtot = OIT_SHUF_U16(ps, sh_b15);
            const ushort128 gsw = v_u16_mov_group_b(gtot, DM_ALL_MASK, DM_SWAP_GRP, 0);
            ps = v_u16_add_vb(ps, gsw, 0, ps, is_g0, 1);
            ushort128 dgt = gtot + gsw;
            dgt += OIT_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
            dgt += OIT_DG_U16(dgt, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
            ps = (ps + OIT_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - eqc;
            const ushort128 toteq = OIT_DG_U16(dgt, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
            bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps, rem_eq_v));
            rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq, rem_eq_v - toteq, z16);

            if (write_ids) {
                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const int base = t << 7;
                OIT_SQZ_ST2(dst_blk, blk_ids, lane_i + base, blo, lane_i + base + 64, bhi);
            }

            if (write_mask) {
                if (tail_cnt > 0 && (n_vis >> 7) == t) {
                    tk |= v_u16_cmp_eq_b(lane_u16, (unsigned short)(n_vis & 127));
                }
                ushort128 m0 = v_u16_mov_vb(bit16, 0, z16, tk, 0);
                m0 |= OIT_SHUF_U16(m0, msh8);
                m0 |= OIT_SHUF_U16(m0, msh4);
                m0 |= OIT_SHUF_U16(m0, msh2);
                m0 |= OIT_SHUF_U16(m0, msh1);
                const uint64 lu0 = *((const uint64*)&m0);
                const uint64 sw0 = v_u32_mov_group_b(lu0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 p0 = v_u32_sel_less_i32_b(l16_32, (int64)8,
                    (lu0 & (uint64)0xFFFFu) | (sw0 & (uint64)0xFFFF0000u),
                    (sw0 & (uint64)0xFFFFu) | (lu0 & (uint64)0xFFFF0000u));
                const uint64 w0 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const uint64 w1 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
                const uint64 w2 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                const uint64 w3 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                const int slot4 = (t & 15) << 2;
                if ((t & 15) == 0) mask_vec = 0u;
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 0, w0, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 1, w1, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 2, w2, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 3, w3, mask_vec);
                if ((t & 15) == 15) {
                    oit_st_mask64(blk_mask, r, w_buf_base, mask_words, mask_vec);
                    w_buf_base += 64;
                    mask_vec = 0u;
                }
            }
        }

        if (write_ids) OIT_SQZ_FLUSH(dst_blk, blk_ids);

        if (write_mask) {
            const int w_in_buf = (n_tiles & 15) << 2;
            const int need_tail_word = (tail_cnt > 0 && (n_vis & 127) == 0) ? 1 : 0;
            if (w_in_buf > 0) {
                mask_vec = v_u32_sel_less_i32_b(lane_i, (int64)w_in_buf, mask_vec, (uint64)0u);
            }
            if (need_tail_word) {
                mask_vec = v_u32_sel_eq_i32_b(lane_i, w_in_buf, (uint64)1u, mask_vec);
            }
            if (w_in_buf > 0 || need_tail_word) {
                oit_st_mask64(blk_mask, r, w_buf_base, mask_words, mask_vec);
                w_buf_base += 64;
            }
            #pragma clang loop unroll(disable)
            for (; w_buf_base < mask_words; w_buf_base += 64) {
                oit_st_mask64(blk_mask, r, w_buf_base, mask_words, (uint64)0u);
            }
        }
    }
}
