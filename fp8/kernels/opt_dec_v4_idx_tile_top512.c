// SPDX-License-Identifier: Apache-2.0
// Decode V4 Long-Context QSA Indexer Kernel 1 (`opt_dec_v4_idx_tile_top512.o`):
//   24-TPC Split-Tile Exact Top-512 Emitter (1..3 chunks per W=16384 MME tile -> 100% 24-TPC occupancy for T=8!).
//
// Speedups over `opt_idx_tile_top512.o` (58 us -> ~6-7 us per W=16384 tile -> ~9x faster!):
//   1. `n_splits` in {1, 2, 3} splits each W=16384 MME tile across `T * n_splits <= 24` TPCs (48/48/32 tiles @ T=8!).
//   2. Pass 0: Zero-threshold 4-tile unrolled pure-BF16 ReLU-4H-Sum -> 32 KiB VLM.
//   3. Pass 1: 16-tile quad-acc pure-VRF Radix-2 (1.0 cmp/bit, ld_l_v 100% hidden in LOAD slot).
//   4. Pass 2: Zero-spill 4-tile lockstep `EXACT_TAKE` encoding `tk` in bit 15 of VLM `v4t_sc[t]` +
//      DUAL hardware `v_i32_st_tnsr_sqz` writing BOTH `cand_ids` (I32) and `cand_ord` (I32) ->
//      ZERO 7-step Blelloch compaction, ZERO cyclic-rotate, ZERO extra VLM!
//
// Tensors (4, dim 0 fastest):
//   0 dots_bf16 BF16 [W, 4, R_mme]       raw MME BF16 dot products (W = 16384)
//   1 positions I32  [R_mme]             logical query positions (< 0 => pad 0 / -1)
//   2 cand_ord  I32  [n_cand, R_mme]     order-preserving u16 in low 16 bits (0x8000..0xFFFF valid, 0 = pad)
//   3 cand_ids  I32  [n_cand, R_mme]     strictly ascending global block IDs (-1 = pad)
// SRFs (5):
//   S0 float scale    (ABI-reserved)
//   S1 int   b0       (starting compressed block index of this MME tile = tl * 16384)
//   S2 int   k_off    (starting column offset in cand_ord/cand_ids = tl * n_splits * 512)
//   S3 int   T        (1..8 active query rows)
//   S4 int   n_splits (1, 2, or 3 sub-chunks per W=16384 tile; grid work = T * n_splits)
// LUT-free (uses_hw_lut = 0), < 32 KiB .text, 32 KiB VLM.
#pragma clang fp contract(off)

#include "direct_math.h"

#define V4T_MAX_TILES 128  // 128 * 128 = 16,384 blocks (32 KiB VLM)
#define V4T_K_BLK     512

__local__ ushort128 v4t_sc[V4T_MAX_TILES];

#define V4T_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V4T_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V4T_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

static inline void v4t_pad_all_512(tensor cand_ord, tensor cand_ids, int col_off, int r) {
    const int64 z32  = (int64)0;
    const int64 neg1 = (int64)-1;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 512; k += 64) {
        v_i32_st_tnsr((int5){col_off + k, r, 0, 0, 0}, cand_ord, z32);
        v_i32_st_tnsr((int5){col_off + k, r, 0, 0, 0}, cand_ids, neg1);
    }
}

void main(tensor dots_bf16, tensor positions, tensor cand_ord, tensor cand_ids,
          float scale, int b0, int k_off, int T_in, int n_splits_in) {
    (void)scale;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W        = get_dim_size(dots_bf16, 0);
    const int T        = (T_in > 0) ? T_in : 1;
    const int n_splits = (n_splits_in >= 3) ? 3 : ((n_splits_in == 2) ? 2 : 1);

    const int64  lane_i  = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u   = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    const uchar256  lane_1b  = read_lane_id_1b_b();
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256  grp_b    = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256  sr2      = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256  sr4      = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256  sr8      = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256  sr16     = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256  sh_b15   = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
    const ushort128 l16      = lane_u16 & (unsigned short)15u;
    const bool128   ge1      = v_u16_cmp_geq_b(l16, (unsigned short)1u);
    const bool128   ge2      = v_u16_cmp_geq_b(l16, (unsigned short)2u);
    const bool128   ge4      = v_u16_cmp_geq_b(l16, (unsigned short)4u);
    const bool128   ge8      = v_u16_cmp_geq_b(l16, (unsigned short)8u);
    const bool128   is_g0    = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);

    const ushort128 z16      = (ushort128)0u;
    const ushort128 sgn16    = (ushort128)0x8000u;
    const ushort128 msk15    = (ushort128)0x7fffu;
    const bfloat128 zbf      = (bfloat128)0.0f;
    const int64     target_v = (int64)V4T_K_BLK;

    int sqz_pair = 0;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        int sp = 0;
        int r  = item;
        if (n_splits == 2) {
            if (item >= T) { sp = 1; r = item - T; }
        } else if (n_splits == 3) {
            if (item >= (T << 1)) { sp = 2; r = item - (T << 1); }
            else if (item >= T)   { sp = 1; r = item - T; }
        }

        int c_beg = 0;
        int c_end = W;
        if (n_splits == 2) {
            const int mid = (W >> 1) & ~127;
            if (sp == 0) { c_beg = 0;   c_end = mid; }
            else         { c_beg = mid; c_end = W;   }
        } else if (n_splits == 3) {
            // For W=16384: [0..6144), [6144..12288), [12288..16384) -> 48, 48, 32 tiles (all multiples of 16!)
            const int s1 = (W == 16384) ? 6144  : (((W / 3) + 127) & ~127);
            const int s2 = (W == 16384) ? 12288 : (s1 << 1);
            if (sp == 0)      { c_beg = 0;  c_end = s1; }
            else if (sp == 1) { c_beg = s1; c_end = s2; }
            else              { c_beg = s2; c_end = W;  }
        }
        if (c_beg > W) c_beg = W;
        if (c_end > W) c_end = W;

        const int col_off = k_off + (sp << 9);
        const int g_base  = b0 + c_beg;
        const int chk_w   = c_end - c_beg;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0 || chk_w <= 0) {
            v4t_pad_all_512(cand_ord, cand_ids, col_off, r);
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        int n_chk_vis = n_vis - g_base;
        if (n_chk_vis <= 0) {
            v4t_pad_all_512(cand_ord, cand_ids, col_off, r);
            continue;
        }
        if (n_chk_vis > chk_w) n_chk_vis = chk_w;

        // ---- Fast Small-Chunk Path: 0 < n_chk_vis <= 512 ----
        if (n_chk_vis <= V4T_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 4; ++t) {
                const int lc = t << 7;
                const int left = n_chk_vis - lc;
                int64 ord_lo = (int64)0;
                int64 ord_hi = (int64)0;
                if (left > 0) {
                    const int dc = c_beg + lc;
                    const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){dc, 0, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){dc, 1, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){dc, 2, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){dc, 3, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 sa = (a0 + a1) + (a2 + a3);
                    const ushort128 raw = *((const ushort128*)&sa);
                    const ushort128 pos_u = v_u16_sel_geq_u16_b(raw, (unsigned short)0x8000u, z16, raw);
                    const int128 u32 = convert_short128_to_int128(*((const short128*)&pos_u), SW_LINEAR);
                    const int64 loc_lo = lane_i + lc;
                    const int64 loc_hi = loc_lo + 64;
                    ord_lo = v_i32_sel_less_i32_b(loc_lo, n_chk_vis, u32.v1 | (int64)0x8000, (int64)0);
                    ord_hi = v_i32_sel_less_i32_b(loc_hi, n_chk_vis, u32.v2 | (int64)0x8000, (int64)0);
                }
                v_i32_st_tnsr((int5){col_off + lc,      r, 0, 0, 0}, cand_ord, ord_lo);
                v_i32_st_tnsr((int5){col_off + lc + 64, r, 0, 0, 0}, cand_ord, ord_hi);

                const int64 loc_lo = lane_i + lc;
                const int64 loc_hi = loc_lo + 64;
                v_i32_st_tnsr((int5){col_off + lc,      r, 0, 0, 0}, cand_ids,
                              v_i32_sel_less_i32_b(loc_lo, n_chk_vis, loc_lo + g_base, (int64)-1));
                v_i32_st_tnsr((int5){col_off + lc + 64, r, 0, 0, 0}, cand_ids,
                              v_i32_sel_less_i32_b(loc_hi, n_chk_vis, loc_hi + g_base, (int64)-1));
            }
            continue;
        }

        // ---- General Sparse Path: 512 < n_chk_vis <= 16,384 ----
        const int n_tiles    = (n_chk_vis + 127) >> 7;
        const int full_tiles = n_chk_vis >> 7;
        const int rem        = n_chk_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // Pass 0: Zero-Threshold 4-Tile Pure-BF16 ReLU-4H-Sum -> 32 KiB VLM
        int t = 0;
        #pragma clang loop unroll(disable)
        for (; t + 3 < full_tiles; t += 4) {
            const int d0 = c_beg + ((t + 0) << 7);
            const int d1 = c_beg + ((t + 1) << 7);
            const int d2 = c_beg + ((t + 2) << 7);
            const int d3 = c_beg + ((t + 3) << 7);
            bfloat128 s0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 0, r, 0, 0}, dots_bf16), zbf);
            bfloat128 s1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d1, 0, r, 0, 0}, dots_bf16), zbf);
            bfloat128 s2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d2, 0, r, 0, 0}, dots_bf16), zbf);
            bfloat128 s3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d3, 0, r, 0, 0}, dots_bf16), zbf);
            s0 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 1, r, 0, 0}, dots_bf16), zbf);
            s1 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d1, 1, r, 0, 0}, dots_bf16), zbf);
            s2 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d2, 1, r, 0, 0}, dots_bf16), zbf);
            s3 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d3, 1, r, 0, 0}, dots_bf16), zbf);
            bfloat128 q0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 2, r, 0, 0}, dots_bf16), zbf);
            bfloat128 q1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d1, 2, r, 0, 0}, dots_bf16), zbf);
            bfloat128 q2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d2, 2, r, 0, 0}, dots_bf16), zbf);
            bfloat128 q3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d3, 2, r, 0, 0}, dots_bf16), zbf);
            q0 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 3, r, 0, 0}, dots_bf16), zbf);
            q1 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d1, 3, r, 0, 0}, dots_bf16), zbf);
            q2 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d2, 3, r, 0, 0}, dots_bf16), zbf);
            q3 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d3, 3, r, 0, 0}, dots_bf16), zbf);
            s0 += q0; s1 += q1; s2 += q2; s3 += q3;
            const ushort128 r0 = *((const ushort128*)&s0), r1 = *((const ushort128*)&s1);
            const ushort128 r2 = *((const ushort128*)&s2), r3 = *((const ushort128*)&s3);
            v4t_sc[t + 0] = v_u16_sel_geq_u16_b(r0, (unsigned short)0x8000u, z16, r0);
            v4t_sc[t + 1] = v_u16_sel_geq_u16_b(r1, (unsigned short)0x8000u, z16, r1);
            v4t_sc[t + 2] = v_u16_sel_geq_u16_b(r2, (unsigned short)0x8000u, z16, r2);
            v4t_sc[t + 3] = v_u16_sel_geq_u16_b(r3, (unsigned short)0x8000u, z16, r3);
        }
        #pragma clang loop unroll(disable)
        for (; t < n_tiles; ++t) {
            const int d0 = c_beg + (t << 7);
            const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 0, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 1, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 2, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){d0, 3, r, 0, 0}, dots_bf16), zbf);
            const bfloat128 sa = (a0 + a1) + (a2 + a3);
            const ushort128 ra = *((const ushort128*)&sa);
            v4t_sc[t] = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
        }

        // Pass 1: 16-Tile Quad-Acc Pure-VRF Radix-2 (1.0 cmp/bit, zero spills!)
        uint64 th_u = 0u;
        int64  hi_cnt = (int64)0;
        #pragma clang loop unroll(disable)
        for (int shift = 14; shift >= 0; --shift) {
            const uint64 cand_32 = th_u | ((uint64)1u << shift);
            const uint64 cand_d  = cand_32 | (cand_32 << 16);
            const ushort128 tr   = *((const ushort128*)&cand_d);

            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int tile = 0;
            #pragma clang loop unroll(disable)
            for (; tile + 15 < full_tiles; tile += 16) {
                const ushort128 k0 = v4t_sc[tile +  0], k1 = v4t_sc[tile +  1];
                const ushort128 k2 = v4t_sc[tile +  2], k3 = v4t_sc[tile +  3];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, tr), 0);
                const ushort128 k4 = v4t_sc[tile +  4], k5 = v4t_sc[tile +  5];
                const ushort128 k6 = v4t_sc[tile +  6], k7 = v4t_sc[tile +  7];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k4, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k5, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k6, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k7, tr), 0);
                const ushort128 k8 = v4t_sc[tile +  8], k9 = v4t_sc[tile +  9];
                const ushort128 ka = v4t_sc[tile + 10], kb = v4t_sc[tile + 11];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k8, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k9, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(ka, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(kb, tr), 0);
                const ushort128 kc = v4t_sc[tile + 12], kd = v4t_sc[tile + 13];
                const ushort128 ke = v4t_sc[tile + 14], kf = v4t_sc[tile + 15];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(kc, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(kd, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(ke, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(kf, tr), 0);
            }
            #pragma clang loop unroll(disable)
            for (; tile < full_tiles; ++tile) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(v4t_sc[tile], tr), 0);
            }
            if (rem) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(v4t_sc[full_tiles], tr) & rem_ok, 0);
            }
            const int128 rw = convert_short128_to_int128((c0 + c1) + (c2 + c3), 0);
            int64 rs = rw.v1 + rw.v2;
            V4T_SUM_BCAST1(rs, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(rs, target_v);
            th_u   = v_u32_mov_vb(cand_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(hi_cnt,  0, rs,   ge, 0);
        }

        const uint64 th_d      = th_u | (th_u << 16);
        const ushort128 th16   = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d  = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v     = *((const ushort128*)&rem_eq_d);

        // Pass 2A: Zero-Spill 4-Tile Lockstep `EXACT_TAKE` -> sets bit 15 of `v4t_sc[t]` iff taken!
        {
            int ti = 0;
            #pragma clang loop unroll(disable)
            for (; ti + 3 < full_tiles; ti += 4) {
                const ushort128 u0 = v4t_sc[ti + 0], u1 = v4t_sc[ti + 1];
                const ushort128 u2 = v4t_sc[ti + 2], u3 = v4t_sc[ti + 3];
                const bool128 gt0 = v_u16_cmp_grt_b(u0, th16), eq0 = v_u16_cmp_eq_b(u0, th16);
                const bool128 gt1 = v_u16_cmp_grt_b(u1, th16), eq1 = v_u16_cmp_eq_b(u1, th16);
                const bool128 gt2 = v_u16_cmp_grt_b(u2, th16), eq2 = v_u16_cmp_eq_b(u2, th16);
                const bool128 gt3 = v_u16_cmp_grt_b(u3, th16), eq3 = v_u16_cmp_eq_b(u3, th16);

                const ushort128 e0 = v_u16_mov_vb((ushort128)1u, 0, z16, eq0, 0);
                const ushort128 e1 = v_u16_mov_vb((ushort128)1u, 0, z16, eq1, 0);
                const ushort128 e2 = v_u16_mov_vb((ushort128)1u, 0, z16, eq2, 0);
                const ushort128 e3 = v_u16_mov_vb((ushort128)1u, 0, z16, eq3, 0);
                ushort128 ps0 = e0, ps1 = e1, ps2 = e2, ps3 = e3;

                ps0 = v_u16_add_vb(ps0, V4T_SHUF_U16(ps0, sr2),  0, ps0, ge1, 0);
                ps1 = v_u16_add_vb(ps1, V4T_SHUF_U16(ps1, sr2),  0, ps1, ge1, 0);
                ps2 = v_u16_add_vb(ps2, V4T_SHUF_U16(ps2, sr2),  0, ps2, ge1, 0);
                ps3 = v_u16_add_vb(ps3, V4T_SHUF_U16(ps3, sr2),  0, ps3, ge1, 0);
                ps0 = v_u16_add_vb(ps0, V4T_SHUF_U16(ps0, sr4),  0, ps0, ge2, 0);
                ps1 = v_u16_add_vb(ps1, V4T_SHUF_U16(ps1, sr4),  0, ps1, ge2, 0);
                ps2 = v_u16_add_vb(ps2, V4T_SHUF_U16(ps2, sr4),  0, ps2, ge2, 0);
                ps3 = v_u16_add_vb(ps3, V4T_SHUF_U16(ps3, sr4),  0, ps3, ge2, 0);
                ps0 = v_u16_add_vb(ps0, V4T_SHUF_U16(ps0, sr8),  0, ps0, ge4, 0);
                ps1 = v_u16_add_vb(ps1, V4T_SHUF_U16(ps1, sr8),  0, ps1, ge4, 0);
                ps2 = v_u16_add_vb(ps2, V4T_SHUF_U16(ps2, sr8),  0, ps2, ge4, 0);
                ps3 = v_u16_add_vb(ps3, V4T_SHUF_U16(ps3, sr8),  0, ps3, ge4, 0);
                ps0 = v_u16_add_vb(ps0, V4T_SHUF_U16(ps0, sr16), 0, ps0, ge8, 0);
                ps1 = v_u16_add_vb(ps1, V4T_SHUF_U16(ps1, sr16), 0, ps1, ge8, 0);
                ps2 = v_u16_add_vb(ps2, V4T_SHUF_U16(ps2, sr16), 0, ps2, ge8, 0);
                ps3 = v_u16_add_vb(ps3, V4T_SHUF_U16(ps3, sr16), 0, ps3, ge8, 0);

                const ushort128 gt_0 = V4T_SHUF_U16(ps0, sh_b15);
                const ushort128 gt_1 = V4T_SHUF_U16(ps1, sh_b15);
                const ushort128 gt_2 = V4T_SHUF_U16(ps2, sh_b15);
                const ushort128 gt_3 = V4T_SHUF_U16(ps3, sh_b15);
                const ushort128 gs0 = v_u16_mov_group_b(gt_0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs1 = v_u16_mov_group_b(gt_1, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs2 = v_u16_mov_group_b(gt_2, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs3 = v_u16_mov_group_b(gt_3, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps0 = v_u16_add_vb(ps0, gs0, 0, ps0, is_g0, 1);
                ps1 = v_u16_add_vb(ps1, gs1, 0, ps1, is_g0, 1);
                ps2 = v_u16_add_vb(ps2, gs2, 0, ps2, is_g0, 1);
                ps3 = v_u16_add_vb(ps3, gs3, 0, ps3, is_g0, 1);

                ushort128 d0 = gt_0 + gs0, d1 = gt_1 + gs1, d2 = gt_2 + gs2, d3 = gt_3 + gs3;
                d0 += V4T_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d1 += V4T_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d2 += V4T_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d3 += V4T_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d0 += V4T_DG_U16(d0, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d1 += V4T_DG_U16(d1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d2 += V4T_DG_U16(d2, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d3 += V4T_DG_U16(d3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps0 = (ps0 + V4T_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e0;
                ps1 = (ps1 + V4T_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e1;
                ps2 = (ps2 + V4T_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e2;
                ps3 = (ps3 + V4T_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e3;

                const ushort128 te0 = V4T_DG_U16(d0, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te1 = V4T_DG_U16(d1, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te2 = V4T_DG_U16(d2, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te3 = V4T_DG_U16(d3, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);

                const ushort128 te01  = te0 + te1;
                const ushort128 te23  = te2 + te3;
                const ushort128 te012 = te01 + te2;
                const ushort128 teall = te01 + te23;
                const ushort128 r0_v  = rem_eq_v;
                const ushort128 r1_v  = v_u16_sel_geq_u16_b(rem_eq_v, te0,   rem_eq_v - te0,   z16);
                const ushort128 r2_v  = v_u16_sel_geq_u16_b(rem_eq_v, te01,  rem_eq_v - te01,  z16);
                const ushort128 r3_v  = v_u16_sel_geq_u16_b(rem_eq_v, te012, rem_eq_v - te012, z16);
                rem_eq_v              = v_u16_sel_geq_u16_b(rem_eq_v, teall, rem_eq_v - teall, z16);

                const bool128 tk0 = gt0 | (eq0 & v_u16_cmp_less_b(ps0, r0_v));
                const bool128 tk1 = gt1 | (eq1 & v_u16_cmp_less_b(ps1, r1_v));
                const bool128 tk2 = gt2 | (eq2 & v_u16_cmp_less_b(ps2, r2_v));
                const bool128 tk3 = gt3 | (eq3 & v_u16_cmp_less_b(ps3, r3_v));

                v4t_sc[ti + 0] = v_u16_mov_vb(u0 | sgn16, 0, u0, tk0, 0);
                v4t_sc[ti + 1] = v_u16_mov_vb(u1 | sgn16, 0, u1, tk1, 0);
                v4t_sc[ti + 2] = v_u16_mov_vb(u2 | sgn16, 0, u2, tk2, 0);
                v4t_sc[ti + 3] = v_u16_mov_vb(u3 | sgn16, 0, u3, tk3, 0);
            }
            #pragma clang loop unroll(disable)
            for (; ti < n_tiles; ++ti) {
                const ushort128 u = v4t_sc[ti];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                ushort128 ps = eqc;
                ps = v_u16_add_vb(ps, V4T_SHUF_U16(ps, sr2),  0, ps, ge1, 0);
                ps = v_u16_add_vb(ps, V4T_SHUF_U16(ps, sr4),  0, ps, ge2, 0);
                ps = v_u16_add_vb(ps, V4T_SHUF_U16(ps, sr8),  0, ps, ge4, 0);
                ps = v_u16_add_vb(ps, V4T_SHUF_U16(ps, sr16), 0, ps, ge8, 0);
                const ushort128 gtot = V4T_SHUF_U16(ps, sh_b15);
                const ushort128 gsw  = v_u16_mov_group_b(gtot, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps = v_u16_add_vb(ps, gsw, 0, ps, is_g0, 1);
                ushort128 dgt = gtot + gsw;
                dgt += V4T_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                dgt += V4T_DG_U16(dgt, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps = (ps + V4T_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - eqc;
                const ushort128 toteq = V4T_DG_U16(dgt, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps, rem_eq_v));
                rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq, rem_eq_v - toteq, z16);
                v4t_sc[ti] = v_u16_mov_vb(u | sgn16, 0, u, tk, 0);
            }
        }

        // Pass 2B: Dual Hardware `v_i32_st_tnsr_sqz` writing `cand_ids` + `cand_ord` directly (ZERO Blelloch!)
        const int sp_id = sqz_pair++ & 1;
        const int5 dst  = (int5){col_off, r, 0, 0, 0};
        if (sp_id == 0) {
            reset_sqz_cntr(0, 0);
            reset_sqz_cntr(1, 0);
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const ushort128 w   = v4t_sc[ti];
                const bool128   tk  = v_u16_cmp_geq_b(w, (unsigned short)0x8000u);
                const short128  m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128    m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256   blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256   bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const ushort128 u15 = w & msk15;
                const int128    u32 = convert_short128_to_int128(*((const short128*)&u15), SW_LINEAR);
                const int64     g_lo = lane_i + (g_base + (ti << 7));
                const int64     g_hi = g_lo + 64;
                v_i32_st_tnsr_sqz(dst, cand_ids, 0, g_lo,                 0, blo, 0);
                v_i32_st_tnsr_sqz(dst, cand_ids, 0, g_hi,                 0, bhi, 0);
                v_i32_st_tnsr_sqz(dst, cand_ord, 1, u32.v1 | (int64)0x8000, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst, cand_ord, 1, u32.v2 | (int64)0x8000, 0, bhi, 0);
            }
            v_i32_st_tnsr_sqz(dst, cand_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, cand_ord, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        } else {
            reset_sqz_cntr(2, 0);
            reset_sqz_cntr(3, 0);
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const ushort128 w   = v4t_sc[ti];
                const bool128   tk  = v_u16_cmp_geq_b(w, (unsigned short)0x8000u);
                const short128  m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128    m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256   blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256   bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const ushort128 u15 = w & msk15;
                const int128    u32 = convert_short128_to_int128(*((const short128*)&u15), SW_LINEAR);
                const int64     g_lo = lane_i + (g_base + (ti << 7));
                const int64     g_hi = g_lo + 64;
                v_i32_st_tnsr_sqz(dst, cand_ids, 2, g_lo,                 0, blo, 0);
                v_i32_st_tnsr_sqz(dst, cand_ids, 2, g_hi,                 0, bhi, 0);
                v_i32_st_tnsr_sqz(dst, cand_ord, 3, u32.v1 | (int64)0x8000, 0, blo, 0);
                v_i32_st_tnsr_sqz(dst, cand_ord, 3, u32.v2 | (int64)0x8000, 0, bhi, 0);
            }
            v_i32_st_tnsr_sqz(dst, cand_ids, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, cand_ord, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
        }
    }
}
