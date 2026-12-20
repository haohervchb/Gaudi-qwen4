// SPDX-License-Identifier: Apache-2.0
// Decode V4 Long-Context QSA Indexer Kernel 2 (`opt_dec_v4_idx_merge_top512.o`):
//   Ultra-Fast Decode Global Top-512 Merge reading I32 `cand_ord` + I32 `cand_ids` (up to 16 chunks = 8,192 cands = 1M ctx!).
//
// Design:
//   1. Packs I32 `cand_ord` (low 16 bits in 0x8000..0xFFFF valid, 0x0000 pad) into 16 KiB VLM `ushort128 v4m_sc[64]`
//      via 8-op bit-exact `v_bf16_pack_b` (ZERO float conversion!).
//   2. 4-tile quad-acc Radix-2 over bits 14..0 starting at `th_u = 0x8000u` (since n_vis > 512 => count(>=0x8000) >= 512!).
//   3. 4-tile lockstep `EXACT_TAKE` + hardware `v_i32_st_tnsr_sqz` straight into `blk_ids` (~7-10 us!).
//
// Tensors (6, dim 0 fastest — same ABI as `opt_idx_merge_top512.o`, `cand_ord` is I32):
//   0 cand_ord  I32 [n_cand, R_mme]   order-preserving u16 in low 16 bits (multiple of 512, <= 8192)
//   1 cand_ids  I32 [n_cand, R_mme]   strictly ascending global block IDs (-1 = padding)
//   2 positions I32 [R_mme]           logical query positions
//   3 blk_ids   I32 [512, R_mme]      selected compressed block IDs
//   4 sel_lens  I32 [R_mme]           valid selected token count per row (<= 2051)
//   5 blk_mask  I32 [1, R_mme]        ABI-reserved (decode always uses flags=2: write_ids only)
// SRFs (1): S0 int flags (bit 1: write_ids)
// LUT-free (uses_hw_lut = 0), < 32 KiB .text, 16 KiB VLM.
#pragma clang fp contract(off)

#include "direct_math.h"

#define V4M_MAX_TILES 64  // 64 * 128 = 8,192 candidates (16 chunks = 1M tokens!)
#define V4M_K_BLK     512

__local__ ushort128 v4m_sc[V4M_MAX_TILES];

#define V4M_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V4M_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V4M_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

// Bit-exact pack of two 64-lane U32 vectors (low 16 bits valid) -> 128-lane linear ushort128!
static inline ushort128 v4m_pack_u32_pair_to_u16(uint64 lo, uint64 hi) {
    const bfloat128 sp0 = *((const bfloat128*)&lo);
    const bfloat128 sp1 = *((const bfloat128*)&hi);
    bfloat128 p0 = v_bf16_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, sp0);
    bfloat128 p1 = v_bf16_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, sp1);
    p0 = v_bf16_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_bf16_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_bf16_mov_dual_group_pack_b(p0, SW_PACK21, p0);
    p1 = v_bf16_mov_dual_group_pack_b(p1, SW_PACK21, p1);
    p0 = v_bf16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return *((const ushort128*)&p0);
}

void main(tensor cand_ord, tensor cand_ids, tensor positions,
          tensor blk_ids, tensor sel_lens, tensor blk_mask,
          int flags) {
    (void)blk_mask;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_ids = (flags >> 1) & 1;
    const int n_cand    = get_dim_size(cand_ord, 0);
    const int n_t       = ((n_cand >> 7) <= V4M_MAX_TILES) ? (n_cand >> 7) : V4M_MAX_TILES;  // mult of 4!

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
    const int64     target_v = (int64)V4M_K_BLK;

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
            continue;
        }

        const int total_toks = pos + 1;
        const int n_vis      = total_toks >> 2;
        const int tail_cnt   = total_toks & 3;
        const int sel_len    = (n_vis <= V4M_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // ---- Fast Dense Path: n_vis <= 512 ----
        if (n_vis <= V4M_K_BLK) {
            if (write_ids) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) {
                    const int64 bv = lane_i + k;
                    v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(bv, n_vis, bv, (int64)-1));
                }
            }
            continue;
        }
        if (!write_ids) continue;

        // ---- Pass 0: Load I32 `cand_ord` -> pack to 16 KiB VLM `ushort128 v4m_sc[0..n_t-1]` ----
        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_t; t += 2) {
            const int b0 = (t + 0) << 7;
            const int b1 = (t + 1) << 7;
            const uint64 l0 = v_u32_ld_tnsr_b((int5){b0,      r, 0, 0, 0}, cand_ord);
            const uint64 h0 = v_u32_ld_tnsr_b((int5){b0 + 64, r, 0, 0, 0}, cand_ord);
            const uint64 l1 = v_u32_ld_tnsr_b((int5){b1,      r, 0, 0, 0}, cand_ord);
            const uint64 h1 = v_u32_ld_tnsr_b((int5){b1 + 64, r, 0, 0, 0}, cand_ord);
            v4m_sc[t + 0] = v4m_pack_u32_pair_to_u16(l0, h0);
            v4m_sc[t + 1] = v4m_pack_u32_pair_to_u16(l1, h1);
        }

        // ---- Pass 1: 4-Tile Quad-Acc Radix-2 starting at `th_u = 0x8000u` (since n_vis > 512!) ----
        uint64 th_u   = (uint64)0x8000u;
        int64  hi_cnt = (int64)0;
        #pragma clang loop unroll(disable)
        for (int shift = 14; shift >= 0; --shift) {
            const uint64 cand_32 = th_u | ((uint64)1u << shift);
            const uint64 cand_d  = cand_32 | (cand_32 << 16);
            const ushort128 tr   = *((const ushort128*)&cand_d);

            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_t; t += 4) {
                const ushort128 k0 = v4m_sc[t + 0], k1 = v4m_sc[t + 1];
                const ushort128 k2 = v4m_sc[t + 2], k3 = v4m_sc[t + 3];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, tr), 0);
            }
            const int128 rw = convert_short128_to_int128((c0 + c1) + (c2 + c3), 0);
            int64 rs = rw.v1 + rw.v2;
            V4M_SUM_BCAST1(rs, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(rs, target_v);
            th_u   = v_u32_mov_vb(cand_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(hi_cnt,  0, rs,   ge, 0);
        }

        const uint64 th_d      = th_u | (th_u << 16);
        const ushort128 th16   = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d  = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v     = *((const ushort128*)&rem_eq_d);

        // ---- Pass 2A: 4-Tile Lockstep `EXACT_TAKE` -> overwrites `v4m_sc[t]` with 0xFFFF / 0x0000 ----
        {
            const ushort128 all16 = (ushort128)0xffffu;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_t; t += 4) {
                const ushort128 u0 = v4m_sc[t + 0], u1 = v4m_sc[t + 1];
                const ushort128 u2 = v4m_sc[t + 2], u3 = v4m_sc[t + 3];
                const bool128 gt0 = v_u16_cmp_grt_b(u0, th16), eq0 = v_u16_cmp_eq_b(u0, th16);
                const bool128 gt1 = v_u16_cmp_grt_b(u1, th16), eq1 = v_u16_cmp_eq_b(u1, th16);
                const bool128 gt2 = v_u16_cmp_grt_b(u2, th16), eq2 = v_u16_cmp_eq_b(u2, th16);
                const bool128 gt3 = v_u16_cmp_grt_b(u3, th16), eq3 = v_u16_cmp_eq_b(u3, th16);

                const ushort128 e0 = v_u16_mov_vb((ushort128)1u, 0, z16, eq0, 0);
                const ushort128 e1 = v_u16_mov_vb((ushort128)1u, 0, z16, eq1, 0);
                const ushort128 e2 = v_u16_mov_vb((ushort128)1u, 0, z16, eq2, 0);
                const ushort128 e3 = v_u16_mov_vb((ushort128)1u, 0, z16, eq3, 0);
                ushort128 ps0 = e0, ps1 = e1, ps2 = e2, ps3 = e3;

                ps0 = v_u16_add_vb(ps0, V4M_SHUF_U16(ps0, sr2),  0, ps0, ge1, 0);
                ps1 = v_u16_add_vb(ps1, V4M_SHUF_U16(ps1, sr2),  0, ps1, ge1, 0);
                ps2 = v_u16_add_vb(ps2, V4M_SHUF_U16(ps2, sr2),  0, ps2, ge1, 0);
                ps3 = v_u16_add_vb(ps3, V4M_SHUF_U16(ps3, sr2),  0, ps3, ge1, 0);
                ps0 = v_u16_add_vb(ps0, V4M_SHUF_U16(ps0, sr4),  0, ps0, ge2, 0);
                ps1 = v_u16_add_vb(ps1, V4M_SHUF_U16(ps1, sr4),  0, ps1, ge2, 0);
                ps2 = v_u16_add_vb(ps2, V4M_SHUF_U16(ps2, sr4),  0, ps2, ge2, 0);
                ps3 = v_u16_add_vb(ps3, V4M_SHUF_U16(ps3, sr4),  0, ps3, ge2, 0);
                ps0 = v_u16_add_vb(ps0, V4M_SHUF_U16(ps0, sr8),  0, ps0, ge4, 0);
                ps1 = v_u16_add_vb(ps1, V4M_SHUF_U16(ps1, sr8),  0, ps1, ge4, 0);
                ps2 = v_u16_add_vb(ps2, V4M_SHUF_U16(ps2, sr8),  0, ps2, ge4, 0);
                ps3 = v_u16_add_vb(ps3, V4M_SHUF_U16(ps3, sr8),  0, ps3, ge4, 0);
                ps0 = v_u16_add_vb(ps0, V4M_SHUF_U16(ps0, sr16), 0, ps0, ge8, 0);
                ps1 = v_u16_add_vb(ps1, V4M_SHUF_U16(ps1, sr16), 0, ps1, ge8, 0);
                ps2 = v_u16_add_vb(ps2, V4M_SHUF_U16(ps2, sr16), 0, ps2, ge8, 0);
                ps3 = v_u16_add_vb(ps3, V4M_SHUF_U16(ps3, sr16), 0, ps3, ge8, 0);

                const ushort128 gt_0 = V4M_SHUF_U16(ps0, sh_b15);
                const ushort128 gt_1 = V4M_SHUF_U16(ps1, sh_b15);
                const ushort128 gt_2 = V4M_SHUF_U16(ps2, sh_b15);
                const ushort128 gt_3 = V4M_SHUF_U16(ps3, sh_b15);
                const ushort128 gs0 = v_u16_mov_group_b(gt_0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs1 = v_u16_mov_group_b(gt_1, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs2 = v_u16_mov_group_b(gt_2, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs3 = v_u16_mov_group_b(gt_3, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps0 = v_u16_add_vb(ps0, gs0, 0, ps0, is_g0, 1);
                ps1 = v_u16_add_vb(ps1, gs1, 0, ps1, is_g0, 1);
                ps2 = v_u16_add_vb(ps2, gs2, 0, ps2, is_g0, 1);
                ps3 = v_u16_add_vb(ps3, gs3, 0, ps3, is_g0, 1);

                ushort128 d0 = gt_0 + gs0, d1 = gt_1 + gs1, d2 = gt_2 + gs2, d3 = gt_3 + gs3;
                d0 += V4M_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d1 += V4M_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d2 += V4M_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d3 += V4M_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d0 += V4M_DG_U16(d0, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d1 += V4M_DG_U16(d1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d2 += V4M_DG_U16(d2, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d3 += V4M_DG_U16(d3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps0 = (ps0 + V4M_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e0;
                ps1 = (ps1 + V4M_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e1;
                ps2 = (ps2 + V4M_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e2;
                ps3 = (ps3 + V4M_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e3;

                const ushort128 te0 = V4M_DG_U16(d0, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te1 = V4M_DG_U16(d1, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te2 = V4M_DG_U16(d2, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te3 = V4M_DG_U16(d3, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);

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

                v4m_sc[t + 0] = v_u16_mov_vb(all16, 0, z16, tk0, 0);
                v4m_sc[t + 1] = v_u16_mov_vb(all16, 0, z16, tk1, 0);
                v4m_sc[t + 2] = v_u16_mov_vb(all16, 0, z16, tk2, 0);
                v4m_sc[t + 3] = v_u16_mov_vb(all16, 0, z16, tk3, 0);
            }
        }

        // ---- Pass 2B: Hardware `v_i32_st_tnsr_sqz` directly into `blk_ids` ----
        const int5 dst_blk = (int5){0, r, 0, 0, 0};
        reset_sqz_cntr(0, 0);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_t; ++t) {
            const short128 m16 = *((const short128*)&v4m_sc[t]);
            const int128   m32 = convert_short128_to_int128(m16, SW_LINEAR);
            const bool256  blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
            const bool256  bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
            const int base = t << 7;
            const int64 id_lo = v_i32_ld_tnsr_b((int5){base,      r, 0, 0, 0}, cand_ids);
            const int64 id_hi = v_i32_ld_tnsr_b((int5){base + 64, r, 0, 0, 0}, cand_ids);
            v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, id_lo, 0, blo, 0);
            v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, id_hi, 0, bhi, 0);
        }
        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
    }
}
