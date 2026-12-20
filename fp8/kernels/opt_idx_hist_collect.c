// SPDX-License-Identifier: Apache-2.0
// Prefill v3 2-Pass Exact Coarse-Histogram Streaming Indexer — Kernel B1 (`opt_idx_hist_collect.o`):
//   Branchless 4-Vector (512-Block) Lockstep Hardware Squeeze into SRAM `s_cand`!
//   - Rotates hardware squeeze counters 0 / 1 across rows (OUTSIDE inner loop -> 0 inner branches,
//     0 SPU-vs-ST counter reset hazard!) + flushes at end of every row.
//
// Tensors (5, dim 0 fastest):
//   0 ord_u16   BF16 [N_cap, Bq]         non-negative raw u16 scores (0x0000..0x7F7F) in HBM
//   1 hist_i32  I32  [64, Bq]            cumulative counts at OH_TH_0..11 (SRAM)
//   2 positions I32  [Bq]                logical query positions
//   3 s_cand    I32  [cand_cap, Bq]      output SRAM packed candidate buffer (delta<<18 | blk_id)
//   4 meta_i32  I32  [8, Bq]             output per-row bracket meta [lo_th, hi_th, le_cnt, gt_cnt, mode, 0, 0, 0]
// SRFs (0): none.
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OHC_K_BLK 512

#define OHC_SQZ_256(SID, DST, T_CAND, UA, UB, C_BASE, LO_V, LANE_I, C16383) do {                     \
    const int128 _a = convert_short128_to_int128(*((const short128*)&(UA)), SW_LINEAR);              \
    const int128 _b = convert_short128_to_int128(*((const short128*)&(UB)), SW_LINEAR);              \
    const bool64 _k0 = v_i32_cmp_geq_b(_a.v1, (LO_V));                                               \
    const bool64 _k1 = v_i32_cmp_geq_b(_a.v2, (LO_V));                                               \
    const bool64 _k2 = v_i32_cmp_geq_b(_b.v1, (LO_V));                                               \
    const bool64 _k3 = v_i32_cmp_geq_b(_b.v2, (LO_V));                                               \
    const int64 _d0 = v_i32_min_b(_a.v1 - (LO_V), (C16383));                                         \
    const int64 _d1 = v_i32_min_b(_a.v2 - (LO_V), (C16383));                                         \
    const int64 _d2 = v_i32_min_b(_b.v1 - (LO_V), (C16383));                                         \
    const int64 _d3 = v_i32_min_b(_b.v2 - (LO_V), (C16383));                                         \
    const int64 _m0 = v_i32_mov_vb((int64)-1, 0, (int64)0, _k0, 0);                                  \
    const int64 _m1 = v_i32_mov_vb((int64)-1, 0, (int64)0, _k1, 0);                                  \
    const int64 _m2 = v_i32_mov_vb((int64)-1, 0, (int64)0, _k2, 0);                                  \
    const int64 _m3 = v_i32_mov_vb((int64)-1, 0, (int64)0, _k3, 0);                                  \
    const int64 _p0 = (_d0 << 18) | ((LANE_I) + ((C_BASE) +   0));                                   \
    const int64 _p1 = (_d1 << 18) | ((LANE_I) + ((C_BASE) +  64));                                   \
    const int64 _p2 = (_d2 << 18) | ((LANE_I) + ((C_BASE) + 128));                                   \
    const int64 _p3 = (_d3 << 18) | ((LANE_I) + ((C_BASE) + 192));                                   \
    const bool256 _b0 = v_i8_cmp_neq_b(*((const char256*)&_m0), (char256)0);                         \
    const bool256 _b1 = v_i8_cmp_neq_b(*((const char256*)&_m1), (char256)0);                         \
    const bool256 _b2 = v_i8_cmp_neq_b(*((const char256*)&_m2), (char256)0);                         \
    const bool256 _b3 = v_i8_cmp_neq_b(*((const char256*)&_m3), (char256)0);                         \
    v_i32_st_tnsr_sqz((DST), (T_CAND), (SID), _p0, 0, _b0, 0);                                       \
    v_i32_st_tnsr_sqz((DST), (T_CAND), (SID), _p1, 0, _b1, 0);                                       \
    v_i32_st_tnsr_sqz((DST), (T_CAND), (SID), _p2, 0, _b2, 0);                                       \
    v_i32_st_tnsr_sqz((DST), (T_CAND), (SID), _p3, 0, _b3, 0);                                       \
} while (0)

#define OHC_RUN_ROW(SID) do {                                                                        \
    reset_sqz_cntr((SID), 0);                                                                        \
    const int full_512 = n_vis & ~511;                                                               \
    int c = 0;                                                                                       \
    if (full_512 > 0) {                                                                              \
        ushort128 p0 = v_u16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, ord_u16);                            \
        ushort128 p1 = v_u16_ld_tnsr_b((int5){128, r, 0, 0, 0}, ord_u16);                            \
        ushort128 p2 = v_u16_ld_tnsr_b((int5){256, r, 0, 0, 0}, ord_u16);                            \
        ushort128 p3 = v_u16_ld_tnsr_b((int5){384, r, 0, 0, 0}, ord_u16);                            \
        for (; c + 512 < full_512; c += 512) {                                                       \
            const ushort128 n0 = v_u16_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, ord_u16);              \
            const ushort128 n1 = v_u16_ld_tnsr_b((int5){c + 640, r, 0, 0, 0}, ord_u16);              \
            OHC_SQZ_256((SID), dst, s_cand, p0, p1, c,       lo_v, lane_i, c16383);                  \
            const ushort128 n2 = v_u16_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, ord_u16);              \
            const ushort128 n3 = v_u16_ld_tnsr_b((int5){c + 896, r, 0, 0, 0}, ord_u16);              \
            OHC_SQZ_256((SID), dst, s_cand, p2, p3, c + 256, lo_v, lane_i, c16383);                  \
            p0 = n0; p1 = n1; p2 = n2; p3 = n3;                                                      \
        }                                                                                            \
        OHC_SQZ_256((SID), dst, s_cand, p0, p1, c,       lo_v, lane_i, c16383);                      \
        OHC_SQZ_256((SID), dst, s_cand, p2, p3, c + 256, lo_v, lane_i, c16383);                      \
        c += 512;                                                                                    \
    }                                                                                                \
    for (; c < n_vis; c += 128) {                                                                    \
        ushort128 u = v_u16_ld_tnsr_b((int5){c, r, 0, 0, 0}, ord_u16);                               \
        if (c + 128 > n_vis) {                                                                       \
            const int left = n_vis - c;                                                              \
            u = v_u16_sel_less_u16_b(lane_u16, (unsigned short)left, u, (ushort128)0u);              \
        }                                                                                            \
        const int128 u32 = convert_short128_to_int128(*((const short128*)&u), SW_LINEAR);            \
        const int64 id0 = lane_i + c;                                                                \
        const int64 id1 = id0 + 64;                                                                  \
        const bool64 ok0 = v_i32_cmp_geq_b(u32.v1, lo_v) & v_i32_cmp_less_b(id0, (int64)n_vis);      \
        const bool64 ok1 = v_i32_cmp_geq_b(u32.v2, lo_v) & v_i32_cmp_less_b(id1, (int64)n_vis);      \
        const int64 m0 = v_i32_mov_vb((int64)-1, 0, (int64)0, ok0, 0);                               \
        const int64 m1 = v_i32_mov_vb((int64)-1, 0, (int64)0, ok1, 0);                               \
        const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m0), (char256)0);                       \
        const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m1), (char256)0);                       \
        const int64 p0 = (v_i32_min_b(u32.v1 - lo_v, c16383) << 18) | id0;                           \
        const int64 p1 = (v_i32_min_b(u32.v2 - lo_v, c16383) << 18) | id1;                           \
        v_i32_st_tnsr_sqz(dst, s_cand, (SID), p0, 0, b0, 0);                                         \
        v_i32_st_tnsr_sqz(dst, s_cand, (SID), p1, 0, b1, 0);                                         \
    }                                                                                                \
    v_i32_st_tnsr_sqz(dst, s_cand, (SID), (int64)0, SW_FLUSH, (bool256)0, 0);                        \
} while (0)

void main(tensor ord_u16, tensor hist_i32, tensor positions,
          tensor s_cand, tensor meta_i32) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int cand_cap = get_dim_size(s_cand, 0);
    const int N_cap    = get_dim_size(ord_u16, 0);

    const int th_tab[12] = {
        0x3F00, 0x4100, 0x41C0, 0x4200, 0x4220, 0x4240,
        0x4260, 0x4280, 0x42A0, 0x42C0, 0x4300, 0x4400
    };

    const int64 lane_i       = as_int64(read_lane_id_4b_b());
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const int64 c16383       = (int64)16383;
    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0 || ((pos + 1) >> 2) <= OHC_K_BLK) {
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, meta_i32, (int64)0, 7, 0);
            continue;
        }
        int n_vis = (pos + 1) >> 2;
        if (n_vis > N_cap) n_vis = N_cap;

        int hc[12];
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 12; ++k) {
            hc[k] = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, hist_i32));
        }

        int lo_th  = 0;
        int hi_th  = th_tab[0];
        int le_cnt = n_vis;
        int gt_cnt = hc[0];
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 12; ++k) {
            if (hc[k] >= OHC_K_BLK) {
                lo_th  = th_tab[k];
                le_cnt = hc[k];
                hi_th  = (k + 1 < 12) ? th_tab[k + 1] : 0x8000;
                gt_cnt = (k + 1 < 12) ? hc[k + 1] : 0;
            }
        }

        const int width = hi_th - lo_th;
        const int mode  = (le_cnt <= cand_cap && width <= 16382) ? 1 : 2;

        int64 mv = (int64)0;
        mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, (int64)lo_th,  mv);
        mv = v_i32_sel_eq_i32_b(lane_i, (int64)1, (int64)hi_th,  mv);
        mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)le_cnt, mv);
        mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)gt_cnt, mv);
        mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, (int64)mode,   mv);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, meta_i32, mv, 7, 0);

        if (mode != 1) continue;

        const int5 dst   = (int5){0, r, 0, 0, 0};
        const int64 lo_v = (int64)lo_th;
        const int sid = sqz_id++ & 1;
        if (sid == 0) { OHC_RUN_ROW(0); }
        else          { OHC_RUN_ROW(1); }
    }
}
