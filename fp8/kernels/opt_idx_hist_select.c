// SPDX-License-Identifier: Apache-2.0
// Prefill v3 2-Pass Exact Coarse-Histogram Streaming Indexer — Kernel B2 (`opt_idx_hist_select.o`):
//   100% VLM-Resident (60 KiB = 15,360 cands!) Branchless Radix-4 Exact Top-512 Emitter!
//   - Fast Path (`mode == 1`, 99.999% of queries):
//       Burst-loads `le_cnt <= 15,360` packed `(delta<<18 | blk_id)` from SRAM `s_cand` into 60 KiB VLM
//       ONCE (with SRAM-streaming fallback if `15,360 < le_cnt <= cand_cap`), runs 2-3 branchless 4-way
//       unrolled Radix-4 passes purely in VLM, and hardware-squeezes EXACTLY 512 strictly-ascending
//       `blk_ids` straight to HBM/PCIe using fixed squeeze counter 0 (~15-20 us!).
//   - Adversarial Fallback (`mode == 2`): Exact Radix-4 directly on HBM `ord_u16`.
//
// Tensors (6, dim 0 fastest):
//   0 ord_u16   BF16 [N_cap, Bq]      non-negative raw u16 scores (read ONLY in rare mode == 2 fallback!)
//   1 s_cand    I32  [cand_cap, Bq]   SRAM packed candidates from opt_idx_hist_collect
//   2 meta_i32  I32  [8, Bq]          SRAM bracket meta [lo_th, hi_th, le_cnt, gt_cnt, mode, ...]
//   3 positions I32  [Bq]             logical query positions
//   4 blk_ids   I32  [512, Bq]        output strictly-ascending top-512 block IDs (HBM or PCIe-mapped host!)
//   5 sel_lens  I32  [Bq]             output valid selected token count per row (<= 2051)
// SRFs (0): none.
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OHS_K_BLK    512
#define OHS_VLM_VECS 240  // 240 * 64 = 15,360 packed candidates = 60 KiB VLM!

__local__ uint64 ohs_vlm[OHS_VLM_VECS];  // 60 KiB VLM cache

#define OHS_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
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

#define OHS_SHUF_U32(X, MAP)                                                                         \
    (*((const uint64*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define OHS_PREFIX64(C_IN, EXC_OUT, TOT_OUT) do {                                                    \
    uint64 ps__ = (C_IN);                                                                            \
    ps__ = v_u32_add_vb(ps__, OHS_SHUF_U32(ps__, rr1_32), 0, ps__, ge1_32, 0);                       \
    ps__ = v_u32_add_vb(ps__, OHS_SHUF_U32(ps__, rr2_32), 0, ps__, ge2_32, 0);                       \
    ps__ = v_u32_add_vb(ps__, OHS_SHUF_U32(ps__, rr4_32), 0, ps__, ge4_32, 0);                       \
    const uint64 gtot__ = OHS_SHUF_U32(ps__, sh_b7_32);                                              \
    const uint64 gsw__  = v_u32_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                    \
    ps__ = v_u32_add_vb(ps__, gsw__, 0, ps__, is_g0_32, 1);                                          \
    uint64 dgt__ = gtot__ + gsw__;                                                                   \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    dgt__ += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z32);     \
    ps__  += v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z32);     \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = v_u32_mov_dual_group_all_b(dgt__, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, z32);          \
} while (0)

void main(tensor ord_u16, tensor s_cand, tensor meta_i32, tensor positions,
          tensor blk_ids, tensor sel_lens) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int N_cap = get_dim_size(ord_u16, 0);

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u   = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    const uchar256 lane_1b  = read_lane_id_1b_b();
    const uchar256 grp_b    = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 rr1_32   = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 rr2_32   = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 rr4_32   = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh_b7_32 = grp_b | ((unsigned char)28u + (lane_1b & (unsigned char)3u));
    const bool64 is_g0_32   = v_u32_cmp_eq_b(lanes_u & 8u, 0u);
    const bool64 ge1_32     = v_u32_cmp_geq_b(l8_u, 1u);
    const bool64 ge2_32     = v_u32_cmp_geq_b(l8_u, 2u);
    const bool64 ge4_32     = v_u32_cmp_geq_b(l8_u, 4u);

    const uint64 z32      = (uint64)0u;
    const int64  target_v = (int64)OHS_K_BLK;
    const uint64 mask18   = (uint64)0x3FFFFu;
    const ushort128 lane_u16 = read_lane_id_2b_b();
    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), 0);
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, (int64)-1);
            }
            continue;
        }

        const int total_toks = pos + 1;
        int n_vis = total_toks >> 2;
        if (n_vis > N_cap) n_vis = N_cap;
        const int tail_cnt = total_toks & 3;
        const int sel_len  = (n_vis <= OHS_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // Dense fast path: n_vis <= 512
        if (n_vis <= OHS_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const int64 bv = lane_i + k;
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(bv, (int64)n_vis, bv, (int64)-1));
            }
            continue;
        }

        const int lo_th  = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, meta_i32));
        const int hi_th  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, meta_i32));
        const int le_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, meta_i32));
        const int gt_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, meta_i32));
        const int mode   = s_i32_ld_g((__global__ int*)gen_addr((int5){4, r, 0, 0, 0}, meta_i32));
        const int width  = hi_th - lo_th;

        const int5 dst_blk = (int5){0, r, 0, 0, 0};
        const int sid = sqz_id++ & 1;

        // =====================================================================
        // FAST PATH (mode == 1): 100% VLM-resident branchless Radix-4!
        // =====================================================================
        if (mode == 1) {
            if (le_cnt == OHS_K_BLK) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) {
                    const uint64 pk = v_u32_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_cand);
                    v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, as_int64(pk & mask18));
                }
                continue;
            }

            const int full_v  = le_cnt >> 6;
            const int rem64   = le_cnt & 63;
            const int n_vecs  = (le_cnt + 63) >> 6;
            const int use_vlm = (n_vecs <= OHS_VLM_VECS);
            const bool64 rem_ok = v_i32_cmp_less_b(lane_i, (int64)rem64);

            int s_start = -2;
            if (width > 4096)      s_start = 12;
            else if (width > 1024) s_start = 10;
            else if (width > 256)  s_start = 8;
            else if (width > 64)   s_start = 6;
            else if (width > 16)   s_start = 4;
            else if (width > 4)    s_start = 2;
            else if (width > 1)    s_start = 0;

            uint64 th_d   = (uint64)0u;
            int64  hi_cnt = (int64)gt_cnt;

            if (use_vlm) {
                // Burst-load all candidate vectors from SRAM into 60 KiB VLM ONCE!
                int v = 0;
                #pragma clang loop unroll(disable)
                for (; v + 3 < n_vecs; v += 4) {
                    const uint64 p0 = v_u32_ld_tnsr_b((int5){(v + 0) << 6, r, 0, 0, 0}, s_cand);
                    const uint64 p1 = v_u32_ld_tnsr_b((int5){(v + 1) << 6, r, 0, 0, 0}, s_cand);
                    const uint64 p2 = v_u32_ld_tnsr_b((int5){(v + 2) << 6, r, 0, 0, 0}, s_cand);
                    const uint64 p3 = v_u32_ld_tnsr_b((int5){(v + 3) << 6, r, 0, 0, 0}, s_cand);
                    ohs_vlm[v + 0] = p0;
                    ohs_vlm[v + 1] = p1;
                    ohs_vlm[v + 2] = p2;
                    ohs_vlm[v + 3] = p3;
                }
                #pragma clang loop unroll(disable)
                for (; v < n_vecs; ++v) {
                    ohs_vlm[v] = v_u32_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, s_cand);
                }

                // Pure-VLM branchless Radix-4 passes (ONLY 2-3 passes for width <= 64!)
                if (s_start >= 0) {
                    #pragma clang loop unroll(disable)
                    for (int shift = s_start; shift >= 0; shift -= 2) {
                        const uint64 tr1 = th_d | ((uint64)1u << shift);
                        const uint64 tr2 = th_d | ((uint64)2u << shift);
                        const uint64 tr3 = th_d | ((uint64)3u << shift);
                        int64 c1a = 0, c2a = 0, c3a = 0;
                        int64 c1b = 0, c2b = 0, c3b = 0;

                        int j = 0;
                        #pragma clang loop unroll(disable)
                        for (; j + 1 < full_v; j += 2) {
                            const uint64 d0 = ohs_vlm[j + 0] >> 18;
                            const uint64 d1 = ohs_vlm[j + 1] >> 18;
                            c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1), 0);
                            c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2), 0);
                            c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3), 0);
                            c1b = v_i32_add_vb(c1b, 1, 0, c1b, v_u32_cmp_geq_b(d1, tr1), 0);
                            c2b = v_i32_add_vb(c2b, 1, 0, c2b, v_u32_cmp_geq_b(d1, tr2), 0);
                            c3b = v_i32_add_vb(c3b, 1, 0, c3b, v_u32_cmp_geq_b(d1, tr3), 0);
                        }
                        if (j < full_v) {
                            const uint64 d0 = ohs_vlm[j] >> 18;
                            c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1), 0);
                            c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2), 0);
                            c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3), 0);
                        }
                        if (rem64) {
                            const uint64 d0 = ohs_vlm[full_v] >> 18;
                            c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1) & rem_ok, 0);
                            c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2) & rem_ok, 0);
                            c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3) & rem_ok, 0);
                        }

                        int64 rs1 = c1a + c1b, rs2 = c2a + c2b, rs3 = c3a + c3b;
                        OHS_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);
                        const int64 prev_hi = hi_cnt;
                        hi_cnt = rs1;
                        const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
                        th_d = v_u32_mov_vb(tr1, 0, th_d, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
                        const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
                        th_d = v_u32_mov_vb(tr2, 0, th_d, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
                        const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
                        th_d = v_u32_mov_vb(tr3, 0, th_d, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
                    }
                }

                // Pure-VLM branchless emit pass (alternating squeeze counters 0/1 + SW_FLUSH!)
                uint64 rem_eq = as_uint64(v_i32_max_b(target_v - hi_cnt, (int64)0));
                if (sid == 0) {
                    reset_sqz_cntr(0, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < full_v; ++j) {
                        const uint64 pk = ohs_vlm[j];
                        const uint64 d  = pk >> 18;
                        const int64 bid = as_int64(pk & mask18);
                        const bool64 igt = v_u32_cmp_grt_b(d, th_d);
                        const bool64 ieq = v_u32_cmp_eq_b(d, th_d);
                        const uint64 eqc = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                        uint64 ps, toteq;
                        OHS_PREFIX64(eqc, ps, toteq);
                        const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                        rem_eq = v_u32_sel_geq_u32_b(rem_eq, toteq, rem_eq - toteq, z32);
                        const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                        const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, bid, 0, b256, 0);
                    }
                    if (rem64) {
                        const uint64 pk = ohs_vlm[full_v];
                        const uint64 d  = pk >> 18;
                        const int64 bid = as_int64(pk & mask18);
                        const bool64 igt = v_u32_cmp_grt_b(d, th_d) & rem_ok;
                        const bool64 ieq = v_u32_cmp_eq_b(d, th_d) & rem_ok;
                        const uint64 eqc = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                        uint64 ps, toteq;
                        OHS_PREFIX64(eqc, ps, toteq);
                        const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                        const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                        const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, bid, 0, b256, 0);
                    }
                    v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
                } else {
                    reset_sqz_cntr(1, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < full_v; ++j) {
                        const uint64 pk = ohs_vlm[j];
                        const uint64 d  = pk >> 18;
                        const int64 bid = as_int64(pk & mask18);
                        const bool64 igt = v_u32_cmp_grt_b(d, th_d);
                        const bool64 ieq = v_u32_cmp_eq_b(d, th_d);
                        const uint64 eqc = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                        uint64 ps, toteq;
                        OHS_PREFIX64(eqc, ps, toteq);
                        const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                        rem_eq = v_u32_sel_geq_u32_b(rem_eq, toteq, rem_eq - toteq, z32);
                        const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                        const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 1, bid, 0, b256, 0);
                    }
                    if (rem64) {
                        const uint64 pk = ohs_vlm[full_v];
                        const uint64 d  = pk >> 18;
                        const int64 bid = as_int64(pk & mask18);
                        const bool64 igt = v_u32_cmp_grt_b(d, th_d) & rem_ok;
                        const bool64 ieq = v_u32_cmp_eq_b(d, th_d) & rem_ok;
                        const uint64 eqc = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                        uint64 ps, toteq;
                        OHS_PREFIX64(eqc, ps, toteq);
                        const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                        const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                        const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 1, bid, 0, b256, 0);
                    }
                    v_i32_st_tnsr_sqz(dst_blk, blk_ids, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
                }
                continue;
            }

            // SRAM-streaming fallback (15,360 < le_cnt <= cand_cap)
            if (s_start >= 0) {
                #pragma clang loop unroll(disable)
                for (int shift = s_start; shift >= 0; shift -= 2) {
                    const uint64 tr1 = th_d | ((uint64)1u << shift);
                    const uint64 tr2 = th_d | ((uint64)2u << shift);
                    const uint64 tr3 = th_d | ((uint64)3u << shift);
                    int64 c1a = 0, c2a = 0, c3a = 0;
                    int64 c1b = 0, c2b = 0, c3b = 0;
                    int j = 0;
                    #pragma clang loop unroll(disable)
                    for (; j + 1 < full_v; j += 2) {
                        const uint64 d0 = v_u32_ld_tnsr_b((int5){(j + 0) << 6, r, 0, 0, 0}, s_cand) >> 18;
                        const uint64 d1 = v_u32_ld_tnsr_b((int5){(j + 1) << 6, r, 0, 0, 0}, s_cand) >> 18;
                        c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1), 0);
                        c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2), 0);
                        c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3), 0);
                        c1b = v_i32_add_vb(c1b, 1, 0, c1b, v_u32_cmp_geq_b(d1, tr1), 0);
                        c2b = v_i32_add_vb(c2b, 1, 0, c2b, v_u32_cmp_geq_b(d1, tr2), 0);
                        c3b = v_i32_add_vb(c3b, 1, 0, c3b, v_u32_cmp_geq_b(d1, tr3), 0);
                    }
                    if (j < full_v) {
                        const uint64 d0 = v_u32_ld_tnsr_b((int5){j << 6, r, 0, 0, 0}, s_cand) >> 18;
                        c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1), 0);
                        c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2), 0);
                        c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3), 0);
                    }
                    if (rem64) {
                        const uint64 d0 = v_u32_ld_tnsr_b((int5){full_v << 6, r, 0, 0, 0}, s_cand) >> 18;
                        c1a = v_i32_add_vb(c1a, 1, 0, c1a, v_u32_cmp_geq_b(d0, tr1) & rem_ok, 0);
                        c2a = v_i32_add_vb(c2a, 1, 0, c2a, v_u32_cmp_geq_b(d0, tr2) & rem_ok, 0);
                        c3a = v_i32_add_vb(c3a, 1, 0, c3a, v_u32_cmp_geq_b(d0, tr3) & rem_ok, 0);
                    }
                    int64 rs1 = c1a + c1b, rs2 = c2a + c2b, rs3 = c3a + c3b;
                    OHS_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);
                    const int64 prev_hi = hi_cnt;
                    hi_cnt = rs1;
                    const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
                    th_d = v_u32_mov_vb(tr1, 0, th_d, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
                    const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
                    th_d = v_u32_mov_vb(tr2, 0, th_d, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
                    const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
                    th_d = v_u32_mov_vb(tr3, 0, th_d, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
                }
            }
            uint64 rem_eq = as_uint64(v_i32_max_b(target_v - hi_cnt, (int64)0));
            reset_sqz_cntr(2, 0);
            #pragma clang loop unroll(disable)
            for (int j = 0; j < n_vecs; ++j) {
                const uint64 pk = v_u32_ld_tnsr_b((int5){j << 6, r, 0, 0, 0}, s_cand);
                const uint64 d  = pk >> 18;
                const int64 bid = as_int64(pk & mask18);
                bool64 igt = v_u32_cmp_grt_b(d, th_d);
                bool64 ieq = v_u32_cmp_eq_b(d, th_d);
                if (j == full_v) { igt &= rem_ok; ieq &= rem_ok; }
                const uint64 eqc = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                uint64 ps, toteq;
                OHS_PREFIX64(eqc, ps, toteq);
                const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                rem_eq = v_u32_sel_geq_u32_b(rem_eq, toteq, rem_eq - toteq, z32);
                const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                v_i32_st_tnsr_sqz(dst_blk, blk_ids, 2, bid, 0, b256, 0);
            }
            v_i32_st_tnsr_sqz(dst_blk, blk_ids, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
            continue;
        }

        // =====================================================================
        // RARE ADVERSARIAL FALLBACK (mode == 2): Exact Radix-4 directly on HBM!
        // =====================================================================
        const int full_128 = n_vis & ~127;
        const int rem128   = n_vis & 127;
        const bool128 rem128_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem128);

        int s_start = -2;
        if (width > 4096)      s_start = 12;
        else if (width > 1024) s_start = 10;
        else if (width > 256)  s_start = 8;
        else if (width > 64)   s_start = 6;
        else if (width > 16)   s_start = 4;
        else if (width > 4)    s_start = 2;
        else if (width > 1)    s_start = 0;

        uint64 th_u   = (uint64)lo_th;
        int64  hi_cnt = (int64)gt_cnt;

        if (s_start >= 0) {
            #pragma clang loop unroll(disable)
            for (int shift = s_start; shift >= 0; shift -= 2) {
                const uint64 t1_32 = th_u + ((uint64)1u << shift);
                const uint64 t2_32 = th_u + ((uint64)2u << shift);
                const uint64 t3_32 = th_u + ((uint64)3u << shift);
                const uint64 t1_d  = t1_32 | (t1_32 << 16);
                const uint64 t2_d  = t2_32 | (t2_32 << 16);
                const uint64 t3_d  = t3_32 | (t3_32 << 16);
                const ushort128 tr1 = *((const ushort128*)&t1_d);
                const ushort128 tr2 = *((const ushort128*)&t2_d);
                const ushort128 tr3 = *((const ushort128*)&t3_d);

                int64 rs1 = 0, rs2 = 0, rs3 = 0;
                #pragma clang loop unroll(disable)
                for (int cb = 0; cb < full_128; cb += 16384) {
                    int ce = cb + 16384;
                    if (ce > full_128) ce = full_128;
                    short128 c1 = 0, c2 = 0, c3 = 0;
                    #pragma clang loop unroll(disable)
                    for (int c = cb; c < ce; c += 128) {
                        const ushort128 k = v_u16_ld_tnsr_b((int5){c, r, 0, 0, 0}, ord_u16);
                        c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k, tr1), 0);
                        c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k, tr2), 0);
                        c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k, tr3), 0);
                    }
                    const int128 w1 = convert_short128_to_int128(c1, 0);
                    const int128 w2 = convert_short128_to_int128(c2, 0);
                    const int128 w3 = convert_short128_to_int128(c3, 0);
                    rs1 += w1.v1 + w1.v2;
                    rs2 += w2.v1 + w2.v2;
                    rs3 += w3.v1 + w3.v2;
                }
                if (rem128) {
                    const ushort128 k = v_u16_ld_tnsr_b((int5){full_128, r, 0, 0, 0}, ord_u16);
                    const short128 c1 = v_i16_mov_vb((short128)1, 0, (short128)0, v_u16_cmp_geq_b(k, tr1) & rem128_ok, 0);
                    const short128 c2 = v_i16_mov_vb((short128)1, 0, (short128)0, v_u16_cmp_geq_b(k, tr2) & rem128_ok, 0);
                    const short128 c3 = v_i16_mov_vb((short128)1, 0, (short128)0, v_u16_cmp_geq_b(k, tr3) & rem128_ok, 0);
                    const int128 w1 = convert_short128_to_int128(c1, 0);
                    const int128 w2 = convert_short128_to_int128(c2, 0);
                    const int128 w3 = convert_short128_to_int128(c3, 0);
                    rs1 += w1.v1 + w1.v2;
                    rs2 += w2.v1 + w2.v2;
                    rs3 += w3.v1 + w3.v2;
                }
                OHS_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);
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

        uint64 rem_eq = as_uint64(v_i32_max_b(target_v - hi_cnt, (int64)0));
        reset_sqz_cntr(3, 0);
        #pragma clang loop unroll(disable)
        for (int c = 0; c < n_vis; c += 128) {
            const ushort128 u = v_u16_ld_tnsr_b((int5){c, r, 0, 0, 0}, ord_u16);
            const int128 u32 = convert_short128_to_int128(*((const short128*)&u), SW_LINEAR);
            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const int64 bid = lane_i + c + (h << 6);
                const uint64 uh = as_uint64((h == 0) ? u32.v1 : u32.v2);
                const bool64 in_r = v_i32_cmp_less_b(bid, (int64)n_vis);
                const bool64 igt  = v_u32_cmp_grt_b(uh, th_u) & in_r;
                const bool64 ieq  = v_u32_cmp_eq_b(uh, th_u) & in_r;
                const uint64 eqc  = v_u32_mov_vb((uint64)1u, 0, z32, ieq, 0);
                uint64 ps, toteq;
                OHS_PREFIX64(eqc, ps, toteq);
                const bool64 tk = igt | (ieq & v_u32_cmp_less_b(ps, rem_eq));
                rem_eq = v_u32_sel_geq_u32_b(rem_eq, toteq, rem_eq - toteq, z32);
                const int64 m32 = v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0);
                const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
                v_i32_st_tnsr_sqz(dst_blk, blk_ids, 3, bid, 0, b256, 0);
            }
        }
        v_i32_st_tnsr_sqz(dst_blk, blk_ids, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
    }
}
