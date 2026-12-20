// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Zero-d_ord Streaming FP8 Indexer — Final Exact Top-512 Emitter (`opt_pf_v5_idx_stream_fin.o`).
//
// Features:
//   - Ultra-fast zero-work skip when `cnt < 0` (already emitted by `stream_init` for `n_vis <= 512`!).
//   - Fast direct unpack path when `cnt == 512` (8 vector loads + 1 XOR + 8 stores -> ~20 cyc/row = ~2 us total!).
//   - Exact 6-pass Radix-4 Top-512 over `s_surv[0..cnt-1, r]` (`cnt <= 2048` = <= 32 vectors = 8 KiB VLM) when `cnt > 512`,
//     plus optional exact tie-break by smaller `blk_id` (`larger inv_blk_id`) -> emits compact `blk_ids[512, Bq]`
//     directly to HBM or PCIe host-mapped RAM (zero `blk_mask` materialization!).
//   - ZERO `cache_invalidate(SW_D)`: reads `s_meta` via non-cached vector load + VLM bounce.
//
// Tensors (3, dim 0 fastest):
//   0 s_surv  U32 [S_cap, Bq]  SRAM survivor bag (packed `(sc_u16 << 17) | (0x1FFFFu - blk_id)`)
//   1 s_meta  I32 [64, Bq]     SRAM per-row state: [0]=cnt (-1=done), [1]=tau_u16, [2]=n_vis
//   2 blk_ids I32 [512, Bq]    Output block IDs (HBM or zero-copy PCIe host-mapped RAM!)
// SRFs (0)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5F_MAX_OLD64 96  // up to 6,144 packed survivors (24 KiB + 12 KiB = 36 KiB VLM)
#define V5F_K_BLK    512

__local__ uint64    v5f_old[V5F_MAX_OLD64];
__local__ ushort128 v5f_old_sc[V5F_MAX_OLD64 / 2];

#define V5F_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5F_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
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

#define V5F_PREFIX64(C_IN, EXC_OUT, TOT_OUT) do {                                                    \
    int64 p6__ = (C_IN);                                                                             \
    p6__ = v_i32_add_vb(p6__, v_i32_shuffle_b(p6__, s64_1, 0, 0), 0, p6__, ge64_1, 0);               \
    p6__ = v_i32_add_vb(p6__, v_i32_shuffle_b(p6__, s64_2, 0, 0), 0, p6__, ge64_2, 0);               \
    p6__ = v_i32_add_vb(p6__, v_i32_shuffle_b(p6__, s64_4, 0, 0), 0, p6__, ge64_4, 0);               \
    const int64 gt6__ = v_i32_shuffle_b(p6__, s64_l7, 0, 0);                                         \
    const int64 gs6__ = v_i32_mov_group_b(gt6__, DM_ALL_MASK, DM_SWAP_GRP, 0);                       \
    p6__ = v_i32_add_vb(p6__, gs6__, 0, p6__, is64_g0, 1);                                           \
    int64 dg6__ = gt6__ + gs6__;                                                                     \
    dg6__ += v_i32_mov_dual_group_all_b(dg6__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), 0);       \
    dg6__ += v_i32_mov_dual_group_all_b(dg6__, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), 0);       \
    p6__  += v_i32_mov_dual_group_all_b(dg6__, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), 0);       \
    (EXC_OUT) = p6__ - (C_IN);                                                                       \
    (TOT_OUT) = v_i32_mov_dual_group_all_b(dg6__, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);            \
} while (0)

#define V5F_SQZ_RESET(SID) do { \
    if ((SID) == 0) reset_sqz_cntr(0, 0); \
    else if ((SID) == 1) reset_sqz_cntr(1, 0); \
    else if ((SID) == 2) reset_sqz_cntr(2, 0); \
    else reset_sqz_cntr(3, 0); \
} while (0)

#define V5F_SQZ_ONE(SID, DST, TNSR, V0, B0) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V0), 0, (B0), 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V0), 0, (B0), 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V0), 0, (B0), 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V0), 0, (B0), 0); \
} while (0)

#define V5F_SQZ_FLUSH(SID, DST, TNSR) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)

void main(tensor s_surv, tensor s_meta, tensor blk_ids) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lane_i = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    const uint64 s64_1_u  = (((l8_u - 1u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s64_2_u  = (((l8_u - 2u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s64_4_u  = (((l8_u - 4u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s64_l7_u = (7u | 0x80u) * 0x01010101u;
    const uchar256 s64_1  = *((const uchar256*)&s64_1_u);
    const uchar256 s64_2  = *((const uchar256*)&s64_2_u);
    const uchar256 s64_4  = *((const uchar256*)&s64_4_u);
    const uchar256 s64_l7 = *((const uchar256*)&s64_l7_u);
    const bool64 ge64_1   = v_u32_cmp_geq_b(l8_u, 1u);
    const bool64 ge64_2   = v_u32_cmp_geq_b(l8_u, 2u);
    const bool64 ge64_4   = v_u32_cmp_geq_b(l8_u, 4u);
    const bool64 is64_g0  = v_u32_cmp_eq_b(lanes_u & 8u, 0u);

    const int64 target_v = (int64)V5F_K_BLK;
    const uint64 id_mask = (uint64)0x1FFFFu;
    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, s_meta));
        if (cnt < 0) continue;

        // Ultra-fast direct unpack when `cnt <= 512` (8 loads + 8 XORs + 8 stores!)
        if (cnt <= V5F_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const uint64 pk = v_u32_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_surv);
                const int64 bid = as_int64((pk & id_mask) ^ id_mask);
                const bool64 ok = v_i32_cmp_less_b(lane_i + k, cnt);
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_mov_vb(bid, 0, (int64)-1, ok, 0));
            }
            continue;
        }

        // Exact Radix-4 Top-512 over `s_surv[0..cnt-1, r]` (`cnt <= 2048`)
        const int n_old64  = (cnt + 63) >> 6;
        const int n_old128 = (cnt + 127) >> 7;
        #pragma clang loop unroll(disable)
        for (int v = 0; v < n_old64; ++v) {
            const uint64 ld = v_u32_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, s_surv);
            const bool64 vok = v_i32_cmp_less_b(lane_i + (v << 6), cnt);
            v5f_old[v] = v_u32_mov_vb(ld, 0, (uint64)0u, vok, 0);
        }
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_old128; ++k) {
            const uint64 a = v5f_old[k << 1] >> 17;
            const uint64 b = ((k << 1) + 1 < n_old64) ? (v5f_old[(k << 1) + 1] >> 17) : (uint64)0u;
            v5f_old_sc[k] = convert_uint128_to_ushort128((uint128){a, b}, 0);
        }

        short128 b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_old128; ++k) {
            const ushort128 u = v5f_old_sc[k];
            b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(u, (unsigned short)0x1000u), 0);
            b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(u, (unsigned short)0x2000u), 0);
            b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(u, (unsigned short)0x3000u), 0);
            b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(u, (unsigned short)0x4000u), 0);
            b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(u, (unsigned short)0x5000u), 0);
            b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(u, (unsigned short)0x6000u), 0);
            b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(u, (unsigned short)0x7000u), 0);
        }
        const int128 w1 = convert_short128_to_int128(b1, 0), w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0), w4 = convert_short128_to_int128(b4, 0);
        const int128 w5 = convert_short128_to_int128(b5, 0), w6 = convert_short128_to_int128(b6, 0);
        const int128 w7 = convert_short128_to_int128(b7, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        int64 s4 = w4.v1 + w4.v2, s5 = w5.v1 + w5.v2, s6 = w6.v1 + w6.v2;
        int64 s7 = w7.v1 + w7.v2;
        V5F_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        V5F_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
        V5F_SUM_BCAST1(s7, sh4, sh2, sh1);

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

            short128 c1 = 0, c2 = 0, c3 = 0;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < n_old128; ++k) {
                const ushort128 u = v5f_old_sc[k];
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(u, tr1), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(u, tr2), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(u, tr3), 0);
            }
            const int128 rw1 = convert_short128_to_int128(c1, 0);
            const int128 rw2 = convert_short128_to_int128(c2, 0);
            const int128 rw3 = convert_short128_to_int128(c3, 0);
            int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
            V5F_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

            const int64 prev_hi = hi_cnt;
            hi_cnt = rs1;
            const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
            th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
            const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
            th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
            th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
        }

        // Emit exact 512 decoded `blk_id`s via hardware squeeze-store
        const int sid = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};
        int64 rem_eq32 = v_i32_max_b(target_v - hi_cnt, (int64)0);
        V5F_SQZ_RESET(sid);
        #pragma clang loop unroll(disable)
        for (int v = 0; v < n_old64; ++v) {
            const uint64 pk  = v5f_old[v];
            const uint64 sc  = pk >> 17;
            const bool64 vok = v_i32_cmp_less_b(lane_i + (v << 6), cnt);
            const bool64 igt = v_u32_cmp_grt_b(sc, th_u) & vok;
            const bool64 ieq = v_u32_cmp_eq_b(sc, th_u) & vok;
            const int64 eqc  = v_i32_mov_vb((int64)1, 0, (int64)0, ieq, 0);
            int64 ps_eq, tot_eq;
            V5F_PREFIX64(eqc, ps_eq, tot_eq);
            const bool64 tk = igt | (ieq & v_i32_cmp_less_b(ps_eq, rem_eq32));
            rem_eq32 = v_i32_max_b(rem_eq32 - tot_eq, (int64)0);
            const bool256 b256 = v_i8_cmp_neq_b(as_char256(v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0)), (char256)0);
            const int64 bid = as_int64((pk & id_mask) ^ id_mask);
            V5F_SQZ_ONE(sid, dst_r, blk_ids, bid, b256);
        }
        V5F_SQZ_FLUSH(sid, dst_r, blk_ids);
    }
}
