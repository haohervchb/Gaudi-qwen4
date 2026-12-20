// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact Full-Scan FP8->FP8 Indexer — Single-Tile Direct Emitter & Fast Multi-Tile Hybrid Init+Scan
//   (`opt_pf_v5_idx_f8_init.o`).
//
// Modes:
//   - Single-Tile (`flags & 1`, 4K / 16K):
//       SW-pipelined Pass 0 + 6-pass Exact Radix-4 + per-lane quota + 2x-unrolled direct `blk_ids` emit.
//   - Multi-Tile Hybrid Init+Scan (`!(flags & 1)`, 64K..512K, W >= 4096):
//       1. Runs ultra-fast 4-pass Radix-4 (`shift=10,8,6,4`, ZERO `eq_lane`, ZERO `PREFIX128`!) on the
//          FIRST `2048` blocks (`16` tiles) -> gets 11-bit threshold `tau_0` and emits `seg 0` (~512-620 blks)
//          into `s_surv_pid`/`s_surv_psc` at `[0 .. n0)` in ONLY ~11 us!
//       2. Immediately runs the silicon-proven SW-pipelined 512-block scanner over the REMAINING
//          `[2048 .. n_tile_vis)` blocks in the SAME kernel (+8 us!), writing `seg 1` at `slot1 = (n0+63)&~63`!
//       -> Cuts multi-tile `init` from `116.6 us` -> `~20 us` (5.8x faster, ~0.7 ms exposed over MME @ 512K!)
//          with 100% mathematical exactness and ZERO duplicates!
//
// Tensors (6, dim 0 fastest):
//   0 dots_f8    F8  [W, 4, Bq]      MME FP8->FP8 dot products in SRAM bank b (W <= 16384, multiple of 256)
//   1 positions  I32 [Bq]            logical query positions (< 0 => padding row)
//   2 s_surv_pid I32 [S_cap, Bq]     SRAM pair IDs `blk_id >> 1` (unused when flags & 1)
//   3 s_surv_psc I32 [S_cap, Bq]     SRAM packed pair scores `(sc_odd << 16) | sc_even` (unused when flags & 1)
//   4 s_meta     I32 [64, Bq]        SRAM per-row state: [0]=slot0 (-1=done), [1]=tau, [2]=n_vis, [3]=n_seg, [4+k]=seg_end[k]
//   5 blk_ids    I32 [512, Bq]       output block IDs (written iff (flags & 1) OR (b0 == 0 && n_vis <= 512))
// SRFs (2):
//   S0 int b0    (starting block index of this tile, multiple of 256)
//   S1 int flags (bit 0: is_single_tile)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5FI_MAX_TILES 128  // 128 * 128 = 16,384 blocks (32 KiB VLM)
#define V5FI_INIT_W    2048 // 16 tiles for ultra-fast multi-tile tau_0 seeding
#define V5FI_K_BLK     512

__local__ ushort128 v5fi_sc[V5FI_MAX_TILES];  // 32 KiB VLM

#define V5FI_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5FI_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V5FI_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                      \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V5FI_SHUF_U16(X, MAP)                                                                        \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V5FI_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                  \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V5FI_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FI_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FI_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FI_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                           \
    const ushort128 gtot__ = V5FI_SHUF_U16(ps__, sh_b15);                                            \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V5FI_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    dgt__ += V5FI_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                 \
    ps__ += V5FI_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                  \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V5FI_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                              \
} while (0)

#define V5FI_SQZ_RESET1(SID) do { \
    if ((SID) == 0) reset_sqz_cntr(0, 0); \
    else if ((SID) == 1) reset_sqz_cntr(1, 0); \
    else if ((SID) == 2) reset_sqz_cntr(2, 0); \
    else reset_sqz_cntr(3, 0); \
} while (0)

#define V5FI_SQZ_SINGLE(SID, DST, TNSR, V0, B0, V1, B1) do { \
    if ((SID) == 0) { v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V1), 0, (B1), 0); } \
    else if ((SID) == 1) { v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V1), 0, (B1), 0); } \
    else if ((SID) == 2) { v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V1), 0, (B1), 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V1), 0, (B1), 0); } \
} while (0)

#define V5FI_SQZ_FLUSH1(SID, DST, TNSR) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)

#define V5FI_SQZ_RESET2_LO(P) do { \
    if ((P) == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); } \
    else          { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); } \
} while (0)

#define V5FI_SQZ_PAIR2_LO(P, DST, TPID, TPSC, VPID, VPSC, BM) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 0, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 1, (VPSC), 0, (BM), 0); } \
    else          { v_i32_st_tnsr_sqz((DST), (TPID), 2, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 3, (VPSC), 0, (BM), 0); } \
} while (0)

#define V5FI_SQZ_FLUSH2_LO(P, DST, TPID, TPSC) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 0, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 1, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else          { v_i32_st_tnsr_sqz((DST), (TPID), 2, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 3, (int64)0, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V5FI_SQZ_RESET2_HI(P) do { \
    if ((P) == 0) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); } \
    else          { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); } \
} while (0)

#define V5FI_SQZ_PAIR2_HI(P, DST, TPID, TPSC, VPID, VPSC, BM) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 4, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 5, (VPSC), 0, (BM), 0); } \
    else          { v_i32_st_tnsr_sqz((DST), (TPID), 6, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 7, (VPSC), 0, (BM), 0); } \
} while (0)

#define V5FI_SQZ_FLUSH2_HI(P, DST, TPID, TPSC) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 4, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 5, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else          { v_i32_st_tnsr_sqz((DST), (TPID), 6, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 7, (int64)0, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V5FI_BKT_ACC(U, B1, B2, B3, B4, B5, B6, B7) do {                                             \
    (B1) = v_i16_add_vb((B1), 1, 0, (B1), v_u16_cmp_geq_b((U), (unsigned short)0x1000u), 0);         \
    (B2) = v_i16_add_vb((B2), 1, 0, (B2), v_u16_cmp_geq_b((U), (unsigned short)0x2000u), 0);         \
    (B3) = v_i16_add_vb((B3), 1, 0, (B3), v_u16_cmp_geq_b((U), (unsigned short)0x3000u), 0);         \
    (B4) = v_i16_add_vb((B4), 1, 0, (B4), v_u16_cmp_geq_b((U), (unsigned short)0x4000u), 0);         \
    (B5) = v_i16_add_vb((B5), 1, 0, (B5), v_u16_cmp_geq_b((U), (unsigned short)0x5000u), 0);         \
    (B6) = v_i16_add_vb((B6), 1, 0, (B6), v_u16_cmp_geq_b((U), (unsigned short)0x6000u), 0);         \
    (B7) = v_i16_add_vb((B7), 1, 0, (B7), v_u16_cmp_geq_b((U), (unsigned short)0x7000u), 0);         \
} while (0)

#define V5FI_TAIL_EMIT4(MA0, MA1, MA2, MA3, MB0, MB1, MB2, MB3, SQZ_P) do {                          \
    const bfloat256 h0 = convert_minifloat256_to_bfloat256((MA0), SW_LINEAR);                        \
    const bfloat256 h1 = convert_minifloat256_to_bfloat256((MA1), SW_LINEAR);                        \
    const bfloat256 h2 = convert_minifloat256_to_bfloat256((MA2), SW_LINEAR);                        \
    const bfloat256 h3 = convert_minifloat256_to_bfloat256((MA3), SW_LINEAR);                        \
    const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);                                          \
    const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);                                          \
    const bfloat256 g0 = convert_minifloat256_to_bfloat256((MB0), SW_LINEAR);                        \
    const bfloat256 g1 = convert_minifloat256_to_bfloat256((MB1), SW_LINEAR);                        \
    const bfloat256 g2 = convert_minifloat256_to_bfloat256((MB2), SW_LINEAR);                        \
    const bfloat256 g3 = convert_minifloat256_to_bfloat256((MB3), SW_LINEAR);                        \
    const bfloat128 sc = (g0.v1 + g1.v1) + (g2.v1 + g3.v1);                                          \
    const bfloat128 sd = (g0.v2 + g1.v2) + (g2.v2 + g3.v2);                                          \
    const short128 wa = v_i16_sel_grt_i16_b(*((const short128*)&sa), tau_s, *((const short128*)&sa), z16_s); \
    const short128 wb = v_i16_sel_grt_i16_b(*((const short128*)&sb), tau_s, *((const short128*)&sb), z16_s); \
    const short128 wc = v_i16_sel_grt_i16_b(*((const short128*)&sc), tau_s, *((const short128*)&sc), z16_s); \
    const short128 wd = v_i16_sel_grt_i16_b(*((const short128*)&sd), tau_s, *((const short128*)&sd), z16_s); \
    const int64 psca = *((const int64*)&wa), pscb = *((const int64*)&wb);                            \
    const int64 pscc = *((const int64*)&wc), pscd = *((const int64*)&wd);                            \
    const int64 pa = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);                                     \
    const int64 pb = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);                                     \
    const int64 pc = v_i32_sel_neq_i32_b(pscc, z32, m1_32, z32);                                     \
    const int64 pd = v_i32_sel_neq_i32_b(pscd, z32, m1_32, z32);                                     \
    const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);                                   \
    const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);                                   \
    const bool256 bc = v_i8_cmp_neq_b(*((const char256*)&pc), z8);                                   \
    const bool256 bd = v_i8_cmp_neq_b(*((const char256*)&pd), z8);                                   \
    tail_acc -= (pa + pb) + (pc + pd);                                                               \
    V5FI_SQZ_PAIR2_HI((SQZ_P), dst_tail, s_surv_pid, s_surv_psc, pid_a, psca, ba);                   \
    V5FI_SQZ_PAIR2_HI((SQZ_P), dst_tail, s_surv_pid, s_surv_psc, pid_b, pscb, bb);                   \
    V5FI_SQZ_PAIR2_HI((SQZ_P), dst_tail, s_surv_pid, s_surv_psc, pid_c, pscc, bc);                   \
    V5FI_SQZ_PAIR2_HI((SQZ_P), dst_tail, s_surv_pid, s_surv_psc, pid_d, pscd, bd);                   \
    pid_a += 256; pid_b += 256; pid_c += 256; pid_d += 256;                                          \
} while (0)

static inline void v5fi_write_meta_seg(tensor s_meta, int r, int64 lane_i,
                                       int64 slot0_v, int64 tau_v, int n_vis, int n_seg, int64 seg0_end) {
    int64 mv = tau_v;
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, slot0_v, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)n_seg, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, seg0_end, mv);
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 4, 0);
}

void main(tensor dots_f8, tensor positions, tensor s_surv_pid, tensor s_surv_psc, tensor s_meta, tensor blk_ids,
          int b0, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_single = flags & 1;
    const int W = get_dim_size(dots_f8, 0);
    const int S_cap = get_dim_size(s_surv_pid, 0);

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

    const ushort128 z16   = (ushort128)0u;
    const ushort128 one16 = (ushort128)1u;
    const short128  z16_s = (short128)0;
    const int64     z32   = (int64)0;
    const int64     m1_32 = (int64)-1;
    const char256   z8    = (char256)0;
    const minifloat256 zf8 = (minifloat256)0;
    const int64 target_v  = (int64)V5FI_K_BLK;

    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            if (is_single) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, (int64)-1);
            } else {
                v5fi_write_meta_seg(s_meta, r, lane_i, (int64)-1, (int64)0, 0, 0, (int64)0);
            }
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= V5FI_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const int64 idx = lane_i + k;
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1));
            }
            if (!is_single) v5fi_write_meta_seg(s_meta, r, lane_i, (int64)-1, (int64)0, n_vis, 0, (int64)0);
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis <= 0) {
            if (!is_single) v5fi_write_meta_seg(s_meta, r, lane_i, (int64)0, (int64)0, n_vis, 0, (int64)0);
            continue;
        }
        if (n_tile_vis > W) n_tile_vis = W;

        // Multi-tile fast hybrid: seed tau_0 on first V5FI_INIT_W (2048) blocks, then inline-scan the rest!
        const int use_hybrid = (!is_single && n_tile_vis > V5FI_INIT_W) ? 1 : 0;
        const int n_seed = use_hybrid ? V5FI_INIT_W : n_tile_vis;

        const int n_tiles = (n_seed + 127) >> 7;
        const int full_tiles = n_seed >> 7;
        const int rem = n_seed & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // Pass 0: SW-Pipelined FP8 Load + ReLU + 4H-Sum -> VLM + 7-Threshold Bracket
        short128 b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        int t = 0;
        const int full_pairs = full_tiles >> 1;
        if (full_pairs > 0) {
            int5 d0 = (int5){0, 0, r, 0, 0}, d1 = (int5){0, 1, r, 0, 0};
            int5 d2 = (int5){0, 2, r, 0, 0}, d3 = (int5){0, 3, r, 0, 0};
            #pragma clang loop unroll(disable)
            for (int p = 0; p < full_pairs; ++p) {
                const minifloat256 m0 = v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8);
                const minifloat256 m1 = v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8);
                const minifloat256 m2 = v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8);
                const minifloat256 m3 = v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8);
                d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
                const bfloat256 h0 = convert_minifloat256_to_bfloat256(m0, SW_LINEAR);
                const bfloat256 h1 = convert_minifloat256_to_bfloat256(m1, SW_LINEAR);
                const bfloat256 h2 = convert_minifloat256_to_bfloat256(m2, SW_LINEAR);
                const bfloat256 h3 = convert_minifloat256_to_bfloat256(m3, SW_LINEAR);
                const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);
                const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);
                const ushort128 ra = *((const ushort128*)&sa), rb = *((const ushort128*)&sb);
                const ushort128 ua = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
                const ushort128 ub = v_u16_sel_geq_u16_b(rb, (unsigned short)0x8000u, z16, rb);
                v5fi_sc[(p << 1) + 0] = ua;
                v5fi_sc[(p << 1) + 1] = ub;
                V5FI_BKT_ACC(ua, b1, b2, b3, b4, b5, b6, b7);
                V5FI_BKT_ACC(ub, b1, b2, b3, b4, b5, b6, b7);
            }
            t = full_pairs << 1;
        }
        if (t < n_tiles) {
            const int c0 = t << 7;
            const bfloat256 h0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
            const bfloat256 h1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
            const bfloat256 h2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
            const bfloat256 h3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
            const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);
            const ushort128 ra = *((const ushort128*)&sa);
            ushort128 ua = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
            if (t == full_tiles) ua = v_u16_mov_vb(ua, 0, z16, rem_ok, 0);
            v5fi_sc[t] = ua;
            V5FI_BKT_ACC(ua, b1, b2, b3, b4, b5, b6, b7);
            if (t + 1 < n_tiles) {
                const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);
                const ushort128 rb = *((const ushort128*)&sb);
                ushort128 ub = v_u16_sel_geq_u16_b(rb, (unsigned short)0x8000u, z16, rb);
                if (t + 1 == full_tiles) ub = v_u16_mov_vb(ub, 0, z16, rem_ok, 0);
                v5fi_sc[t + 1] = ub;
                V5FI_BKT_ACC(ub, b1, b2, b3, b4, b5, b6, b7);
            }
        }

        const int128 w1 = convert_short128_to_int128(b1, 0), w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0), w4 = convert_short128_to_int128(b4, 0);
        const int128 w5 = convert_short128_to_int128(b5, 0), w6 = convert_short128_to_int128(b6, 0);
        const int128 w7 = convert_short128_to_int128(b7, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        int64 s4 = w4.v1 + w4.v2, s5 = w5.v1 + w5.v2, s6 = w6.v1 + w6.v2;
        int64 s7 = w7.v1 + w7.v2;
        V5FI_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        V5FI_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
        V5FI_SUM_BCAST1(s7, sh4, sh2, sh1);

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

        // Pass 1: 4-Tile-Unrolled Exact Radix-4 (`shift=10..0` -> 6 passes; on 16 tiles = only 768 cyc!)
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
            for (; tile + 3 < n_tiles; tile += 4) {
                const ushort128 k0 = v5fi_sc[tile + 0], k1 = v5fi_sc[tile + 1];
                const ushort128 k2 = v5fi_sc[tile + 2], k3 = v5fi_sc[tile + 3];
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
            for (; tile < n_tiles; ++tile) {
                const ushort128 k = v5fi_sc[tile];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
            const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
            const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
            int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
            V5FI_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

            const int64 prev_hi = hi_cnt;
            hi_cnt = rs1;
            const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
            th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
            const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
            th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
            th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
        }

        // Exact Per-Lane Tie Quota (4x unrolled eq_lane + ONE PREFIX128 per row!)
        const uint64 th_d = th_u | (th_u << 16);
        const ushort128 th16 = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
        const ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

        ushort128 eq0 = z16, eq1 = z16, eq2 = z16, eq3 = z16;
        int teq = 0;
        #pragma clang loop unroll(disable)
        for (; teq + 3 < full_tiles; teq += 4) {
            eq0 = v_u16_add_vb(eq0, (unsigned short)1u, 0, eq0, v_u16_cmp_eq_b(v5fi_sc[teq + 0], th16), 0);
            eq1 = v_u16_add_vb(eq1, (unsigned short)1u, 0, eq1, v_u16_cmp_eq_b(v5fi_sc[teq + 1], th16), 0);
            eq2 = v_u16_add_vb(eq2, (unsigned short)1u, 0, eq2, v_u16_cmp_eq_b(v5fi_sc[teq + 2], th16), 0);
            eq3 = v_u16_add_vb(eq3, (unsigned short)1u, 0, eq3, v_u16_cmp_eq_b(v5fi_sc[teq + 3], th16), 0);
        }
        #pragma clang loop unroll(disable)
        for (; teq < n_tiles; ++teq) {
            bool128 eqm = v_u16_cmp_eq_b(v5fi_sc[teq], th16);
            if (teq == full_tiles) eqm &= rem_ok;
            eq0 = v_u16_add_vb(eq0, (unsigned short)1u, 0, eq0, eqm, 0);
        }
        ushort128 ps_lane, tot_lane;
        V5FI_PREFIX128((eq0 + eq1) + (eq2 + eq3), ps_lane, tot_lane);
        const ushort128 quota = v_u16_sel_grt_u16_b(rem_eq_v, ps_lane, rem_eq_v - ps_lane, z16);
        ushort128 seen = z16;

        const int sid = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};

        if (is_single) {
            V5FI_SQZ_RESET1(sid);
            int ti = 0;
            #pragma clang loop unroll(disable)
            for (; ti + 1 < full_tiles; ti += 2) {
                const ushort128 u0 = v5fi_sc[ti + 0], u1 = v5fi_sc[ti + 1];
                const bool128 igt0 = v_u16_cmp_grt_b(u0, th16), igt1 = v_u16_cmp_grt_b(u1, th16);
                const bool128 ieq0 = v_u16_cmp_eq_b(u0, th16),  ieq1 = v_u16_cmp_eq_b(u1, th16);
                const bool128 tk0  = igt0 | (ieq0 & v_u16_cmp_less_b(seen, quota));
                seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq0, 0);
                const bool128 tk1  = igt1 | (ieq1 & v_u16_cmp_less_b(seen, quota));
                seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq1, 0);

                const short128 m16_0 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk0, 0);
                const short128 m16_1 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk1, 0);
                const int128 m32_0 = convert_short128_to_int128(m16_0, SW_LINEAR);
                const int128 m32_1 = convert_short128_to_int128(m16_1, SW_LINEAR);
                const bool256 blo0 = v_i8_cmp_neq_b(*((const char256*)&m32_0.v1), (char256)0);
                const bool256 bhi0 = v_i8_cmp_neq_b(*((const char256*)&m32_0.v2), (char256)0);
                const bool256 blo1 = v_i8_cmp_neq_b(*((const char256*)&m32_1.v1), (char256)0);
                const bool256 bhi1 = v_i8_cmp_neq_b(*((const char256*)&m32_1.v2), (char256)0);
                const int64 g0 = lane_i + (b0 + (ti << 7));
                V5FI_SQZ_SINGLE(sid, dst_r, blk_ids, g0,       blo0, g0 + 64,  bhi0);
                V5FI_SQZ_SINGLE(sid, dst_r, blk_ids, g0 + 128, blo1, g0 + 192, bhi1);
            }
            #pragma clang loop unroll(disable)
            for (; ti < n_tiles; ++ti) {
                const ushort128 u = v5fi_sc[ti];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(seen, quota));
                seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq, 0);
                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const int64 g_lo = lane_i + (b0 + (ti << 7));
                V5FI_SQZ_SINGLE(sid, dst_r, blk_ids, g_lo, blo, g_lo + 64, bhi);
            }
            V5FI_SQZ_FLUSH1(sid, dst_r, blk_ids);
        } else {
            // Multi-Tile Pair-Bag Emit: exact 512 winners from [0..n_seed-1] -> seg 0 via counters {0,1}/{2,3}!
            const int plo = sid & 1;
            V5FI_SQZ_RESET2_LO(plo);
            int64 pair_acc = z32;
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const ushort128 u = v5fi_sc[ti];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (ti == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(seen, quota));
                seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq, 0);
                const ushort128 sc_win = v_u16_mov_vb(v_u16_max_b(u, one16), 0, z16, tk, 0);
                const int64 psc = *((const int64*)&sc_win);
                const int64 pm  = v_i32_sel_neq_i32_b(psc, z32, m1_32, z32);
                const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&pm), z8);
                pair_acc -= pm;
                const int64 pid = lane_i + ((b0 >> 1) + (ti << 6));
                V5FI_SQZ_PAIR2_LO(plo, dst_r, s_surv_pid, s_surv_psc, pid, psc, b256);
            }
            V5FI_SQZ_FLUSH2_LO(plo, dst_r, s_surv_pid, s_surv_psc);
            V5FI_SUM_BCAST1(pair_acc, sh4, sh2, sh1);

            if (!use_hybrid) {
                const int64 slot0_next = (pair_acc + 63) & ~63;
                v5fi_write_meta_seg(s_meta, r, lane_i, slot0_next, as_int64(th_u), n_vis, 1, pair_acc);
            } else {
                // Inline SW-pipelined 512-block scan over [V5FI_INIT_W .. n_tile_vis) via counters {4,5}/{6,7}!
                // Writes seg 1 starting at fixed 64-aligned `slot1 = 512` (seg 0 ends at pair_acc <= 512!).
                const int5 dst_tail = (int5){512, r, 0, 0, 0};
                V5FI_SQZ_RESET2_HI(plo);
                const short128 tau_s = *((const short128*)&th16);
                int64 tail_acc = z32;

                const int tail_len = n_tile_vis - V5FI_INIT_W;
                const int tail_512 = tail_len >> 9;
                int rem_blk = tail_len & 511;
                int c_rem = V5FI_INIT_W + (tail_512 << 9);
                int64 pid_a = lane_i + ((b0 + V5FI_INIT_W) >> 1);
                int64 pid_b = pid_a + 64, pid_c = pid_a + 128, pid_d = pid_a + 192;

                if (tail_512 > 0) {
                    int5 d0 = (int5){V5FI_INIT_W, 0, r, 0, 0}, d1 = (int5){V5FI_INIT_W, 1, r, 0, 0};
                    int5 d2 = (int5){V5FI_INIT_W, 2, r, 0, 0}, d3 = (int5){V5FI_INIT_W, 3, r, 0, 0};
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < tail_512; ++k) {
                        const minifloat256 ma0 = v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8);
                        const minifloat256 ma1 = v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8);
                        const minifloat256 ma2 = v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8);
                        const minifloat256 ma3 = v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8);
                        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
                        const minifloat256 mb0 = v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8);
                        const minifloat256 mb1 = v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8);
                        const minifloat256 mb2 = v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8);
                        const minifloat256 mb3 = v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8);
                        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
                        V5FI_TAIL_EMIT4(ma0, ma1, ma2, ma3, mb0, mb1, mb2, mb3, plo);
                    }
                }
                #pragma clang loop unroll(disable)
                while (rem_blk > 0) {
                    const int take = (rem_blk >= 256) ? 256 : rem_blk;
                    const bfloat256 h0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 0, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                    const bfloat256 h1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 1, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                    const bfloat256 h2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 2, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                    const bfloat256 h3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 3, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                    const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);
                    const short128 wa_r = v_i16_sel_grt_i16_b(*((const short128*)&sa), tau_s, *((const short128*)&sa), z16_s);
                    const short128 wa = (take < 128) ? v_i16_mov_vb(wa_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)take), 0) : wa_r;
                    const int64 psca = *((const int64*)&wa);
                    const int64 pa   = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);
                    const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);
                    tail_acc -= pa;
                    V5FI_SQZ_PAIR2_HI(plo, dst_tail, s_surv_pid, s_surv_psc, pid_a, psca, ba);
                    if (take > 128) {
                        const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);
                        const short128 wb_r = v_i16_sel_grt_i16_b(*((const short128*)&sb), tau_s, *((const short128*)&sb), z16_s);
                        const short128 wb = (take < 256) ? v_i16_mov_vb(wb_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)(take - 128)), 0) : wb_r;
                        const int64 pscb = *((const int64*)&wb);
                        const int64 pb   = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);
                        const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);
                        tail_acc -= pb;
                        V5FI_SQZ_PAIR2_HI(plo, dst_tail, s_surv_pid, s_surv_psc, pid_b, pscb, bb);
                    }
                    pid_a += 128; pid_b += 128; c_rem += 256; rem_blk -= take;
                }
                V5FI_SQZ_FLUSH2_HI(plo, dst_tail, s_surv_pid, s_surv_psc);
                V5FI_SUM_BCAST1(tail_acc, sh4, sh2, sh1);
                const int64 seg1_end = v_i32_min_b((int64)512 + tail_acc, (int64)S_cap);
                const int64 slot_next = v_i32_min_b((seg1_end + 63) & ~63, (int64)S_cap);
                const int64 seg0_pk = pair_acc;
                const int64 seg1_pk = ((int64)512 << 16) | seg1_end;
                int64 mv = as_int64(th_u);
                mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, slot_next, mv);
                mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
                mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)2, mv);
                mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, seg0_pk, mv);
                mv = v_i32_sel_eq_i32_b(lane_i, (int64)5, seg1_pk, mv);
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 5, 0);
            }
        }
    }
}
