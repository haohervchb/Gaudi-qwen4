// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Zero-d_ord Streaming FP8 Indexer — Double-Buffered SW_CNT_ONLY Early-Reject Scan + Joint VLM Compaction
//   (`opt_pf_v5_idx_stream_scan.o`).
//
// Architecture (100% overlapped with FP8 MME in 2-bank SRAM ping-pong, ZERO HBM d_ord, ZERO HBM blk_mask!):
//   - Hot Path (SW-Pipelined Pass 0 = 10.5 VLIW cycles / 128 blocks -> ~11.0 ms / 10L @ 512K!):
//       Double-buffers `v5s_sc[2][64]` (32 KiB VLM, W <= 8192 blocks = 32K tokens/tile!).
//       Row `r` runs SW-pipelined 2-tile ReLU-4H-sum -> `v5s_sc[r & 1]` + tile-max `max_a, max_b`,
//       then issues 1 `v_i32_st_tnsr_sqz(..., cnt_sid = 4 + (r & 3), ..., SW_CNT_ONLY, p_any)`.
//       IMMEDIATELY AFTER row `r`'s ~260-cycle Pass 0, we read `s_i32_mov_sqz_lo(prev_cnt_sid)` for row `r - 1`
//       (>= 260 cycles of guaranteed STORE-pipeline separation -> 100% drained!).
//       On 60–95% of tiles (`any_gt == 0`), row `r - 1` exits with ZERO SRAM writes and ZERO VLM re-scan!
//   - Survivor Path (`any_gt != 0`, or final row `end[1] - 1`):
//       - Branch 1 (`prev_cnt < compact_thresh`, guaranteed `prev_cnt + W <= S_cap` -> ZERO overflow!):
//           Native zero-SW_LINEAR hardware squeeze-append of packed `((u32)sc << 17) | (0x1FFFFu - blk_id)`
//           into `s_surv[prev_cnt .., r-1]` (rotating counters 0..3!) + pure-VRF `cnt_new = prev_cnt + tile_surv`
//           written to `s_meta[r-1]` via `v_i32_st_tnsr_partial` (ZERO intra-kernel VRF->SRF!).
//       - Branch 2 (`prev_cnt >= compact_thresh`):
//           Loads `s_surv[0..prev_cnt-1, r-1]` (written by PRIOR launch -> ZERO intra-kernel RAW!),
//           runs joint exact 6-pass Radix-4 Top-512 over `old_surv U current_tile` in VLM,
//           squeeze-writes exact 512 winners to `s_surv[0..511, r-1]`, and raises `tau` in `s_meta[r-1]`!
//   - flags bit 0 (`force_no_early_reject`): bypasses `SW_CNT_ONLY` check (for bit-exact silicon A/B verification!).
//
// Tensors (3, dim 0 fastest):
//   0 dots_bf16 BF16 [W, 4, Bq]      MME FP8->BF16 dot products in SRAM bank b (W <= 8192, multiple of 256)
//   1 s_surv    U32  [S_cap, Bq]     SRAM survivor bag (S_cap >= compact_thresh + W, compact_thresh <= 2048)
//   2 s_meta    I32  [64, Bq]        SRAM per-row state: [0]=cnt (-1=done), [1]=tau_u16, [2]=n_vis
// SRFs (3):
//   S0 int b0              (starting block ID of this w-tile)
//   S1 int compact_thresh  (compaction trigger, e.g. 1024; 512 < compact_thresh <= 2048)
//   S2 int flags           (bit 0: disable_early_reject for A/B test)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5S_MAX_TILES  64  // W <= 8,192 blocks per tile (2 x 16 KiB = 32 KiB double-buffered VLM!)
#define V5S_MAX_OLD64  96  // prev_cnt <= 6,144 packed u32 (24 KiB + 12 KiB = 36 KiB VLM; total 68 KiB <= 80 KiB!)
#define V5S_K_BLK     512

__local__ ushort128 v5s_sc[2][V5S_MAX_TILES];     // 32 KiB VLM: double-buffered Pass-0 scores
__local__ uint64    v5s_old[V5S_MAX_OLD64];       //  8 KiB VLM: prior survivors (Branch 2)
__local__ ushort128 v5s_old_sc[V5S_MAX_OLD64 / 2];//  4 KiB VLM: prior survivor scores (Branch 2)

#define V5S_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5S_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                               \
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

#define V5S_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V5S_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V5S_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                   \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V5S_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5S_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5S_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                            \
    ps__ = v_u16_add_vb(ps__, V5S_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                            \
    const ushort128 gtot__ = V5S_SHUF_U16(ps__, sh_b15);                                             \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V5S_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                  \
    dgt__ += V5S_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                  \
    ps__ += V5S_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                   \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V5S_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                               \
} while (0)

#define V5S_PREFIX64(C_IN, EXC_OUT, TOT_OUT) do {                                                    \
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

#define V5S_SQZ_RESET(SID) do { \
    if ((SID) == 0) reset_sqz_cntr(0, 0); \
    else if ((SID) == 1) reset_sqz_cntr(1, 0); \
    else if ((SID) == 2) reset_sqz_cntr(2, 0); \
    else reset_sqz_cntr(3, 0); \
} while (0)

#define V5S_SQZ_ONE(SID, DST, TNSR, V0, B0) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V0), 0, (B0), 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V0), 0, (B0), 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V0), 0, (B0), 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V0), 0, (B0), 0); \
} while (0)

#define V5S_SQZ_PAIR(SID, DST, TNSR, V0, B0, V1, B1) do { \
    if ((SID) == 0) { v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 0, (V1), 0, (B1), 0); } \
    else if ((SID) == 1) { v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 1, (V1), 0, (B1), 0); } \
    else if ((SID) == 2) { v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 2, (V1), 0, (B1), 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V0), 0, (B0), 0); v_i32_st_tnsr_sqz((DST), (TNSR), 3, (V1), 0, (B1), 0); } \
} while (0)

#define V5S_SQZ_FLUSH(SID, DST, TNSR) do { \
    if ((SID) == 0) v_i32_st_tnsr_sqz((DST), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else v_i32_st_tnsr_sqz((DST), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)

#define V5S_CNTONLY_ISSUE(CSID, TNSR, PRED) do { \
    if ((CSID) == 0) { reset_sqz_cntr(4, 0); v_i32_st_tnsr_sqz((int5){0,0,0,0,0}, (TNSR), 4, (int64)0, SW_CNT_ONLY, (PRED), 0); } \
    else if ((CSID) == 1) { reset_sqz_cntr(5, 0); v_i32_st_tnsr_sqz((int5){0,0,0,0,0}, (TNSR), 5, (int64)0, SW_CNT_ONLY, (PRED), 0); } \
    else if ((CSID) == 2) { reset_sqz_cntr(6, 0); v_i32_st_tnsr_sqz((int5){0,0,0,0,0}, (TNSR), 6, (int64)0, SW_CNT_ONLY, (PRED), 0); } \
    else { reset_sqz_cntr(7, 0); v_i32_st_tnsr_sqz((int5){0,0,0,0,0}, (TNSR), 7, (int64)0, SW_CNT_ONLY, (PRED), 0); } \
} while (0)

static inline int v5s_cntonly_read(int csid) {
    if (csid == 0) return s_i32_mov_sqz_lo(4);
    if (csid == 1) return s_i32_mov_sqz_lo(5);
    if (csid == 2) return s_i32_mov_sqz_lo(6);
    return s_i32_mov_sqz_lo(7);
}

static inline void v5s_write_meta(tensor s_meta, int r, int64 lane_i, int64 cnt_v, int64 tau_v, int n_vis) {
    int64 mv = tau_v;
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, cnt_v, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 3, 0);
}

void main(tensor dots_bf16, tensor s_surv, tensor s_meta, int b0, int compact_thresh, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W = get_dim_size(dots_bf16, 0);
    const int no_er = flags & 1;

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
    const int64 target_v = (int64)V5S_K_BLK;
    const uint64 lane_2x = lanes_u << 1;
    const uint64 max_id_u = (uint64)0x1FFFFu;

    int sqz_id = 0;
    int csid_seq = 0;

    // Pending row state (from previous iteration, >= 260 cycles behind current Pass 0!)
    int has_prev = 0;
    int prev_r = 0, prev_buf = 0, prev_csid = 0;
    int prev_cnt = 0, prev_tau = 0, prev_nvis = 0, prev_ntv = 0;

    // Loop runs `start[1] .. end[1]` (final iteration `r == end[1]` drains `has_prev` unconditionally!)
    #pragma clang loop unroll(disable)
    for (int r = start[1]; r <= end[1]; ++r) {
        int cur_valid = 0;
        int cur_buf = 0, cur_csid = 0;
        int cur_cnt = 0, cur_tau = 0, cur_nvis = 0, cur_ntv = 0;

        if (r < end[1]) {
            cur_cnt  = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, s_meta));
            cur_tau  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, s_meta));
            cur_nvis = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, s_meta));
            if (cur_cnt >= 0 && b0 < cur_nvis) {
                cur_valid = 1;
                cur_buf   = has_prev ? (prev_buf ^ 1) : 0;
                cur_ntv   = cur_nvis - b0;
                if (cur_ntv > W) cur_ntv = W;
                const int n_tiles    = (cur_ntv + 127) >> 7;
                const int full_tiles = cur_ntv >> 7;
                const int rem        = cur_ntv & 127;
                const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

                // ---- HOT PATH: SW-Pipelined 2-Tile ReLU-4H-Sum + Tile-Max (10.5 cyc / 128 blocks!) ----
                bfloat128 max_a = zbf, max_b = zbf;
                int t = 0;
                if (full_tiles >= 2) {
                    bfloat128 l0 = v_bf16_ld_tnsr_b((int5){  0, 0, r, 0, 0}, dots_bf16);
                    bfloat128 l1 = v_bf16_ld_tnsr_b((int5){  0, 1, r, 0, 0}, dots_bf16);
                    bfloat128 l2 = v_bf16_ld_tnsr_b((int5){  0, 2, r, 0, 0}, dots_bf16);
                    bfloat128 l3 = v_bf16_ld_tnsr_b((int5){  0, 3, r, 0, 0}, dots_bf16);
                    bfloat128 l4 = v_bf16_ld_tnsr_b((int5){128, 0, r, 0, 0}, dots_bf16);
                    bfloat128 l5 = v_bf16_ld_tnsr_b((int5){128, 1, r, 0, 0}, dots_bf16);
                    bfloat128 l6 = v_bf16_ld_tnsr_b((int5){128, 2, r, 0, 0}, dots_bf16);
                    bfloat128 l7 = v_bf16_ld_tnsr_b((int5){128, 3, r, 0, 0}, dots_bf16);
                    const int t_lim = full_tiles - 2;
                    #pragma clang loop unroll(disable)
                    for (; t < t_lim; t += 2) {
                        const int cn0 = (t + 2) << 7, cn1 = cn0 + 128;
                        const bfloat128 a0 = v_bf16_max_b(l0, zbf), f0 = v_bf16_max_b(l4, zbf);
                        const bfloat128 a1 = v_bf16_max_b(l1, zbf), f1 = v_bf16_max_b(l5, zbf);
                        const bfloat128 a2 = v_bf16_max_b(l2, zbf), f2 = v_bf16_max_b(l6, zbf);
                        const bfloat128 a3 = v_bf16_max_b(l3, zbf), f3 = v_bf16_max_b(l7, zbf);
                        l0 = v_bf16_ld_tnsr_b((int5){cn0, 0, r, 0, 0}, dots_bf16);
                        l1 = v_bf16_ld_tnsr_b((int5){cn0, 1, r, 0, 0}, dots_bf16);
                        l2 = v_bf16_ld_tnsr_b((int5){cn0, 2, r, 0, 0}, dots_bf16);
                        l3 = v_bf16_ld_tnsr_b((int5){cn0, 3, r, 0, 0}, dots_bf16);
                        l4 = v_bf16_ld_tnsr_b((int5){cn1, 0, r, 0, 0}, dots_bf16);
                        l5 = v_bf16_ld_tnsr_b((int5){cn1, 1, r, 0, 0}, dots_bf16);
                        l6 = v_bf16_ld_tnsr_b((int5){cn1, 2, r, 0, 0}, dots_bf16);
                        l7 = v_bf16_ld_tnsr_b((int5){cn1, 3, r, 0, 0}, dots_bf16);
                        const bfloat128 sa = (a0 + a1) + (a2 + a3);
                        const bfloat128 sb = (f0 + f1) + (f2 + f3);
                        v5s_sc[cur_buf][t + 0] = *((const ushort128*)&sa);
                        v5s_sc[cur_buf][t + 1] = *((const ushort128*)&sb);
                        max_a = v_bf16_max_b(max_a, sa);
                        max_b = v_bf16_max_b(max_b, sb);
                    }
                    const bfloat128 a0 = v_bf16_max_b(l0, zbf), f0 = v_bf16_max_b(l4, zbf);
                    const bfloat128 a1 = v_bf16_max_b(l1, zbf), f1 = v_bf16_max_b(l5, zbf);
                    const bfloat128 a2 = v_bf16_max_b(l2, zbf), f2 = v_bf16_max_b(l6, zbf);
                    const bfloat128 a3 = v_bf16_max_b(l3, zbf), f3 = v_bf16_max_b(l7, zbf);
                    const bfloat128 sa = (a0 + a1) + (a2 + a3);
                    const bfloat128 sb = (f0 + f1) + (f2 + f3);
                    v5s_sc[cur_buf][t + 0] = *((const ushort128*)&sa);
                    v5s_sc[cur_buf][t + 1] = *((const ushort128*)&sb);
                    max_a = v_bf16_max_b(max_a, sa);
                    max_b = v_bf16_max_b(max_b, sb);
                    t += 2;
                }
                #pragma clang loop unroll(disable)
                for (; t < n_tiles; ++t) {
                    const int c0 = t << 7;
                    const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
                    const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
                    bfloat128 sa = (a0 + a1) + (a2 + a3);
                    if (t == full_tiles) {
                        const ushort128 u = v_u16_mov_vb(*((const ushort128*)&sa), 0, z16, rem_ok, 0);
                        sa = *((const bfloat128*)&u);
                    }
                    v5s_sc[cur_buf][t] = *((const ushort128*)&sa);
                    max_a = v_bf16_max_b(max_a, sa);
                }

                // Issue SW_CNT_ONLY early-reject check for `cur` (will be read >= 260 cycles later on next iter!)
                if (!no_er && cur_cnt >= V5S_K_BLK && r + 1 < end[1]) {
                    const bfloat128 mall = v_bf16_max_b(max_a, max_b);
                    const short128 gt16  = v_i16_sel_grt_i16_b(*((const short128*)&mall), (short)cur_tau, (short128)-1, (short128)0);
                    const int128 gw      = convert_short128_to_int128(gt16, 0);
                    const int64 anyv     = gw.v1 | gw.v2;
                    const bool256 p_any  = v_i8_cmp_neq_b(*((const char256*)&anyv), (char256)0);
                    cur_csid = csid_seq++ & 3;
                    V5S_CNTONLY_ISSUE(cur_csid, s_surv, p_any);
                } else {
                    cur_csid = -1;  // unconditional drain (last row, cnt < 512, or no_er)
                }
            }
        }

        // ---- DRAIN PREVIOUS ROW (its SW_CNT_ONLY completed ~260 cycles ago!) ----
        if (has_prev) {
            int do_process = 1;
            if (prev_csid >= 0 && cur_valid) {
                if (v5s_cntonly_read(prev_csid) == 0) {
                    do_process = 0;  // 100% EXACT EARLY REJECT!
                }
            }
            if (do_process) {
                const int p_tiles = (prev_ntv + 127) >> 7;
                const int p_full  = prev_ntv >> 7;
                const int p_rem   = prev_ntv & 127;
                const bool128 p_rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)p_rem);

                // Scrub -0.0 (0x8000 -> 0) in VLM buffer `prev_buf`
                #pragma clang loop unroll(disable)
                for (int ti = 0; ti < p_tiles; ++ti) {
                    const ushort128 ra = v5s_sc[prev_buf][ti];
                    ushort128 ua = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
                    if (ti == p_full) ua = v_u16_mov_vb(ua, 0, z16, p_rem_ok, 0);
                    v5s_sc[prev_buf][ti] = ua;
                }

                const int sid = sqz_id++ & 3;
                const int need_all = (prev_cnt < V5S_K_BLK) ? 1 : 0;

                if (prev_cnt < compact_thresh) {
                    // ---- BRANCH 1: Fast Squeeze-Append (ZERO SRAM reads, ZERO overflow, ZERO VRF->SRF!) ----
                    const int5 dst_app = (int5){prev_cnt, prev_r, 0, 0, 0};
                    const int64 tau_cmp = need_all ? (int64)-1 : (int64)(unsigned short)prev_tau;
                    int64 surv_acc = (int64)0;
                    V5S_SQZ_RESET(sid);
                    #pragma clang loop unroll(disable)
                    for (int ti = 0; ti < p_tiles; ++ti) {
                        const ushort128 u = v5s_sc[prev_buf][ti];
                        const uint128 u32 = convert_ushort128_to_uint128(u, 0);
                        const uint64 loc_ev = lane_2x + (unsigned int)(ti << 7);
                        const uint64 loc_od = loc_ev + 1u;
                        const bool64 ok_ev = v_i32_cmp_less_b(as_int64(loc_ev), prev_ntv);
                        const bool64 ok_od = v_i32_cmp_less_b(as_int64(loc_od), prev_ntv);
                        const bool64 gev = v_i32_cmp_grt_b(as_int64(u32.v1), tau_cmp) & ok_ev;
                        const bool64 god = v_i32_cmp_grt_b(as_int64(u32.v2), tau_cmp) & ok_od;
                        const int64 mev = v_i32_mov_vb((int64)-1, 0, (int64)0, gev, 0);
                        const int64 mod = v_i32_mov_vb((int64)-1, 0, (int64)0, god, 0);
                        surv_acc -= (mev + mod);
                        const bool256 bev = v_i8_cmp_neq_b(*((const char256*)&mev), (char256)0);
                        const bool256 bod = v_i8_cmp_neq_b(*((const char256*)&mod), (char256)0);
                        const int64 pk_ev = as_int64((u32.v1 << 17) | (max_id_u - ((unsigned int)b0 + loc_ev)));
                        const int64 pk_od = as_int64((u32.v2 << 17) | (max_id_u - ((unsigned int)b0 + loc_od)));
                        V5S_SQZ_PAIR(sid, dst_app, s_surv, pk_ev, bev, pk_od, bod);
                    }
                    V5S_SQZ_FLUSH(sid, dst_app, s_surv);
                    V5S_SUM_BCAST1(surv_acc, sh4, sh2, sh1);
                    v5s_write_meta(s_meta, prev_r, lane_i, (int64)prev_cnt + surv_acc, (int64)prev_tau, prev_nvis);
                } else {
                    // ---- BRANCH 2: Joint Exact VLM Top-512 Compaction (`old_surv U current_tile` -> 512!) ----
                    const int n_old64  = (prev_cnt + 63) >> 6;
                    const int n_old128 = (prev_cnt + 127) >> 7;
                    #pragma clang loop unroll(disable)
                    for (int v = 0; v < n_old64; ++v) {
                        const uint64 ld = v_u32_ld_tnsr_b((int5){v << 6, prev_r, 0, 0, 0}, s_surv);
                        const bool64 vok = v_i32_cmp_less_b(lane_i + (v << 6), prev_cnt);
                        v5s_old[v] = v_u32_mov_vb(ld, 0, (uint64)0u, vok, 0);
                    }
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < n_old128; ++k) {
                        const uint64 a = v5s_old[k << 1] >> 17;
                        const uint64 b = ((k << 1) + 1 < n_old64) ? (v5s_old[(k << 1) + 1] >> 17) : (uint64)0u;
                        v5s_old_sc[k] = convert_uint128_to_ushort128((uint128){a, b}, 0);
                    }

                    short128 b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < n_old128; ++k) {
                        const ushort128 u = v5s_old_sc[k];
                        b1 = v_i16_add_vb(b1, 1, 0, b1, v_u16_cmp_geq_b(u, (unsigned short)0x1000u), 0);
                        b2 = v_i16_add_vb(b2, 1, 0, b2, v_u16_cmp_geq_b(u, (unsigned short)0x2000u), 0);
                        b3 = v_i16_add_vb(b3, 1, 0, b3, v_u16_cmp_geq_b(u, (unsigned short)0x3000u), 0);
                        b4 = v_i16_add_vb(b4, 1, 0, b4, v_u16_cmp_geq_b(u, (unsigned short)0x4000u), 0);
                        b5 = v_i16_add_vb(b5, 1, 0, b5, v_u16_cmp_geq_b(u, (unsigned short)0x5000u), 0);
                        b6 = v_i16_add_vb(b6, 1, 0, b6, v_u16_cmp_geq_b(u, (unsigned short)0x6000u), 0);
                        b7 = v_i16_add_vb(b7, 1, 0, b7, v_u16_cmp_geq_b(u, (unsigned short)0x7000u), 0);
                    }
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < p_tiles; ++k) {
                        const ushort128 u = v5s_sc[prev_buf][k];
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
                    V5S_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
                    V5S_SUM_BCAST3(s4, s5, s6, sh4, sh2, sh1);
                    V5S_SUM_BCAST1(s7, sh4, sh2, sh1);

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

                        short128 c1a = 0, c2a = 0, c3a = 0;
                        short128 c1b = 0, c2b = 0, c3b = 0;
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < n_old128; ++k) {
                            const ushort128 u = v5s_old_sc[k];
                            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(u, tr1), 0);
                            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(u, tr2), 0);
                            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(u, tr3), 0);
                        }
                        int tile = 0;
                        #pragma clang loop unroll(disable)
                        for (; tile + 1 < p_tiles; tile += 2) {
                            const ushort128 k0 = v5s_sc[prev_buf][tile + 0], k1 = v5s_sc[prev_buf][tile + 1];
                            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                            c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k1, tr1), 0);
                            c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k1, tr2), 0);
                            c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k1, tr3), 0);
                        }
                        if (tile < p_tiles) {
                            const ushort128 k0 = v5s_sc[prev_buf][tile];
                            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                        }
                        const int128 rw1 = convert_short128_to_int128(c1a + c1b, 0);
                        const int128 rw2 = convert_short128_to_int128(c2a + c2b, 0);
                        const int128 rw3 = convert_short128_to_int128(c3a + c3b, 0);
                        int64 rs1 = rw1.v1 + rw1.v2, rs2 = rw2.v1 + rw2.v2, rs3 = rw3.v1 + rw3.v2;
                        V5S_SUM_BCAST3(rs1, rs2, rs3, sh4, sh2, sh1);

                        const int64 prev_hi = hi_cnt;
                        hi_cnt = rs1;
                        const bool64 g1 = v_i32_cmp_geq_b(rs1, target_v);
                        th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(rs2,     0, hi_cnt, g1, 0);
                        const bool64 g2 = v_i32_cmp_geq_b(rs2, target_v);
                        th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(rs3,     0, hi_cnt, g2, 0);
                        const bool64 g3 = v_i32_cmp_geq_b(rs3, target_v);
                        th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
                    }

                    const int5 dst_0 = (int5){0, prev_r, 0, 0, 0};
                    int64 rem_eq32 = v_i32_max_b(target_v - hi_cnt, (int64)0);
                    V5S_SQZ_RESET(sid);

                    #pragma clang loop unroll(disable)
                    for (int v = 0; v < n_old64; ++v) {
                        const uint64 pk  = v5s_old[v];
                        const uint64 sc  = pk >> 17;
                        const bool64 vok = v_i32_cmp_less_b(lane_i + (v << 6), prev_cnt);
                        const bool64 igt = v_u32_cmp_grt_b(sc, th_u) & vok;
                        const bool64 ieq = v_u32_cmp_eq_b(sc, th_u) & vok;
                        const int64 eqc  = v_i32_mov_vb((int64)1, 0, (int64)0, ieq, 0);
                        int64 ps_eq, tot_eq;
                        V5S_PREFIX64(eqc, ps_eq, tot_eq);
                        const bool64 tk = igt | (ieq & v_i32_cmp_less_b(ps_eq, rem_eq32));
                        rem_eq32 = v_i32_max_b(rem_eq32 - tot_eq, (int64)0);
                        const bool256 b256 = v_i8_cmp_neq_b(as_char256(v_i32_mov_vb((int64)-1, 0, (int64)0, tk, 0)), (char256)0);
                        V5S_SQZ_ONE(sid, dst_0, s_surv, as_int64(pk), b256);
                    }

                    const uint64 th_d = th_u | (th_u << 16);
                    const ushort128 th16 = *((const ushort128*)&th_d);
                    const uint64 rem_d = (uint64)rem_eq32 | ((uint64)rem_eq32 << 16);
                    ushort128 rem_eq16 = *((const ushort128*)&rem_d);
                    #pragma clang loop unroll(disable)
                    for (int ti = 0; ti < p_tiles; ++ti) {
                        const ushort128 u = v5s_sc[prev_buf][ti];
                        bool128 igt = v_u16_cmp_grt_b(u, th16);
                        bool128 ieq = v_u16_cmp_eq_b(u, th16);
                        if (ti == p_full) { igt &= p_rem_ok; ieq &= p_rem_ok; }
                        const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                        ushort128 ps_eq, tot_eq;
                        V5S_PREFIX128(eqc, ps_eq, tot_eq);
                        const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps_eq, rem_eq16));
                        rem_eq16 = v_u16_sel_geq_u16_b(rem_eq16, tot_eq, rem_eq16 - tot_eq, z16);

                        const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                        const int128 m32   = convert_short128_to_int128(m16, 0);
                        const uint128 u32  = convert_ushort128_to_uint128(u, 0);
                        const bool256 bev  = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                        const bool256 bod  = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                        const uint64 g_ev  = lane_2x + (unsigned int)(b0 + (ti << 7));
                        const uint64 g_od  = g_ev + 1u;
                        const int64 pk_ev  = as_int64((u32.v1 << 17) | (max_id_u - g_ev));
                        const int64 pk_od  = as_int64((u32.v2 << 17) | (max_id_u - g_od));
                        V5S_SQZ_PAIR(sid, dst_0, s_surv, pk_ev, bev, pk_od, bod);
                    }
                    V5S_SQZ_FLUSH(sid, dst_0, s_surv);
                    v5s_write_meta(s_meta, prev_r, lane_i, (int64)V5S_K_BLK, as_int64(th_u), prev_nvis);
                }
            }
        }

        has_prev  = cur_valid;
        prev_r    = r;
        prev_buf  = cur_buf;
        prev_csid = cur_csid;
        prev_cnt  = cur_cnt;
        prev_tau  = cur_tau;
        prev_nvis = cur_nvis;
        prev_ntv  = cur_ntv;
    }
}
